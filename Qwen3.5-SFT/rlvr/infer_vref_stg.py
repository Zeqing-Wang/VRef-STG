#!/usr/bin/env python3
"""Deterministic offline Qwen3.5 inference for TimeLens VREF difficulty scoring."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from qwen_vl_utils import process_vision_info
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor


REPO_ROOT = Path(__file__).resolve().parents[2]
TIMELENS_ROOT = REPO_ROOT / "TimeLens"
QWEN35_ROOT = Path(__file__).resolve().parents[1]
if str(TIMELENS_ROOT) not in sys.path:
    sys.path.insert(0, str(TIMELENS_ROOT))
if str(QWEN35_ROOT) not in sys.path:
    sys.path.insert(0, str(QWEN35_ROOT))

from positional_encoding.temporal_config import load_manifest
from positional_encoding.timelens_interleaved import expand_openai_messages
from training.data.vref import VRefSTGInferenceDataset
from training.vref.schema import load_internal_annotations, load_vref_annotations, score_completion


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--canonical-input")
    parser.add_argument("--durations-csv", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output-shard", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-tokens", type=int, default=64)
    parser.add_argument("--total-tokens", type=int, default=14336)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=448)
    parser.add_argument("--image-min-pixels", type=int, default=16 * 28 * 28)
    parser.add_argument("--image-max-pixels", type=int, default=576 * 28 * 28)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--disable-flash-attn", action="store_true")
    parser.add_argument(
        "--position-encoding-mode",
        choices=("native_mrope", "timelens_interleaved"),
        default="native_mrope",
    )
    parser.add_argument("--temporal-encoding-config")
    return parser.parse_args()


def _repair_and_load_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    rows = []
    repaired = False
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
                if not isinstance(row.get("id"), str):
                    raise ValueError("missing id")
                rows.append(row)
            except (json.JSONDecodeError, ValueError):
                repaired = True
    if repaired:
        temporary = path.with_suffix(path.suffix + ".repair")
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    return {row["id"] for row in rows}


def _collate(batch, processor, position_encoding_mode="native_mrope", total_tokens=10240):
    messages = [item["messages"] for item in batch]
    annotations = [item["anno"] for item in batch]
    temporal_audits = [[] for _ in batch]
    if position_encoding_mode == "timelens_interleaved":
        expanded_messages = []
        temporal_audits = []
        for message in messages:
            expanded, audits = expand_openai_messages(
                message,
                image_patch_size=16,
                total_tokens=total_tokens,
            )
            expanded_messages.append(expanded)
            temporal_audits.append(audits)
        messages = expanded_messages
    texts = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    images, videos, video_kwargs = process_vision_info(
        messages,
        image_patch_size=16,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    if videos is not None:
        videos, video_metadata = zip(*videos)
        videos, video_metadata = list(videos), list(video_metadata)
    else:
        video_metadata = None
    inputs = processor(
        text=texts,
        images=images,
        videos=videos,
        video_metadata=video_metadata,
        padding=True,
        padding_side="left",
        return_tensors="pt",
        do_resize=False,
        **video_kwargs,
    )
    return {"inputs": inputs, "annos": annotations, "temporal_audits": temporal_audits}


def _validate_temporal_config(args):
    if not args.temporal_encoding_config:
        if args.position_encoding_mode != "native_mrope":
            raise ValueError("--temporal-encoding-config is required for a non-native encoding mode")
        return None
    manifest = load_manifest(args.temporal_encoding_config)
    expected = {
        "position_encoding_mode": args.position_encoding_mode,
        "fps": args.fps,
        "min_frames": args.min_frames,
        "max_frames": args.max_frames,
        "video_total_token_num": args.total_tokens,
    }
    actual = {
        "position_encoding_mode": manifest["position_encoding_mode"],
        "fps": manifest["sampling"]["fps"],
        "min_frames": manifest["sampling"]["min_frames"],
        "max_frames": manifest["sampling"]["max_frames"],
        "video_total_token_num": manifest["sampling"]["video_total_token_num"],
    }
    if actual != expected:
        raise ValueError(f"train/eval temporal encoding mismatch: expected {expected}, manifest has {actual}")
    return manifest


def main():
    args = parse_args()
    temporal_manifest = _validate_temporal_config(args)
    if args.rank < 0 or args.rank >= args.world_size:
        raise ValueError("rank must be in [0, world_size)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output = Path(args.output_shard)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.resume:
        raise FileExistsError(f"output exists; pass --resume: {output}")
    completed = _repair_and_load_completed(output) if args.resume else set()
    if args.canonical_input and Path(args.canonical_input).is_file():
        annotations = load_internal_annotations(args.canonical_input)
        if args.limit is not None:
            annotations = annotations[:args.limit]
    else:
        annotations = load_vref_annotations(
            args.data_path,
            args.durations_csv,
            data_root=args.data_root,
            require_media=True,
            limit=args.limit,
        )
    annotations.sort(key=lambda row: (-row["duration"], row["id"]))
    assigned = annotations[args.rank::args.world_size]
    pending = [row for row in assigned if row["id"] not in completed]
    print(f"rank={args.rank}/{args.world_size} assigned={len(assigned)} pending={len(pending)}", flush=True)
    if not pending:
        return

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    if getattr(config, "model_type", None) not in {"qwen3_5", "qwen3_5_moe"}:
        raise ValueError(f"expected Qwen3.5, found model_type={getattr(config, 'model_type', None)!r}")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa" if args.disable_flash_attn else "flash_attention_2",
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        padding_side="left",
        trust_remote_code=True,
    )
    data_args = SimpleNamespace(
        min_tokens=args.min_tokens,
        total_tokens=args.total_tokens,
        fps=args.fps,
        fps_min_frames=args.min_frames,
        fps_max_frames=args.max_frames,
        image_min_pixels=args.image_min_pixels,
        image_max_pixels=args.image_max_pixels,
    )
    dataset = VRefSTGInferenceDataset(pending, data_args)
    loader_kwargs = {
        "batch_size": 1,
        "shuffle": False,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "collate_fn": partial(
            _collate,
            processor=processor,
            position_encoding_mode=args.position_encoding_mode,
            total_tokens=args.total_tokens,
        ),
    }
    if args.num_workers > 0:
        loader_kwargs.update(prefetch_factor=2, persistent_workers=True)
    data_loader = DataLoader(dataset, **loader_kwargs)

    started = time.monotonic()
    with output.open("a", encoding="utf-8", buffering=1) as handle:
        for step, data in enumerate(data_loader, 1):
            inputs = data["inputs"].to("cuda", non_blocking=True)
            annotation = data["annos"][0]
            temporal_audits = data["temporal_audits"][0]
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=None,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                )
            prompt_length = inputs.input_ids.shape[1]
            answer = processor.batch_decode(
                generated[:, prompt_length:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            scores = score_completion(answer, annotation)
            result = dict(annotation)
            result.update({
                "offline_prediction": answer,
                "format_valid": scores["format_valid"],
                "tiou": scores["tiou"],
                "bbox_iou_start": scores["bbox_iou_start"],
                "bbox_iou_end": scores["bbox_iou_end"],
                "bbox_iou": scores["bbox_iou"],
                "reward": scores["reward"],
                "iou": scores["reward"],
                "parse_error": scores["parse_error"],
                "offline_rank": args.rank,
            })
            if temporal_manifest is not None:
                result.update({
                    "position_encoding_mode": args.position_encoding_mode,
                    "temporal_encoding_fingerprint": temporal_manifest["fingerprint"],
                    "temporal_encoding_audit": temporal_audits,
                })
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            if step % 10 == 0 or step == len(pending):
                elapsed = max(time.monotonic() - started, 1e-6)
                print(f"rank={args.rank} progress={step}/{len(pending)} rate={step / elapsed:.3f} samples/s", flush=True)


if __name__ == "__main__":
    main()
