"""Offline Qwen3-VL inference for the VREF STG RLVR pool."""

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
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from training.data.vref import VRefSTGInferenceDataset, vref_inference_collate
from training.vref.schema import load_internal_annotations, load_vref_annotations, score_completion
from training.model_loader import normalize_qwen3_config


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
    parser.add_argument("--max-frames", type=int, default=448)
    parser.add_argument("--image-min-pixels", type=int, default=16 * 28 * 28)
    parser.add_argument("--image-max-pixels", type=int, default=576 * 28 * 28)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--disable-flash-attn", action="store_true")
    return parser.parse_args()


def _repair_and_load_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    valid_rows = []
    repaired = False
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
                if not isinstance(row.get("id"), str):
                    raise ValueError("missing id")
                valid_rows.append(row)
            except (json.JSONDecodeError, ValueError):
                repaired = True
    if repaired:
        temporary = path.with_suffix(path.suffix + ".repair")
        with temporary.open("w", encoding="utf-8") as handle:
            for row in valid_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    return {row["id"] for row in valid_rows}


def main():
    args = parse_args()
    if args.rank < 0 or args.rank >= args.world_size:
        raise ValueError("rank must be in [0, world_size)")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_path = Path(args.output_shard)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not args.resume:
        raise FileExistsError(f"output exists; pass --resume to continue: {output_path}")
    completed_ids = _repair_and_load_completed(output_path) if args.resume else set()

    if args.canonical_input and Path(args.canonical_input).is_file():
        annotations = load_internal_annotations(args.canonical_input)
        if args.limit is not None:
            annotations = annotations[: args.limit]
    else:
        annotations = load_vref_annotations(
            args.data_path,
            args.durations_csv,
            data_root=args.data_root,
            require_media=True,
            limit=args.limit,
        )
    annotations.sort(key=lambda row: (-row["duration"], row["id"]))
    assigned = annotations[args.rank :: args.world_size]
    pending = [row for row in assigned if row["id"] not in completed_ids]
    print(
        f"rank={args.rank}/{args.world_size} assigned={len(assigned)} "
        f"completed={len(completed_ids)} pending={len(pending)}",
        flush=True,
    )
    if not pending:
        return

    config = normalize_qwen3_config(
        AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    )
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
        extra_special_tokens={},
    )
    data_args = SimpleNamespace(
        min_tokens=args.min_tokens,
        total_tokens=args.total_tokens,
        fps=args.fps,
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
        "collate_fn": partial(vref_inference_collate, processor=processor),
    }
    if args.num_workers > 0:
        loader_kwargs.update(prefetch_factor=2, persistent_workers=True)
    data_loader = DataLoader(dataset, **loader_kwargs)

    started = time.monotonic()
    with output_path.open("a", encoding="utf-8", buffering=1) as output:
        for step, data in enumerate(data_loader, 1):
            inputs = data["inputs"].to("cuda", non_blocking=True)
            annotation = data["annos"][0]
            with torch.inference_mode():
                output_ids = model.generate(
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
                output_ids[:, prompt_length:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            scores = score_completion(answer, annotation)
            result = dict(annotation)
            result.update(
                {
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
                }
            )
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            if step % 10 == 0 or step == len(pending):
                elapsed = max(time.monotonic() - started, 1e-6)
                print(
                    f"rank={args.rank} progress={step}/{len(pending)} "
                    f"rate={step / elapsed:.3f} samples/s reward={scores['reward']:.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
