#!/usr/bin/env python3
"""Encode representative VREF rows with the installed Qwen3.5 ms-swift template."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
from typing import Any


NEGATIVE_RESPONSE = "No matching query target is present in the video."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--require-negative", action="store_true")
    parser.add_argument(
        "--position-encoding-mode",
        choices=("native_mrope", "timelens_interleaved"),
        default="native_mrope",
    )
    parser.add_argument("--template")
    parser.add_argument("--external-plugins", nargs="*", default=[])
    return parser.parse_args()


def load_examples(path: Path, require_negative: bool) -> list[dict[str, Any]]:
    positive = None
    negative = None
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = json.loads(line)
            response = record["messages"][-1]["content"]
            if response == NEGATIVE_RESPONSE:
                negative = negative or record
            else:
                positive = positive or record
            if positive is not None and (negative is not None or not require_negative):
                break
    if positive is None:
        raise RuntimeError("no positive row found")
    if require_negative and negative is None:
        raise RuntimeError("no negative row found")
    return [positive] + ([negative] if negative is not None and require_negative else [])


def main() -> int:
    args = parse_args()
    required_env = (
        "FORCE_QWENVL_VIDEO_READER",
        "FPS",
        "FPS_MIN_FRAMES",
        "FPS_MAX_FRAMES",
        "VIDEO_TOTAL_TOKEN_NUM",
        "MODEL_SEQ_LEN",
    )
    missing_env = [key for key in required_env if not os.environ.get(key)]
    if missing_env:
        raise RuntimeError(f"missing video environment settings: {missing_env}")
    if os.environ["FORCE_QWENVL_VIDEO_READER"] != "torchcodec":
        raise RuntimeError("template smoke requires the TorchCodec video reader")

    for index, plugin in enumerate(args.external_plugins):
        plugin_path = Path(plugin).resolve()
        spec = importlib.util.spec_from_file_location(f"qwen35_smoke_plugin_{index}", plugin_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load external plugin: {plugin_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

    from swift import get_processor, get_template

    processor = get_processor(str(args.model), download_model=False)
    template = get_template(
        processor,
        template_type=args.template,
        max_length=65536,
        loss_scale="ignore_empty_think",
        add_non_thinking_prefix=True,
        truncation_strategy="raise",
    )
    template.set_mode("train")

    results = []
    for record in load_examples(args.dataset, args.require_negative):
        user_text = record["messages"][0]["content"]
        response = record["messages"][-1]["content"]
        if user_text.count("<video>") != 1 or user_text.count("<image>") != 1:
            raise RuntimeError(f"{record['id']}: duplicate or missing placeholders")
        if len(record.get("videos", [])) != 1 or len(record.get("images", [])) != 1:
            raise RuntimeError(f"{record['id']}: expected one video and one image")

        encoded = template.encode(record, return_template_inputs=True)
        template_inputs = encoded["template_inputs"]
        min_frames = int(os.environ["FPS_MIN_FRAMES"])
        max_frames = int(os.environ["FPS_MAX_FRAMES"])
        if args.position_encoding_mode == "native_mrope":
            if len(template_inputs.videos) != 1 or len(template_inputs.images) != 1:
                raise RuntimeError(f"{record['id']}: native template received duplicated media")
            video = template_inputs.videos[0]
            if not hasattr(video, "shape") or len(video.shape) != 4:
                raise RuntimeError(f"{record['id']}: template did not decode video frames")
            sampled_frames = int(video.shape[0])
            video_metadata = template_inputs.mm_processor_kwargs.get("video_metadata", [{}])[0]
            video_backend = video_metadata.get("video_backend")
        else:
            audits = template_inputs.extra_kwargs.get("temporal_encoding_audit", [])
            if len(audits) != 1 or template_inputs.videos:
                raise RuntimeError(f"{record['id']}: interleaved template did not consume one video")
            sampled_frames = int(audits[0]["frame_count"])
            video_backend = audits[0]["video_backend"]
            if len(template_inputs.images) != sampled_frames + 1:
                raise RuntimeError(f"{record['id']}: expected sampled frames plus one reference image")
            decoded_text = template.safe_decode(encoded["input_ids"])
            for timestamp in audits[0]["timestamps"]:
                if f"{timestamp:.1f} seconds" not in decoded_text:
                    raise RuntimeError(f"{record['id']}: missing interleaved timestamp {timestamp:.1f}")
        if not min_frames <= sampled_frames <= max_frames:
            raise RuntimeError(
                f"{record['id']}: sampled {sampled_frames} frames outside {min_frames}-{max_frames}"
            )
        if video_backend != "torchcodec":
            raise RuntimeError(f"{record['id']}: expected torchcodec backend, found {video_backend!r}")
        labels_text = template.safe_decode(encoded["labels"])
        if response not in labels_text:
            raise RuntimeError(f"{record['id']}: labels do not preserve the assistant response")
        results.append({
            "id": record["id"],
            "kind": "negative" if response == NEGATIVE_RESPONSE else "positive",
            "input_tokens": len(encoded["input_ids"]),
            "supervised_tokens": sum(token != -100 for token in encoded["labels"]),
            "position_encoding_mode": args.position_encoding_mode,
            "videos": len(template_inputs.videos),
            "images": len(template_inputs.images),
            "sampled_video_frames": sampled_frames,
            "video_backend": video_backend,
            "labels_preserved": True,
        })

    report = {
        "status": "passed",
        "model": str(args.model.resolve()),
        "dataset": str(args.dataset.resolve()),
        "video_reader": os.environ["FORCE_QWENVL_VIDEO_READER"],
        "position_encoding_mode": args.position_encoding_mode,
        "template": args.template or "qwen3_5",
        "fps": float(os.environ["FPS"]),
        "frame_bounds": [int(os.environ["FPS_MIN_FRAMES"]), int(os.environ["FPS_MAX_FRAMES"])],
        "video_budget_model_seq_len": int(os.environ["MODEL_SEQ_LEN"]),
        "video_total_token_budget": int(os.environ["VIDEO_TOTAL_TOKEN_NUM"]),
        "examples": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
