#!/usr/bin/env python3
"""Write and validate immutable temporal-encoding experiment manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
VALID_MODES = {"native_mrope", "timelens_interleaved"}


def fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    if args.mode not in VALID_MODES:
        raise ValueError(f"unsupported temporal encoding mode: {args.mode}")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "position_encoding_mode": args.mode,
        "template": args.template or "qwen3_5",
        "model": str(Path(args.model).resolve()),
        "dataset": {
            "source": str(Path(args.annotation).resolve()),
            "prepared": str(Path(args.prepared).resolve()),
            "rows": args.rows,
            "negatives": args.negatives,
        },
        "sampling": {
            "fps": args.fps,
            "min_frames": args.min_frames,
            "max_frames": args.max_frames,
            "video_total_token_num": args.total_tokens,
            "model_seq_len": args.model_seq_len,
            "coverage": "full_duration_uniform",
        },
        "timestamp": {
            "format": "{seconds:.1f} seconds",
            "source": "sampled_frame_index/source_fps",
            "interleaved_before_each_frame": args.mode == "timelens_interleaved",
        },
        "visual_position_encoding": (
            "independent_image_spatial_mrope_no_cross_frame_temporal_axis"
            if args.mode == "timelens_interleaved"
            else "qwen3.5_native_timestamp_aware_3d_mrope"
        ),
    }
    return {**payload, "fingerprint": fingerprint(payload)}


def load_manifest(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    recorded = payload.pop("fingerprint", None)
    actual = fingerprint(payload)
    if recorded != actual:
        raise ValueError(f"temporal manifest fingerprint mismatch: {path}")
    payload["fingerprint"] = recorded
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    write = subparsers.add_parser("write")
    write.add_argument("--output", type=Path, required=True)
    write.add_argument("--mode", required=True, choices=sorted(VALID_MODES))
    write.add_argument("--template")
    write.add_argument("--model", required=True)
    write.add_argument("--annotation", required=True)
    write.add_argument("--prepared", required=True)
    write.add_argument("--rows", type=int, required=True)
    write.add_argument("--negatives", type=int, required=True)
    write.add_argument("--fps", type=float, required=True)
    write.add_argument("--min-frames", type=int, required=True)
    write.add_argument("--max-frames", type=int, required=True)
    write.add_argument("--total-tokens", type=int, required=True)
    write.add_argument("--model-seq-len", type=int, required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--input", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "write":
        manifest = build_manifest(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        manifest = load_manifest(args.input)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
