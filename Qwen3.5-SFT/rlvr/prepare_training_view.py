#!/usr/bin/env python3
"""Convert a canonical TimeLens VREF manifest into an ms-swift GRPO view."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
TIMELENS_ROOT = REPO_ROOT / "TimeLens"
QWEN35_ROOT = Path(__file__).resolve().parents[1]
if str(TIMELENS_ROOT) not in sys.path:
    sys.path.insert(0, str(TIMELENS_ROOT))
if str(QWEN35_ROOT) not in sys.path:
    sys.path.insert(0, str(QWEN35_ROOT))

from training.vref.schema import load_internal_annotations


VERSION = "vref_qwen35_grpo_view"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_view(
    source: Path,
    output: Path,
    expected_rows: int,
    force: bool = False,
    position_encoding_mode: str = "native_mrope",
    temporal_encoding_fingerprint: str | None = None,
    visual_media: bool = False,
):
    source, output = source.resolve(), output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    source_hash = _sha256(source)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    expected = {
        "version": "vref_qwen35_grpo_view_visual_media" if visual_media else VERSION,
        "source": str(source),
        "source_sha256": source_hash,
        "expected_rows": expected_rows,
        "position_encoding_mode": position_encoding_mode,
        "temporal_encoding_fingerprint": temporal_encoding_fingerprint,
    }
    if not force and output.is_file() and manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(old.get(key) == value for key, value in expected.items()) \
                and old.get("output_sha256") == _sha256(output):
            return old, True

    annotations = load_internal_annotations(source)
    if len(annotations) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, found {len(annotations)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    digest = hashlib.sha256()
    answer_types: dict[str, int] = {}
    with temporary.open("wb") as handle:
        for annotation in annotations:
            if position_encoding_mode != "native_mrope":
                if annotation.get("position_encoding_mode") != position_encoding_mode:
                    raise ValueError(
                        f"{annotation['id']}: difficulty-sampling position encoding mode mismatch"
                    )
                if annotation.get("temporal_encoding_fingerprint") != temporal_encoding_fingerprint:
                    raise ValueError(
                        f"{annotation['id']}: difficulty-sampling temporal encoding fingerprint mismatch"
                    )
            answer_type = annotation.get("answer_type", "positive")
            answer_types[answer_type] = answer_types.get(answer_type, 0) + 1
            reward_annotation = {
                "id": annotation["id"],
                "duration": annotation["duration"],
                "answer_type": answer_type,
                "span": annotation["span"],
                "bbox_2d": annotation["bbox_2d"],
            }
            if visual_media:
                reward_annotation["video_path"] = annotation["video_path"]
                reward_annotation["reference_image_path"] = annotation["reference_image_path"]
            row = {
                "id": annotation["id"],
                "messages": [{
                    "role": "user",
                    "content": f"<video>\n<image>\n{annotation['query']}",
                }],
                "videos": [annotation["video_path"]],
                "images": [annotation["reference_image_path"]],
                "solution": annotation["gt_answer"],
                "vref_annotation": reward_annotation,
            }
            encoded = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
            handle.write(encoded)
            digest.update(encoded)
    os.replace(temporary, output)
    manifest = {
        **expected,
        "status": "passed",
        "output": str(output),
        "output_sha256": digest.hexdigest(),
        "rows": len(annotations),
        "unique_ids": len({row["id"] for row in annotations}),
        "answer_types": dict(sorted(answer_types.items())),
    }
    temporary_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp.{os.getpid()}")
    temporary_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary_manifest, manifest_path)
    return manifest, False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--visual-media", action="store_true")
    parser.add_argument(
        "--position-encoding-mode",
        choices=("native_mrope", "timelens_interleaved"),
        default="native_mrope",
    )
    parser.add_argument("--temporal-encoding-config")
    args = parser.parse_args()
    temporal_fingerprint = None
    if args.temporal_encoding_config:
        from positional_encoding.temporal_config import load_manifest

        temporal_manifest = load_manifest(args.temporal_encoding_config)
        if temporal_manifest["position_encoding_mode"] != args.position_encoding_mode:
            raise ValueError("training view temporal encoding mode does not match its manifest")
        temporal_fingerprint = temporal_manifest["fingerprint"]
    elif args.position_encoding_mode != "native_mrope":
        raise ValueError("non-native position encoding requires --temporal-encoding-config")
    manifest, reused = build_view(
        args.input,
        args.output,
        args.expected_rows,
        args.force,
        args.position_encoding_mode,
        temporal_fingerprint,
        args.visual_media,
    )
    print(json.dumps({"result": "reused" if reused else "created", **manifest}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
