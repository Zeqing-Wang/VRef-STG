#!/usr/bin/env python3
"""Validate the full VREF corpus and probe representative video durations."""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoProcessor
from transformers.video_utils import VideoMetadata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwenvl.data.data_processor import (
    normalize_annotation_format,
    preprocess_qwen_visual,
    update_processor_pixels,
)

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[3].parent / "VRef-STG-55K"
DEFAULT_ANNOTATION = DEFAULT_DATA_ROOT / "train.jsonl"
DEFAULT_MODEL = None
DEFAULT_DURATIONS = DEFAULT_DATA_ROOT / "video_durations.csv"
EXPECTED_ROWS = 54_844
NEGATIVE_RESPONSE = "No matching query target is present in the video."
TIMESTAMP_RE = re.compile(r"^\d{2,}:[0-5]\d\.\d{2}$")
PROBE_TARGET_SECONDS = (30.0, 300.0, 1000.0, 5000.0)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--durations", type=Path, default=DEFAULT_DURATIONS)
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_ROWS)
    parser.add_argument("--expected-negatives", type=int)
    parser.add_argument("--expected-bbox-count", type=int, default=2, choices=(2, 3))
    parser.add_argument(
        "--input-mode",
        choices=("reference-image", "detailed-caption"),
        default="reference-image",
        help="Expected model-visible input modality for every annotation row.",
    )
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def select_probe_rows(duration_csv: Path):
    rows = []
    with duration_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "relative_path": row["relative_path"],
                    "duration_seconds": float(row["duration_seconds"]),
                    "fps": float(row["fps"]),
                    "frame_count": int(row["frame_count"]),
                }
            )
    if not rows:
        raise RuntimeError(f"No video durations found in {duration_csv}")
    return {
        target: min(rows, key=lambda row: abs(row["duration_seconds"] - target))
        for target in PROBE_TARGET_SECONDS
    }


def validate_answer(record, expected_bbox_count):
    sample_id = record.get("id")
    metadata = record.get("metadata") or {}
    assistant = record["messages"][1]["content"]
    if not isinstance(assistant, list) or len(assistant) != 1:
        raise RuntimeError(f"Invalid assistant content: {sample_id}")
    response = assistant[0].get("text")
    is_negative = metadata.get("negative_sample") is True
    if is_negative:
        if response != NEGATIVE_RESPONSE:
            raise RuntimeError(f"Non-canonical negative response: {sample_id}")
        return True
    try:
        payload = json.loads(response)
    except (TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid positive response JSON: {sample_id}") from exc
    if not isinstance(payload, dict) or set(payload) != {"timestamp", "bbox_2d"}:
        raise RuntimeError(f"Invalid positive response keys: {sample_id}")
    timestamps = payload["timestamp"]
    if not isinstance(timestamps, list) or len(timestamps) != 2 or not all(
        isinstance(value, str) and TIMESTAMP_RE.fullmatch(value) for value in timestamps
    ):
        raise RuntimeError(f"Invalid timestamps: {sample_id}")
    boxes = payload["bbox_2d"]
    if not isinstance(boxes, list) or len(boxes) != expected_bbox_count:
        raise RuntimeError(f"Expected {expected_bbox_count} bbox slots: {sample_id}")
    for index, box in enumerate(boxes):
        if box is None and expected_bbox_count == 3 and index == 1:
            continue
        if not isinstance(box, list) or len(box) != 4:
            raise RuntimeError(f"Invalid bbox at slot {index}: {sample_id}")
        if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1000
            for value in box
        ) or box[0] >= box[2] or box[1] >= box[3]:
            raise RuntimeError(f"Invalid bbox coordinates at slot {index}: {sample_id}")
    return False


def scan_annotations(
    annotation_path: Path, data_root: Path, probe_rows, expected_rows, input_mode,
    expected_bbox_count=None, expected_negatives=None,
):
    ids = set()
    video_paths = set()
    image_paths = set()
    probe_records = {}
    negatives = 0
    target_paths = {row["relative_path"] for row in probe_rows.values()}

    with annotation_path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                record = json.loads(line)
                normalized = normalize_annotation_format(record, str(data_root))
            except Exception as exc:
                raise RuntimeError(f"Invalid annotation at line {line_number}: {exc}") from exc
            sample_id = normalized["id"]
            if expected_bbox_count is not None:
                negatives += int(validate_answer(record, expected_bbox_count))
            else:
                negatives += int((record.get("metadata") or {}).get("negative_sample") is True)
            if sample_id in ids:
                raise RuntimeError(f"Duplicate sample id at line {line_number}: {sample_id}")
            ids.add(sample_id)
            video_paths.add(normalized["video"])
            has_image = "image" in normalized
            if input_mode == "reference-image" and not has_image:
                raise RuntimeError(
                    f"Expected reference-image input at line {line_number}: {sample_id}"
                )
            if input_mode == "detailed-caption":
                if has_image:
                    raise RuntimeError(
                        f"Detailed-caption input still supplies an image at line {line_number}: {sample_id}"
                    )
                description = record.get("detailed_description")
                user_text = normalized["conversations"][0]["value"]
                expected_prefix = f"<video>\nDetailed target description: {description}\n"
                if not isinstance(description, str) or not description.strip():
                    raise RuntimeError(
                        f"Missing detailed_description at line {line_number}: {sample_id}"
                    )
                if not user_text.startswith(expected_prefix):
                    raise RuntimeError(
                        f"Detailed-caption prefix mismatch at line {line_number}: {sample_id}"
                    )
                if "<image>" in user_text.lower() or "reference image" in user_text.lower():
                    raise RuntimeError(
                        f"Reference image leaks into model-visible text at line {line_number}: {sample_id}"
                    )
            if has_image:
                image_paths.add(normalized["image"])
            if normalized["video"] in target_paths and normalized["video"] not in probe_records:
                normalized["data_path"] = str(data_root)
                probe_records[normalized["video"]] = normalized

    if len(ids) != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} rows, found {len(ids)}")
    if expected_negatives is not None and negatives != expected_negatives:
        raise RuntimeError(f"Expected {expected_negatives} negatives, found {negatives}")

    for media_type, paths in (("video", video_paths), ("image", image_paths)):
        for relative_path in paths:
            if not (data_root / relative_path).is_file():
                raise RuntimeError(f"Missing {media_type}: {relative_path}")
    missing_probes = target_paths - probe_records.keys()
    if missing_probes:
        raise RuntimeError(f"Probe videos are not referenced by JSONL: {sorted(missing_probes)}")

    return {
        "rows": len(ids),
        "unique_ids": len(ids),
        "unique_videos": len(video_paths),
        "unique_images": len(image_paths),
        "input_mode": input_mode,
        "positive_samples": len(ids) - negatives,
        "negative_samples": negatives,
        "expected_bbox_count": expected_bbox_count,
    }, probe_records


def configure_processor(model_path: Path):
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    settings = SimpleNamespace(
        min_pixels=16 * 28 * 28,
        max_pixels=576 * 28 * 28,
        video_min_pixels=64 * 32 * 32,
        video_max_pixels=14_336 * 32 * 32,
        video_min_frames=4,
        video_max_frames=448,
        video_fps=2.0,
    )
    update_processor_pixels(processor, settings)
    return processor, settings


def run_probes(processor, records, selected_rows):
    results = []
    temporal_patch_size = int(processor.video_processor.temporal_patch_size)
    for target, duration_row in selected_rows.items():
        record = records[duration_row["relative_path"]]
        started = time.perf_counter()
        processed = preprocess_qwen_visual([record], processor)
        elapsed = time.perf_counter() - started
        temporal_grid = int(processed["video_grid_thw"][0][0])
        decoded_frames = temporal_grid * temporal_patch_size
        sequence_length = int(processed["input_ids"].shape[-1])

        metadata = VideoMetadata(
            total_num_frames=duration_row["frame_count"],
            fps=duration_row["fps"],
            duration=duration_row["duration_seconds"],
        )
        sampled_indices = processor.video_processor.sample_frames(metadata)
        if decoded_frames > 448:
            raise RuntimeError(f"Probe decoded {decoded_frames} frames, above limit 448")
        if sequence_length > 65_536:
            raise RuntimeError(f"Probe sequence length {sequence_length} exceeds 65536")
        if int(sampled_indices[0]) != 0 or int(sampled_indices[-1]) != duration_row["frame_count"] - 1:
            raise RuntimeError("Video sampler does not cover the full time axis")

        image_grid = processed.get("image_grid_thw")
        results.append(
            {
                "target_seconds": target,
                **duration_row,
                "sampled_frames": len(sampled_indices),
                "decoded_frames": decoded_frames,
                "first_frame_index": int(sampled_indices[0]),
                "last_frame_index": int(sampled_indices[-1]),
                "sequence_length": sequence_length,
                "video_grid_thw": processed["video_grid_thw"][0].tolist(),
                "image_grid_thw": (
                    image_grid[0].tolist() if image_grid is not None else None
                ),
                "elapsed_seconds": round(elapsed, 3),
            }
        )
    return results


def main():
    args = parse_args()
    for required in (args.annotation, args.data_root, args.model, args.durations):
        if not required.exists():
            raise SystemExit(f"Required path does not exist: {required}")

    started = time.perf_counter()
    selected_rows = select_probe_rows(args.durations)
    corpus, records = scan_annotations(
        args.annotation,
        args.data_root.resolve(),
        selected_rows,
        args.expected_rows,
        args.input_mode,
        args.expected_bbox_count,
        args.expected_negatives,
    )
    processor, settings = configure_processor(args.model)
    probes = run_probes(processor, records, selected_rows)
    report = {
        "status": "passed",
        "annotation": str(args.annotation),
        "data_root": str(args.data_root),
        "model": str(args.model),
        "input_mode": args.input_mode,
        "corpus": corpus,
        "processor": vars(settings),
        "probes": probes,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
