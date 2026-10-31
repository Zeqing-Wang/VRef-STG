"""Build a duration index that includes validated short-video augmentations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path


def _positive_duration(value: object, context: str) -> float:
    try:
        duration = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid duration for {context}: {value!r}") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"invalid duration for {context}: {duration!r}")
    return duration


def build_index(base_csv: Path, augmentation_jsonl: Path) -> dict[str, float]:
    durations: dict[str, float] = {}
    with base_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"relative_path", "duration_seconds"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"base duration CSV must contain {sorted(required)}")
        for line_number, row in enumerate(reader, 2):
            path = row["relative_path"].strip()
            if not path or path in durations:
                raise ValueError(f"invalid or duplicate base path at line {line_number}: {path!r}")
            durations[path] = _positive_duration(row["duration_seconds"], path)

    augmented: dict[str, float] = {}
    with augmentation_jsonl.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") != "completed":
                continue
            path = row.get("output_video")
            if not isinstance(path, str) or not path:
                raise ValueError(f"augmentation line {line_number} has no output_video")
            duration = _positive_duration(row.get("actual_output_duration_seconds"), path)
            previous = augmented.get(path)
            if previous is not None and abs(previous - duration) > 1e-6:
                raise ValueError(f"conflicting augmented durations for {path}: {previous} vs {duration}")
            augmented[path] = duration

    if len(augmented) != 12_001:
        raise ValueError(f"expected 12,001 completed augmented videos, found {len(augmented)}")
    overlap = set(durations).intersection(augmented)
    if overlap:
        raise ValueError(f"augmented paths overlap the base index: {sorted(overlap)[:3]}")
    durations.update(augmented)
    return durations


def write_index(path: Path, durations: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["relative_path", "duration_seconds"])
        for relative_path in sorted(durations):
            writer.writerow([relative_path, f"{durations[relative_path]:.9f}"])
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-csv", type=Path, required=True)
    parser.add_argument("--augmentation-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    durations = build_index(args.base_csv, args.augmentation_jsonl)
    write_index(args.output, durations)
    print(json.dumps({"status": "pass", "rows": len(durations), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
