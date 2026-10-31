"""Deterministic duration-stratified Gaussian selection for VREF RLVR."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np


DURATION_BUCKETS = [(start, start + 30) for start in range(0, 240, 30)] + [(240, math.inf)]
SELECTION_VERSION = "vref_gaussian_duration_negative_aware"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-glob", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--target-size", type=int, default=12000)
    parser.add_argument("--expected-size", type=int, default=45703)
    parser.add_argument("--mean", type=float, default=0.05)
    parser.add_argument("--std", type=float, default=0.2)
    parser.add_argument("--long-video-threshold", type=float, default=500.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def _load_rows(pattern: str):
    paths = sorted(Path(path) for path in glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no files matched {pattern!r}")
    rows = []
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
                sample_id = row.get("id")
                if sample_id in seen:
                    raise ValueError(f"duplicate sample id across shards: {sample_id}")
                if not isinstance(row.get("reward"), (int, float)) or not 0 <= row["reward"] <= 1:
                    raise ValueError(f"invalid reward for {sample_id}: {row.get('reward')}")
                seen.add(sample_id)
                rows.append(row)
    return paths, rows


def _bucket_index(duration: float) -> int:
    for index, (lower, upper) in enumerate(DURATION_BUCKETS):
        if lower <= duration < upper:
            return index
    raise ValueError(f"duration does not fit any bucket: {duration}")


def _weights(rows, indices, mean, std):
    rewards = np.asarray([rows[index]["reward"] for index in indices], dtype=np.float64)
    gaussian = np.exp(-0.5 * ((rewards - mean) / std) ** 2)
    counts, edges = np.histogram(rewards, bins=20, range=(0.0, 1.0))
    bins = np.clip(np.digitize(rewards, edges) - 1, 0, 19)
    weighted = gaussian / np.maximum(counts[bins], 1)
    if not np.isfinite(weighted).all() or weighted.sum() <= 0:
        weighted = np.ones_like(weighted)
    return weighted / weighted.sum()


def _sample(rows, indices, count, rng, mean, std):
    if count <= 0:
        return []
    if count >= len(indices):
        return list(indices)
    probabilities = _weights(rows, indices, mean, std)
    return rng.choice(indices, size=count, replace=False, p=probabilities).tolist()


def _select_indices(rows, target_size, rng, mean, std, long_video_threshold):
    mandatory = [
        index
        for index, row in enumerate(rows)
        if float(row["duration"]) > long_video_threshold
    ]
    if len(mandatory) > target_size:
        raise ValueError(
            f"{len(mandatory)} long-video rows exceed target size {target_size}"
        )
    mandatory_set = set(mandatory)

    buckets = [[] for _ in DURATION_BUCKETS]
    for index, row in enumerate(rows):
        if index in mandatory_set:
            continue
        buckets[_bucket_index(float(row["duration"]))].append(index)

    sampling_budget = target_size - len(mandatory)
    base, remainder = divmod(sampling_budget, len(buckets))
    quotas = [base + (1 if index < remainder else 0) for index in range(len(buckets))]
    selected = list(mandatory)
    for indices, quota in zip(buckets, quotas):
        selected.extend(_sample(rows, indices, min(quota, len(indices)), rng, mean, std))

    if len(selected) < target_size:
        selected_set = set(selected)
        remaining = [index for index in range(len(rows)) if index not in selected_set]
        selected.extend(
            _sample(rows, remaining, target_size - len(selected), rng, mean, std)
        )
    return selected, buckets, quotas, mandatory_set


def _atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def main():
    args = parse_args()
    if args.target_size <= 0 or args.std <= 0:
        raise ValueError("target-size and std must be positive")
    paths, rows = _load_rows(args.input_glob)
    if not args.allow_incomplete and len(rows) != args.expected_size:
        raise ValueError(f"expected {args.expected_size} unique rows, found {len(rows)}")
    if args.target_size > len(rows):
        raise ValueError(f"target size {args.target_size} exceeds pool size {len(rows)}")

    rng = np.random.default_rng(args.seed)
    selected, buckets, quotas, mandatory = _select_indices(
        rows,
        args.target_size,
        rng,
        args.mean,
        args.std,
        args.long_video_threshold,
    )

    selected_set = set(selected)
    if len(selected_set) != args.target_size:
        raise RuntimeError("selection did not produce the requested number of unique rows")
    selected_rows = []
    for index, row in enumerate(rows):
        if index not in selected_set:
            continue
        result = dict(row)
        result["selection"] = {
            "version": SELECTION_VERSION,
            "seed": args.seed,
            "mean": args.mean,
            "std": args.std,
            "target_size": args.target_size,
            "duration_bucket": _bucket_index(float(row["duration"])),
            "long_video_mandatory": index in mandatory,
        }
        selected_rows.append(result)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in selected_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, output_path)

    selected_by_bucket = Counter(_bucket_index(float(row["duration"])) for row in selected_rows)
    all_by_bucket = Counter(_bucket_index(float(row["duration"])) for row in rows)
    mandatory_by_bucket = Counter(
        _bucket_index(float(rows[index]["duration"])) for index in mandatory
    )
    stats = {
        "version": SELECTION_VERSION,
        "input_shards": [str(path) for path in paths],
        "pool_size": len(rows),
        "target_size": args.target_size,
        "selected_size": len(selected_rows),
        "seed": args.seed,
        "gaussian_mean": args.mean,
        "gaussian_std": args.std,
        "long_video_threshold": args.long_video_threshold,
        "long_video_mandatory_pool": len(mandatory),
        "long_video_mandatory_selected": sum(
            bool(row["selection"]["long_video_mandatory"])
            for row in selected_rows
        ),
        "format_valid_pool": sum(bool(row.get("format_valid")) for row in rows),
        "format_valid_selected": sum(bool(row.get("format_valid")) for row in selected_rows),
        "pool_reward_mean": float(np.mean([row["reward"] for row in rows])),
        "selected_reward_mean": float(np.mean([row["reward"] for row in selected_rows])),
        "source_pool": dict(sorted(Counter(row["source"] for row in rows).items())),
        "source_selected": dict(sorted(Counter(row["source"] for row in selected_rows).items())),
        "answer_type_pool": dict(
            sorted(Counter(row.get("answer_type", "positive") for row in rows).items())
        ),
        "answer_type_selected": dict(
            sorted(
                Counter(row.get("answer_type", "positive") for row in selected_rows).items()
            )
        ),
        "duration_buckets": [
            {
                "index": index,
                "range": [lower, None if math.isinf(upper) else upper],
                "pool": all_by_bucket[index],
                "mandatory_long_video": mandatory_by_bucket[index],
                "gaussian_pool": len(buckets[index]),
                "requested_quota": quotas[index],
                "selected": selected_by_bucket[index],
            }
            for index, (lower, upper) in enumerate(DURATION_BUCKETS)
        ],
    }
    _atomic_json(Path(args.stats), stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
