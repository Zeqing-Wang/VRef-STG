#!/usr/bin/env python3
"""Validate native VREF/VidSTG JSONL and build deterministic ms-swift views."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch


ADAPTER_VERSION = "vref_stg_55k_qwen35"
NEGATIVE_RESPONSE = "No matching query target is present in the video."
TIMESTAMP_RE = re.compile(r"^\d{2,}:[0-5]\d\.\d{2}$")


class ValidationError(ValueError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_media(data_root: Path, value: Any, kind: str, sample_id: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{sample_id}: invalid {kind} path")
    supplied = Path(value)
    _require(not supplied.is_absolute(), f"{sample_id}: {kind} path must be relative")
    _require(".." not in supplied.parts, f"{sample_id}: {kind} path escapes data root")
    resolved = (data_root / supplied).resolve()
    try:
        resolved.relative_to(data_root)
    except ValueError as exc:
        raise ValidationError(f"{sample_id}: {kind} path escapes data root") from exc
    _require(resolved.is_file(), f"{sample_id}: missing {kind}: {resolved}")
    return str(resolved)


def _validate_positive(response: str, sample_id: str, expected_bbox_count: int = 2) -> None:
    try:
        payload = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"{sample_id}: positive response is not JSON") from exc
    _require(isinstance(payload, dict) and set(payload) == {"timestamp", "bbox_2d"},
             f"{sample_id}: invalid response keys")
    timestamps = payload["timestamp"]
    boxes = payload["bbox_2d"]
    _require(isinstance(timestamps, list) and len(timestamps) == 2,
             f"{sample_id}: expected two timestamps")
    _require(all(isinstance(value, str) and TIMESTAMP_RE.fullmatch(value) for value in timestamps),
             f"{sample_id}: invalid timestamp")
    _require(expected_bbox_count in {2, 3}, f"{sample_id}: unsupported bbox count")
    _require(isinstance(boxes, list) and len(boxes) == expected_bbox_count,
             f"{sample_id}: expected {expected_bbox_count} bbox slots")
    for index, box in enumerate(boxes):
        if box is None and expected_bbox_count == 3 and index == 1:
            continue
        _require(isinstance(box, list) and len(box) == 4, f"{sample_id}: invalid bbox")
        _require(all(isinstance(value, (int, float)) and not isinstance(value, bool)
                     and 0 <= value <= 1000 for value in box), f"{sample_id}: invalid bbox coordinate")
        _require(box[0] < box[2] and box[1] < box[3], f"{sample_id}: degenerate bbox")


def adapt_record(record: Any, data_root: Path, expected_bbox_count: int = 2) -> tuple[dict[str, Any], bool, tuple[bool, bool]]:
    _require(isinstance(record, dict), "record must be an object")
    sample_id = record.get("id")
    _require(isinstance(sample_id, str) and bool(sample_id), "record id is missing")
    messages = record.get("messages")
    _require(isinstance(messages, list) and len(messages) == 2,
             f"{sample_id}: expected user and assistant messages")
    _require([message.get("role") for message in messages] == ["user", "assistant"],
             f"{sample_id}: invalid message roles")
    user_parts = messages[0].get("content")
    assistant_parts = messages[1].get("content")
    _require(isinstance(user_parts, list), f"{sample_id}: invalid user content")
    types = [part.get("type") for part in user_parts if isinstance(part, dict)]
    _require(types in (["video", "text"], ["video", "image", "text"]),
             f"{sample_id}: unsupported media order: {types}")
    _require(isinstance(assistant_parts, list) and len(assistant_parts) == 1
             and assistant_parts[0].get("type") == "text", f"{sample_id}: invalid assistant content")

    has_image = types == ["video", "image", "text"]
    text_part = user_parts[-1]
    user_text = text_part.get("text")
    response = assistant_parts[0].get("text")
    _require(isinstance(user_text, str) and bool(user_text.strip()), f"{sample_id}: query is missing")
    _require(isinstance(response, str) and bool(response.strip()), f"{sample_id}: answer is missing")
    _require(user_text.count("<video>") == 1, f"{sample_id}: expected one video placeholder")
    _require(user_text.count("<image>") == int(has_image), f"{sample_id}: image placeholder mismatch")
    expected_prefix = r"^\s*<video>\s*<image>\s*\S" if has_image else r"^\s*<video>\s*\S"
    _require(re.match(expected_prefix, user_text, re.DOTALL) is not None,
             f"{sample_id}: media placeholders must lead the query")

    video = _resolve_media(data_root, user_parts[0].get("video"), "video", sample_id)
    images: list[str] = []
    if has_image:
        images.append(_resolve_media(data_root, user_parts[1].get("image"), "image", sample_id))
    metadata = record.get("metadata") or {}
    _require(isinstance(metadata, dict), f"{sample_id}: metadata must be an object")
    is_negative = metadata.get("negative_sample") is True
    if is_negative:
        _require(response == NEGATIVE_RESPONSE, f"{sample_id}: non-canonical negative answer")
        _require(has_image, f"{sample_id}: negative VREF rows require a reference image")
    else:
        _validate_positive(response, sample_id, expected_bbox_count)

    adapted = {
        "id": sample_id,
        "source_id": sample_id,
        "messages": [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": response},
        ],
        "videos": [video],
        "modality_signature": "video_image" if has_image else "video_only",
        "padding_duplicate": False,
    }
    if images:
        adapted["images"] = images
    return adapted, is_negative, (has_image, True)


def _shuffle(indices: list[int], seed: int) -> list[int]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    permutation = torch.randperm(len(indices), generator=generator).tolist()
    return [indices[index] for index in permutation]


def _homogeneous_order(rows: list[dict[str, Any]], signatures: list[tuple[bool, bool]],
                       world_size: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    groups: dict[tuple[bool, bool], list[int]] = defaultdict(list)
    for index, signature in enumerate(signatures):
        groups[signature].append(index)
    _require(len(groups) > 1, "homogeneous scheduling requires more than one modality")
    group_names = sorted(groups)
    batches = {signature: math.ceil(len(indices) / world_size) for signature, indices in groups.items()}
    padded: dict[tuple[bool, bool], list[int]] = {}
    for signature, indices in groups.items():
        shuffled = _shuffle(indices, seed)
        target = batches[signature] * world_size
        padded[signature] = (shuffled * (target // len(shuffled) + 1))[:target]

    remaining = dict(batches)
    last_used = {signature: -len(group_names) for signature in group_names}
    schedule: list[tuple[bool, bool]] = []
    for micro_index in range(sum(batches.values())):
        candidates = [signature for signature in group_names if remaining[signature] > 0]
        candidates.sort(key=lambda signature: (-remaining[signature], last_used[signature]))
        selected = candidates[0]
        schedule.append(selected)
        remaining[selected] -= 1
        last_used[selected] = micro_index

    # Hugging Face datasets infers JSON features from its first Arrow chunk.
    # Seed that chunk with a real image list, then represent video-only rows as
    # empty image lists. This preserves homogeneous global micro-batches while
    # keeping one stable schema across both modalities.
    image_schedule_index = next(
        (index for index, signature in enumerate(schedule) if signature[0]), None
    )
    _require(image_schedule_index is not None, "mixed scheduling requires an image modality")
    if image_schedule_index:
        schedule[0], schedule[image_schedule_index] = schedule[image_schedule_index], schedule[0]

    pointers = {signature: 0 for signature in group_names}
    ordered: list[dict[str, Any]] = []
    pad_number = 0
    seen_occurrences: dict[int, int] = defaultdict(int)
    for signature in schedule:
        start = pointers[signature]
        batch_indices = padded[signature][start:start + world_size]
        pointers[signature] += world_size
        for index in batch_indices:
            row = dict(rows[index])
            row.setdefault("images", [])
            occurrence = seen_occurrences[index]
            seen_occurrences[index] += 1
            if occurrence:
                pad_number += 1
                row["id"] = f"{row['source_id']}__modality_pad_{pad_number:06d}"
                row["padding_duplicate"] = True
            ordered.append(row)

    expected_keys = frozenset(ordered[0])
    _require(bool(ordered[0]["images"]), "the schema-seeding row must contain a reference image")
    for start in range(0, len(ordered), world_size):
        block = ordered[start:start + world_size]
        _require(len(block) == world_size, "incomplete homogeneous global micro-batch")
        _require(len({row["modality_signature"] for row in block}) == 1,
                 f"mixed modalities in global micro-batch {start // world_size}")
        _require(all(frozenset(row) == expected_keys for row in block),
                 f"inconsistent JSON schema in global micro-batch {start // world_size}")

    return ordered, {
        "global_micro_batches": len(schedule),
        "padding_rows": pad_number,
        "schema_seed_modality": ordered[0]["modality_signature"],
    }


def _pad_rows(rows: list[dict[str, Any]], world_size: int) -> tuple[list[dict[str, Any]], int]:
    target = math.ceil(len(rows) / world_size) * world_size
    result = list(rows)
    for offset in range(target - len(rows)):
        row = dict(rows[offset % len(rows)])
        row["id"] = f"{row['source_id']}__world_pad_{offset + 1:06d}"
        row["padding_duplicate"] = True
        result.append(row)
    return result, target - len(rows)


def build_training_view(source_path: Path, output_path: Path, data_root: Path,
                        expected_rows: int, expected_negatives: int, pad_world_size: int,
                        homogeneous_modalities: bool, seed: int, force: bool = False,
                        expected_bbox_count: int = 2) -> tuple[dict[str, Any], bool]:
    source_path, output_path, data_root = source_path.resolve(), output_path.resolve(), data_root.resolve()
    _require(source_path.is_file(), f"source JSONL is missing: {source_path}")
    _require(data_root.is_dir(), f"data root is missing: {data_root}")
    _require(expected_rows > 0 and 0 <= expected_negatives <= expected_rows, "invalid expected counts")
    _require(pad_world_size > 0, "pad world size must be positive")
    _require(expected_bbox_count in {2, 3}, "expected bbox count must be 2 or 3")
    source_hash = sha256_file(source_path)
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    reuse_keys = {
        "version": ADAPTER_VERSION, "source": str(source_path), "source_sha256": source_hash,
        "data_root": str(data_root), "expected_rows": expected_rows,
        "expected_negatives": expected_negatives, "pad_world_size": pad_world_size,
        "homogeneous_modalities": homogeneous_modalities, "seed": seed,
        "expected_bbox_count": expected_bbox_count,
    }
    if not force and output_path.is_file() and manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if all(old.get(key) == value for key, value in reuse_keys.items()) \
                    and old.get("output_sha256") == sha256_file(output_path):
                return old, True
        except (OSError, json.JSONDecodeError):
            pass

    rows: list[dict[str, Any]] = []
    signatures: list[tuple[bool, bool]] = []
    ids: set[str] = set()
    negatives = 0
    with source_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            _require(bool(line.strip()), f"line {line_number}: blank lines are not allowed")
            try:
                adapted, is_negative, signature = adapt_record(
                    json.loads(line), data_root, expected_bbox_count
                )
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValidationError(f"line {line_number}: {exc}") from exc
            _require(adapted["id"] not in ids, f"line {line_number}: duplicate id {adapted['id']}")
            ids.add(adapted["id"])
            rows.append(adapted)
            signatures.append(signature)
            negatives += int(is_negative)
    _require(len(rows) == expected_rows, f"expected {expected_rows} rows, found {len(rows)}")
    _require(negatives == expected_negatives,
             f"expected {expected_negatives} negatives, found {negatives}")

    if homogeneous_modalities:
        output_rows, scheduling = _homogeneous_order(rows, signatures, pad_world_size, seed)
    else:
        output_rows, padding = _pad_rows(rows, pad_world_size)
        scheduling = {"global_micro_batches": len(output_rows) // pad_world_size, "padding_rows": padding}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    digest = hashlib.sha256()
    try:
        with temporary.open("wb") as output:
            for row in output_rows:
                encoded = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                output.write(encoded)
                digest.update(encoded)
        os.replace(temporary, output_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    counts: dict[str, int] = defaultdict(int)
    for row in output_rows:
        counts[row["modality_signature"]] += 1
    manifest = {
        **reuse_keys,
        "status": "passed",
        "source_bytes": source_path.stat().st_size,
        "output": str(output_path),
        "output_sha256": digest.hexdigest(),
        "output_bytes": output_path.stat().st_size,
        "stats": {
            "input_rows": len(rows), "output_rows": len(output_rows), "unique_source_ids": len(ids),
            "unique_training_ids": len({row["id"] for row in output_rows}),
            "positive_samples": len(rows) - negatives, "negative_samples": negatives,
            "output_modality_counts": dict(sorted(counts.items())), "missing_media": 0, **scheduling,
        },
    }
    temp_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp.{os.getpid()}")
    temp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp_manifest, manifest_path)
    return manifest, False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, required=True)
    parser.add_argument("--expected-negatives", type=int, required=True)
    parser.add_argument("--expected-bbox-count", type=int, choices=(2, 3), default=2)
    parser.add_argument("--pad-world-size", type=int, default=1)
    parser.add_argument("--homogeneous-modalities", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest, reused = build_training_view(
            args.input, args.output, args.data_root, args.expected_rows, args.expected_negatives,
            args.pad_world_size, args.homogeneous_modalities, args.seed, args.force,
            args.expected_bbox_count,
        )
    except (OSError, ValidationError) as exc:
        print(f"multimodal adapter failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"result": "reused" if reused else "created", **manifest}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
