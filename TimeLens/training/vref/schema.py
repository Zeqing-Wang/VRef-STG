"""Canonical VREF STG schema, validation, and verifiable rewards."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable


TIMESTAMP_RE = re.compile(r"^(\d+):([0-5]\d)\.(\d{2})$")
MEDIA_PLACEHOLDER_RE = re.compile(r"<(video|image)>")
EXPECTED_ANSWER_KEYS = {"timestamp", "bbox_2d"}
MAX_DURATION_ROUNDING_SECONDS = 0.12
NEGATIVE_ANSWER = "No matching query target is present in the video."


class VRefFormatError(ValueError):
    """Raised when a VREF annotation or completion violates the STG contract."""


def parse_timestamp(value: str) -> float:
    if not isinstance(value, str):
        raise VRefFormatError("timestamp must be a string")
    match = TIMESTAMP_RE.fullmatch(value.strip())
    if match is None:
        raise VRefFormatError(f"invalid mm:ss.ff timestamp: {value!r}")
    minutes, seconds, centiseconds = (int(part) for part in match.groups())
    return minutes * 60.0 + seconds + centiseconds / 100.0


def _validate_bbox(value: Any) -> list[float]:
    if not isinstance(value, list) or len(value) != 4:
        raise VRefFormatError("each bbox must contain four coordinates")
    if any(isinstance(coord, bool) or not isinstance(coord, (int, float)) for coord in value):
        raise VRefFormatError("bbox coordinates must be numeric")
    bbox = [float(coord) for coord in value]
    if any(not math.isfinite(coord) or coord < 0.0 or coord > 1000.0 for coord in bbox):
        raise VRefFormatError("bbox coordinates must be finite and within [0, 1000]")
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        raise VRefFormatError("bbox must have positive width and height")
    return bbox


def parse_stg_answer(text: str, duration: float | None = None) -> dict[str, Any]:
    """Parse the exact VREF JSON answer contract.

    Minutes are intentionally unbounded because the corpus contains videos longer
    than one hour. Seconds remain constrained to 00-59.
    """

    if not isinstance(text, str) or not text.strip():
        raise VRefFormatError("answer must be non-empty text")
    try:
        payload = json.loads(text.strip())
    except json.JSONDecodeError as exc:
        raise VRefFormatError(f"answer is not valid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict) or set(payload) != EXPECTED_ANSWER_KEYS:
        raise VRefFormatError("answer must contain exactly timestamp and bbox_2d")

    timestamps = payload["timestamp"]
    if not isinstance(timestamps, list) or len(timestamps) != 2:
        raise VRefFormatError("timestamp must contain exactly start and end")
    span = [parse_timestamp(value) for value in timestamps]
    if span[0] >= span[1]:
        raise VRefFormatError("start timestamp must be earlier than end timestamp")
    if duration is not None:
        if not math.isfinite(duration) or duration <= 0:
            raise VRefFormatError("video duration must be positive and finite")
        # Some source annotations round an endpoint to the nearest frame/decimal;
        # the audited corpus maximum overflow is 0.1098 seconds.
        if span[0] < 0 or span[1] > float(duration) + MAX_DURATION_ROUNDING_SECONDS:
            raise VRefFormatError("timestamps are outside the video duration")

    boxes = payload["bbox_2d"]
    if not isinstance(boxes, list) or len(boxes) != 2:
        raise VRefFormatError("bbox_2d must contain exactly start and end boxes")
    parsed_boxes = [_validate_bbox(box) for box in boxes]
    return {
        "timestamp": list(timestamps),
        "span": span,
        "bbox_2d": parsed_boxes,
    }


def temporal_iou(first: Iterable[float], second: Iterable[float]) -> float:
    a0, a1 = (float(value) for value in first)
    b0, b1 = (float(value) for value in second)
    union_start = min(a0, b0)
    union_end = max(a1, b1)
    if union_end <= union_start:
        return 0.0
    intersection = max(0.0, min(a1, b1) - max(a0, b0))
    return max(0.0, min(1.0, intersection / (union_end - union_start)))


def bbox_iou(first: Iterable[float], second: Iterable[float]) -> float:
    ax0, ay0, ax1, ay1 = (float(value) for value in first)
    bx0, by0, bx1, by1 = (float(value) for value in second)
    intersection_w = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    intersection_h = max(0.0, min(ay1, by1) - max(ay0, by0))
    intersection = intersection_w * intersection_h
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return max(0.0, min(1.0, intersection / union))


def score_completion(completion: str, annotation: dict[str, Any]) -> dict[str, Any]:
    """Score one completion with the joint TimeLens-style VREF reward."""

    answer_type = annotation.get("answer_type", "positive")
    if answer_type == "negative":
        matched = isinstance(completion, str) and completion.strip() == NEGATIVE_ANSWER
        return {
            "format_valid": matched,
            "tiou": 0.0,
            "bbox_iou_start": 0.0,
            "bbox_iou_end": 0.0,
            "bbox_iou": 0.0,
            "reward": float(matched),
            "parse_error": None if matched else "completion does not match the canonical negative answer",
        }
    if answer_type != "positive":
        return {
            "format_valid": False,
            "tiou": 0.0,
            "bbox_iou_start": 0.0,
            "bbox_iou_end": 0.0,
            "bbox_iou": 0.0,
            "reward": 0.0,
            "parse_error": f"unsupported answer_type: {answer_type!r}",
        }

    try:
        prediction = parse_stg_answer(completion, duration=float(annotation["duration"]))
    except (KeyError, TypeError, ValueError, VRefFormatError) as exc:
        return {
            "format_valid": False,
            "tiou": 0.0,
            "bbox_iou_start": 0.0,
            "bbox_iou_end": 0.0,
            "bbox_iou": 0.0,
            "reward": 0.0,
            "parse_error": str(exc),
        }

    time_score = temporal_iou(prediction["span"], annotation["span"])
    start_box_score = bbox_iou(prediction["bbox_2d"][0], annotation["bbox_2d"][0])
    end_box_score = bbox_iou(prediction["bbox_2d"][1], annotation["bbox_2d"][1])
    box_score = (start_box_score + end_box_score) / 2.0
    reward = 0.7 * time_score + 0.3 * time_score * box_score
    return {
        "format_valid": True,
        "tiou": time_score,
        "bbox_iou_start": start_box_score,
        "bbox_iou_end": end_box_score,
        "bbox_iou": box_score,
        "reward": max(0.0, min(1.0, reward)),
        "parse_error": None,
    }


def load_duration_index(path: str | Path) -> dict[str, float]:
    index: dict[str, float] = {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"relative_path", "duration_seconds"}
        if not required.issubset(reader.fieldnames or []):
            raise VRefFormatError(f"duration CSV must contain {sorted(required)}")
        for row in reader:
            relative_path = row["relative_path"].strip()
            duration = float(row["duration_seconds"])
            if relative_path in index:
                raise VRefFormatError(f"duplicate duration entry: {relative_path}")
            if not math.isfinite(duration) or duration <= 0:
                raise VRefFormatError(f"invalid duration for {relative_path}: {duration}")
            index[relative_path] = duration
    return index


def _assistant_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if not isinstance(content, list) or len(content) != 1:
        raise VRefFormatError("assistant content must contain one text item")
    item = content[0]
    if not isinstance(item, dict) or item.get("type") != "text":
        raise VRefFormatError("assistant content must be text")
    text = item.get("text")
    if not isinstance(text, str):
        raise VRefFormatError("assistant text is missing")
    return text


def _resolve_media_path(data_root: Path, value: Any, kind: str) -> tuple[str, str]:
    if not isinstance(value, str) or not value.strip():
        raise VRefFormatError(f"{kind} path is missing")
    supplied = Path(value)
    absolute = supplied if supplied.is_absolute() else data_root / supplied
    try:
        relative = absolute.relative_to(data_root).as_posix()
    except ValueError:
        relative = supplied.as_posix()
    return str(absolute), relative


def normalize_vref_row(
    row: dict[str, Any],
    data_root: str | Path,
    durations: dict[str, float],
    *,
    require_media: bool = True,
) -> dict[str, Any]:
    sample_id = row.get("id")
    if not isinstance(sample_id, str) or not sample_id:
        raise VRefFormatError("sample id is missing")
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        raise VRefFormatError(f"{sample_id}: messages must contain user and assistant")
    user, assistant = messages
    if user.get("role") != "user" or assistant.get("role") != "assistant":
        raise VRefFormatError(f"{sample_id}: message roles must be user then assistant")
    content = user.get("content")
    if not isinstance(content, list) or [item.get("type") for item in content] != ["video", "image", "text"]:
        raise VRefFormatError(f"{sample_id}: content order must be video, image, text")

    root = Path(data_root)
    video_path, video_relative = _resolve_media_path(root, content[0].get("video"), "video")
    image_path, image_relative = _resolve_media_path(root, content[1].get("image"), "image")
    if require_media:
        if not Path(video_path).is_file():
            raise VRefFormatError(f"{sample_id}: video does not exist: {video_path}")
        if not Path(image_path).is_file():
            raise VRefFormatError(f"{sample_id}: image does not exist: {image_path}")

    query = content[2].get("text")
    if not isinstance(query, str) or not query.strip():
        raise VRefFormatError(f"{sample_id}: query is missing")
    placeholders = MEDIA_PLACEHOLDER_RE.findall(query)
    if placeholders != ["video", "image"]:
        raise VRefFormatError(f"{sample_id}: query placeholders must be video then image")
    prompt = MEDIA_PLACEHOLDER_RE.sub("", query).strip()
    if MEDIA_PLACEHOLDER_RE.search(prompt):
        raise VRefFormatError(f"{sample_id}: query contains extra media placeholders")

    if video_relative not in durations:
        raise VRefFormatError(f"{sample_id}: duration missing for {video_relative}")
    duration = float(durations[video_relative])
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    gt_text = _assistant_text(assistant)
    is_negative = metadata.get("negative_sample") is True
    if is_negative:
        if gt_text.strip() != NEGATIVE_ANSWER:
            raise VRefFormatError(
                f"{sample_id}: negative sample must use the canonical negative answer"
            )
        answer_type = "negative"
        span = None
        bbox_2d = None
    else:
        if gt_text.strip() == NEGATIVE_ANSWER:
            raise VRefFormatError(
                f"{sample_id}: canonical negative answer requires metadata.negative_sample=true"
            )
        parsed = parse_stg_answer(gt_text, duration=duration)
        answer_type = "positive"
        span = parsed["span"]
        bbox_2d = parsed["bbox_2d"]
        # Short-video concatenation keeps the original source span for
        # provenance, but shifts the answer into the output video's timeline.
        # Validate against that effective span when it is recorded; ordinary
        # samples continue to use their source span.
        metadata_span = metadata.get("effective_span_seconds")
        if not isinstance(metadata_span, list) or len(metadata_span) != 2:
            metadata_span = metadata.get("source_span_seconds")
        if isinstance(metadata_span, list) and len(metadata_span) == 2:
            if max(abs(float(metadata_span[i]) - span[i]) for i in range(2)) > 0.051:
                raise VRefFormatError(f"{sample_id}: metadata span disagrees with assistant JSON")

    return {
        "id": sample_id,
        "source": metadata.get("source_dataset", "unknown"),
        "source_annotation_id": metadata.get("source_annotation_id"),
        "video_path": video_path,
        "video_relative_path": video_relative,
        "reference_image_path": image_path,
        "reference_image_relative_path": image_relative,
        "duration": duration,
        "query": prompt,
        "answer_type": answer_type,
        "span": span,
        "bbox_2d": bbox_2d,
        "gt_answer": gt_text,
    }


def load_vref_annotations(
    jsonl_path: str | Path,
    durations_csv: str | Path,
    *,
    data_root: str | Path | None = None,
    require_media: bool = True,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    jsonl_path = Path(jsonl_path)
    root = (Path(data_root) if data_root is not None else jsonl_path.parent).resolve()
    durations = load_duration_index(durations_csv)
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with jsonl_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if limit is not None and len(rows) >= limit:
                break
            try:
                raw = json.loads(line)
                normalized = normalize_vref_row(
                    raw, root, durations, require_media=require_media
                )
            except (json.JSONDecodeError, VRefFormatError, TypeError, ValueError) as exc:
                raise VRefFormatError(f"line {line_number}: {exc}") from exc
            if normalized["id"] in seen_ids:
                raise VRefFormatError(f"line {line_number}: duplicate id {normalized['id']}")
            seen_ids.add(normalized["id"])
            normalized["data_index"] = line_number - 1
            rows.append(normalized)
    return rows


def load_internal_annotations(path: str | Path) -> list[dict[str, Any]]:
    """Load the canonical output of offline inference or selection."""

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                required = {
                    "id", "source", "video_path", "reference_image_path",
                    "duration", "query", "span", "bbox_2d", "gt_answer",
                }
                if not required.issubset(row):
                    missing = sorted(required - set(row))
                    raise VRefFormatError(f"missing internal fields: {missing}")
                answer_type = row.get("answer_type", "positive")
                if answer_type == "negative":
                    if row["gt_answer"].strip() != NEGATIVE_ANSWER:
                        raise VRefFormatError("negative row has a non-canonical answer")
                    if row["span"] is not None or row["bbox_2d"] is not None:
                        raise VRefFormatError("negative row must have null span and bbox_2d")
                elif answer_type == "positive":
                    parse_stg_answer(row["gt_answer"], duration=float(row["duration"]))
                else:
                    raise VRefFormatError(f"unsupported answer_type: {answer_type!r}")
                if row["id"] in seen_ids:
                    raise VRefFormatError(f"duplicate id {row['id']}")
                seen_ids.add(row["id"])
                rows.append(row)
            except (json.JSONDecodeError, VRefFormatError, TypeError, ValueError) as exc:
                raise VRefFormatError(f"line {line_number}: {exc}") from exc
    return rows
