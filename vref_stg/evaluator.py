#!/usr/bin/env python3
"""Strict, resumable VRef Bench evaluation for positive and negative samples."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("VREF_BENCH_ROOT", REPO_ROOT.parent / "VRef-Bench")).resolve()
ANNOTATIONS = ROOT / "annotations"
EVALUATIONS = Path(os.environ.get("VREF_EVAL_ROOT", REPO_ROOT / "runs")).resolve()
DEFAULT_VERSIONS = ("positive", "negative")
VERSIONS = DEFAULT_VERSIONS
QUERY_FORMAT_MODES = ("original", "baseline-format-basic", "baseline-format-example")
MODEL_MODALITIES = ("multimodal", "text-only")
VIDEO_SAMPLING_PROFILES = ("standard", "gemma4", "gemma4_fps")
OUTPUT_CONSTRAINTS = ("none", "vref-strict")
POSITION_ENCODING_MODES = ("native_mrope", "timelens_interleaved")
EVALUATION_COHORTS = ("full", "manual-45")
THINKING_MODES = ("default", "off", "on")
SELECTION_MODES = ("standard", "smoke-representative")
BASELINE_FORMAT_SUFFIX = (
    "Respond with only the requested JSON object and no analysis, explanation, Markdown, or code "
    "fences; if no matching query target is present, respond with exactly this sentence and nothing "
    "else: No matching query target is present in the video."
)
BASELINE_FORMAT_EXAMPLE_SUFFIX = (
    'Reply with ONLY the requested JSON object and no markdown, analysis, or code fence. '
    'Format example: {"timestamp":["00:01.00","00:03.50"],'
    '"bbox_2d":[[10,20,300,400],[15,25,310,410]]}. '
    "If no matching target is present, reply exactly: "
    "No matching query target is present in the video."
)
QUERY_FORMAT_SUFFIXES = {
    "baseline-format-basic": BASELINE_FORMAT_SUFFIX,
    "baseline-format-example": BASELINE_FORMAT_EXAMPLE_SUFFIX,
}
MANUAL_RE = re.compile(r"tg_only_manual_\d{4}_.+")
THINK_PREFIX_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
SEED = 20260909
GEMMA4_NUM_FRAMES = 32

sys.path.insert(0, str(REPO_ROOT / "TimeLens"))
from training.vref.schema import (  # noqa: E402
    NEGATIVE_ANSWER,
    bbox_iou,
    parse_stg_answer,
    temporal_iou,
)


def read_jsonl(path: Path, *, tolerate_truncated_tail: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        lines = handle.readlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            if tolerate_truncated_tail and index == len(lines) - 1:
                break
            raise
        if not isinstance(value, dict):
            raise ValueError(f"{path}: line {index + 1} is not an object")
        rows.append(value)
    return rows


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_benchmark(
    requested_versions: Iterable[str] = DEFAULT_VERSIONS,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    requested = set(requested_versions)
    unsupported = requested - set(VERSIONS)
    if unsupported:
        raise RuntimeError(f"unsupported benchmark versions: {sorted(unsupported)}")
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True or manifest.get("validated") is not True:
        raise RuntimeError("benchmark manifest is not complete and validated")
    by_version: dict[str, list[dict[str, Any]]] = {}
    source_sets: list[set[str]] = []
    for version in DEFAULT_VERSIONS:
        path = ROOT / manifest["outputs"][version]
        observed_hash = sha256_file(path)
        expected_hash = manifest["output_sha256"][version]
        if observed_hash != expected_hash:
            raise RuntimeError(f"{version} sha256 mismatch: {observed_hash} != {expected_hash}")
        rows = read_jsonl(path)
        ids = [row.get("id") for row in rows]
        if len(rows) != 325 or len(set(ids)) != 325:
            raise RuntimeError(f"{version} must contain 325 unique IDs")
        sources = {str(row.get("source_sample_id")) for row in rows}
        manual = [
            row
            for row in rows
            if row.get("source_dataset") == "self_collected_stg"
            and MANUAL_RE.fullmatch(str(row.get("source_sample_id", "")))
        ]
        if len(manual) != 45:
            raise RuntimeError(f"{version} manual cohort has {len(manual)} rows, expected 45")
        by_version[version] = rows
        source_sets.append(sources)
    if not all(group == source_sets[0] for group in source_sets[1:]):
        raise RuntimeError("source_sample_id sets differ across benchmark versions")
    return manifest, by_version


def checkpoint_hash(model_path: Path) -> tuple[str, list[dict[str, Any]]]:
    patterns = ("*.safetensors", "*.bin", "config.json", "*.jinja", "*processor_config.json")
    files = sorted({path for pattern in patterns for path in model_path.glob(pattern) if path.is_file()})
    if not files or not any(path.suffix in {".safetensors", ".bin"} for path in files):
        raise RuntimeError(f"no model weights found in {model_path}")
    manifest = []
    digest = hashlib.sha256()
    for path in files:
        file_hash = sha256_file(path)
        item = {"name": path.name, "size": path.stat().st_size, "sha256": file_hash}
        manifest.append(item)
        digest.update(json.dumps(item, sort_keys=True).encode())
    return digest.hexdigest(), manifest


def cached_checkpoint_hash(model_path: Path, model_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    """Hash a checkpoint once across slugs and concurrent inference shards."""

    resolved = model_path.resolve()
    shared_dir = EVALUATIONS / "_checkpoint_identities"
    shared_key = hashlib.sha256(str(resolved).encode()).hexdigest()
    identity_path = shared_dir / f"{shared_key}.json"
    lock_path = shared_dir / f"{shared_key}.lock"
    shared_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity: dict[str, Any] | None = None
        if identity_path.exists():
            candidate = json.loads(identity_path.read_text(encoding="utf-8"))
            if candidate.get("model_path") == str(resolved):
                files = candidate.get("model_files")
                if isinstance(files, list) and all(
                    (model_path / item["name"]).is_file()
                    and (model_path / item["name"]).stat().st_size == item["size"]
                    for item in files
                ):
                    identity = candidate
        if identity is None:
            model_hash, files = checkpoint_hash(model_path)
            identity = {
                "model_path": str(resolved),
                "model_checkpoint_sha256": model_hash,
                "model_files": files,
            }
            atomic_json(identity_path, identity)
    atomic_json(model_dir / "checkpoint_identity.json", identity)
    return str(identity["model_checkpoint_sha256"]), identity["model_files"]


def probe_duration(video_path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        bundled = REPO_ROOT / "ffmpeg-master-latest-linux64-gpl" / "bin" / "ffprobe"
        ffprobe = str(bundled) if bundled.is_file() else None
    if ffprobe is None:
        from decord import VideoReader

        reader = VideoReader(str(video_path))
        duration = len(reader) / float(reader.get_avg_fps())
        if not math.isfinite(duration) or duration <= 0:
            raise RuntimeError(f"invalid duration for {video_path}: {duration}")
        return duration
    result = subprocess.run(
        [
            ffprobe, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    duration = float(result.stdout.strip())
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"invalid duration for {video_path}: {duration}")
    return duration


def duration_index(by_version: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
    cache_path = EVALUATIONS / "duration_cache.json"
    cache: dict[str, float] = {}
    if cache_path.exists():
        cache = {key: float(value) for key, value in json.loads(cache_path.read_text()).items()}
    videos = sorted({str(row["video"]) for rows in by_version.values() for row in rows})
    changed = False
    for relative in videos:
        absolute = ROOT / relative
        if not absolute.is_file():
            raise RuntimeError(f"missing video: {absolute}")
        if relative not in cache:
            cache[relative] = probe_duration(absolute)
            changed = True
    if changed or not cache_path.exists():
        atomic_json(cache_path, cache)
    return cache


def extract_final_answer(raw_prediction: str) -> str:
    match = THINK_PREFIX_RE.match(raw_prediction)
    if match:
        return raw_prediction[match.end():].strip()
    if "</think>" in raw_prediction:
        return raw_prediction.rsplit("</think>", 1)[1].strip()
    return raw_prediction.strip()


def apply_query_format(query: str, mode: str) -> str:
    if mode == "original":
        return query
    if mode in QUERY_FORMAT_SUFFIXES:
        suffix = QUERY_FORMAT_SUFFIXES[mode]
        if query.rstrip().endswith(suffix):
            return query
        return f"{query.rstrip()}\n{suffix}"
    raise ValueError(f"unsupported query format mode: {mode}")


def thinking_template_kwargs(mode: str) -> dict[str, bool]:
    if mode == "default":
        return {}
    if mode in {"off", "on"}:
        return {"enable_thinking": mode == "on"}
    raise ValueError(f"unsupported thinking mode: {mode}")


def configure_interleaved_preprocessing(args: argparse.Namespace) -> None:
    """Apply Swift's effective qwen-vl-utils budgets without loading a training model."""
    if args.position_encoding_mode != "timelens_interleaved":
        if getattr(args, "match_training_preprocessing", False):
            raise ValueError("--match-training-preprocessing requires timelens_interleaved")
        return
    backend = getattr(args, "interleaved_video_backend", None)
    match_training = getattr(args, "match_training_preprocessing", False)
    if not backend and not match_training:
        return
    from qwen_vl_utils import vision_process

    if backend:
        os.environ["FORCE_QWENVL_VIDEO_READER"] = backend
        vision_process.FORCE_QWENVL_VIDEO_READER = backend
        vision_process.get_video_reader_backend.cache_clear()
    if match_training:
        manifest = args._temporal_manifest
        if manifest is None:
            raise RuntimeError("training preprocessing requires a checkpoint temporal manifest")
        factor_squared = 32 * 32  # Qwen3.5 patch_size * spatial_merge_size.
        for pixels in (args.image_min_pixels, args.image_max_pixels, args.video_min_pixels):
            if pixels % factor_squared:
                raise ValueError("Qwen3.5 pixel budgets must be multiples of 32 * 32")
        vision_process.FPS = args.fps
        vision_process.FPS_MIN_FRAMES = args.min_frames
        vision_process.FPS_MAX_FRAMES = args.max_frames
        vision_process.IMAGE_MIN_TOKEN_NUM = args.image_min_pixels // factor_squared
        vision_process.IMAGE_MAX_TOKEN_NUM = args.image_max_pixels // factor_squared
        vision_process.VIDEO_MIN_TOKEN_NUM = args.video_min_pixels // factor_squared
        vision_process.VIDEO_MAX_TOKEN_NUM = args.video_total_tokens
        vision_process.MODEL_SEQ_LEN = manifest["sampling"]["model_seq_len"]


def validate_temporal_encoding(args: argparse.Namespace) -> dict[str, Any] | None:
    """Bind an evaluation process to the immutable training-time manifest."""

    manifest_path_value = getattr(args, "temporal_encoding_config", None)
    mode = getattr(args, "position_encoding_mode", "native_mrope")
    if not manifest_path_value:
        if mode != "native_mrope":
            raise RuntimeError(
                "--temporal-encoding-config is required for timelens_interleaved"
            )
        return None

    qwen35_root = REPO_ROOT / "Qwen3.5-SFT"
    if str(qwen35_root) not in sys.path:
        sys.path.insert(0, str(qwen35_root))
    from positional_encoding.temporal_config import load_manifest

    manifest_path = Path(manifest_path_value).resolve()
    model_path = Path(args.model_path).resolve()
    if manifest_path.parent != model_path:
        raise RuntimeError(
            f"temporal manifest must come from the evaluated checkpoint: {manifest_path}"
        )
    manifest = load_manifest(manifest_path)
    total_tokens = getattr(args, "video_total_tokens", None)
    expected = {
        "position_encoding_mode": mode,
        "fps": args.fps,
        "min_frames": args.min_frames,
        "max_frames": args.max_frames,
        "video_total_token_num": total_tokens,
    }
    actual = {
        "position_encoding_mode": manifest["position_encoding_mode"],
        "fps": manifest["sampling"]["fps"],
        "min_frames": manifest["sampling"]["min_frames"],
        "max_frames": manifest["sampling"]["max_frames"],
        "video_total_token_num": manifest["sampling"]["video_total_token_num"],
    }
    if actual != expected:
        raise RuntimeError(
            f"train/eval temporal encoding mismatch: expected {expected}, manifest has {actual}"
        )
    expected_template = (
        "qwen3_5_timelens_interleaved"
        if mode == "timelens_interleaved"
        else "qwen3_5"
    )
    if manifest.get("template") != expected_template:
        raise RuntimeError(
            f"temporal template mismatch: expected {expected_template}, "
            f"manifest has {manifest.get('template')}"
        )
    return manifest


def select_evaluation_cohort(rows: list[dict[str, Any]], cohort: str) -> list[dict[str, Any]]:
    if cohort == "full":
        return list(rows)
    if cohort == "manual-45":
        selected = [row for row in rows if MANUAL_RE.fullmatch(str(row.get("source_sample_id", "")))]
        if len(selected) != 45:
            raise RuntimeError(f"manual-45 cohort has {len(selected)} rows, expected 45")
        return selected
    raise ValueError(f"unsupported evaluation cohort: {cohort}")


def select_representative_smoke_rows(
    rows: list[dict[str, Any]], durations: dict[str, float]
) -> list[dict[str, Any]]:
    if not rows:
        return []
    manual = next(
        (row for row in rows if MANUAL_RE.fullmatch(str(row.get("source_sample_id", "")))),
        rows[0],
    )
    longest = max(rows, key=lambda row: durations[str(row["video"])])
    return list({row["id"]: row for row in (manual, longest)}.values())


def build_messages(
    row: dict[str, Any],
    system_prompt: str | None,
    *,
    model_modality: str = "multimodal",
    query_format_mode: str = "original",
) -> list[dict[str, Any]]:
    version = row["benchmark_version"]
    if version not in DEFAULT_VERSIONS:
        raise ValueError(f"unsupported benchmark split: {version}")
    query = apply_query_format(row["query"], query_format_mode)
    if model_modality == "text-only":
        messages: list[dict[str, Any]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": query})
        return messages
    if model_modality != "multimodal":
        raise ValueError(f"unsupported model modality: {model_modality}")
    content: list[dict[str, Any]] = [
        {"type": "video", "video": str(ROOT / row["video"])},
    ]
    content.append({"type": "image", "image": str(ROOT / row["image"])})
    content.append({"type": "text", "text": query})
    messages: list[dict[str, Any]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    messages.append({"role": "user", "content": content})
    return messages


def set_pixel_budget(component: Any, minimum: int, maximum: int, label: str) -> None:
    size = getattr(component, "size", None)
    if isinstance(size, dict):
        size["shortest_edge"] = minimum
        size["longest_edge"] = maximum
    elif size is not None and hasattr(size, "shortest_edge"):
        size.shortest_edge = minimum
        size.longest_edge = maximum
    else:
        raise RuntimeError(f"{label} processor has no writable size budget")
    observed_minimum = size.get("shortest_edge") if isinstance(size, dict) else size.shortest_edge
    observed_maximum = size.get("longest_edge") if isinstance(size, dict) else size.longest_edge
    if observed_minimum != minimum or observed_maximum != maximum:
        raise RuntimeError(
            f"{label} processor pixel budget mismatch: expected {minimum}-{maximum}, "
            f"observed {observed_minimum}-{observed_maximum}"
        )


def is_qwen2_video_processor(processor: Any) -> bool:
    return type(getattr(processor, "video_processor", None)).__name__ == "Qwen2VLVideoProcessor"


def qwen2_sample_pixel_budget(
    *,
    duration: float,
    fps: float,
    min_frames: int,
    max_frames: int,
    temporal_patch_size: int,
    patch_size: int,
    merge_size: int,
    total_min_pixels: int,
    total_max_pixels: int,
) -> dict[str, int]:
    """Translate Qwen3's total-video budget to Qwen2.5's per-frame budget."""

    if duration <= 0 or fps <= 0:
        raise ValueError("duration and fps must be positive")
    sampled_frames = min(max(duration * fps, min_frames), max_frames)
    sampled_frames = math.floor(sampled_frames / temporal_patch_size) * temporal_patch_size
    sampled_frames = max(temporal_patch_size, sampled_frames)
    padded_frames = math.ceil(sampled_frames / temporal_patch_size) * temporal_patch_size
    spatial_factor = patch_size * merge_size
    minimum_per_frame = max(spatial_factor**2, math.floor(total_min_pixels / padded_frames))
    maximum_per_frame = max(
        minimum_per_frame,
        spatial_factor**2,
        math.floor(total_max_pixels / padded_frames),
    )
    return {
        "estimated_sampled_frames": sampled_frames,
        "padded_frames": padded_frames,
        "per_frame_min_pixels": minimum_per_frame,
        "per_frame_max_pixels": maximum_per_frame,
        "effective_total_min_pixels": minimum_per_frame * padded_frames,
        "effective_total_max_pixels": maximum_per_frame * padded_frames,
    }


def configure_sample_video_budget(
    processor: Any, args: argparse.Namespace, duration: float
) -> dict[str, Any]:
    if args.model_modality == "text-only":
        return {"modality": "text-only", "visual_inputs": 0}
    if args.position_encoding_mode == "timelens_interleaved":
        return {
            "adapter": "timelens-independent-image-budget",
            "configured_total_tokens": args.video_total_tokens,
            "configured_total_pixels": (
                args.video_total_tokens * 32 * 32
                if args.video_total_tokens is not None
                else None
            ),
        }
    video = processor.video_processor
    if not is_qwen2_video_processor(processor):
        return {
            "adapter": "native-total-video-budget",
            "configured_total_min_pixels": args.video_min_pixels,
            "configured_total_max_pixels": args.video_max_pixels,
        }
    budget = qwen2_sample_pixel_budget(
        duration=duration,
        fps=args.fps,
        min_frames=args.min_frames,
        max_frames=args.max_frames,
        temporal_patch_size=int(video.temporal_patch_size),
        patch_size=int(video.patch_size),
        merge_size=int(video.merge_size),
        total_min_pixels=args.video_min_pixels,
        total_max_pixels=args.video_max_pixels,
    )
    set_pixel_budget(
        video,
        budget["per_frame_min_pixels"],
        budget["per_frame_max_pixels"],
        "Qwen2.5 per-frame video",
    )
    return {"adapter": "qwen2-per-frame-from-total", **budget}


def configure_processor(processor: Any, args: argparse.Namespace) -> None:
    if args.model_modality == "text-only":
        return
    from transformers import video_processing_utils
    from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
    from transformers.video_utils import load_video

    def fetch_videos_decord(self: Any, value: Any, sample_indices_fn: Any = None) -> Any:
        if isinstance(value, list):
            return list(zip(*[fetch_videos_decord(self, item, sample_indices_fn) for item in value]))
        return load_video(value, backend="decord", sample_indices_fn=sample_indices_fn)

    video_processing_utils.BaseVideoProcessor.fetch_videos = fetch_videos_decord

    if not getattr(Qwen2VLVideoProcessor.sample_frames, "_vref_safe_clamp", False):
        original_sample_frames = Qwen2VLVideoProcessor.sample_frames

        def safe_sample_frames(
            self: Any,
            metadata: Any,
            temporal_patch_size: int | None = None,
            min_frames: int | None = None,
            max_frames: int | None = None,
            num_frames: int | None = None,
            fps: int | float | None = None,
            **kwargs: Any,
        ) -> Any:
            indices = original_sample_frames(
                self,
                metadata,
                temporal_patch_size=temporal_patch_size,
                min_frames=min_frames,
                max_frames=max_frames,
                num_frames=num_frames,
                fps=fps,
                **kwargs,
            )
            if metadata is not None and getattr(metadata, "total_num_frames", None):
                total_num_frames = int(metadata.total_num_frames)
                temporal_patch_size = (
                    temporal_patch_size
                    if temporal_patch_size is not None
                    else int(self.temporal_patch_size)
                )
                min_frames = min_frames if min_frames is not None else int(self.min_frames)
                max_frames = max_frames if max_frames is not None else int(self.max_frames)
                fps = fps if fps is not None else getattr(self, "fps", None)
                num_frames = num_frames if num_frames is not None else getattr(self, "num_frames", None)
                if num_frames is not None:
                    expected_frames = round(num_frames / temporal_patch_size) * temporal_patch_size
                elif fps is not None and getattr(metadata, "fps", None):
                    max_frames = (
                        math.floor(min(max_frames, total_num_frames) / temporal_patch_size)
                        * temporal_patch_size
                    )
                    expected_frames = total_num_frames / float(metadata.fps) * float(fps)
                    expected_frames = min(
                        max(expected_frames, min_frames), max_frames, total_num_frames
                    )
                    expected_frames = (
                        math.floor(expected_frames / temporal_patch_size) * temporal_patch_size
                    )
                else:
                    expected_frames = total_num_frames
                if expected_frames > 0:
                    indices = indices[: int(expected_frames)]
                indices = indices.clamp(max=total_num_frames - 1)
            return indices

        safe_sample_frames._vref_safe_clamp = True
        Qwen2VLVideoProcessor.sample_frames = safe_sample_frames

    if args.video_sampling_profile in {"gemma4", "gemma4_fps"}:
        if args.video_sampling_profile == "gemma4_fps":
            from transformers.models.gemma4.video_processing_gemma4 import Gemma4VideoProcessor

            if not getattr(Gemma4VideoProcessor.sample_frames, "_vref_fps_clamp", False):
                def gemma4_sample_frames(self: Any, metadata: Any, **kwargs: Any) -> Any:
                    total = int(metadata.total_num_frames)
                    count = min(
                        total,
                        args.max_frames,
                        max(args.min_frames, round(total / float(metadata.fps) * args.fps)),
                    )
                    indices = video_processing_utils.BaseVideoProcessor.sample_frames(
                        self, metadata, num_frames=count
                    )
                    return indices.clamp(max=total - 1)

                gemma4_sample_frames._vref_fps_clamp = True
                Gemma4VideoProcessor.sample_frames = gemma4_sample_frames
        return

    set_pixel_budget(processor.image_processor, args.image_min_pixels, args.image_max_pixels, "image")
    video = processor.video_processor
    if is_qwen2_video_processor(processor):
        # Qwen2.5 interprets this field per frame. Each sample receives its exact
        # duration-aware value immediately before preprocessing.
        initial = qwen2_sample_pixel_budget(
            duration=args.max_frames / args.fps,
            fps=args.fps,
            min_frames=args.min_frames,
            max_frames=args.max_frames,
            temporal_patch_size=int(video.temporal_patch_size),
            patch_size=int(video.patch_size),
            merge_size=int(video.merge_size),
            total_min_pixels=args.video_min_pixels,
            total_max_pixels=args.video_max_pixels,
        )
        set_pixel_budget(
            video,
            initial["per_frame_min_pixels"],
            initial["per_frame_max_pixels"],
            "Qwen2.5 per-frame video",
        )
    else:
        set_pixel_budget(video, args.video_min_pixels, args.video_max_pixels, "video")
    video.fps = args.fps
    video.min_frames = args.min_frames
    video.max_frames = args.max_frames


def build_output_constraint(tokenizer: Any, mode: str) -> Any:
    if mode == "none":
        return None

    # lm-format-enforcer 0.11 imports this class from its previous location.
    import transformers.tokenization_utils as tokenization_utils
    from transformers import PreTrainedTokenizerBase

    tokenization_utils.PreTrainedTokenizerBase = PreTrainedTokenizerBase
    from lmformatenforcer import RegexParser
    from lmformatenforcer.integrations.transformers import (
        build_transformers_prefix_allowed_tokens_fn,
    )

    endpoint_json = (
        r'\{"timestamp":\["[0-9]{2,3}:[0-9]{2}\.[0-9]{2}",'
        r'"[0-9]{2,3}:[0-9]{2}\.[0-9]{2}"\],"bbox_2d":\['
        r'\[[0-9]{1,4},[0-9]{1,4},[0-9]{1,4},[0-9]{1,4}\],'
        r'\[[0-9]{1,4},[0-9]{1,4},[0-9]{1,4},[0-9]{1,4}\]\]\}'
    )
    pattern = f"({endpoint_json}|{re.escape(NEGATIVE_ANSWER)})"
    return build_transformers_prefix_allowed_tokens_fn(tokenizer, RegexParser(pattern))


def load_model(
    model_path: str,
    attention: str,
    device_map: str = "auto",
    max_memory_per_gpu_gib: int | None = None,
    require_multi_gpu_map: bool = False,
    processor_path: str | None = None,
) -> tuple[Any, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model_type = str(getattr(config, "model_type", ""))
    architectures = " ".join(getattr(config, "architectures", []) or [])
    is_moe = bool(re.search(r"(moe|a\d+b|30a)", f"{model_type} {architectures}".lower()))
    if "qwen3_5" in model_type:
        from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5MoeForConditionalGeneration

        model_class = Qwen3_5MoeForConditionalGeneration if is_moe else Qwen3_5ForConditionalGeneration
        dtype_key = "torch_dtype"
    elif "qwen2_5_vl" in model_type:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_class = Qwen2_5_VLForConditionalGeneration
        dtype_key = "torch_dtype"
    elif "gemma4" in model_type:
        from transformers import Gemma4ForConditionalGeneration

        model_class = Gemma4ForConditionalGeneration
        dtype_key = "dtype"
    elif model_type == "llama" or "LlamaForCausalLM" in architectures:
        model_class = AutoModelForCausalLM
        dtype_key = "torch_dtype"
    else:
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLMoeForConditionalGeneration

        model_class = Qwen3VLMoeForConditionalGeneration if is_moe else Qwen3VLForConditionalGeneration
        dtype_key = "dtype"
    kwargs = {dtype_key: torch.bfloat16, "device_map": device_map, "attn_implementation": attention}
    if max_memory_per_gpu_gib is not None:
        if device_map == "auto":
            raise RuntimeError("--max-memory-per-gpu-gib requires a non-auto device map")
        if torch.cuda.device_count() < 2:
            raise RuntimeError("multi-GPU max-memory mapping requires at least two visible GPUs")
        kwargs["max_memory"] = {
            index: f"{max_memory_per_gpu_gib}GiB" for index in range(torch.cuda.device_count())
        }
    model = model_class.from_pretrained(model_path, trust_remote_code=True, **kwargs).eval()
    if require_multi_gpu_map:
        mapping = getattr(model, "hf_device_map", None)
        devices = set()
        for value in (mapping or {}).values():
            if isinstance(value, int):
                devices.add(value)
            elif isinstance(value, str) and re.fullmatch(r"(?:cuda:)?\d+", value):
                devices.add(int(value.rsplit(":", 1)[-1]))
        if len(devices) < 2:
            raise RuntimeError(f"model did not span multiple GPUs: {mapping}")
    if model_class is AutoModelForCausalLM:
        processor = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    else:
        processor = AutoProcessor.from_pretrained(processor_path or model_path, trust_remote_code=True)
        if processor_path:
            processor.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            processor.chat_template = processor.tokenizer.chat_template
    return model, processor


def infer_input_device(model: Any) -> str:
    mapping = getattr(model, "hf_device_map", None)
    if isinstance(mapping, dict):
        for key in ("model.embed_tokens", "language_model.model.embed_tokens"):
            if key in mapping and str(mapping[key]) not in {"cpu", "disk"}:
                value = mapping[key]
                return f"cuda:{value}" if isinstance(value, int) else str(value)
        for value in mapping.values():
            if str(value) not in {"cpu", "disk"}:
                return f"cuda:{value}" if isinstance(value, int) else str(value)
    return str(getattr(model, "device", "cuda"))


def generate_one(
    model: Any,
    processor: Any,
    row: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[str, dict[str, Any]]:
    import torch

    messages = build_messages(
        row,
        args.system_prompt,
        model_modality=args.model_modality,
        query_format_mode=args.query_format_mode,
    )
    template_kwargs = thinking_template_kwargs(args.thinking_mode)
    tokenizer = getattr(processor, "tokenizer", processor)
    if args.model_modality == "text-only":
        inputs = processor.apply_chat_template(
            [messages],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **template_kwargs,
        )
        input_tokens = int(inputs.input_ids.shape[-1])
        if input_tokens > args.max_input_tokens:
            raise RuntimeError(f"input has {input_tokens} tokens, above limit {args.max_input_tokens}")
        inputs = inputs.to(infer_input_device(model))
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                prefix_allowed_tokens_fn=args._output_constraint,
            )
        trimmed = [output[len(input_ids):] for input_ids, output in zip(inputs.input_ids, generated)]
        decoded = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return decoded, {
            "modality": "text-only",
            "input_tokens": input_tokens,
            "visual_inputs": 0,
        }
    temporal_audits: list[dict[str, Any]] = []
    if args.position_encoding_mode == "timelens_interleaved":
        if args.video_total_tokens is None:
            raise RuntimeError("TimeLens evaluation requires --video-total-tokens")
        from qwen_vl_utils import process_vision_info

        qwen35_root = REPO_ROOT / "Qwen3.5-SFT"
        if str(qwen35_root) not in sys.path:
            sys.path.insert(0, str(qwen35_root))
        from positional_encoding.timelens_interleaved import expand_openai_messages

        video_count = 0
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if item.get("type") != "video":
                    continue
                video_count += 1
                item.update({
                    "fps": args.fps,
                    "min_frames": args.min_frames,
                    "max_frames": args.max_frames,
                })
                if not getattr(args, "match_training_preprocessing", False):
                    item.update({
                        "min_pixels": args.video_min_pixels,
                        "total_pixels": args.video_total_tokens * 32 * 32,
                    })
        if video_count != 1:
            raise RuntimeError(f"expected exactly one video block, found {video_count}")
        messages, temporal_audits = expand_openai_messages(
            messages,
            image_patch_size=16,
            total_tokens=args.video_total_tokens,
        )
        prompt_text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        images, videos, video_kwargs = process_vision_info(
            messages,
            image_patch_size=16,
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        if videos is not None:
            raise RuntimeError("TimeLens expansion retained a video block")
        inputs = processor(
            text=[prompt_text],
            images=images,
            videos=None,
            video_metadata=None,
            padding=True,
            padding_side="left",
            return_tensors="pt",
            do_resize=False,
            **video_kwargs,
        )
    else:
        if args.video_sampling_profile == "gemma4":
            processor_kwargs = {"num_frames": args.gemma4_num_frames}
        elif args.video_sampling_profile == "gemma4_fps":
            processor_kwargs = {}
        else:
            processor_kwargs = {
                "fps": args.fps,
                "min_frames": args.min_frames,
                "max_frames": args.max_frames,
            }
        inputs = processor.apply_chat_template(
            [messages],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=processor_kwargs,
            **template_kwargs,
        )
    video_grid = inputs.get("video_grid_thw")
    if args.position_encoding_mode == "timelens_interleaved":
        if video_grid is not None:
            raise RuntimeError("TimeLens input unexpectedly produced a video grid")
        if len(temporal_audits) != 1:
            raise RuntimeError(
                f"expected exactly one temporal audit, found {len(temporal_audits)}"
            )
        image_grid = inputs.get("image_grid_thw")
        if image_grid is None:
            raise RuntimeError("TimeLens input did not produce independent image grids")
        frame_count = int(temporal_audits[0]["frame_count"])
        expected_images = frame_count + 1
        if len(image_grid) != expected_images:
            raise RuntimeError(
                f"expected {expected_images} image grids, found {len(image_grid)}"
            )
        timestamps = [float(value) for value in temporal_audits[0]["timestamps"]]
        if timestamps != sorted(timestamps):
            raise RuntimeError("TimeLens timestamps are not monotonic")
        decoded_frames = frame_count
        visual_audit = {
            "position_encoding_mode": "timelens_interleaved",
            "video_grid_thw": None,
            "image_grid_count": len(image_grid),
            "image_grid_thw": [
                [int(value) for value in grid.tolist()] for grid in image_grid
            ],
            "decoded_frames": decoded_frames,
            "temporal_encoding_audit": temporal_audits,
        }
    elif video_grid is not None:
        if len(video_grid) != 1:
            raise RuntimeError("expected exactly one decoded video grid")
        grid = [int(value) for value in video_grid[0].tolist()]
        decoded_frames = grid[0] * int(processor.video_processor.temporal_patch_size)
        visual_audit = {"video_grid_thw": grid, "decoded_frames": decoded_frames}
    elif args.video_sampling_profile in {"gemma4", "gemma4_fps"}:
        pixel_values_videos = inputs.get("pixel_values_videos")
        if pixel_values_videos is None:
            raise RuntimeError("expected Gemma4 video pixel values")
        decoded_frames = int(pixel_values_videos.shape[1])
        visual_audit = {
            "video_sampling_profile": args.video_sampling_profile,
            "decoded_frames": decoded_frames,
        }
        if args.video_sampling_profile == "gemma4":
            visual_audit["num_frames"] = args.gemma4_num_frames
    else:
        raise RuntimeError("expected exactly one decoded video grid")
    input_tokens = int(inputs.input_ids.shape[-1])
    if decoded_frames > args.max_frames:
        raise RuntimeError(f"decoded {decoded_frames} frames, above limit {args.max_frames}")
    if input_tokens > args.max_input_tokens:
        raise RuntimeError(f"input has {input_tokens} tokens, above limit {args.max_input_tokens}")
    inputs = inputs.to(infer_input_device(model))
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            eos_token_id=(
                model.generation_config.eos_token_id
                if args.video_sampling_profile in {"gemma4", "gemma4_fps"}
                else tokenizer.eos_token_id
            ),
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            prefix_allowed_tokens_fn=args._output_constraint,
        )
    trimmed = [output[len(input_ids):] for input_ids, output in zip(inputs.input_ids, generated)]
    decoded = processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    visual_audit["input_tokens"] = input_tokens
    return decoded, visual_audit


def score_prediction(row: dict[str, Any], raw: str, duration: float, error: str | None) -> dict[str, Any]:
    final = extract_final_answer(raw)
    base: dict[str, Any] = {
        "id": row["id"],
        "source_sample_id": row["source_sample_id"],
        "benchmark_version": row["benchmark_version"],
        "raw_prediction": raw,
        "final_prediction": final,
        "format_valid": False,
        "pred_timestamp_seconds": None,
        "pred_bbox_2d": None,
        "tg_iou": None,
        "sg_iou_start": None,
        "sg_iou_end": None,
        "sg_iou": None,
        "tg_weighted_sg": None,
        "vref_score": None,
        "negative_correct": False if row["benchmark_version"] == "negative" else None,
        "response_kind": "api_error" if error is not None else None,
        "parse_error": None,
        "inference_error": error,
    }
    if error is not None:
        if row["benchmark_version"] != "negative":
            base.update(
                tg_iou=0.0,
                sg_iou_start=0.0,
                sg_iou_end=0.0,
                sg_iou=0.0,
                tg_weighted_sg=0.0,
                vref_score=0.0,
            )
        return base
    if row["benchmark_version"] == "negative":
        if final == NEGATIVE_ANSWER:
            base.update(format_valid=True, negative_correct=True, response_kind="no_match")
            return base
        try:
            prediction = parse_stg_answer(final, duration=duration)
        except Exception as exc:
            base["parse_error"] = str(exc)
            base["response_kind"] = "invalid"
            return base
        # A complete endpoint JSON is contract-valid on a negative sample, but
        # it is a semantic false positive rather than a correct answer.
        base.update(
            format_valid=True,
            negative_correct=False,
            response_kind="json",
            pred_timestamp_seconds=prediction["span"],
            pred_bbox_2d=prediction["bbox_2d"],
            parse_error="negative sample received a localization JSON",
        )
        return base
    base.update(
        tg_iou=0.0,
        sg_iou_start=0.0,
        sg_iou_end=0.0,
        sg_iou=0.0,
        tg_weighted_sg=0.0,
        vref_score=0.0,
    )
    if final == NEGATIVE_ANSWER:
        # A no-match answer is syntactically complete and therefore belongs in
        # the contract-valid denominator, but is wrong for a positive sample.
        base.update(format_valid=True, response_kind="no_match")
        return base
    try:
        prediction = parse_stg_answer(final, duration=duration)
        tg = temporal_iou(prediction["span"], row["span_seconds"])
        sg_start = bbox_iou(prediction["bbox_2d"][0], row["bbox_2d"][0])
        sg_end = bbox_iou(prediction["bbox_2d"][1], row["bbox_2d"][1])
        sg = (sg_start + sg_end) / 2.0
        weighted = tg * sg
        vref = 0.7 * tg + 0.3 * weighted
        base.update(
            format_valid=True,
            pred_timestamp_seconds=prediction["span"],
            pred_bbox_2d=prediction["bbox_2d"],
            tg_iou=tg,
            sg_iou_start=sg_start,
            sg_iou_end=sg_end,
            sg_iou=sg,
            tg_weighted_sg=weighted,
            vref_score=vref,
            response_kind="json",
        )
    except Exception as exc:  # The strict parser intentionally turns all format issues into zeroes.
        base["parse_error"] = str(exc)
        base["response_kind"] = "invalid"
    return base


def config_for(args: argparse.Namespace, manifest: dict[str, Any], model_hash: str, weights: list[dict[str, Any]]) -> dict[str, Any]:
    config = {
        "schema_version": 1,
        "model_slug": args.model_slug,
        "model_path": str(Path(args.model_path).resolve()),
        "model_checkpoint_sha256": model_hash,
        "model_files": weights,
        "benchmark_sha256": manifest["output_sha256"],
        "generation": {
            "seed": SEED,
            "fps": args.fps,
            "min_frames": args.min_frames,
            "max_frames": args.max_frames,
            "video_min_pixels": args.video_min_pixels,
            "video_max_pixels": args.video_max_pixels,
            "image_min_pixels": args.image_min_pixels,
            "image_max_pixels": args.image_max_pixels,
            "max_new_tokens": args.max_new_tokens,
            "max_input_tokens": args.max_input_tokens,
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
            "attn_implementation": args.attn_implementation,
            "dtype": "bfloat16",
            "system_prompt": args.system_prompt,
            "video_backend": (
                getattr(args, "interleaved_video_backend", None)
                or os.environ.get("FORCE_QWENVL_VIDEO_READER", "torchcodec")
                if args.position_encoding_mode == "timelens_interleaved"
                else "decord"
            ),
        },
    }
    temporal_manifest = getattr(args, "_temporal_manifest", None)
    if temporal_manifest is not None:
        config["temporal_encoding"] = {
            "position_encoding_mode": args.position_encoding_mode,
            "manifest_path": str(Path(args.temporal_encoding_config).resolve()),
            "manifest_fingerprint": temporal_manifest["fingerprint"],
            "template": temporal_manifest["template"],
            "sampling": temporal_manifest["sampling"],
            "timestamp": temporal_manifest["timestamp"],
            "shared_preprocessor": str(
                (REPO_ROOT / "Qwen3.5-SFT/positional_encoding/timelens_interleaved.py").resolve()
            ),
            "shared_preprocessor_sha256": sha256_file(
                REPO_ROOT / "Qwen3.5-SFT/positional_encoding/timelens_interleaved.py"
            ),
        }
    if args.video_total_tokens is not None:
        config["generation"]["video_total_tokens"] = args.video_total_tokens
    if getattr(args, "match_training_preprocessing", False):
        config["generation"]["match_training_preprocessing"] = True
        config["generation"]["qwen_vl_utils_model_seq_len"] = temporal_manifest["sampling"]["model_seq_len"]
    if args.processor_path:
        processor_path = Path(args.processor_path).resolve()
        processor_config = processor_path / "processor_config.json"
        if not processor_config.is_file():
            raise FileNotFoundError(f"processor config missing: {processor_config}")
        config["processor_source"] = {
            "path": str(processor_path),
            "processor_config_sha256": sha256_file(processor_config),
            "tokenizer_source": "checkpoint",
        }
    if args.model_modality != "multimodal":
        config["generation"]["model_modality"] = args.model_modality
    if args.video_sampling_profile != "standard":
        config["generation"]["video_sampling_profile"] = args.video_sampling_profile
    if args.video_sampling_profile == "gemma4":
        config["generation"]["gemma4_num_frames"] = args.gemma4_num_frames
    if args.output_constraint != "none":
        config["generation"]["output_constraint"] = args.output_constraint
    if args.model_modality == "text-only":
        config["generation"]["visual_inputs"] = "none"
    if tuple(args.versions) != DEFAULT_VERSIONS:
        config["versions"] = list(args.versions)
    benchmark_input: dict[str, Any] = {}
    if args.query_format_mode != "original":
        suffix = QUERY_FORMAT_SUFFIXES[args.query_format_mode]
        benchmark_input["query_format_mode"] = args.query_format_mode
        benchmark_input["query_format_suffix"] = suffix
        benchmark_input["query_format_suffix_sha256"] = hashlib.sha256(
            suffix.encode()
        ).hexdigest()
    if args.cohort != "full":
        benchmark_input["evaluation_cohort"] = args.cohort
    if args.selection_mode != "standard":
        benchmark_input["sample_selection"] = args.selection_mode
    if benchmark_input:
        config["benchmark_input"] = benchmark_input
    if args.thinking_mode != "default":
        config["generation"]["thinking_mode"] = args.thinking_mode
    model_config = json.loads((Path(args.model_path) / "config.json").read_text(encoding="utf-8"))
    if model_config.get("model_type") == "qwen2_5_vl":
        config["generation"]["video_pixel_budget_semantics"] = "total_across_sampled_frames"
        config["generation"]["video_pixel_budget_adapter"] = "qwen2-per-frame-from-total"
    runtime: dict[str, Any] = {}
    if args.query_format_mode != "original" or args.cohort != "full" or args.thinking_mode != "default":
        runtime["device_map"] = args.device_map
    if args.max_samples is not None:
        runtime["max_samples_per_shard"] = args.max_samples
    if args.max_memory_per_gpu_gib is not None:
        runtime["max_memory_per_gpu_gib"] = args.max_memory_per_gpu_gib
    if args.require_multi_gpu_map:
        runtime["require_multi_gpu_map"] = True
    if runtime:
        config["runtime"] = runtime
    config["config_hash"] = stable_hash(config)
    return config


def run_inference(args: argparse.Namespace) -> None:
    import torch

    interleaved_backend = getattr(args, "interleaved_video_backend", None)
    if args.position_encoding_mode == "timelens_interleaved" and interleaved_backend:
        os.environ["FORCE_QWENVL_VIDEO_READER"] = interleaved_backend
    random.seed(SEED)
    torch.manual_seed(SEED)
    manifest, benchmark = load_benchmark(args.versions)
    args._temporal_manifest = validate_temporal_encoding(args)
    configure_interleaved_preprocessing(args)
    durations = duration_index(benchmark)
    model_dir = EVALUATIONS / args.model_slug
    model_dir.mkdir(parents=True, exist_ok=True)
    model_hash, weights = cached_checkpoint_hash(Path(args.model_path), model_dir)
    config = config_for(args, manifest, model_hash, weights)
    config_path = model_dir / "config.json"
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old.get("config_hash") != config["config_hash"]:
            raise RuntimeError(f"existing config hash mismatch in {config_path}")
    atomic_json(config_path, config)

    selected: dict[str, list[dict[str, Any]]] = {}
    for version in args.versions:
        cohort_rows = select_evaluation_cohort(benchmark[version], args.cohort)
        if args.selection_mode == "smoke-representative":
            cohort_rows = select_representative_smoke_rows(cohort_rows, durations)
        selected[version] = [
            row for index, row in enumerate(cohort_rows) if index % args.num_shards == args.shard_index
        ]
        if args.max_samples is not None:
            selected[version] = selected[version][: args.max_samples]

    print(f"[{args.model_slug}] loading {args.model_path}", flush=True)
    model, processor = load_model(
        args.model_path,
        args.attn_implementation,
        args.device_map,
        args.max_memory_per_gpu_gib,
        args.require_multi_gpu_map,
        args.processor_path,
    )
    if args.model_modality == "multimodal":
        configure_processor(processor, args)
    tokenizer = getattr(processor, "tokenizer", processor)
    args._output_constraint = build_output_constraint(tokenizer, args.output_constraint)
    started = time.time()
    for version in args.versions:
        part = model_dir / f"predictions_{version}.part-{args.shard_index:03d}-of-{args.num_shards:03d}.jsonl"
        existing = read_jsonl(part, tolerate_truncated_tail=True) if args.resume and part.exists() else []
        if args.resume and existing:
            successful = [row for row in existing if row.get("inference_error") is None]
            if len(successful) != len(existing):
                atomic_jsonl(part, successful)
                existing = successful
        if part.exists() and (not args.resume or len(existing) != sum(1 for line in part.open() if line.strip())):
            atomic_jsonl(part, existing if args.resume else [])
        done = {row["id"]: row for row in existing if row.get("config_hash") == config["config_hash"]}
        if len(done) != len(existing):
            raise RuntimeError(f"resume records in {part} do not match config hash")
        with part.open("a", encoding="utf-8") as handle:
            for position, row in enumerate(selected[version], 1):
                if row["id"] in done:
                    continue
                raw = ""
                error = None
                visual_input_audit = configure_sample_video_budget(
                    processor, args, durations[row["video"]]
                )
                try:
                    raw, processed_input_audit = generate_one(
                        model,
                        processor,
                        row,
                        args,
                    )
                    visual_input_audit.update(processed_input_audit)
                except Exception as exc:
                    error = repr(exc)
                    gc.collect()
                    torch.cuda.empty_cache()
                    if not args.continue_on_error:
                        raise
                prediction = score_prediction(row, raw, durations[row["video"]], error)
                prediction["jgs"] = prediction.get("tg_weighted_sg")
                prediction["config_hash"] = config["config_hash"]
                prediction["query_format_mode"] = args.query_format_mode
                prediction["evaluation_cohort"] = args.cohort
                prediction["thinking_mode"] = args.thinking_mode
                prediction["visual_input_audit"] = visual_input_audit
                if args._temporal_manifest is not None:
                    prediction["position_encoding_mode"] = args.position_encoding_mode
                    prediction["temporal_encoding_fingerprint"] = args._temporal_manifest[
                        "fingerprint"
                    ]
                handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                handle.flush()
                if position % 10 == 0 or position == len(selected[version]):
                    print(
                        f"[{args.model_slug}] {version} shard {args.shard_index + 1}/{args.num_shards}: "
                        f"{position}/{len(selected[version])}",
                        flush=True,
                    )
    print(f"[{args.model_slug}] inference finished in {time.time() - started:.1f}s", flush=True)


def mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows) if rows else 0.0


def bootstrap_ci(rows: list[dict[str, Any]], key: str, iterations: int = 10_000) -> list[float]:
    values = [float(row[key]) for row in rows]
    if not values:
        return [0.0, 0.0]
    rng = random.Random(f"{SEED}:{key}:{len(values)}")
    estimates = []
    for _ in range(iterations):
        estimates.append(sum(values[rng.randrange(len(values))] for _ in values) / len(values))
    estimates.sort()
    return [estimates[int(iterations * 0.025)], estimates[int(iterations * 0.975)]]


def cohort_metrics(rows: list[dict[str, Any]], version: str) -> dict[str, Any]:
    inference_errors = sum(row.get("inference_error") is not None for row in rows)
    if version == "negative":
        correct = sum(row.get("negative_correct") is True for row in rows)
        contract_valid_rows = [
            row for row in rows
            if row.get("format_valid") is True and row.get("inference_error") is None
        ]
        false_positives = sum(
            row.get("format_valid") is True and row.get("negative_correct") is False
            for row in rows
        )
        invalid_outputs = len(rows) - len(contract_valid_rows) - inference_errors
        scored = [
            {"negative_score": float(row.get("negative_correct") is True)}
            for row in contract_valid_rows
        ]
        return {
            "n": len(rows),
            "contract_valid": len(contract_valid_rows),
            "contract_valid_rate": len(contract_valid_rows) / len(rows) if rows else 0.0,
            "json_count": sum(row.get("response_kind") == "json" for row in rows),
            "no_match_count": sum(row.get("response_kind") == "no_match" for row in rows),
            "negative_correct": correct,
            "negative_accuracy": correct / len(contract_valid_rows) if contract_valid_rows else 0.0,
            "negative_accuracy_ci95": bootstrap_ci(scored, "negative_score"),
            "negative_accuracy_full": correct / len(rows) if rows else 0.0,
            "negative_accuracy_full_ci95": bootstrap_ci(
                [{"negative_score": float(row.get("negative_correct") is True)} for row in rows],
                "negative_score",
            ),
            "exact_answer_rate": correct / len(contract_valid_rows) if contract_valid_rows else 0.0,
            "exact_answer_rate_full": correct / len(rows) if rows else 0.0,
            "false_positive_count": false_positives,
            "invalid_output_count": invalid_outputs,
            "inference_error_count": inference_errors,
        }
    keys = ("tg_iou", "sg_iou_start", "sg_iou_end", "sg_iou", "tg_weighted_sg", "vref_score")
    result = {
        "n": len(rows),
        "format_valid": sum(row.get("format_valid") is True for row in rows),
        "format_rate": sum(row.get("format_valid") is True for row in rows) / len(rows) if rows else 0.0,
        "contract_valid": sum(
            row.get("format_valid") is True and row.get("inference_error") is None
            for row in rows
        ),
        "contract_valid_rate": sum(
            row.get("format_valid") is True and row.get("inference_error") is None
            for row in rows
        ) / len(rows) if rows else 0.0,
        "invalid_output_count": len(rows)
        - sum(
            row.get("format_valid") is True and row.get("inference_error") is None
            for row in rows
        )
        - inference_errors,
        "json_count": sum(row.get("response_kind") == "json" for row in rows),
        "no_match_count": sum(row.get("response_kind") == "no_match" for row in rows),
        "inference_error_count": inference_errors,
    }
    for key in keys:
        result[f"mean_{key}"] = mean(rows, key)
        if key in {"tg_iou", "sg_iou", "vref_score"}:
            result[f"mean_{key}_ci95"] = bootstrap_ci(rows, key)
    result["mean_jgs"] = result["mean_tg_weighted_sg"]
    valid_rows = [row for row in rows if row.get("format_valid") is True]
    result["format_valid_only"] = {
        "n": len(valid_rows),
        **{f"mean_{key}": mean(valid_rows, key) for key in keys},
    }
    return result


def split_cohorts(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    manual = [row for row in rows if MANUAL_RE.fullmatch(str(row["source_sample_id"]))]
    remaining = [row for row in rows if row not in manual]
    if len(rows) != 325 or len(manual) != 45 or len(remaining) != 280:
        raise RuntimeError("invalid full/manual/remaining cohort sizes")
    return {"full": rows, "manual_45": manual, "remaining_280": remaining}


def finalize(args: argparse.Namespace) -> None:
    manifest, benchmark = load_benchmark(args.versions)
    durations = duration_index(benchmark)
    model_dir = EVALUATIONS / args.model_slug
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    configured_versions = config.get("versions", list(DEFAULT_VERSIONS))
    if set(configured_versions) != set(args.versions):
        raise RuntimeError(
            f"finalize versions {args.versions} do not match configured versions {configured_versions}"
        )
    configured_cohort = config.get("benchmark_input", {}).get("evaluation_cohort", "full")
    if configured_cohort != args.cohort:
        raise RuntimeError(
            f"finalize cohort {args.cohort} does not match configured cohort {configured_cohort}"
        )
    expected_hash = config["config_hash"]
    predictions: dict[str, list[dict[str, Any]]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    expected_by_version = {
        version: select_evaluation_cohort(rows, configured_cohort)
        for version, rows in benchmark.items()
    }
    order_by_version = {
        version: {row["id"]: index for index, row in enumerate(rows)}
        for version, rows in expected_by_version.items()
    }
    for version in args.versions:
        parts = sorted(model_dir.glob(f"predictions_{version}.part-*.jsonl"))
        if not parts:
            raise RuntimeError(f"no prediction parts found for {args.model_slug} {version}")
        rows = [row for part in parts for row in read_jsonl(part, tolerate_truncated_tail=True)]
        ids = [row["id"] for row in rows]
        expected_ids = set(order_by_version[version])
        if len(rows) != len(expected_ids) or len(set(ids)) != len(expected_ids) or set(ids) != expected_ids:
            raise RuntimeError(f"{args.model_slug} {version} is incomplete or duplicated ({len(rows)} rows)")
        if any(row.get("config_hash") != expected_hash for row in rows):
            raise RuntimeError(f"{args.model_slug} {version} contains mismatched config hashes")
        benchmark_by_id = {row["id"]: row for row in expected_by_version[version]}
        rescored_rows: list[dict[str, Any]] = []
        for stored in rows:
            benchmark_row = benchmark_by_id[stored["id"]]
            rescored = score_prediction(
                benchmark_row,
                stored.get("raw_prediction", ""),
                durations[benchmark_row["video"]],
                stored.get("inference_error"),
            )
            # Keep inference/configuration audits while refreshing score fields.
            rescored.update({key: value for key, value in stored.items() if key not in rescored})
            rescored["jgs"] = rescored.get("tg_weighted_sg")
            rescored_rows.append(rescored)
        rows = rescored_rows
        rows.sort(key=lambda row: order_by_version[version][row["id"]])
        atomic_jsonl(model_dir / f"predictions_{version}.jsonl", rows)
        predictions[version] = rows
        cohorts = split_cohorts(rows) if configured_cohort == "full" else {"manual_45": rows}
        version_metrics = {
            "version": version,
            "cohorts": {
                name: cohort_metrics(cohort, version)
                for name, cohort in cohorts.items()
            },
        }
        atomic_json(model_dir / f"metrics_{version}.json", version_metrics)
        metrics[version] = version_metrics
        failures.extend(
            row for row in rows
            if row.get("inference_error") is not None or row.get("format_valid") is not True
        )
    atomic_jsonl(model_dir / "failures.jsonl", failures)

    differences: dict[str, Any] = {}
    for version in (item for item in ("positive",) if item in metrics):
        cohorts = metrics[version]["cohorts"]
        if {"full", "manual_45", "remaining_280"}.issubset(cohorts):
            for comparison, right in (("manual_vs_full", "full"), ("manual_vs_remaining", "remaining_280")):
                differences[f"{version}_{comparison}"] = {
                    key: cohorts["manual_45"][f"mean_{key}"] - cohorts[right][f"mean_{key}"]
                    for key in ("tg_iou", "sg_iou", "vref_score")
                }
    if "negative" in metrics and {"manual_45", "remaining_280"}.issubset(metrics["negative"]["cohorts"]):
        differences["negative_manual_minus_remaining_negative_accuracy"] = (
            metrics["negative"]["cohorts"]["manual_45"]["negative_accuracy"]
            - metrics["negative"]["cohorts"]["remaining_280"]["negative_accuracy"]
        )
    summary = {
        "model_slug": args.model_slug,
        "model_path": config["model_path"],
        "config_hash": expected_hash,
        "benchmark_sha256": manifest["output_sha256"],
        "evaluation_cohort": configured_cohort,
        "metrics": metrics,
        "differences": differences,
        "failure_count": len(failures),
        "failure_types": dict(Counter(
            "inference_error" if row.get("inference_error") else str(row.get("parse_error"))
            for row in failures
        )),
    }
    atomic_json(model_dir / "summary.json", summary)
    (model_dir / "REPORT.md").write_text(render_report(summary), encoding="utf-8")
    print(f"finalized {args.model_slug}: {len(failures)} failures", flush=True)


def render_report(summary: dict[str, Any]) -> str:
    lines = [f"# VRef Bench: {summary['model_slug']}", "", f"Model: `{summary['model_path']}`", ""]
    labels = {"full": "Full", "manual_45": "Manual-45", "remaining_280": "Remaining-280"}
    endpoint_versions = [item for item in ("positive",) if item in summary["metrics"]]
    if endpoint_versions:
        lines += [
            "## Endpoint Positive Results",
            "",
            "| Split | Cohort | N | Contract-valid % | Temporal IoU | Spatial Start | Spatial End | Spatial Avg | JGS (T-w bbox) | VRef Score |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for version in endpoint_versions:
            for cohort, value in summary["metrics"][version]["cohorts"].items():
                label = labels.get(cohort, cohort)
                lines.append(
                    f"| Positive | {label} | {value['n']} | {100 * value['contract_valid_rate']:.2f} | "
                    f"{value['mean_tg_iou']:.4f} | {value['mean_sg_iou_start']:.4f} | "
                    f"{value['mean_sg_iou_end']:.4f} | {value['mean_sg_iou']:.4f} | "
                    f"{value['mean_tg_weighted_sg']:.4f} | {value['mean_vref_score']:.4f} |"
                )
        lines += [
            "",
            "## Contract-valid Positive Denominator",
            "",
            "Strict STG JSON and the canonical no-match sentence are contract-valid. "
            "API errors and invalid or incomplete outputs are excluded from the conditional view; "
            "a positive no-match remains a zero-scoring answer.",
            "",
            "| Split | Cohort | Contract-valid | Excluded invalid / API | JSON | No-match | Temporal IoU | Spatial Avg | JGS (T-w bbox) | VRef Score |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for version in endpoint_versions:
            for cohort, value in summary["metrics"][version]["cohorts"].items():
                label = labels.get(cohort, cohort)
                conditional = value["format_valid_only"]
                excluded = value["n"] - value["contract_valid"]
                lines.append(
                    f"| Positive | {label} | {value['contract_valid']} / {value['n']} | "
                    f"{excluded} | {value['json_count']} | {value['no_match_count']} | "
                    f"{conditional['mean_tg_iou']:.4f} | {conditional['mean_sg_iou']:.4f} | "
                    f"{conditional['mean_tg_weighted_sg']:.4f} | {conditional['mean_vref_score']:.4f} |"
                )
    if "negative" in summary["metrics"]:
        lines += [
        "", "## Negative Results", "",
        "| Split | Cohort | Contract-valid / N | Correct | Negative Accuracy | JSON false positives | Invalid output | API errors |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for cohort, value in summary["metrics"]["negative"]["cohorts"].items():
            label = labels.get(cohort, cohort)
            lines.append(
                f"| Negative | {label} | {value['contract_valid']} / {value['n']} | "
                f"{value['negative_correct']} | {value['negative_accuracy']:.4f} | "
                f"{value['false_positive_count']} | {value['invalid_output_count']} | "
                f"{value['inference_error_count']} |"
            )
    lines += ["", "## Consistency", "", "```json", json.dumps(summary["differences"], indent=2), "```", ""]
    lines += ["## Integrity", "", f"- Failures: {summary['failure_count']}", f"- Config hash: `{summary['config_hash']}`", ""]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight_parser = subparsers.add_parser("preflight")
    preflight_parser.add_argument("--write-report", action="store_true")
    preflight_parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(VERSIONS))

    prepare_parser = subparsers.add_parser("prepare-model")
    prepare_parser.add_argument("--model-path", required=True)
    prepare_parser.add_argument("--model-slug", required=True)

    infer_parser = subparsers.add_parser("infer")
    infer_parser.add_argument("--model-path", required=True)
    infer_parser.add_argument("--processor-path")
    infer_parser.add_argument("--model-slug", required=True)
    infer_parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(DEFAULT_VERSIONS))
    infer_parser.add_argument("--num-shards", type=int, default=1)
    infer_parser.add_argument("--shard-index", type=int, default=0)
    infer_parser.add_argument("--max-samples", type=int)
    infer_parser.add_argument("--resume", action="store_true")
    infer_parser.add_argument("--continue-on-error", action="store_true")
    infer_parser.add_argument("--fps", type=float, default=2.0)
    infer_parser.add_argument("--min-frames", type=int, default=4)
    infer_parser.add_argument("--max-frames", type=int, default=448)
    infer_parser.add_argument("--video-min-pixels", type=int, default=65536)
    infer_parser.add_argument("--video-max-pixels", type=int, default=14680064)
    infer_parser.add_argument("--video-total-tokens", type=int)
    infer_parser.add_argument("--image-min-pixels", type=int, default=12544)
    infer_parser.add_argument("--image-max-pixels", type=int, default=451584)
    infer_parser.add_argument("--max-new-tokens", type=int, default=128)
    infer_parser.add_argument("--max-input-tokens", type=int, default=65_536)
    infer_parser.add_argument("--attn-implementation", default="eager")
    infer_parser.add_argument("--system-prompt", default="You are a helpful assistant.")
    infer_parser.add_argument("--query-format-mode", choices=QUERY_FORMAT_MODES, default="original")
    infer_parser.add_argument("--output-constraint", choices=OUTPUT_CONSTRAINTS, default="none")
    infer_parser.add_argument("--cohort", choices=EVALUATION_COHORTS, default="full")
    infer_parser.add_argument("--thinking-mode", choices=THINKING_MODES, default="default")
    infer_parser.add_argument(
        "--position-encoding-mode",
        choices=POSITION_ENCODING_MODES,
        default="native_mrope",
    )
    infer_parser.add_argument("--temporal-encoding-config")
    infer_parser.add_argument("--interleaved-video-backend", choices=("decord", "torchcodec"))
    infer_parser.add_argument("--match-training-preprocessing", action="store_true")
    infer_parser.add_argument("--device-map", choices=("auto", "balanced", "balanced_low_0"), default="auto")
    infer_parser.add_argument("--max-memory-per-gpu-gib", type=int)
    infer_parser.add_argument("--require-multi-gpu-map", action="store_true")
    infer_parser.add_argument("--selection-mode", choices=SELECTION_MODES, default="standard")
    infer_parser.add_argument("--model-modality", choices=MODEL_MODALITIES, default="multimodal")
    infer_parser.add_argument(
        "--video-sampling-profile",
        choices=VIDEO_SAMPLING_PROFILES,
        default="standard",
    )
    infer_parser.add_argument("--gemma4-num-frames", type=int, default=GEMMA4_NUM_FRAMES)

    finalize_parser = subparsers.add_parser("finalize")
    finalize_parser.add_argument("--model-slug", required=True)
    finalize_parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(DEFAULT_VERSIONS))
    finalize_parser.add_argument("--cohort", choices=EVALUATION_COHORTS, default="full")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.command == "preflight":
        manifest, benchmark = load_benchmark(args.versions)
        durations = duration_index(benchmark)
        report = {
            "status": "passed",
            "manifest_complete": manifest["complete"],
            "manifest_validated": manifest["validated"],
            "counts": {version: len(rows) for version, rows in benchmark.items()},
            "manual_counts": {
                version: sum(bool(MANUAL_RE.fullmatch(str(row["source_sample_id"]))) for row in rows)
                for version, rows in benchmark.items()
            },
            "sha256": manifest["output_sha256"],
            "video_durations": len(durations),
        }
        if args.write_report:
            atomic_json(EVALUATIONS / "preflight.json", report)
        print(json.dumps(report, indent=2))
    elif args.command == "prepare-model":
        model_dir = EVALUATIONS / args.model_slug
        model_hash, files = cached_checkpoint_hash(Path(args.model_path), model_dir)
        print(json.dumps({"model_slug": args.model_slug, "checkpoint_sha256": model_hash, "files": files}, indent=2))
    elif args.command == "infer":
        if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
            raise SystemExit("invalid shard selection")
        if args.video_sampling_profile == "gemma4" and not 1 <= args.gemma4_num_frames <= args.max_frames:
            raise SystemExit("Gemma4 frame count must be between 1 and --max-frames")
        run_inference(args)
    else:
        finalize(args)


if __name__ == "__main__":
    main()
