"""Shared TimeLens-style interleaved timestamp preprocessing.

The Qwen3.5 native video processor temporally patches pairs of frames and
assigns video M-RoPE coordinates.  This ablation instead turns every sampled
source frame into an independent image block and prefixes that block with a
raw textual timestamp.  Training and evaluation import this module directly,
which prevents the two paths from drifting.
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image


TIMELENS_TEMPLATE = "qwen3_5_timelens_interleaved"
TIMESTAMP_PATTERN = "{seconds:.1f} seconds"
_MEDIA_TAG = re.compile(r"(<video>|<image>)")


def format_timestamp(seconds: float) -> str:
    """Format a raw sampling time exactly as used in both train and eval."""
    return f"{float(seconds):.1f} seconds"


def _metadata_get(metadata: Any, key: str) -> Any:
    if isinstance(metadata, dict):
        return metadata[key]
    return getattr(metadata, key)


def timestamps_from_metadata(metadata: Any) -> list[float]:
    """Return absolute per-frame seconds from qwen-vl-utils metadata."""
    fps = float(_metadata_get(metadata, "fps"))
    if fps <= 0:
        raise ValueError(f"video metadata fps must be positive, found {fps}")
    indices = _metadata_get(metadata, "frames_indices")
    if isinstance(indices, torch.Tensor):
        indices = indices.tolist()
    return [float(index) / fps for index in indices]


def _frame_to_pil(frame: torch.Tensor) -> Image.Image:
    frame = frame.detach().cpu()
    if frame.dtype.is_floating_point:
        frame = frame.round()
    array = frame.clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    return Image.fromarray(np.ascontiguousarray(array))


def _resize_for_independent_budget(
    image: Image.Image,
    *,
    frame_count: int,
    total_tokens: int,
    image_patch_size: int,
) -> Image.Image:
    """Share the video token budget across independent image frame blocks.

    Native Qwen video patching merges two source frames.  Independent image
    blocks do not, so retaining the video-resized spatial area would roughly
    double the visual sequence.  Reallocating ``total_tokens / frame_count``
    spatial tokens per image keeps the configured experiment budget intact.
    """
    from qwen_vl_utils.vision_process import IMAGE_MAX_TOKEN_NUM, IMAGE_MIN_TOKEN_NUM, smart_resize

    factor = image_patch_size * 2  # Qwen spatial_merge_size is 2.
    target_tokens = max(1.0, float(total_tokens) / max(frame_count, 1))
    min_tokens = min(float(IMAGE_MIN_TOKEN_NUM), target_tokens)
    max_tokens = min(float(IMAGE_MAX_TOKEN_NUM), max(target_tokens, min_tokens * 1.05))
    resized_height, resized_width = smart_resize(
        image.height,
        image.width,
        factor=factor,
        min_pixels=int(min_tokens * factor * factor),
        max_pixels=int(max_tokens * factor * factor),
    )
    if (image.height, image.width) != (resized_height, resized_width):
        image = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    return image


@dataclass(frozen=True)
class InterleavedVideo:
    images: list[Image.Image]
    timestamps: list[float]
    frame_indices: list[int]
    source_fps: float
    backend: str
    estimated_visual_tokens: int

    @property
    def prompt_fragment(self) -> str:
        return "".join(f"{format_timestamp(value)}\n<image>\n" for value in self.timestamps)


def decode_interleaved_video(
    video: str | dict[str, Any],
    *,
    chat_template_kwargs: dict[str, Any] | None = None,
    image_patch_size: int = 16,
    total_tokens: int | None = None,
) -> InterleavedVideo:
    """Sample one video once, then expose every sampled frame as an image."""
    from qwen_vl_utils import fetch_video

    if isinstance(video, dict):
        video_inputs = copy.deepcopy(video)
    else:
        video_inputs = {"video": video}
    for key, value in (chat_template_kwargs or {}).items():
        video_inputs.setdefault(key, value)

    decoded, _sample_fps = fetch_video(
        video_inputs,
        image_patch_size=image_patch_size,
        return_video_sample_fps=True,
        return_video_metadata=True,
    )
    frames, metadata = decoded
    if not isinstance(frames, torch.Tensor) or frames.ndim != 4:
        raise TypeError(f"expected decoded video tensor [T,C,H,W], found {type(frames)!r}")

    timestamps = timestamps_from_metadata(metadata)
    if len(timestamps) != int(frames.shape[0]):
        raise ValueError(
            f"frame/metadata length mismatch: {frames.shape[0]} frames and {len(timestamps)} timestamps"
        )
    if total_tokens is None:
        factor = image_patch_size * 2
        if "total_pixels" in video_inputs:
            total_tokens = round(float(video_inputs["total_pixels"]) / (factor * factor))
        else:
            total_tokens = int(os.environ.get("VIDEO_TOTAL_TOKEN_NUM", "10240"))
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be positive, found {total_tokens}")

    images = [
        _resize_for_independent_budget(
            _frame_to_pil(frame),
            frame_count=int(frames.shape[0]),
            total_tokens=total_tokens,
            image_patch_size=image_patch_size,
        )
        for frame in frames
    ]
    factor = image_patch_size * 2
    estimated_tokens = sum((image.height * image.width) // (factor * factor) for image in images)
    raw_indices = _metadata_get(metadata, "frames_indices")
    if isinstance(raw_indices, torch.Tensor):
        raw_indices = raw_indices.tolist()
    return InterleavedVideo(
        images=images,
        timestamps=timestamps,
        frame_indices=[int(value) for value in raw_indices],
        source_fps=float(_metadata_get(metadata, "fps")),
        backend=str(_metadata_get(metadata, "video_backend")) if (
            isinstance(metadata, dict) and "video_backend" in metadata
        ) or hasattr(metadata, "video_backend") else "unknown",
        estimated_visual_tokens=estimated_tokens,
    )


def _assert_fully_consumed(name: str, iterator: Iterable[Any]) -> None:
    try:
        next(iterator)
    except StopIteration:
        return
    raise ValueError(f"unreferenced {name} media remain after message expansion")


def expand_swift_template_inputs(inputs: Any, *, image_patch_size: int = 16) -> list[dict[str, Any]]:
    """Mutate ms-swift ``StdTemplateInputs`` into interleaved image inputs."""
    original_images = iter(list(inputs.images))
    original_videos = iter(list(inputs.videos))
    reordered_images: list[Any] = []
    audits: list[dict[str, Any]] = []

    for message in inputs.messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        pieces = _MEDIA_TAG.split(content)
        rewritten: list[str] = []
        for piece in pieces:
            if piece == "<image>":
                try:
                    reordered_images.append(next(original_images))
                except StopIteration as exc:
                    raise ValueError("message contains more <image> tags than image inputs") from exc
                rewritten.append(piece)
            elif piece == "<video>":
                try:
                    video = next(original_videos)
                except StopIteration as exc:
                    raise ValueError("message contains more <video> tags than video inputs") from exc
                decoded = decode_interleaved_video(
                    video,
                    chat_template_kwargs=inputs.chat_template_kwargs,
                    image_patch_size=image_patch_size,
                )
                reordered_images.extend(decoded.images)
                rewritten.append(decoded.prompt_fragment)
                audits.append({
                    "frame_count": len(decoded.images),
                    "frame_indices": decoded.frame_indices,
                    "timestamps": decoded.timestamps,
                    "source_fps": decoded.source_fps,
                    "video_backend": decoded.backend,
                    "estimated_visual_tokens": decoded.estimated_visual_tokens,
                })
            else:
                rewritten.append(piece)
        message["content"] = "".join(rewritten)

    _assert_fully_consumed("image", original_images)
    _assert_fully_consumed("video", original_videos)
    inputs.images = reordered_images
    inputs.videos = []
    inputs.extra_kwargs["temporal_encoding_audit"] = audits
    return audits


def expand_openai_messages(
    messages: list[dict[str, Any]],
    *,
    image_patch_size: int = 16,
    total_tokens: int = 10240,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand OpenAI-style multimodal messages for Transformers inference."""
    expanded = copy.deepcopy(messages)
    audits: list[dict[str, Any]] = []
    for message in expanded:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        new_content: list[dict[str, Any]] = []
        for item in content:
            if item.get("type") != "video":
                new_content.append(item)
                continue
            decoded = decode_interleaved_video(
                item,
                image_patch_size=image_patch_size,
                total_tokens=total_tokens,
            )
            for timestamp, image in zip(decoded.timestamps, decoded.images):
                new_content.append({"type": "text", "text": f"{format_timestamp(timestamp)}\n"})
                new_content.append({"type": "image", "image": image})
            audits.append({
                "frame_count": len(decoded.images),
                "frame_indices": decoded.frame_indices,
                "timestamps": decoded.timestamps,
                "source_fps": decoded.source_fps,
                "video_backend": decoded.backend,
                "estimated_visual_tokens": decoded.estimated_visual_tokens,
            })
        message["content"] = new_content
    return expanded, audits
