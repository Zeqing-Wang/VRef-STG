import json
import os
import random
import logging
import re
import time
import itertools
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List, Tuple, Any
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

import transformers

from . import data_list
from .rope2d import get_rope_index_25, get_rope_index_2, get_rope_index_3

# Patch video decoding to use decord instead of torchvision/pyav.
# TimeLens videos fail with torchvision's PyAV swscaler due to color-space
# conversion issues; decord handles them correctly.
try:
    import decord  # noqa: F401
    from transformers.video_processing_utils import BaseVideoProcessor
    import transformers.video_utils as _video_utils

    def _fetch_videos_decord(self, video_url_or_urls, sample_indices_fn=None):
        backend = "decord"
        if isinstance(video_url_or_urls, list):
            return list(
                zip(*[self.fetch_videos(x, sample_indices_fn=sample_indices_fn) for x in video_url_or_urls])
            )
        return _video_utils.load_video(
            video_url_or_urls, backend=backend, sample_indices_fn=sample_indices_fn
        )

    BaseVideoProcessor.fetch_videos = _fetch_videos_decord
except Exception as _e:
    print(f"[data_processor] Could not patch decord video backend: {_e}")

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 151655
VIDEO_TOKEN_INDEX = 151656
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def _get_rank_for_log() -> str:
    rank = os.environ.get("LOCAL_RANK")
    if rank is not None:
        return rank
    if local_rank is not None:
        return str(local_rank)
    return "-1"


def _get_debug_threshold(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _normalize_media_list(media):
    if media is None:
        return []
    if isinstance(media, str):
        return [media]
    return list(media)


def _summarize_media(items, max_items: int = 2) -> str:
    if not items:
        return "[]"
    shown = [str(item) for item in items[:max_items]]
    if len(items) > max_items:
        shown.append(f"...(+{len(items) - max_items} more)")
    return "[" + ", ".join(shown) + "]"


def _sample_summary(source: Dict[str, Any]) -> str:
    images = _normalize_media_list(source.get("image"))
    videos = _normalize_media_list(source.get("video"))
    return (
        f"data_path={source.get('data_path', '')}, "
        f"images={len(images)} {_summarize_media(images)}, "
        f"videos={len(videos)} {_summarize_media(videos)}, "
        f"turns={len(source.get('conversations', []))}"
    )


def _format_grid_for_log(grid_value: Any) -> str:
    if grid_value is None:
        return "None"
    if torch.is_tensor(grid_value):
        return str(grid_value.tolist())
    if isinstance(grid_value, Sequence) and not isinstance(grid_value, (str, bytes)):
        formatted = []
        for item in grid_value:
            if torch.is_tensor(item):
                formatted.append(item.tolist())
            else:
                formatted.append(item)
        return str(formatted)
    return str(grid_value)


def read_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]


def _make_abs_paths(base: Path, files: str) -> str:
    return f"{(base / files).resolve()}"


def _validate_native_media_path(value: Any, field_name: str, data_path: Optional[str]) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Native VREF {field_name} path must be a non-empty string")

    relative_path = Path(value)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Native VREF {field_name} path must stay relative: {value!r}")

    normalized = relative_path.as_posix()
    if data_path:
        root = Path(data_path).resolve()
        resolved = (root / relative_path).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Native VREF {field_name} path escapes data root: {value!r}"
            ) from exc
    return normalized


def normalize_annotation_format(
    annotation: Dict[str, Any], data_path: Optional[str] = None
) -> Dict[str, Any]:
    """Convert dataset records to the trainer's conversation schema."""
    if not isinstance(annotation, dict):
        raise ValueError("Annotation must be a JSON object")
    if "messages" not in annotation:
        return dict(annotation)
    if "conversations" in annotation:
        raise ValueError("Annotation cannot contain both messages and conversations")

    sample_id = annotation.get("id", "<missing-id>")
    messages = annotation["messages"]
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("Native VREF annotation id must be a non-empty string")
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError(f"{sample_id}: expected exactly two messages")
    if [message.get("role") for message in messages if isinstance(message, dict)] != [
        "user",
        "assistant",
    ]:
        raise ValueError(f"{sample_id}: roles must be user then assistant")

    user_content = messages[0].get("content")
    assistant_content = messages[1].get("content")
    if not isinstance(user_content, list) or not isinstance(assistant_content, list):
        raise ValueError(f"{sample_id}: message content must be a list")
    content_types = [
        part.get("type") if isinstance(part, dict) else None for part in user_content
    ]
    if content_types not in (["video", "text"], ["video", "image", "text"]):
        raise ValueError(
            f"{sample_id}: user content must be video then text, or video, image, then text"
        )
    if len(assistant_content) != 1 or not isinstance(assistant_content[0], dict):
        raise ValueError(f"{sample_id}: assistant content must contain one text item")
    if assistant_content[0].get("type") != "text":
        raise ValueError(f"{sample_id}: assistant content must be text")

    video_path = _validate_native_media_path(
        user_content[0].get("video"), "video", data_path
    )
    has_image = content_types == ["video", "image", "text"]
    image_path = None
    text_part = user_content[2] if has_image else user_content[1]
    if has_image:
        image_path = _validate_native_media_path(
            user_content[1].get("image"), "image", data_path
        )
    user_text = text_part.get("text")
    assistant_text = assistant_content[0].get("text")
    if not isinstance(user_text, str) or not user_text.strip():
        raise ValueError(f"{sample_id}: user text must be non-empty")
    if not isinstance(assistant_text, str) or not assistant_text.strip():
        raise ValueError(f"{sample_id}: assistant text must be non-empty")
    placeholders = re.findall(r"<(?:video|image)>", user_text)
    expected_placeholders = [DEFAULT_VIDEO_TOKEN]
    if has_image:
        expected_placeholders.append(DEFAULT_IMAGE_TOKEN)
    if placeholders != expected_placeholders:
        raise ValueError(
            f"{sample_id}: placeholders must occur exactly once in the provided media order"
        )

    normalized = dict(annotation)
    normalized["video"] = video_path
    if has_image:
        normalized["image"] = image_path
    else:
        normalized.pop("image", None)
    normalized["conversations"] = [
        {"from": "human", "value": user_text},
        {"from": "gpt", "value": assistant_text},
    ]
    return normalized


def _size_value(size: Any, key: str) -> Any:
    if isinstance(size, dict):
        return size.get(key)
    return getattr(size, key, None)


def _set_and_verify_pixel_budget(
    component: Any, min_pixels: int, max_pixels: int, label: str
) -> None:
    size = getattr(component, "size", None)
    if isinstance(size, dict):
        size["shortest_edge"] = min_pixels
        size["longest_edge"] = max_pixels
    elif size is not None and hasattr(size, "shortest_edge") and hasattr(
        size, "longest_edge"
    ):
        size.shortest_edge = min_pixels
        size.longest_edge = max_pixels
    else:
        raise RuntimeError(f"{label} processor has no writable pixel SizeDict")

    if hasattr(component, "min_pixels"):
        component.min_pixels = min_pixels
    if hasattr(component, "max_pixels"):
        component.max_pixels = max_pixels

    observed_min = _size_value(component.size, "shortest_edge")
    observed_max = _size_value(component.size, "longest_edge")
    if observed_min != min_pixels or observed_max != max_pixels:
        raise RuntimeError(
            f"{label} pixel budget mismatch: expected {min_pixels}-{max_pixels}, "
            f"observed {observed_min}-{observed_max}"
        )
    if hasattr(component, "min_pixels") and component.min_pixels != min_pixels:
        raise RuntimeError(f"{label} min_pixels did not update")
    if hasattr(component, "max_pixels") and component.max_pixels != max_pixels:
        raise RuntimeError(f"{label} max_pixels did not update")


def update_processor_pixels(processor, data_args):
    logger = logging.getLogger(__name__)

    # --- Image Processor ---
    ip = processor.image_processor
    rank0_print("=== BEFORE IMAGE PROCESSOR PARAMETERS ===")
    rank0_print(f"Image min_pixels: {getattr(ip, 'min_pixels', 'N/A')}")
    rank0_print(f"Image max_pixels: {getattr(ip, 'max_pixels', 'N/A')}")
    rank0_print(f"ip.size: {ip.size}")
    rank0_print(f"Image size (shortest_edge): {ip.size.get('shortest_edge', 'N/A')}")
    rank0_print(f"Image size (longest_edge):  {ip.size.get('longest_edge', 'N/A')}")

    _set_and_verify_pixel_budget(ip, data_args.min_pixels, data_args.max_pixels, "image")

    rank0_print("=== AFTER IMAGE PROCESSOR PARAMETERS ===")
    rank0_print(f"Image min_pixels: {getattr(ip, 'min_pixels', 'N/A')}")
    rank0_print(f"Image max_pixels: {getattr(ip, 'max_pixels', 'N/A')}")
    rank0_print(f"Image size (shortest_edge): {ip.size.get('shortest_edge', 'N/A')}")
    rank0_print(f"Image size (longest_edge):  {ip.size.get('longest_edge', 'N/A')}")

    # --- Video Processor ---
    if hasattr(processor, "video_processor") and processor.video_processor is not None:
        vp = processor.video_processor
        rank0_print("\n=== BEFORE VIDEO PROCESSOR PARAMETERS ===")
        rank0_print(f"Video min_pixels: {getattr(vp, 'min_pixels', 'N/A')}")
        rank0_print(f"Video max_pixels: {getattr(vp, 'max_pixels', 'N/A')}")
        rank0_print(f"Video min_frames: {getattr(vp, 'min_frames', 'N/A')}")
        rank0_print(f"Video max_frames: {getattr(vp, 'max_frames', 'N/A')}")
        rank0_print(f"Video fps: {getattr(vp, 'fps', 'N/A')}")
        rank0_print(
            f"Video size (shortest_edge): {vp.size.get('shortest_edge', 'N/A')}"
        )
        rank0_print(f"Video size (longest_edge):  {vp.size.get('longest_edge', 'N/A')}")

        _set_and_verify_pixel_budget(
            vp, data_args.video_min_pixels, data_args.video_max_pixels, "video"
        )

        if hasattr(vp, "min_frames") and hasattr(vp, "max_frames"):
            vp.min_frames = data_args.video_min_frames
            vp.max_frames = data_args.video_max_frames
            rank0_print(
                f"✅ Updated video_processor min_frames to {data_args.video_min_frames}"
            )
            rank0_print(
                f"✅ Updated video_processor max_frames to {data_args.video_max_frames}"
            )

        if hasattr(vp, "fps"):
            vp.fps = data_args.video_fps
            rank0_print(f"✅ Updated video_processor fps to {data_args.video_fps}")

        expected_runtime = {
            "min_frames": data_args.video_min_frames,
            "max_frames": data_args.video_max_frames,
            "fps": data_args.video_fps,
        }
        for name, expected in expected_runtime.items():
            if not hasattr(vp, name) or getattr(vp, name) != expected:
                raise RuntimeError(
                    f"video processor {name} mismatch: expected {expected}, "
                    f"observed {getattr(vp, name, None)}"
                )

        rank0_print("=== AFTER VIDEO PROCESSOR PARAMETERS ===")
        rank0_print(f"Video min_pixels: {getattr(vp, 'min_pixels', 'N/A')}")
        rank0_print(f"Video max_pixels: {getattr(vp, 'max_pixels', 'N/A')}")
        rank0_print(f"Video min_frames: {getattr(vp, 'min_frames', 'N/A')}")
        rank0_print(f"Video max_frames: {getattr(vp, 'max_frames', 'N/A')}")
        rank0_print(f"Video fps: {getattr(vp, 'fps', 'N/A')}")
        rank0_print(
            f"Video size (shortest_edge): {vp.size.get('shortest_edge', 'N/A')}"
        )
        rank0_print(f"Video size (longest_edge):  {vp.size.get('longest_edge', 'N/A')}")

    return processor


def _build_messages(item: Dict[str, Any], base_path: Path) -> List[Dict[str, Any]]:
    # Extract and normalize images and videos
    images = item.get("image") or []
    if isinstance(images, str):
        images = [images]

    videos = item.get("video") or []
    if isinstance(videos, str):
        videos = [videos]

    # Build media pools with absolute paths
    image_pool = [
        {"type": "image", "image": _make_abs_paths(base_path, img)} for img in images
    ]
    video_pool = [
        {"type": "video", "video": _make_abs_paths(base_path, vid)} for vid in videos
    ]

    messages = []
    for turn in item["conversations"]:
        role = "user" if turn["from"] == "human" else "assistant"
        text: str = turn["value"]

        if role == "user":
            content = []
            # Split text by <image> or <video> placeholders while keeping delimiters
            text_parts = re.split(r"(<image>|<video>)", text)

            for seg in text_parts:
                if seg == "<image>":
                    if not image_pool:
                        raise ValueError(
                            "Number of <image> placeholders exceeds the number of provided images"
                        )
                    content.append(image_pool.pop(0))
                elif seg == "<video>":
                    if not video_pool:
                        raise ValueError(
                            "Number of <video> placeholders exceeds the number of provided videos"
                        )
                    content.append(video_pool.pop(0))
                elif seg.strip():
                    content.append({"type": "text", "text": seg.strip()})

            messages.append({"role": role, "content": content})
        else:
            # Assistant messages contain only text
            messages.append({"role": role, "content": [{"type": "text", "text": text}]})

    # Check for unused media files
    if image_pool:
        raise ValueError(
            f"{len(image_pool)} image(s) remain unused (not consumed by placeholders)"
        )
    if video_pool:
        raise ValueError(
            f"{len(video_pool)} video(s) remain unused (not consumed by placeholders)"
        )

    return messages


def preprocess_qwen_visual(
    sources,
    processor,
) -> Dict:
    if len(sources) != 1:
        raise ValueError(f"Expected 1 source, got {len(sources)}")

    source = sources[0]
    base_path = Path(source.get("data_path", ""))
    build_start = time.perf_counter()
    messages = _build_messages(source, base_path)
    build_elapsed = time.perf_counter() - build_start

    apply_start = time.perf_counter()
    full_result = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt"
    )
    apply_elapsed = time.perf_counter() - apply_start

    input_ids = full_result["input_ids"]
    if isinstance(input_ids, list):
        input_ids = torch.tensor(input_ids).unsqueeze(0)

    labels = torch.full_like(input_ids, IGNORE_INDEX)

    input_ids_flat = input_ids[0].tolist()
    L = len(input_ids_flat)
    pos = 0
    while pos < L:
        if input_ids_flat[pos] == 77091:
            ans_start = pos + 2
            ans_end = ans_start
            while ans_end < L and input_ids_flat[ans_end] != 151645:
                ans_end += 1
            if ans_end < L:
                labels[0, ans_start : ans_end + 2] = input_ids[
                    0, ans_start : ans_end + 2
                ]
                pos = ans_end
        pos += 1

    full_result["labels"] = labels
    full_result["input_ids"] = input_ids
    preprocess_elapsed = build_elapsed + apply_elapsed
    preprocess_threshold = _get_debug_threshold("QWEN_SLOW_PREPROCESS_SEC", 3.0)
    if preprocess_elapsed >= preprocess_threshold:
        print(
            "[slow-preprocess] "
            f"rank={_get_rank_for_log()} took={preprocess_elapsed:.2f}s "
            f"build_messages={build_elapsed:.2f}s apply_chat_template={apply_elapsed:.2f}s "
            f"seq_len={input_ids.shape[-1]} "
            f"image_grid={_format_grid_for_log(full_result.get('image_grid_thw'))} "
            f"video_grid={_format_grid_for_log(full_result.get('video_grid_thw'))} "
            f"{_sample_summary(source)}"
        )
    return full_result


class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, processor, data_args):
        super(LazySupervisedDataset, self).__init__()

        dataset = data_args.dataset_use.split(",")
        dataset_list = data_list(dataset)
        rank0_print(f"Loading datasets: {dataset_list}")
        self.video_max_total_pixels = getattr(
            data_args, "video_max_total_pixels", 1664 * 28 * 28
        )
        self.video_min_total_pixels = getattr(
            data_args, "video_min_total_pixels", 256 * 28 * 28
        )
        self.model_type = data_args.model_type
        if data_args.model_type == "qwen3vl":
            self.get_rope_index = get_rope_index_3
        elif data_args.model_type == "qwen2.5vl":
            self.get_rope_index = get_rope_index_25
        elif data_args.model_type == "qwen2vl":
            self.get_rope_index = get_rope_index_2
        else:
            raise ValueError(f"model_type: {data_args.model_type} not supported")

        list_data_dict = []

        for data in dataset_list:
            file_format = data["annotation_path"].split(".")[-1]
            if file_format == "jsonl":
                annotations = read_jsonl(data["annotation_path"])
            else:
                annotations = json.load(open(data["annotation_path"], "r"))
            sampling_rate = data.get("sampling_rate", 1.0)
            if sampling_rate < 1.0:
                annotations = random.sample(
                    annotations, int(len(annotations) * sampling_rate)
                )
                rank0_print(f"sampling {len(annotations)} examples from dataset {data}")
            else:
                rank0_print(f"dataset name: {data}")
            normalized_annotations = []
            for ann in annotations:
                if isinstance(ann, list):
                    normalized_group = []
                    for sub_ann in ann:
                        normalized = normalize_annotation_format(
                            sub_ann, data["data_path"]
                        )
                        normalized["data_path"] = data["data_path"]
                        normalized_group.append(normalized)
                    normalized_annotations.append(normalized_group)
                else:
                    normalized = normalize_annotation_format(ann, data["data_path"])
                    normalized["data_path"] = data["data_path"]
                    normalized_annotations.append(normalized)
            list_data_dict += normalized_annotations

        rank0_print(f"Total training samples: {len(list_data_dict)}")


        rank0_print("Formatting inputs...Skip in lazy mode")
        processor = update_processor_pixels(processor, data_args)
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.data_args = data_args
        self.merge_size = getattr(processor.image_processor, "merge_size", 2)
        self.list_data_dict = list_data_dict

        if data_args.data_packing:
            self.item_fn = self._get_packed_item
        else:
            self.item_fn = self._get_item

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            length_list.append(
                sum(len(conv["value"].split()) for conv in sample["conversations"])
                + img_tokens
            )
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(
                len(conv["value"].split()) for conv in sample["conversations"]
            )
            cur_len = (
                cur_len if ("image" in sample) or ("video" in sample) else -cur_len
            )
            length_list.append(cur_len)
        return length_list

    @property
    def pre_calculated_length(self):
        if "num_tokens" in self.list_data_dict[0]:
            length_list = [sample["num_tokens"] for sample in self.list_data_dict]
            return np.array(length_list)
        else:
            print("No pre-calculated length available.")
            return np.array([1] * len(self.list_data_dict))

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        num_base_retries = 3
        num_final_retries = 30

        # try the current sample first
        for attempt_idx in range(num_base_retries):
            attempt_start = time.perf_counter()
            try:
                sources = self.list_data_dict[i]
                if isinstance(sources, dict):
                    sources = [sources]
                sample = self.item_fn(sources)
                attempt_elapsed = time.perf_counter() - attempt_start
                slow_sample_threshold = _get_debug_threshold(
                    "QWEN_SLOW_SAMPLE_SEC", 5.0
                )
                if attempt_elapsed >= slow_sample_threshold:
                    print(
                        "[slow-sample] "
                        f"rank={_get_rank_for_log()} idx={i} attempt={attempt_idx} "
                        f"took={attempt_elapsed:.2f}s "
                        f"seq_len={sample['input_ids'][0].size(0)} "
                        f"image_grid={_format_grid_for_log(sample.get('image_grid_thw'))} "
                        f"video_grid={_format_grid_for_log(sample.get('video_grid_thw'))} "
                        f"{_sample_summary(sources[0])}"
                    )
                return sample
            except Exception as e:
                # sleep 1s in case it is a cloud disk issue
                attempt_elapsed = time.perf_counter() - attempt_start
                print(
                    f"[retry-current] rank={_get_rank_for_log()} idx={i} "
                    f"attempt={attempt_idx} took={attempt_elapsed:.2f}s "
                    f"exception={repr(e)}"
                )
                time.sleep(1)

        # Fallback for file corruption.  When the mixed-modality ZeRO-3 sampler
        # is active, falling back to a sample of a different modality breaks the
        # per-micro-batch homogeneity guarantee and causes all-gather deadlock.
        # In that mode, search forward for a sample with the same has_image flag.
        if os.environ.get("QWEN_MODALITY_HOMOGENEOUS_BATCHES") == "1":
            requested_has_image = bool(self.list_data_dict[i].get("image"))
            last_exception = None
            max_scan = min(1000, len(self.list_data_dict) - i - 1)
            for offset in range(1, max_scan + 1):
                fallback_idx = i + offset
                if bool(self.list_data_dict[fallback_idx].get("image")) != requested_has_image:
                    continue
                try:
                    sources = self.list_data_dict[fallback_idx]
                    if isinstance(sources, dict):
                        sources = [sources]
                    sample = self.item_fn(sources)
                    print(
                        f"[modality-aware-fallback] rank={_get_rank_for_log()} "
                        f"requested_idx={i} fallback_idx={fallback_idx} "
                        f"has_image={requested_has_image}",
                        flush=True,
                    )
                    return sample
                except Exception as e:
                    last_exception = e
                    print(
                        f"[modality-aware-fallback-fail] rank={_get_rank_for_log()} "
                        f"requested_idx={i} fallback_idx={fallback_idx} "
                        f"exception={repr(e)}",
                        flush=True,
                    )
            raise last_exception or RuntimeError(
                f"Failed to load idx={i} (has_image={requested_has_image}) and no "
                f"same-modality fallback found within {max_scan} indices."
            )

        # Standard fallback: retry i+1 a few times (original behavior for all
        # non-modality-homogeneous training runs).
        for attempt_idx in range(num_base_retries):
            attempt_start = time.perf_counter()
            try:
                next_index = min(i + 1, len(self.list_data_dict) - 1)
                sources = self.list_data_dict[next_index]
                if isinstance(sources, dict):
                    sources = [sources]

                sample = self.item_fn(sources)
                attempt_elapsed = time.perf_counter() - attempt_start
                slow_sample_threshold = _get_debug_threshold(
                    "QWEN_SLOW_SAMPLE_SEC", 5.0
                )
                if attempt_elapsed >= slow_sample_threshold:
                    print(
                        "[slow-fallback-sample] "
                        f"rank={_get_rank_for_log()} requested_idx={i} "
                        f"fallback_idx={next_index} attempt={attempt_idx} "
                        f"took={attempt_elapsed:.2f}s "
                        f"seq_len={sample['input_ids'][0].size(0)} "
                        f"image_grid={_format_grid_for_log(sample.get('image_grid_thw'))} "
                        f"video_grid={_format_grid_for_log(sample.get('video_grid_thw'))} "
                        f"{_sample_summary(sources[0])}"
                    )
                return sample
            except Exception as e:
                # no need to sleep
                print(
                    f"[retry-fallback] rank={_get_rank_for_log()} requested_idx={i} "
                    f"fallback_idx={next_index} attempt={attempt_idx} "
                    f"took={time.perf_counter() - attempt_start:.2f}s "
                    f"exception={repr(e)}"
                )
                pass

        try:
            sources = self.list_data_dict[i]
            if isinstance(sources, dict):
                sources = [sources]
            sample = self.item_fn(sources)
            return sample
        except Exception as e:
            raise e

    def _get_item(self, sources) -> Dict[str, torch.Tensor]:
        data_dict = preprocess_qwen_visual(
            sources,
            self.processor,
        )

        seq_len = data_dict["input_ids"][0].size(0)

        if "image_grid_thw" in data_dict:
            grid_thw = data_dict.get("image_grid_thw")
            if not isinstance(grid_thw, Sequence):
                grid_thw = [grid_thw]
        else:
            grid_thw = None

        if "video_grid_thw" in data_dict:
            video_grid_thw = data_dict.get("video_grid_thw")
            if not isinstance(video_grid_thw, Sequence):
                video_grid_thw = [video_grid_thw]
            second_per_grid_ts = [
                self.processor.video_processor.temporal_patch_size
                / self.processor.video_processor.fps
            ] * len(video_grid_thw)
        else:
            video_grid_thw = None
            second_per_grid_ts = None

        position_ids, _ = self.get_rope_index(
            self.merge_size,
            data_dict["input_ids"],
            image_grid_thw=torch.cat(grid_thw, dim=0) if grid_thw else None,
            video_grid_thw=(
                torch.cat(video_grid_thw, dim=0) if video_grid_thw else None
            ),
            second_per_grid_ts=second_per_grid_ts if second_per_grid_ts else None,
        )

        data_dict["position_ids"] = position_ids
        data_dict["attention_mask"] = [seq_len]

        text = self.processor.tokenizer.decode(
            data_dict["input_ids"][0], skip_special_tokens=False
        )

        labels = data_dict["labels"][0]
        labels = [
            tid if tid != -100 else self.processor.tokenizer.pad_token_id
            for tid in labels
        ]
        label = self.processor.tokenizer.decode(labels, skip_special_tokens=False)

        return data_dict

    def _get_packed_item(self, sources) -> Dict[str, torch.Tensor]:

        if isinstance(sources, dict):
            if isinstance(source, dict):
                sources = [sources]
            assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME
            return self._get_item(sources)

        if isinstance(sources, list):
            data_list = []
            new_data_dict = {}
            for source in sources:
                if isinstance(source, dict):
                    source = [source]
                assert (
                    len(source) == 1
                ), f"Don't know why it is wrapped to a list.\n {source}"  # FIXME
                data_list.append(self._get_item(source))

            input_ids = torch.cat([d["input_ids"] for d in data_list], dim=1)
            labels = torch.cat([d["labels"] for d in data_list], dim=1)
            position_ids = torch.cat([d["position_ids"] for d in data_list], dim=2)
            attention_mask = [
                d["attention_mask"][0] for d in data_list if "attention_mask" in d
            ]
            new_data_dict = {
                "input_ids": input_ids,
                "labels": labels,
                "position_ids": position_ids,
                "attention_mask": attention_mask if attention_mask else None,
            }

            if any("pixel_values" in d for d in data_list):
                new_data_dict.update(
                    {
                        "pixel_values": torch.cat(
                            [
                                d["pixel_values"]
                                for d in data_list
                                if "pixel_values" in d
                            ],
                            dim=0,
                        ),
                        "image_grid_thw": torch.cat(
                            [
                                d["image_grid_thw"]
                                for d in data_list
                                if "image_grid_thw" in d
                            ],
                            dim=0,
                        ),
                    }
                )

            if any("pixel_values_videos" in d for d in data_list):
                new_data_dict.update(
                    {
                        "pixel_values_videos": torch.cat(
                            [
                                d["pixel_values_videos"]
                                for d in data_list
                                if "pixel_values_videos" in d
                            ],
                            dim=0,
                        ),
                        "video_grid_thw": torch.cat(
                            [
                                d["video_grid_thw"]
                                for d in data_list
                                if "video_grid_thw" in d
                            ],
                            dim=0,
                        ),
                    }
                )
            return new_data_dict


def pad_and_cat(tensor_list):
    max_length = max(tensor.shape[2] for tensor in tensor_list)

    padded_tensors = []
    for tensor in tensor_list:
        pad_length = max_length - tensor.shape[2]
        padded_tensor = torch.nn.functional.pad(tensor, (0, pad_length), "constant", 1)
        padded_tensors.append(padded_tensor)

    stacked_tensor = torch.cat(padded_tensors, dim=1)

    return stacked_tensor


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "position_ids")
        )
        input_ids = [ids.squeeze(0) for ids in input_ids]
        labels = [ids.squeeze(0) for ids in labels]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        position_ids = pad_and_cat(position_ids)
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]
        position_ids = position_ids[:, :, : self.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )
        images = list(
            instance["pixel_values"]
            for instance in instances
            if "pixel_values" in instance
        )
        videos = list(
            instance["pixel_values_videos"]
            for instance in instances
            if "pixel_values_videos" in instance
        )
        if len(images) != 0:
            concat_images = torch.cat([image for image in images], dim=0)
            grid_thw = [
                instance["image_grid_thw"]
                for instance in instances
                if "image_grid_thw" in instance
            ]
            grid_thw = torch.cat(grid_thw, dim=0)
        else:
            concat_images = None
            grid_thw = None

        if len(videos) != 0:
            concat_videos = torch.cat([video for video in videos], dim=0)
            video_grid_thw = [
                instance["video_grid_thw"]
                for instance in instances
                if "video_grid_thw" in instance
            ]
            video_grid_thw = torch.cat(video_grid_thw, dim=0)
        else:
            concat_videos = None
            video_grid_thw = None

        batch["pixel_values"] = concat_images
        batch["image_grid_thw"] = grid_thw
        batch["pixel_values_videos"] = concat_videos
        batch["video_grid_thw"] = video_grid_thw
        batch["position_ids"] = position_ids
        return batch


@dataclass
class FlattenedDataCollatorForSupervisedDataset(DataCollatorForSupervisedDataset):
    """Collate examples into packed sequence with multi-modal support."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids, attention_mask = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "position_ids", "attention_mask")
        )
        attention_mask = list(
            itertools.chain(
                *(
                    instance["attention_mask"]
                    for instance in instances
                    if "attention_mask" in instance
                )
            )
        )
        seq_lens = torch.tensor([0] + attention_mask, dtype=torch.int32)
        cumsum_seq_lens = torch.cumsum(seq_lens, dim=0, dtype=torch.int32)
        input_ids = torch.cat(input_ids, dim=1)
        labels = torch.cat(labels, dim=1)
        position_ids = torch.cat(position_ids, dim=2)

        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=cumsum_seq_lens,
            position_ids=position_ids,
        )
        images = list(
            instance["pixel_values"]
            for instance in instances
            if "pixel_values" in instance
        )
        videos = list(
            instance["pixel_values_videos"]
            for instance in instances
            if "pixel_values_videos" in instance
        )
        if len(images) != 0:
            concat_images = torch.cat([image for image in images], dim=0)
            grid_thw = [
                instance["image_grid_thw"]
                for instance in instances
                if "image_grid_thw" in instance
            ]
            grid_thw = torch.cat(grid_thw, dim=0)
        else:
            concat_images = None
            grid_thw = None

        if len(videos) != 0:
            concat_videos = torch.cat([video for video in videos], dim=0)
            video_grid_thw = [
                instance["video_grid_thw"]
                for instance in instances
                if "video_grid_thw" in instance
            ]
            video_grid_thw = torch.cat(video_grid_thw, dim=0)
        else:
            concat_videos = None
            video_grid_thw = None

        batch["pixel_values"] = concat_images
        batch["image_grid_thw"] = grid_thw
        batch["pixel_values_videos"] = concat_videos
        batch["video_grid_thw"] = video_grid_thw

        return batch


def make_supervised_data_module(processor, data_args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    train_dataset = LazySupervisedDataset(processor, data_args=data_args)
    if data_args.data_flatten or data_args.data_packing:
        data_collator = FlattenedDataCollatorForSupervisedDataset(processor.tokenizer)
        return dict(
            train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator
        )
    data_collator = DataCollatorForSupervisedDataset(processor.tokenizer)
    return dict(
        train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator
    )


if __name__ == "__main__":
    pass
