"""Qwen3-VL dataset adapters for VREF spatio-temporal grounding."""

from __future__ import annotations

import copy
from pathlib import Path

from qwen_vl_utils import process_vision_info
from torch.utils.data import Dataset

from training.vref.schema import load_internal_annotations


def _video_content(annotation, data_args):
    content = {
        "type": "video",
        "video": annotation["video_path"],
        "min_pixels": int(data_args.min_tokens * 32 * 32),
        "total_pixels": int(data_args.total_tokens * 32 * 32),
        "fps": float(data_args.fps),
    }
    if getattr(data_args, "fps_min_frames", None) is not None:
        content["min_frames"] = int(data_args.fps_min_frames)
    if data_args.fps_max_frames is not None:
        content["max_frames"] = int(data_args.fps_max_frames)
    return content


def _image_content(annotation, data_args):
    return {
        "type": "image",
        "image": annotation["reference_image_path"],
        "min_pixels": int(data_args.image_min_pixels),
        "max_pixels": int(data_args.image_max_pixels),
    }


def build_vref_messages(annotation, data_args):
    return [
        {
            "role": "user",
            "content": [
                _video_content(annotation, data_args),
                _image_content(annotation, data_args),
                {"type": "text", "text": annotation["query"]},
            ],
        }
    ]


class VRefSTGDataset(Dataset):
    def __init__(self, processor, model_args, data_args, training_args):
        super().__init__()
        del model_args, training_args
        if not data_args.raw_anno_path:
            raise ValueError("raw_anno_path is required for vref_stg")
        path = Path(data_args.raw_anno_path)
        if not path.is_file():
            raise FileNotFoundError(f"VREF manifest does not exist: {path}")
        annotations = load_internal_annotations(path)
        self.annotations = [
            annotation
            for annotation in annotations
            if not (
                data_args.min_video_len >= 0
                and annotation["duration"] < data_args.min_video_len
            )
            and not (
                data_args.max_video_len >= 0
                and annotation["duration"] > data_args.max_video_len
            )
        ]
        if not self.annotations:
            raise ValueError(f"VREF manifest contains no eligible rows: {path}")
        self.processor = processor
        self.data_args = data_args

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        annotation = copy.deepcopy(self.annotations[index])
        messages = build_vref_messages(annotation, self.data_args)
        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        images, videos, video_kwargs = process_vision_info(
            messages,
            image_patch_size=16,
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        if videos is not None:
            videos, video_metadata = zip(*videos)
            videos, video_metadata = list(videos), list(video_metadata)
        else:
            video_metadata = None

        inputs = self.processor(
            text=[prompt_text],
            images=images,
            videos=videos,
            video_metadata=video_metadata,
            return_tensors="pt",
            do_resize=False,
            **video_kwargs,
        )
        inputs["input_ids"] = inputs["input_ids"][0]
        inputs["prompt"] = messages
        inputs["prompt_text"] = prompt_text
        inputs["anno"] = annotation
        return inputs


class VRefSTGInferenceDataset(Dataset):
    def __init__(self, annotations, data_args):
        self.annotations = annotations
        self.data_args = data_args

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        annotation = copy.deepcopy(self.annotations[index])
        return {
            "messages": build_vref_messages(annotation, self.data_args),
            "anno": annotation,
        }


def vref_inference_collate(batch, processor):
    messages = [item["messages"] for item in batch]
    annotations = [item["anno"] for item in batch]
    texts = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    images, videos, video_kwargs = process_vision_info(
        messages,
        image_patch_size=16,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    if videos is not None:
        videos, video_metadata = zip(*videos)
        videos, video_metadata = list(videos), list(video_metadata)
    else:
        video_metadata = None
    inputs = processor(
        text=texts,
        images=images,
        videos=videos,
        video_metadata=video_metadata,
        padding=True,
        padding_side="left",
        return_tensors="pt",
        do_resize=False,
        **video_kwargs,
    )
    return {"inputs": inputs, "annos": annotations}
