"""VREF rewards and training gates for Qwen3.5 ms-swift GRPO."""

from __future__ import annotations

import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
TIMELENS_ROOT = REPO_ROOT / "TimeLens"
PLUGIN_ROOT = Path(__file__).resolve().parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))
if str(TIMELENS_ROOT) not in sys.path:
    sys.path.insert(0, str(TIMELENS_ROOT))

from swift.callbacks import callbacks_map
from swift.rewards import ORM, orms
from training.vref.callbacks import VRefIntegrityCallback, VRefPlateauCallback
from rewards import component_scores


def normalize_integrity_logs(logs):
    normalized = dict(logs or {})
    format_metric_suffixes = (
        "rewards/VRefFormat/mean",
        "rewards/vref_format/mean",
        "rewards/vref_format_reward/mean",
    )
    for key, value in list(normalized.items()):
        if key.endswith(format_metric_suffixes):
            normalized["vref_format_reward/mean"] = value
    return normalized


class VRefSTG(ORM):
    def __call__(self, completions, vref_annotation, **kwargs):
        return [score["reward"] for score in component_scores(completions, vref_annotation)]


class VRefTIoU(ORM):
    def __call__(self, completions, vref_annotation, **kwargs):
        return [score["tiou"] for score in component_scores(completions, vref_annotation)]


class VRefBBox(ORM):
    def __call__(self, completions, vref_annotation, **kwargs):
        return [score["bbox_iou"] for score in component_scores(completions, vref_annotation)]


class VRefFormat(ORM):
    def __call__(self, completions, vref_annotation, **kwargs):
        return [float(score["format_valid"]) for score in component_scores(completions, vref_annotation)]


class SwiftVRefIntegrity(VRefIntegrityCallback):
    def __init__(self, args, trainer):
        del trainer
        enabled = os.environ.get("VREF_REWARD_HEALTH_STOP", "1") == "1"
        super().__init__(args.output_dir, enforce_reward_health=enabled)

    def on_log(self, args, state, control, logs=None, **kwargs):
        normalized = normalize_integrity_logs(logs)
        return super().on_log(args, state, control, logs=normalized, **kwargs)


class SwiftVRefPlateau(VRefPlateauCallback):
    def __init__(self, args, trainer):
        del trainer
        super().__init__(
            args.output_dir,
            min_step=int(os.environ.get("VREF_PLATEAU_MIN_STEP", "50")),
            window=int(os.environ.get("VREF_PLATEAU_WINDOW", "10")),
            tolerance=float(os.environ.get("VREF_PLATEAU_TOLERANCE", "0.005")),
            consecutive_windows=int(os.environ.get("VREF_PLATEAU_CONSECUTIVE", "2")),
        )


orms["vref_stg_qwen35"] = VRefSTG
orms["vref_tiou_qwen35"] = VRefTIoU
orms["vref_bbox_qwen35"] = VRefBBox
orms["vref_format_qwen35"] = VRefFormat
callbacks_map["vref_integrity_qwen35"] = SwiftVRefIntegrity
callbacks_map["vref_plateau_qwen35"] = SwiftVRefPlateau
