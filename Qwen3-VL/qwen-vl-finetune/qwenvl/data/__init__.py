"""The single VRef-STG-55K dataset used by the released Qwen3 SFT recipe."""

from __future__ import annotations

import os
import re
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_ROOT = Path(os.environ.get("VREF_DATA_ROOT", REPO_ROOT.parent / "VRef-STG-55K")).resolve()
ANNOTATION = Path(os.environ.get("VREF_TRAIN_ANNOTATION", DATA_ROOT / "train.jsonl")).resolve()


def data_list(dataset_names: list[str]) -> list[dict]:
    result = []
    for name in dataset_names:
        match = re.fullmatch(r"vref_stg_55k(?:%(\d+))?", name)
        if match is None:
            raise ValueError(f"unknown released dataset: {name}")
        rate = int(match.group(1)) / 100.0 if match.group(1) else 1.0
        if not 0 < rate <= 1:
            raise ValueError(f"invalid dataset sampling rate: {name}")
        result.append({"annotation_path": str(ANNOTATION), "data_path": str(DATA_ROOT),
                       "sampling_rate": rate})
    return result
