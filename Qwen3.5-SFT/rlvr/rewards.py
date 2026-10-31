"""Framework-neutral VREF reward components shared by the Qwen3.5 plugin/tests."""

from __future__ import annotations

import re
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
TIMELENS_ROOT = REPO_ROOT / "TimeLens"
if str(TIMELENS_ROOT) not in sys.path:
    sys.path.insert(0, str(TIMELENS_ROOT))

from training.vref.schema import score_completion


EMPTY_THINK_PREFIX_RE = re.compile(r"\A<think>\s*</think>\s*")


def normalize_ms_swift_completion(completion):
    """Remove only ms-swift's fixed empty non-thinking prefix.

    The remaining answer is still checked by the strict VREF parser. Non-empty
    reasoning, leading prose, and malformed tags intentionally remain invalid.
    """

    if not isinstance(completion, str):
        return completion
    return EMPTY_THINK_PREFIX_RE.sub("", completion, count=1)


def component_scores(completions, annotations):
    return [score_completion(normalize_ms_swift_completion(completion), annotation)
            for completion, annotation in zip(completions, annotations)]


