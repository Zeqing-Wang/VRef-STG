"""VRef Bench CLI for positive and negative samples."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


SPLITS = ("positive", "negative")


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--bench-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--splits", default="positive,negative")
    public, rest = parser.parse_known_args()
    if not rest or rest[0] not in {"preflight", "prepare-model", "infer", "finalize"}:
        raise SystemExit("usage: python -m vref_stg.bench [--bench-root PATH] [--output-root PATH] "
                         "[--splits positive,negative] {preflight,prepare-model,infer,finalize} ...")
    names = public.splits.split(",")
    if not names or len(set(names)) != len(names) or any(name not in SPLITS for name in names):
        raise SystemExit("--splits must contain positive and/or negative once each")
    if public.bench_root is not None:
        os.environ["VREF_BENCH_ROOT"] = str(public.bench_root.resolve())
    if public.output_root is not None:
        os.environ["VREF_EVAL_ROOT"] = str(public.output_root.resolve())
    if "--versions" in rest:
        raise SystemExit("use --splits positive,negative instead of the internal --versions")
    if rest[0] != "prepare-model":
        rest += ["--versions", *names]
    sys.argv = [sys.argv[0], *rest]
    from . import evaluator

    evaluator.main()


if __name__ == "__main__":
    main()
