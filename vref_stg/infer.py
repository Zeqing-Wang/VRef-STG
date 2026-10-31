"""Run one VRef-STG video/reference/query case with the benchmark preprocessing."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--reference-image", type=Path, required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--max-frames", type=int, default=448)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    opts = parser.parse_args()
    for name, path in (("model", opts.model), ("video", opts.video), ("reference image", opts.reference_image)):
        if not path.exists():
            raise SystemExit(f"missing {name}: {path}")
    if not opts.query.strip():
        raise SystemExit("--query must be nonempty")

    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "decord")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from . import evaluator as engine
    import torch

    original_argv = sys.argv
    try:
        sys.argv = ["vref-stg", "infer", "--model-path", str(opts.model.resolve()),
                    "--model-slug", "single-case", "--fps", str(opts.fps),
                    "--max-frames", str(opts.max_frames),
                    "--max-new-tokens", str(opts.max_new_tokens)]
        config = engine.parse_args()
    finally:
        sys.argv = original_argv
    random.seed(engine.SEED)
    torch.manual_seed(engine.SEED)
    model, processor = engine.load_model(str(opts.model.resolve()), config.attn_implementation)
    engine.configure_processor(processor, config)
    tokenizer = getattr(processor, "tokenizer", processor)
    config._output_constraint = engine.build_output_constraint(tokenizer, config.output_constraint)
    video = opts.video.resolve()
    image = opts.reference_image.resolve()
    duration = engine.probe_duration(video)
    row = {"id": "single-case", "source_sample_id": "single-case", "benchmark_version": "positive",
           "video": str(video), "image": str(image), "query": opts.query}
    input_audit = engine.configure_sample_video_budget(processor, config, duration)
    raw, processed_audit = engine.generate_one(model, processor, row, config)
    input_audit.update(processed_audit)
    output = {
        "model": str(opts.model.resolve()), "video": str(video), "reference_image": str(image),
        "query": opts.query, "duration_seconds": duration, "raw_prediction": raw,
        "final_answer": engine.extract_final_answer(raw), "visual_input_audit": input_audit,
        "generation": {"fps": opts.fps, "max_frames": opts.max_frames,
                       "max_new_tokens": opts.max_new_tokens, "dtype": "bfloat16",
                       "attention": "eager", "do_sample": False},
    }
    serialized = json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    if opts.output:
        opts.output.parent.mkdir(parents=True, exist_ok=True)
        opts.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
