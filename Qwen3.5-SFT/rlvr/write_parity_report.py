#!/usr/bin/env python3
"""Write and validate the Qwen3-to-Qwen3.5 RLVR method-parity contract."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


EXPECTED = {
    "num_devices": 16,
    "global_prompt_batch_size": 64,
    "num_generations": 8,
    "global_completion_batch_size": 512,
    "gradient_accumulation_steps": 32,
    "steps_per_generation": 1,
    "per_device_train_batch_size": 1,
    "video_fps": 2.0,
    "max_video_frames": 448,
    "video_total_tokens": 14336,
    "max_completion_length": 128,
    "learning_rate": 1e-6,
    "scheduler": "constant",
    "loss_type": "bnpo",
    "scale_rewards": "none",
    "beta": 0.0,
    "temperature": 1.0,
    "num_iterations": 1,
    "importance_sampling_level": "token",
    "zero_stage": 1,
    "freeze_vit": True,
    "freeze_aligner": False,
    "freeze_llm": False,
    "seed": 42,
    "reward_names": ["vref_stg", "vref_tiou", "vref_bbox", "vref_format"],
    "reward_weights": [1.0, 0.0, 0.0, 0.0],
    "reward_input_normalization": "strip_empty_think_prefix",
}

RESUME_MUTABLE_FIELDS = {"resume", "cuda_visible_devices"}
BACKWARD_COMPAT_DEFAULTS = {
    "position_encoding_mode": "native_mrope",
    "template": "qwen3_5",
    "min_video_frames": 4,
    "temporal_encoding_config": None,
    "temporal_encoding_fingerprint": None,
}


def validate_resume_config(path: Path, resolved: dict) -> None:
    if not path.is_file():
        raise ValueError(f"resume requested but prior config is missing: {path}")
    previous = json.loads(path.read_text(encoding="utf-8"))
    mismatches = {
        key: {"previous": previous.get(key), "requested": value}
        for key, value in resolved.items()
        if key not in RESUME_MUTABLE_FIELDS
        and previous.get(key) != value
        and not (
            key not in previous
            and key in BACKWARD_COMPAT_DEFAULTS
            and BACKWARD_COMPAT_DEFAULTS[key] == value
        )
    }
    if mismatches:
        details = json.dumps(mismatches, sort_keys=True)
        raise ValueError(f"resume configuration does not match the original run: {details}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--save-steps", type=int, required=True)
    parser.add_argument("--num-devices", type=int, choices=(2, 8, 16, 32), default=16)
    parser.add_argument("--global-prompt-batch-size", type=int, default=64)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, required=True)
    parser.add_argument("--plateau-stop", type=int, choices=(0, 1), required=True)
    parser.add_argument("--reward-health-stop", type=int, choices=(0, 1), required=True)
    parser.add_argument(
        "--position-encoding-mode",
        choices=("native_mrope", "timelens_interleaved"),
        default="native_mrope",
    )
    parser.add_argument("--template", default="qwen3_5")
    parser.add_argument("--temporal-encoding-config")
    parser.add_argument("--video-fps", type=float, default=2.0)
    parser.add_argument("--min-video-frames", type=int, default=4)
    parser.add_argument("--max-video-frames", type=int, default=448)
    parser.add_argument("--video-total-tokens", type=int, default=14336)
    parser.add_argument("--resume", type=int, choices=(0, 1), required=True)
    parser.add_argument("--visual-reward", action="store_true")
    parser.add_argument("--visual-lambda", type=float, default=0.1)
    parser.add_argument("--visual-checkpoint")
    args = parser.parse_args()
    if args.visual_reward and (
        not args.visual_checkpoint or not math.isfinite(args.visual_lambda)
        or args.visual_lambda <= 0
    ):
        parser.error("visual reward requires a checkpoint and a positive finite lambda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporal_manifest = None
    if args.temporal_encoding_config:
        from positional_encoding.temporal_config import load_manifest

        temporal_manifest = load_manifest(args.temporal_encoding_config)
        expected_temporal = {
            "position_encoding_mode": args.position_encoding_mode,
            "template": args.template,
            "fps": args.video_fps,
            "min_frames": args.min_video_frames,
            "max_frames": args.max_video_frames,
            "video_total_token_num": args.video_total_tokens,
        }
        actual_temporal = {
            "position_encoding_mode": temporal_manifest["position_encoding_mode"],
            "template": temporal_manifest["template"],
            "fps": temporal_manifest["sampling"]["fps"],
            "min_frames": temporal_manifest["sampling"]["min_frames"],
            "max_frames": temporal_manifest["sampling"]["max_frames"],
            "video_total_token_num": temporal_manifest["sampling"]["video_total_token_num"],
        }
        if actual_temporal != expected_temporal:
            raise ValueError(
                f"SFT/RLVR temporal encoding mismatch: expected {expected_temporal}, "
                f"manifest has {actual_temporal}"
            )
    elif args.position_encoding_mode != "native_mrope":
        raise ValueError("non-native position encoding requires --temporal-encoding-config")
    expected = {
        **EXPECTED,
        "num_devices": args.num_devices,
        "global_prompt_batch_size": args.global_prompt_batch_size,
        "num_generations": args.num_generations,
        "global_completion_batch_size": args.global_prompt_batch_size * args.num_generations,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "video_fps": args.video_fps,
        "max_video_frames": args.max_video_frames,
        "video_total_tokens": args.video_total_tokens,
    }
    if args.visual_reward:
        expected["reward_names"] = [*EXPECTED["reward_names"], "vref_visual"]
        expected["reward_weights"] = [*EXPECTED["reward_weights"], 1.0]
    resolved = {
        **expected,
        "model_path": str(Path(args.model_path).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "max_steps": args.max_steps,
        "save_steps": args.save_steps,
        "enable_plateau_stop": bool(args.plateau_stop),
        "enable_reward_health_stop": bool(args.reward_health_stop),
        "position_encoding_mode": args.position_encoding_mode,
        "template": args.template,
        "min_video_frames": args.min_video_frames,
        "temporal_encoding_config": (
            str(Path(args.temporal_encoding_config).resolve())
            if args.temporal_encoding_config else None
        ),
        "temporal_encoding_fingerprint": (
            temporal_manifest["fingerprint"] if temporal_manifest is not None else None
        ),
        "resume": bool(args.resume),
        "backend": "ms-swift-4.5.2-transformers",
        "use_vllm": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if args.visual_reward:
        resolved["visual_reward"] = {
            "enabled": True,
            "lambda_vis": args.visual_lambda,
            "checkpoint_path": str(Path(args.visual_checkpoint).resolve()),
        }
    parity = {
        "status": "smoke" if args.num_devices == 2 else "pass",
        "allowed_differences": [
            "model_path", "model_type", "processor", "backend",
            "position_encoding_mode", "template", "video_sampling",
        ],
        "matched_method_fields": expected,
        "qwen35_model_path": resolved["model_path"],
    }
    resolved_path = args.output_dir / "resolved_training_config.json"
    if args.resume:
        validate_resume_config(resolved_path, resolved)
    for name, payload in (("resolved_training_config.json", resolved), ("qwen3_method_parity.json", parity)):
        path = args.output_dir / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
