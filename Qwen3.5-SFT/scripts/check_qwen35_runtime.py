#!/usr/bin/env python3
"""Fail fast when the shared Qwen3.5 training environment has drifted."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path


EXPECTED_VERSIONS = {
    "ms-swift": "4.5.2",
    "torch": "2.6.0",
    "torchvision": "0.21.0",
    "torchaudio": "2.6.0",
    "triton": "3.2.0",
    "transformers": "5.12.1",
    "qwen-vl-utils": "0.0.14",
    "torchcodec": "0.2.0",
    "fla-core": "0.4.2",
    "flash-linear-attention": "0.4.2",
    "causal-conv1d": "1.7.0",
    "flash-attn": "2.7.4.post1",
    "deepspeed": "0.14.4",
    "peft": "0.12.0",
    "datasets": "4.8.4",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--min-gpus", type=int, default=1)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    errors: list[str] = []
    versions: dict[str, str | None] = {}
    for package, expected in EXPECTED_VERSIONS.items():
        try:
            observed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            observed = None
        versions[package] = observed
        if observed != expected:
            errors.append(f"{package}: expected {expected}, found {observed or 'not installed'}")

    model_path = args.model.resolve()
    config_path = model_path / "config.json"
    if not config_path.is_file():
        errors.append(f"missing model config: {config_path}")
        config = {}
    else:
        try:
            config = json.loads(config_path.read_text())
        except json.JSONDecodeError as exc:
            errors.append(f"invalid model config: {exc}")
            config = {}
    if config.get("model_type") != "qwen3_5":
        errors.append(f"model_type must be qwen3_5, found {config.get('model_type')!r}")
    if "Qwen3_5ForConditionalGeneration" not in config.get("architectures", []):
        errors.append("model architecture is not Qwen3_5ForConditionalGeneration")
    if shutil.which("swift") is None:
        errors.append("swift command is not available")

    gpu_info: dict[str, object] = {}
    try:
        import torch

        gpu_info = {
            "available": torch.cuda.is_available(),
            "count": torch.cuda.device_count(),
            "cuda_build": torch.version.cuda,
            "names": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
        }
        if not torch.cuda.is_available():
            errors.append("CUDA is not available")
        elif torch.cuda.device_count() < args.min_gpus:
            errors.append(f"expected at least {args.min_gpus} visible GPUs, found {torch.cuda.device_count()}")
    except Exception as exc:  # pragma: no cover - environment-specific
        errors.append(f"torch CUDA check failed: {exc}")

    imports: dict[str, bool] = {}
    for module_name in ["swift", "fla", "causal_conv1d", "torchcodec", "flash_attn"]:
        try:
            __import__(module_name)
            imports[module_name] = True
        except Exception as exc:  # pragma: no cover - environment-specific
            imports[module_name] = False
            errors.append(f"cannot import {module_name}: {exc}")
    try:
        from transformers.utils.import_utils import (
            is_causal_conv1d_available,
            is_flash_linear_attention_available,
        )

        fast_path = {
            "causal_conv1d": bool(is_causal_conv1d_available()),
            "flash_linear_attention": bool(is_flash_linear_attention_available()),
        }
        if not all(fast_path.values()):
            errors.append(f"Qwen3.5 fast path is unavailable: {fast_path}")
    except Exception as exc:  # pragma: no cover - environment-specific
        fast_path = {}
        errors.append(f"cannot inspect Qwen3.5 fast path: {exc}")

    report = {
        "status": "passed" if not errors else "failed",
        "model": str(model_path),
        "versions": versions,
        "imports": imports,
        "fast_path": fast_path,
        "gpu": gpu_info,
        "errors": errors,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
