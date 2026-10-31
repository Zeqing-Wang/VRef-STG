#!/usr/bin/env python3
"""Fail-closed postflight for an ms-swift Qwen3.5 VREF GRPO run."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


def _checkpoint_step(path: Path) -> int:
    return int(path.name.removeprefix("checkpoint-"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-size", type=int, required=True)
    parser.add_argument("--expected-world-size", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ids = []
    with args.manifest.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            sample_id = row.get("id")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"manifest line {line_number} has no id")
            ids.append(sample_id)
    if len(ids) != args.expected_size or len(set(ids)) != args.expected_size:
        raise ValueError("training manifest row or unique-ID count is incorrect")

    config = json.loads((args.train_dir / "resolved_training_config.json").read_text(encoding="utf-8"))
    parity = json.loads((args.train_dir / "qwen3_method_parity.json").read_text(encoding="utf-8"))
    if config.get("num_devices") != args.expected_world_size or parity.get("status") != "pass":
        raise ValueError("world size or method parity check failed")
    checkpoints = sorted(args.train_dir.glob("checkpoint-*"), key=_checkpoint_step)
    if not checkpoints:
        raise ValueError("no checkpoint was saved")
    latest = checkpoints[-1]
    state_path = args.train_dir / "trainer_state.json"
    if not state_path.is_file():
        state_path = latest / "trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    global_step = int(state.get("global_step", 0))
    if global_step <= 0 or _checkpoint_step(latest) != global_step:
        raise ValueError("latest checkpoint and trainer global step disagree")
    metric_rows = 0
    rewards = []
    for row in state.get("log_history", []):
        metrics = {key: value for key, value in row.items()
                   if isinstance(value, (int, float)) and (key == "loss" or "reward" in key)}
        if metrics:
            metric_rows += 1
        for key, value in metrics.items():
            if not math.isfinite(value):
                raise ValueError(f"non-finite metric: {key}={value}")
        reward = row.get("reward")
        if isinstance(reward, (int, float)):
            rewards.append(float(reward))
    if metric_rows == 0:
        raise ValueError("trainer state contains no loss/reward metrics")
    if not rewards or not any(abs(reward) > 1e-12 for reward in rewards):
        raise ValueError("trainer state contains no nonzero reward")

    integrity_path = args.train_dir / "training_integrity.json"
    integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    for key in ("metrics_finite", "frozen_visual_unchanged", "trainable_parameter_update_verified"):
        if integrity.get(key) is not True:
            raise ValueError(f"integrity check failed: {key}={integrity.get(key)!r}")
    optimizer_shards = list(latest.glob("global_step*/*optim_states.pt"))
    if len(optimizer_shards) != args.expected_world_size:
        raise ValueError(f"expected {args.expected_world_size} optimizer shards, found {len(optimizer_shards)}")

    report = {
        "status": "pass",
        "manifest_rows": len(ids),
        "global_step": global_step,
        "latest_checkpoint": str(latest.resolve()),
        "optimizer_shards": len(optimizer_shards),
        "metric_rows": metric_rows,
        "nonzero_reward_verified": True,
        "method_parity": True,
        "parameter_integrity": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
