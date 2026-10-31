"""Fail-closed postflight checks for a VREF GRPO training run."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


def _load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.removeprefix("checkpoint-"))
    except ValueError as exc:
        raise ValueError(f"invalid checkpoint directory: {path}") from exc


def _validate_manifest(path: Path, expected_size: int):
    ids = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            sample_id = row.get("id")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"{path}:{line_number}: missing id")
            ids.append(sample_id)
    if len(ids) != expected_size or len(set(ids)) != expected_size:
        raise ValueError(
            f"training manifest expected {expected_size} unique rows, found "
            f"{len(ids)} rows and {len(set(ids))} unique IDs"
        )
    return len(ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--expected-size", type=int, required=True)
    parser.add_argument("--expected-world-size", type=int, default=8)
    parser.add_argument("--expected-prompt-batch-size", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    train_dir = Path(args.train_dir)
    manifest_size = _validate_manifest(Path(args.manifest), args.expected_size)
    state = _load_json(train_dir / "trainer_state.json")
    integrity = _load_json(train_dir / "training_integrity.json")
    config = _load_json(train_dir / "resolved_training_config.json")
    visual_config = config.get("visual_reward", {})
    reward_upper_bound = 1.0 + (
        float(visual_config.get("lambda_vis", 0.0)) if visual_config.get("enabled") else 0.0
    )

    global_step = int(state.get("global_step", 0))
    if global_step <= 0:
        raise ValueError(f"invalid final global step: {global_step}")
    if config.get("global_prompt_batch_size") != args.expected_prompt_batch_size:
        raise ValueError("resolved global prompt batch does not match expectation")
    if config.get("num_devices") != args.expected_world_size:
        raise ValueError("resolved world size does not match expectation")

    relevant_prefixes = (
        "loss", "train_loss", "grad_norm", "reward", "rewards/", "kl",
        "clip_ratio", "completions/", "policy/",
    )
    metric_rows = []
    for row in state.get("log_history", []):
        checked = {}
        for key, value in row.items():
            if key.startswith(relevant_prefixes) and isinstance(value, (int, float)):
                if not math.isfinite(value):
                    raise ValueError(f"non-finite metric at step {row.get('step')}: {key}={value}")
                checked[key] = value
        reward = row.get("reward")
        if isinstance(reward, (int, float)) and not 0 <= reward <= reward_upper_bound + 1e-6:
            raise ValueError(
                f"reward outside [0,{reward_upper_bound}] at step {row.get('step')}: {reward}"
            )
        if checked:
            metric_rows.append(checked)
    if not metric_rows or not any("reward" in row for row in metric_rows):
        raise ValueError("trainer state contains no reward metrics")

    required_integrity = {
        "metrics_finite": True,
        "frozen_visual_unchanged": True,
        "trainable_parameter_update_verified": True,
    }
    for key, expected in required_integrity.items():
        if integrity.get(key) is not expected:
            raise ValueError(f"integrity check failed: {key}={integrity.get(key)!r}")

    checkpoints = sorted(train_dir.glob("checkpoint-*"), key=_checkpoint_step)
    if not checkpoints:
        raise ValueError("no training checkpoints were saved")
    latest = checkpoints[-1]
    latest_step = _checkpoint_step(latest)
    if latest_step != global_step:
        raise ValueError(
            f"latest checkpoint step {latest_step} does not match trainer step {global_step}"
        )
    checkpoint_state = _load_json(latest / "trainer_state.json")
    if int(checkpoint_state.get("global_step", -1)) != global_step:
        raise ValueError("checkpoint trainer state disagrees with final trainer state")
    for name in ("scheduler.pt", "training_args.bin"):
        if not (latest / name).is_file():
            raise FileNotFoundError(latest / name)
    rng_files = list(latest.glob("rng_state_*.pth"))
    optimizer_files = list(latest.glob("global_step*/*optim_states.pt"))
    if len(rng_files) != args.expected_world_size:
        raise ValueError(f"expected {args.expected_world_size} RNG states, found {len(rng_files)}")
    if len(optimizer_files) != args.expected_world_size:
        raise ValueError(
            f"expected {args.expected_world_size} optimizer shards, found {len(optimizer_files)}"
        )

    report = {
        "status": "pass",
        "train_dir": str(train_dir.resolve()),
        "manifest_size": manifest_size,
        "global_step": global_step,
        "latest_checkpoint": str(latest.resolve()),
        "checkpoint_count": len(checkpoints),
        "optimizer_shards": len(optimizer_files),
        "rng_states": len(rng_files),
        "metric_log_rows": len(metric_rows),
        "metrics_finite": True,
        "rewards_bounded": True,
        "frozen_visual_unchanged": True,
        "trainable_parameter_update_verified": True,
    }
    _atomic_json(Path(args.output), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
