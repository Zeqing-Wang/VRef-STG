"""Training-integrity and plateau callbacks for VREF GRPO."""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from pathlib import Path

import torch
from transformers import TrainerCallback


def _atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


class VRefIntegrityCallback(TrainerCallback):
    """Fail closed on broken rewards/gradients and audit frozen parameters."""

    def __init__(self, output_dir: str, enforce_reward_health: bool = True):
        self.output_dir = Path(output_dir)
        self.enforce_reward_health = enforce_reward_health
        self.reward_upper_bound = 1.0
        if os.environ.get("VREF_VISUAL_REWARD_ENABLED") == "1":
            self.reward_upper_bound += float(os.environ.get("VREF_VISUAL_REWARD_LAMBDA", "0.1"))
        self.started = None
        self.last_log_time = None
        self.zero_reward_steps = 0
        self.zero_std_steps = 0
        self.low_format_steps = 0
        self.stop_reason = None
        self._frozen_samples = {}
        self._trainable_samples = {}

    @staticmethod
    def _sample_tensor(parameter, max_values=32):
        flat = parameter.detach().view(-1)
        if flat.numel() == 0:
            return torch.empty(0)
        count = min(max_values, flat.numel())
        # Contiguous slicing avoids a PPU device-assert observed with advanced
        # indexing while still providing a stable mutation sentinel.
        return flat[:count].float().cpu().clone()

    @staticmethod
    def _trainable_audit_names(model):
        """Choose small sentinels across both trainable model components."""
        named = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        merger = [item for item in named if ".merger." in item[0]]
        llm_norms = [
            item
            for item in named
            if "visual" not in item[0]
            and ("norm.weight" in item[0] or "layernorm.weight" in item[0])
        ]

        selected = []
        for candidates, limit in ((merger, 4), (llm_norms, 12)):
            if not candidates:
                continue
            if len(candidates) <= limit:
                selected.extend(candidates)
                continue
            # Stable positions cover early, middle, and late transformer layers.
            for index in range(limit):
                position = round(index * (len(candidates) - 1) / (limit - 1))
                selected.append(candidates[position])

        if not selected and named:
            selected.append(named[0])
        return dict(selected)

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        del control, kwargs
        self.started = self.last_log_time = time.monotonic()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if model is not None:
            for name, parameter in model.named_parameters():
                if "visual" in name and not parameter.requires_grad:
                    self._frozen_samples[name] = self._sample_tensor(parameter)
            self._trainable_samples = {
                name: self._sample_tensor(parameter, max_values=32768)
                for name, parameter in self._trainable_audit_names(model).items()
            }
        if state.is_world_process_zero:
            _atomic_json(
                self.output_dir / "parameter_policy.json",
                {
                    "frozen_visual_parameter_tensors": len(self._frozen_samples),
                    "sampled_trainable_parameters": list(self._trainable_samples),
                    "reward_health_stop_enabled": self.enforce_reward_health,
                },
            )

    def _request_stop(self, state, control, reason):
        if self.stop_reason is None:
            self.stop_reason = reason
            control.should_training_stop = True
            if os.environ.get("VREF_SMOKE_NO_SAVE") != "1":
                control.should_save = True
            if state.is_world_process_zero:
                _atomic_json(
                    self.output_dir / "automatic_stop.json",
                    {"step": state.global_step, "reason": reason},
                )

    def on_step_end(self, args, state, control, **kwargs):
        del args, kwargs
        if (os.environ.get("VREF_SMOKE_NO_SAVE") != "1"
                and state.max_steps > 0 and state.global_step >= state.max_steps):
            control.should_save = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        del args, kwargs
        if not logs:
            return control
        now = time.monotonic()
        record = dict(logs)
        record["step"] = state.global_step
        record["wall_seconds"] = now - self.started if self.started is not None else None
        record["step_log_seconds"] = now - self.last_log_time if self.last_log_time is not None else None
        self.last_log_time = now
        if torch.cuda.is_available():
            record["gpu_index"] = torch.cuda.current_device()
            record["gpu_memory_allocated_gib"] = torch.cuda.memory_allocated() / 2**30
            record["gpu_memory_reserved_gib"] = torch.cuda.memory_reserved() / 2**30
            record["gpu_peak_memory_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30

        rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
        log_path = self.output_dir / f"integrity_rank{rank}.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        finite_keys = (
            "loss",
            "reward",
            "reward_std",
            "grad_norm",
            "kl",
            "policy/sampled_token_nll",
        )
        for key in finite_keys:
            value = logs.get(key)
            if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value)):
                self._request_stop(state, control, f"non-finite metric: {key}={value}")
        reward = logs.get("reward")
        if isinstance(reward, (int, float)):
            if reward < -1e-6 or reward > self.reward_upper_bound + 1e-6:
                self._request_stop(state, control, f"reward outside [0,{self.reward_upper_bound}]: {reward}")
            if self.enforce_reward_health:
                self.zero_reward_steps = self.zero_reward_steps + 1 if abs(reward) < 1e-12 else 0
                if self.zero_reward_steps >= 10:
                    self._request_stop(state, control, "reward was zero for 10 consecutive logs")
        reward_std = logs.get("reward_std")
        if self.enforce_reward_health and isinstance(reward_std, (int, float)):
            self.zero_std_steps = self.zero_std_steps + 1 if abs(reward_std) < 1e-12 else 0
            if self.zero_std_steps >= 20:
                self._request_stop(state, control, "group reward std was zero for 20 consecutive logs")

        format_rate = None
        for key, value in logs.items():
            if key.endswith("vref_format_reward/mean"):
                format_rate = value
                break
        if self.enforce_reward_health and isinstance(format_rate, (int, float)):
            self.low_format_steps = self.low_format_steps + 1 if format_rate < 0.05 else 0
            if self.low_format_steps >= 10:
                self._request_stop(state, control, "format success stayed below 5% for 10 logs")
        return control

    def on_train_end(self, args, state, control, model=None, **kwargs):
        del args, control, kwargs
        frozen_changed = []
        trainable_changed = []
        if model is not None:
            named = dict(model.named_parameters())
            for name, before in self._frozen_samples.items():
                if name in named and not torch.equal(before, self._sample_tensor(named[name])):
                    frozen_changed.append(name)
            for name, before in self._trainable_samples.items():
                if name in named:
                    after = self._sample_tensor(named[name], max_values=32768)
                    if not torch.equal(before, after):
                        trainable_changed.append(name)
        report = {
            "completed_step": state.global_step,
            "automatic_stop_reason": self.stop_reason,
            "reward_health_stop_enabled": self.enforce_reward_health,
            "metrics_finite": self.stop_reason is None or not self.stop_reason.startswith("non-finite"),
            "frozen_visual_unchanged": not frozen_changed,
            "changed_frozen_visual_parameters": frozen_changed,
            "sampled_trainable_parameters": list(self._trainable_samples),
            "changed_trainable_parameters": trainable_changed,
            "trainable_parameter_update_verified": bool(trainable_changed),
        }
        if state.is_world_process_zero:
            _atomic_json(self.output_dir / "training_integrity.json", report)


class VRefPlateauCallback(TrainerCallback):
    def __init__(
        self,
        output_dir: str,
        min_step: int,
        window: int,
        tolerance: float,
        consecutive_windows: int,
    ):
        self.output_dir = Path(output_dir)
        self.min_step = min_step
        self.window = window
        self.tolerance = tolerance
        self.consecutive_windows = consecutive_windows
        self.rewards = deque(maxlen=window * 2)
        self.reward_stds = deque(maxlen=window * 2)
        self.stable_windows = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        del args, kwargs
        if not logs or state.global_step < self.min_step:
            return control
        reward, reward_std = logs.get("reward"), logs.get("reward_std")
        if not isinstance(reward, (int, float)) or not isinstance(reward_std, (int, float)):
            return control
        self.rewards.append(float(reward))
        self.reward_stds.append(float(reward_std))
        if len(self.rewards) < self.window * 2:
            return control
        previous_reward = sum(list(self.rewards)[: self.window]) / self.window
        current_reward = sum(list(self.rewards)[self.window :]) / self.window
        previous_std = sum(list(self.reward_stds)[: self.window]) / self.window
        current_std = sum(list(self.reward_stds)[self.window :]) / self.window
        stable = (
            abs(current_reward - previous_reward) < self.tolerance
            and abs(current_std - previous_std) < self.tolerance
        )
        self.stable_windows = self.stable_windows + 1 if stable else 0
        if self.stable_windows >= self.consecutive_windows:
            control.should_training_stop = True
            control.should_save = True
            if state.is_world_process_zero:
                _atomic_json(
                    self.output_dir / "plateau_stop.json",
                    {
                        "step": state.global_step,
                        "window": self.window,
                        "tolerance": self.tolerance,
                        "previous_reward": previous_reward,
                        "current_reward": current_reward,
                        "previous_reward_std": previous_std,
                        "current_reward_std": current_std,
                    },
                )
        return control
