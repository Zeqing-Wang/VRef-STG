"""Modality-homogeneous distributed sampler for ZeRO-3 mixed-modality training.

Qwen3-VL's forward takes different conditional branches depending on whether
``pixel_values`` (image) and/or ``pixel_values_videos`` (video) are present.
Under DeepSpeed ZeRO-3, all ranks must issue the same collective communication
sequence during a single forward pass.  If one rank processes an image+video
sample while another processes a video-only sample, their all-gather sequences
on the shared visual encoder diverge and the training hangs.

This sampler guarantees that every **global micro-batch** (across all ranks) is
modality-homogeneous, while still allowing different modalities to appear inside
a single gradient-accumulation window.  An optimizer step therefore receives
gradients from multiple modalities, preserving the benefit of mixed training.

The sampler is opt-in via the environment variable
``QWEN_MODALITY_HOMOGENEOUS_BATCHES=1``.  When the variable is unset or the
dataset is single-modality, the default HF ``DistributedSampler`` is used.

Current limitations (acceptable for the TG-only bug scenario):
- Designed for ``per_device_train_batch_size=1``.  Larger per-device batches
  would require a ``BatchSampler`` implementation.
- Not used when ``data_packing`` / ``data_flatten`` is enabled.
"""

import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Sampler


class ModalityHomogeneousSampler(Sampler):
    """Distributed sampler yielding per-rank indices so that each global
    micro-batch contains exactly one modality signature across all ranks.

    A "modality signature" is ``(has_image, has_video)`` derived from the raw
    dataset annotations.  Samples with the same signature trigger the same
    Qwen3-VL forward branches.
    """

    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        grad_accum_steps: int = 1,
    ):
        if num_replicas is None:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                num_replicas = torch.distributed.get_world_size()
            else:
                num_replicas = 1
        if rank is None:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()
            else:
                rank = 0

        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.grad_accum_steps = max(1, grad_accum_steps)
        self.epoch = 0

        list_data_dict = getattr(dataset, "list_data_dict", dataset)
        if not isinstance(list_data_dict, (list, tuple)):
            raise ValueError(
                "ModalityHomogeneousSampler expects dataset.list_data_dict to be a list of raw annotations"
            )

        # Group indices by modality signature.
        self.groups: Dict[Tuple[bool, bool], List[int]] = defaultdict(list)
        for idx, sample in enumerate(list_data_dict):
            has_image = bool(sample.get("image"))
            has_video = bool(sample.get("video"))
            self.groups[(has_image, has_video)].append(idx)

        self.group_names = sorted(self.groups.keys())
        if len(self.group_names) < 2:
            raise ValueError(
                "ModalityHomogeneousSampler requires a mixed-modality dataset, "
                f"but only found signatures: {self.group_names}"
            )

        # Number of global micro-batches each group needs to consume its samples.
        self.group_batches: Dict[Tuple[bool, bool], int] = {
            sig: math.ceil(len(indices) / self.num_replicas)
            for sig, indices in self.groups.items()
        }
        self.num_micro_batches = sum(self.group_batches.values())
        self.num_optimizer_steps = math.ceil(
            self.num_micro_batches / self.grad_accum_steps
        )

        # Each rank yields one index per micro-batch.
        self.num_samples = self.num_micro_batches

    @classmethod
    def is_mixed_modality(cls, dataset) -> bool:
        """Return True iff the dataset contains more than one modality signature."""
        list_data_dict = getattr(dataset, "list_data_dict", dataset)
        if not isinstance(list_data_dict, (list, tuple)) or len(list_data_dict) == 0:
            return False
        signatures = set()
        for sample in list_data_dict:
            sig = (bool(sample.get("image")), bool(sample.get("video")))
            signatures.add(sig)
            if len(signatures) > 1:
                return True
        return False

    def _shuffle(self, indices: List[int]) -> List[int]:
        if not self.shuffle:
            return list(indices)
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        perm = torch.randperm(len(indices), generator=g).tolist()
        return [indices[i] for i in perm]

    def _build_schedule(self) -> List[Tuple[bool, bool]]:
        """Build a schedule of group names of length ``num_micro_batches``.

        Greedy round-robin: at each slot prefer the group with the most remaining
        batches and the longest time since last use.  This keeps modalities
        interleaved (mixing within grad_accum windows) while respecting each
        group's required batch count.
        """
        remaining = {sig: self.group_batches[sig] for sig in self.group_names}
        last_used = {sig: -len(self.group_names) for sig in self.group_names}
        schedule = []
        for micro_idx in range(self.num_micro_batches):
            candidates = [sig for sig in self.group_names if remaining[sig] > 0]
            # Prefer more remaining, then least recently used.
            candidates.sort(key=lambda sig: (-remaining[sig], last_used[sig]))
            sig = candidates[0]
            schedule.append(sig)
            remaining[sig] -= 1
            last_used[sig] = micro_idx
        return schedule

    def __iter__(self):
        # Shuffle each group independently and pad to an integer number of
        # world-size micro-batches by repeating the group's own indices.
        padded: Dict[Tuple[bool, bool], List[int]] = {}
        pointers: Dict[Tuple[bool, bool], int] = {sig: 0 for sig in self.group_names}
        for sig, indices in self.groups.items():
            shuffled = self._shuffle(indices)
            target_len = self.group_batches[sig] * self.num_replicas
            if len(shuffled) < target_len:
                repeats = (target_len // len(shuffled)) + 1
                shuffled = (shuffled * repeats)[:target_len]
            else:
                shuffled = shuffled[:target_len]
            padded[sig] = shuffled

        schedule = self._build_schedule()

        for micro_idx, sig in enumerate(schedule):
            start = pointers[sig]
            end = start + self.num_replicas
            batch_indices = padded[sig][start:end]
            pointers[sig] = end
            # Each rank consumes its own slot in the global micro-batch.
            selected = batch_indices[self.rank]
            if micro_idx < 4 and os.environ.get("QWEN_DEBUG_LOG_BATCH") == "1":
                print(
                    f"[SAMPLER-DEBUG] rank={self.rank} micro={micro_idx} "
                    f"sig={sig} batch_indices={batch_indices} selected={selected}",
                    flush=True,
                )
            yield selected

    def __len__(self) -> int:
        return self.num_micro_batches

    def set_epoch(self, epoch: int):
        self.epoch = epoch
