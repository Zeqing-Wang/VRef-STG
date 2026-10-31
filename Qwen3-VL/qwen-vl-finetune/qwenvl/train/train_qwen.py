# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
import transformers
import sys
from pathlib import Path

# PyTorch 2.6 changed torch.load default to weights_only=True.  DeepSpeed
# checkpoints contain internal classes (e.g., ZeroStageEnum) that are not in
# the default allow-list, so resume-from-checkpoint fails.  Restore the old
# default for trusted local checkpoints.
if not hasattr(torch, "_gmonkey_patched_load_weights_only"):
    _orig_torch_load = torch.load

    def _torch_load_with_weights_only_false(*args, **kwargs):
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return _orig_torch_load(*args, **kwargs)

    torch.load = _torch_load_with_weights_only_false
    torch._gmonkey_patched_load_weights_only = True

# PPU may need >30 min to compile kernels on new video shape distributions.
# Extend the default process-group timeout before any distributed init.
import datetime
import torch.distributed as _dist

if not hasattr(_dist, "_gmonkey_patched_init_process_group"):
    _dist.default_pg_timeout = datetime.timedelta(seconds=14400)
    _orig_init_process_group = _dist.init_process_group

    def _init_process_group_with_long_timeout(*args, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"] = datetime.timedelta(seconds=14400)
        return _orig_init_process_group(*args, **kwargs)

    _dist.init_process_group = _init_process_group_with_long_timeout
    _dist._gmonkey_patched_init_process_group = True

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))


def _install_video_decode_patches() -> None:
    """Work around fragile video decoding backends in this environment.

    - Force transformers' `BaseVideoProcessor.fetch_videos` to use the PyAV backend
      (torchcodec native lib may be unloadable, torchvision swscaler hits EAGAIN).
    - Monkey-patch `av.open` so every video stream uses single-threaded decoding,
      which avoids swscaler "Resource temporarily unavailable" failures.
    """
    if os.environ.get("QWEN_SFT_VIDEO_PATCH", "1") != "1":
        return
    try:
        import av as _av

        _orig_av_open = _av.open

        def _av_open_single_thread(*args, **kwargs):
            container = _orig_av_open(*args, **kwargs)
            try:
                for stream in getattr(container, "streams", []):
                    if getattr(stream, "type", None) == "video":
                        try:
                            stream.thread_type = "NONE"
                            stream.thread_count = 1
                        except Exception:
                            pass
            except Exception:
                pass
            return container

        _av.open = _av_open_single_thread
    except Exception:
        pass

    try:
        from transformers import video_processing_utils as _vpu
        from transformers.video_utils import load_video as _load_video

        def _fetch_videos_pyav(self, video_url_or_urls, sample_indices_fn=None):
            if isinstance(video_url_or_urls, list):
                return list(
                    zip(
                        *[
                            _fetch_videos_pyav(self, x, sample_indices_fn=sample_indices_fn)
                            for x in video_url_or_urls
                        ]
                    )
                )
            return _load_video(
                video_url_or_urls,
                backend="pyav",
                sample_indices_fn=sample_indices_fn,
            )

        _vpu.BaseVideoProcessor.fetch_videos = _fetch_videos_pyav
    except Exception:
        pass


_install_video_decode_patches()

from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)
from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoProcessor, Trainer

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def _resolve_mm_submodules(model):
    """Return (visual, language_model, inner_model) across transformers versions.

    Qwen3-VL in newer transformers wraps `visual` / `language_model` under `model.model`,
    while older Qwen2-VL style code exposes them directly on the top-level model.
    """
    inner = getattr(model, "model", None)
    if hasattr(model, "visual"):
        visual = model.visual
    elif inner is not None and hasattr(inner, "visual"):
        visual = inner.visual
    else:
        raise AttributeError("Cannot locate 'visual' submodule on model")

    if hasattr(model, "language_model"):
        language_model = model.language_model
    elif inner is not None and hasattr(inner, "language_model"):
        language_model = inner.language_model
    else:
        raise AttributeError("Cannot locate 'language_model' submodule on model")

    return visual, language_model, inner


def set_model(model_args, model):
    visual, language_model, _ = _resolve_mm_submodules(model)

    for p in visual.parameters():
        p.requires_grad = bool(model_args.tune_mm_vision)

    merger = getattr(visual, "merger", None)
    if merger is not None:
        for p in merger.parameters():
            p.requires_grad = bool(model_args.tune_mm_mlp)

    for p in language_model.parameters():
        p.requires_grad = bool(model_args.tune_mm_llm)
    if hasattr(model, "lm_head"):
        model.lm_head.requires_grad = bool(model_args.tune_mm_llm)


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    model_name = Path(model_args.model_name_or_path.rstrip("/")).name.lower()
    is_qwen3_moe = "qwen3" in model_args.model_name_or_path.lower() and (
        "moe" in model_name or "a3b" in model_name or "30a" in model_name
    )

    if is_qwen3_moe:
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen3" in model_args.model_name_or_path.lower():
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen2.5" in model_args.model_name_or_path.lower():
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2.5vl"
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2vl"

    print(f'the initlized model is {model_args.model_name_or_path} the class is {model.__class__.__name__}')
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
    )

    if data_args.data_flatten or data_args.data_packing:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        print("LoRA enabled")

        for p in model.parameters():
            p.requires_grad = False

        lora_config = LoraConfig(
            r=training_args.lora_r or 64,
            lora_alpha=training_args.lora_alpha or 128,
            lora_dropout=training_args.lora_dropout or 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen 的 attention 线性层
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
    else:
        set_model(model_args, model)

        if training_args.local_rank in (-1, 0):
            visual, _, inner = _resolve_mm_submodules(model)
            if hasattr(visual, "print_trainable_parameters"):
                visual.print_trainable_parameters()
            target = inner if inner is not None else model
            if hasattr(target, "print_trainable_parameters"):
                target.print_trainable_parameters()
    
    data_module = make_supervised_data_module(processor, data_args=data_args)

    # Wrap the raw dataset so each sample carries its original index.  This lets
    # us log exactly which sample each rank is processing when a hang occurs.
    class IndexedDataset(torch.utils.data.Dataset):
        def __init__(self, dataset):
            self.dataset = dataset

        def __getattr__(self, name):
            return getattr(self.dataset, name)

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            sample = self.dataset[idx]
            sample["index"] = idx
            return sample

    # Optional debug hook: log every batch info before forward so we know
    # which sample crashes if training dies at a specific step.
    class Qwen3VLTrainer(Trainer):
        def training_step(self, model, inputs, num_items_in_batch=None):
            step = self.state.global_step
            indices = inputs.pop("indices", None)
            has_video = inputs.get("pixel_values_videos") is not None
            has_image = inputs.get("pixel_values") is not None
            idx = int(indices.item()) if indices is not None else -1

            if os.environ.get("QWEN_DEBUG_LOG_BATCH") == "1":
                seq_len = inputs.get("input_ids").shape[1] if inputs.get("input_ids") is not None else 0
                print(
                    f"[BATCH-LOG] rank={self.args.process_index} step={step} idx={idx} "
                    f"seq_len={seq_len} has_video={has_video} has_image={has_image}",
                    flush=True,
                )

            # Safety net: when the modality-homogeneous sampler is supposed to be
            # active, explicitly verify that all ranks in this micro-batch see the
            # same modality signature.  If the sampler has a bug, fail fast with a
            # clear message instead of hanging for hours inside ZeRO-3 all-gather.
            if (
                os.environ.get("QWEN_MODALITY_HOMOGENEOUS_BATCHES") == "1"
                and self.args.world_size > 1
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
            ):
                # Inputs may still be on CPU at this point (DeepSpeed offloading),
                # so place the small signature tensor on the rank's CUDA device.
                local_rank = int(os.environ.get("LOCAL_RANK", self.args.process_index))
                device = torch.device("cuda", local_rank)
                sig = torch.tensor(
                    [int(has_image), int(has_video)], dtype=torch.long, device=device
                )
                gathered = [torch.zeros_like(sig) for _ in range(self.args.world_size)]
                torch.distributed.all_gather(gathered, sig)
                gathered_sigs = {tuple(t.cpu().tolist()) for t in gathered}
                if len(gathered_sigs) != 1:
                    raise RuntimeError(
                        f"[MODALITY-MISMATCH] step={step} rank={self.args.process_index} "
                        f"idx={idx} signatures across ranks={sorted(gathered_sigs)}"
                    )

            return super().training_step(model, inputs, num_items_in_batch)

        def get_train_dataloader(self):
            # Opt-in modality-homogeneous sampler to avoid ZeRO-3 deadlock when
            # different ranks process different Qwen3-VL forward branches in the
            # same micro-batch.  Mixed-modality gradients are still accumulated
            # across the gradient_accumulation_steps window.
            if os.environ.get("QWEN_MODALITY_HOMOGENEOUS_BATCHES") != "1":
                return super().get_train_dataloader()

            train_dataset = self.train_dataset

            # Packing / flattening merges multiple raw samples, so we cannot
            # guarantee per-micro-batch modality homogeneity from indices alone.
            data_args = getattr(train_dataset, "data_args", None)
            if data_args is not None and (data_args.data_flatten or data_args.data_packing):
                return super().get_train_dataloader()

            from qwenvl.data.modality_sampler import ModalityHomogeneousSampler
            if not ModalityHomogeneousSampler.is_mixed_modality(train_dataset):
                return super().get_train_dataloader()

            sampler = ModalityHomogeneousSampler(
                train_dataset,
                num_replicas=self.args.world_size,
                rank=self.args.process_index,
                seed=self.args.seed,
                grad_accum_steps=self.args.gradient_accumulation_steps,
            )
            print(
                f"[MODALITY-SAMPLER] rank={self.args.process_index}: "
                f"groups={sampler.group_names} "
                f"num_micro_batches={len(sampler)} "
                f"grad_accum_steps={sampler.grad_accum_steps} "
                f"per_device_batch_size={self._train_batch_size}",
                flush=True,
            )

            # Wrap dataset so each sample carries its original index; wrap collator
            # so the index flows into training_step for debugging hangs.
            indexed_train_dataset = IndexedDataset(train_dataset)
            original_collator = self.data_collator

            def collator_with_indices(instances):
                batch = original_collator(instances)
                batch["indices"] = torch.tensor(
                    [instance["index"] for instance in instances],
                    dtype=torch.long,
                )
                return batch

            return torch.utils.data.DataLoader(
                indexed_train_dataset,
                batch_size=self._train_batch_size,
                sampler=sampler,
                collate_fn=collator_with_indices,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
                drop_last=self.args.dataloader_drop_last,
                persistent_workers=self.args.dataloader_persistent_workers,
            )

    trainer_cls = Qwen3VLTrainer

    trainer = trainer_cls(
        model=model, processing_class=tokenizer, args=training_args, **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    
    processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    import os

    train(attn_implementation=os.environ.get("QWEN_SFT_ATTN", "flash_attention_2"))
