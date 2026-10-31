"""ms-swift registration for the TimeLens interleaved timestamp ablation."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from transformers import TrainerCallback

from swift.callbacks import callbacks_map
from swift.template import register_template
from swift.template.templates.qwen import Qwen3_5Template, QwenTemplateMeta

from positional_encoding.timelens_interleaved import TIMELENS_TEMPLATE, expand_swift_template_inputs


class Qwen35TimeLensInterleavedTemplate(Qwen3_5Template):
    """Use text timestamps plus independent image blocks instead of video M-RoPE."""

    def _swift_prepare_inputs(self, inputs):
        if inputs.videos:
            expand_swift_template_inputs(
                inputs,
                image_patch_size=int(self.processor.image_processor.patch_size),
            )
        super()._swift_prepare_inputs(inputs)


register_template(
    QwenTemplateMeta(
        TIMELENS_TEMPLATE,
        template_cls=Qwen35TimeLensInterleavedTemplate,
        default_system=None,
        thinking_prefix="<think>\n",
        non_thinking_prefix="<think>\n\n</think>\n\n",
        agent_template="qwen3_5",
        is_thinking=True,
    ),
    exist_ok=True,
)


class CopyTemporalEncodingManifest(TrainerCallback):
    """Copy the immutable experiment manifest into each saved checkpoint."""

    def __init__(self, args, trainer):
        del args, trainer

    def on_save(self, args, state, control, **kwargs):
        del kwargs
        if not state.is_world_process_zero:
            return control
        source = os.environ.get("TEMPORAL_ENCODING_CONFIG")
        if not source:
            return control
        source_path = Path(source)
        checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if source_path.is_file() and checkpoint.is_dir():
            target = checkpoint / "temporal_encoding.json"
            temporary = checkpoint / "temporal_encoding.json.tmp"
            try:
                shutil.copyfile(source_path, temporary)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        return control


callbacks_map["qwen35_temporal_manifest"] = CopyTemporalEncodingManifest
