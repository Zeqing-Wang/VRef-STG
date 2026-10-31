"""ms-swift callback that guarantees a durable checkpoint at the final step."""

from transformers import TrainerCallback

from swift.callbacks import callbacks_map


class SaveFinalCheckpoint(TrainerCallback):
    def __init__(self, args, trainer):
        del args, trainer

    def on_step_end(self, args, state, control, **kwargs):
        del args, kwargs
        if state.max_steps > 0 and state.global_step >= state.max_steps:
            control.should_save = True
        return control


callbacks_map["qwen35_save_final"] = SaveFinalCheckpoint
