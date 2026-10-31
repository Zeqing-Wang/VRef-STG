"""Initialize SwanLab before the Transformers 4.57 callback checks for a run."""

import os


def initialize_swanlab_run(trainer):
    if "swanlab" not in (trainer.args.report_to or []) or not trainer.is_world_process_zero():
        return

    import swanlab

    if hasattr(swanlab, "has_run"):
        active = swanlab.has_run()
    else:
        try:
            active = swanlab.get_run() is not None
        except RuntimeError as exc:
            if "No active Run" not in str(exc):
                raise
            active = False

    if not active:
        # SwanLab 0.10 treats SWANLAB_PROJECT as a structured Settings field
        # before init() can apply its project argument.
        project = os.environ.pop("SWANLAB_PROJECT", None)
        swanlab.init(
            project=project,
            experiment_name=trainer.args.run_name,
            log_dir=os.environ.get("SWANLAB_LOG_DIR"),
            mode=os.environ.get("SWANLAB_MODE"),
        )
