"""Model/config/processor loader for TimeLens-8B (Qwen3 only)."""

from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor


def _validate_model_path(model_path: str) -> None:
    model_path_lower = model_path.lower()
    if "qwen3" not in model_path_lower and "timelens-8b" not in model_path_lower:
        raise ValueError(
            f"Only Qwen3-VL/TimeLens-8B is supported, got model_path={model_path!r}."
        )


def get_model_class(model_path: str):
    _validate_model_path(model_path)
    return AutoModelForImageTextToText


def get_config_class(model_path: str):
    _validate_model_path(model_path)
    return AutoConfig


def get_processor_class(model_path: str):
    _validate_model_path(model_path)
    return AutoProcessor


def normalize_qwen3_config(config):
    """Bridge Transformers 5.x-saved RoPE metadata to TimeLens 4.57."""
    if getattr(config, "model_type", None) in {"qwen3_5", "qwen3_5_moe"}:
        return config
    text_config = getattr(config, "text_config", None)
    if text_config is None or getattr(text_config, "rope_scaling", None) is not None:
        return config
    rope_parameters = getattr(text_config, "rope_parameters", None)
    if isinstance(rope_parameters, dict):
        text_config.rope_scaling = {
            key: value
            for key, value in rope_parameters.items()
            if key != "rope_theta"
        }
        if "rope_theta" in rope_parameters:
            text_config.rope_theta = float(rope_parameters["rope_theta"])
    return config
