"""Runtime compatibility patches for the pinned Qwen3.5 training stack."""

from __future__ import annotations

from io import BytesIO
import importlib.util
import os
from pathlib import Path
import sys
import warnings

import torch


_INT32_MAX = (1 << 31) - 1
_VIDEO_SUFFIXES = {
    ".3g2",
    ".3gp",
    ".avi",
    ".flv",
    ".m2ts",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".mts",
    ".ts",
    ".webm",
    ".wmv",
}
_DEEPSPEED_STATE_SUFFIXES = ("_optim_states.pt", "_model_states.pt")


def _patch_disabled_vllm_discovery() -> None:
    """Hide incompatible system vLLM for explicit non-vLLM RL runs."""
    if os.environ.get("QWEN35_DISABLE_VLLM") != "1":
        return

    class _BlockedVllmFinder:
        _qwen35_vllm_blocker = True

        @staticmethod
        def find_spec(fullname, path=None, target=None):
            if fullname == "vllm" or fullname.startswith("vllm."):
                raise ModuleNotFoundError(
                    "vLLM is intentionally disabled for the Qwen3.5 non-vLLM RLVR path",
                    name=fullname,
                )
            return None

    if not any(getattr(finder, "_qwen35_vllm_blocker", False) for finder in sys.meta_path):
        # Returning None would let the following path finder import vLLM. Raising
        # ModuleNotFoundError makes optional `try: import vllm` blocks take their
        # supported non-vLLM branch.
        sys.meta_path.insert(0, _BlockedVllmFinder())

    original_find_spec = importlib.util.find_spec
    if getattr(original_find_spec, "_qwen35_vllm_hidden", False):
        return

    def compatible_find_spec(name, *args, **kwargs):
        if name == "vllm" or name.startswith("vllm."):
            return None
        return original_find_spec(name, *args, **kwargs)

    compatible_find_spec._qwen35_vllm_hidden = True
    importlib.util.find_spec = compatible_find_spec


def _large_local_video_path(source):
    """Return a local video path when loading it into BytesIO would overflow."""
    if not isinstance(source, (str, os.PathLike)):
        return None
    source_path = Path(source).expanduser()
    try:
        if source_path.suffix.lower() not in _VIDEO_SUFFIXES:
            return None
        if not source_path.is_file() or source_path.stat().st_size <= _INT32_MAX:
            return None
    except OSError:
        return None
    return str(source_path)


def _patch_swift_large_local_video_loading() -> None:
    """Keep >2 GiB local videos as paths instead of copying them into BytesIO."""
    import swift.template as swift_template

    original_load_file = swift_template.load_file
    if getattr(original_load_file, "_qwen35_large_video_compatible", False):
        return

    def compatible_load_file(source):
        video_path = _large_local_video_path(source)
        if video_path is not None:
            return video_path
        return original_load_file(source)

    compatible_load_file._qwen35_large_video_compatible = True
    swift_template.load_file = compatible_load_file


def _trusted_deepspeed_checkpoint_file(source):
    """Identify DeepSpeed state files below the explicitly requested resume root."""
    resume_root = os.environ.get("RESUME_FROM_CHECKPOINT")
    if not resume_root or not isinstance(source, (str, os.PathLike)):
        return False
    source_path = Path(source).expanduser().resolve(strict=False)
    root_path = Path(resume_root).expanduser().resolve(strict=False)
    try:
        source_path.relative_to(root_path)
    except ValueError:
        return False
    return source_path.name.endswith(_DEEPSPEED_STATE_SUFFIXES)


def _patch_trusted_deepspeed_checkpoint_loading() -> None:
    """Restore local ZeRO checkpoints written before PyTorch 2.6's new default."""
    original_load = torch.load
    if getattr(original_load, "_qwen35_deepspeed_resume_compatible", False):
        return

    def compatible_load(source, *args, **kwargs):
        if kwargs.get("weights_only") is None and _trusted_deepspeed_checkpoint_file(source):
            # RESUME_FROM_CHECKPOINT is an explicit trust decision for our local,
            # self-generated DeepSpeed shards. Do not relax loading elsewhere.
            kwargs["weights_only"] = False
        return original_load(source, *args, **kwargs)

    compatible_load._qwen35_deepspeed_resume_compatible = True
    torch.load = compatible_load


def _rescale_indices_to_end(indices, safe_end):
    """Keep a uniform full-range grid while moving an invalid tail inward."""
    if not indices:
        return indices
    start = int(indices[0])
    original_end = int(indices[-1])
    safe_end = max(start, int(safe_end))
    if original_end <= start:
        return [start for _ in indices]
    scale = (safe_end - start) / (original_end - start)
    return [round(start + (int(index) - start) * scale) for index in indices]


def _patch_torchcodec_bytesio() -> None:
    import torchcodec.decoders as decoders

    VideoDecoder = decoders.VideoDecoder

    # datasets 4.8.4 imports both decoder classes for isinstance checks, while
    # TorchCodec 0.2.0 predates AudioDecoder. VREF has no audio payloads.
    if not hasattr(decoders, "AudioDecoder"):
        class AudioDecoder:
            def __new__(cls, *args, **kwargs):
                raise TypeError("AudioDecoder is unavailable in TorchCodec 0.2.0")

        AudioDecoder.__module__ = decoders.__name__
        decoders.AudioDecoder = AudioDecoder

    if getattr(VideoDecoder, "_qwen35_bytesio_compatible", False):
        return

    original_init = VideoDecoder.__init__
    original_get_frames_at = VideoDecoder.get_frames_at

    def compatible_init(self, source, *args, **kwargs):
        # ms-swift 4.5.2 wraps local videos in BytesIO before dispatching to
        # qwen-vl-utils. TorchCodec 0.2.0 accepts an encoded uint8 tensor.
        if isinstance(source, BytesIO):
            source_buffer = bytearray(source.getbuffer())
            source = torch.frombuffer(source_buffer, dtype=torch.uint8)
            self._qwen35_source_buffer = source_buffer
        original_init(self, source, *args, **kwargs)

    VideoDecoder.__init__ = compatible_init

    def compatible_get_frames_at(self, indices):
        try:
            return original_get_frames_at(self, indices)
        except Exception as error:
            # Some MP4 containers over-report num_frames by a small tail. The
            # stock qwen-vl-utils handler falls back to torchvision, which
            # sequentially decodes multi-hour videos. Retry near the real end
            # while preserving a uniform grid over the decodable duration.
            if "no more frames left to decode" not in str(error).lower() or not indices:
                raise
            original_end = int(indices[-1])
            for tail_offset in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
                retry_indices = _rescale_indices_to_end(indices, original_end - tail_offset)
                try:
                    result = original_get_frames_at(self, retry_indices)
                except Exception as retry_error:
                    if "no more frames left to decode" in str(retry_error).lower():
                        continue
                    raise
                warnings.warn(
                    "TorchCodec container frame count exceeded the decodable tail; "
                    f"sampled uniformly through frame {retry_indices[-1]} instead of {original_end}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return result
            raise

    VideoDecoder.get_frames_at = compatible_get_frames_at
    VideoDecoder._qwen35_bytesio_compatible = True


if Path(sys.argv[0]).name not in {"pip", "pip3", "pip3.12"}:
    _patch_disabled_vllm_discovery()
    _patch_swift_large_local_video_loading()
    _patch_trusted_deepspeed_checkpoint_loading()
    if importlib.util.find_spec("torchcodec") is not None:
        _patch_torchcodec_bytesio()
