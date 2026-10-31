"""Static and processor-level preflight for the VREF RLVR run."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from collections import Counter
from pathlib import Path
from types import SimpleNamespace


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--durations-csv", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--canonical-output")
    parser.add_argument("--expected-size", type=int, default=45703)
    parser.add_argument("--processor-smoke", action="store_true")
    parser.add_argument("--skip-model-hash", action="store_true")
    parser.add_argument(
        "--position-encoding-mode",
        choices=("native_mrope", "timelens_interleaved"),
        default="native_mrope",
    )
    parser.add_argument("--temporal-encoding-config")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=448)
    parser.add_argument("--total-tokens", type=int, default=14336)
    return parser.parse_args()


def _validate_temporal_config(args):
    if not args.temporal_encoding_config:
        if args.position_encoding_mode != "native_mrope":
            raise ValueError("--temporal-encoding-config is required for a non-native encoding mode")
        return None
    from positional_encoding.temporal_config import load_manifest

    manifest = load_manifest(args.temporal_encoding_config)
    expected = {
        "position_encoding_mode": args.position_encoding_mode,
        "fps": args.fps,
        "min_frames": args.min_frames,
        "max_frames": args.max_frames,
        "video_total_token_num": args.total_tokens,
    }
    actual = {
        "position_encoding_mode": manifest["position_encoding_mode"],
        "fps": manifest["sampling"]["fps"],
        "min_frames": manifest["sampling"]["min_frames"],
        "max_frames": manifest["sampling"]["max_frames"],
        "video_total_token_num": manifest["sampling"]["video_total_token_num"],
    }
    if actual != expected:
        raise ValueError(f"SFT/RLVR temporal encoding mismatch: expected {expected}, manifest has {actual}")
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def model_artifact_hashes(model_path: str | Path, include_weights: bool = True):
    root = Path(model_path)
    names = ["config.json", "tokenizer_config.json"]
    # GenerationConfig can be derived from the model config. Some official
    # Qwen3.5 checkpoints therefore do not ship this optional file.
    if (root / "generation_config.json").is_file():
        names.append("generation_config.json")
    if (root / "processor_config.json").is_file():
        names.append("processor_config.json")
    else:
        names.extend(["preprocessor_config.json", "video_preprocessor_config.json"])
    if include_weights:
        if (root / "model.safetensors").is_file():
            names.append("model.safetensors")
        elif (root / "model.safetensors.index.json").is_file():
            index_name = "model.safetensors.index.json"
            index = json.loads((root / index_name).read_text(encoding="utf-8"))
            shards = sorted(set(index.get("weight_map", {}).values()))
            if not shards:
                raise ValueError(f"weight index contains no shards: {root / index_name}")
            names.extend([index_name, *shards])
        else:
            raise FileNotFoundError(f"model weights are missing under {root}")
    result = {}
    for name in names:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"required model artifact is missing: {path}")
        result[name] = {"size": path.stat().st_size, "sha256": _sha256(path)}
    return result


def _package_versions():
    versions = {"python": platform.python_version()}
    for name in ("torch", "transformers", "trl", "deepspeed", "peft", "qwen-vl-utils", "nncore"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main():
    args = parse_args()
    temporal_manifest = _validate_temporal_config(args)
    from transformers import AutoConfig, AutoProcessor

    from training.data.vref import build_vref_messages
    from training.model_loader import normalize_qwen3_config
    from training.vref.schema import load_vref_annotations

    annotations = load_vref_annotations(
        args.data_path,
        args.durations_csv,
        data_root=args.data_root,
        require_media=True,
    )
    if len(annotations) != args.expected_size:
        raise ValueError(f"expected {args.expected_size} rows, found {len(annotations)}")
    if args.canonical_output:
        canonical_path = Path(args.canonical_output)
        canonical_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = canonical_path.with_suffix(canonical_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for annotation in annotations:
                handle.write(json.dumps(annotation, ensure_ascii=False) + "\n")
        os.replace(temporary, canonical_path)

    config = normalize_qwen3_config(
        AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    )
    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        extra_special_tokens={},
    )
    processor_smoke = None
    if args.processor_smoke:
        from qwen_vl_utils import process_vision_info

        sample = min(annotations, key=lambda row: (row["duration"], row["id"]))
        data_args = SimpleNamespace(
            min_tokens=64,
            total_tokens=args.total_tokens,
            fps=args.fps,
            fps_min_frames=args.min_frames,
            fps_max_frames=args.max_frames,
            image_min_pixels=16 * 28 * 28,
            image_max_pixels=576 * 28 * 28,
        )
        messages = build_vref_messages(sample, data_args)
        temporal_audits = []
        if args.position_encoding_mode == "timelens_interleaved":
            from positional_encoding.timelens_interleaved import expand_openai_messages

            messages, temporal_audits = expand_openai_messages(
                messages,
                image_patch_size=16,
                total_tokens=args.total_tokens,
            )
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(
            messages,
            image_patch_size=16,
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        if videos is not None:
            videos, video_metadata = zip(*videos)
            videos, video_metadata = list(videos), list(video_metadata)
        else:
            video_metadata = None
        encoded = processor(
            text=[text],
            images=images,
            videos=videos,
            video_metadata=video_metadata,
            return_tensors="pt",
            do_resize=False,
            **video_kwargs,
        )
        if args.position_encoding_mode == "timelens_interleaved":
            required = {"input_ids", "pixel_values", "image_grid_thw"}
            unexpected = {
                name for name in ("pixel_values_videos", "video_grid_thw")
                if name in encoded and encoded[name] is not None
            }
            if unexpected:
                raise RuntimeError(f"interleaved processor smoke retained video tensors: {sorted(unexpected)}")
        else:
            required = {"input_ids", "pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"}
        missing = sorted(required - set(encoded))
        if missing:
            raise RuntimeError(f"processor smoke is missing multimodal tensors: {missing}")
        processor_smoke = {
            "sample_id": sample["id"],
            "duration": sample["duration"],
            "input_tokens": int(encoded["input_ids"].shape[-1]),
            "image_grid_thw": encoded["image_grid_thw"].tolist(),
            "video_grid_thw": (
                encoded["video_grid_thw"].tolist() if "video_grid_thw" in encoded else None
            ),
            "position_encoding_mode": args.position_encoding_mode,
            "temporal_encoding_fingerprint": (
                temporal_manifest["fingerprint"] if temporal_manifest is not None else None
            ),
            "temporal_encoding_audit": temporal_audits,
        }

    report = {
        "status": "pass",
        "data_path": str(Path(args.data_path).resolve()),
        "durations_csv": str(Path(args.durations_csv).resolve()),
        "model_path": str(Path(args.model_path).resolve()),
        "row_count": len(annotations),
        "unique_ids": len({row["id"] for row in annotations}),
        "unique_videos": len({row["video_path"] for row in annotations}),
        "source_counts": dict(sorted(Counter(row["source"] for row in annotations).items())),
        "answer_type_counts": dict(
            sorted(Counter(row["answer_type"] for row in annotations).items())
        ),
        "samples_over_500_seconds": sum(row["duration"] > 500 for row in annotations),
        "unique_videos_over_500_seconds": len(
            {row["video_path"] for row in annotations if row["duration"] > 500}
        ),
        "canonical_output": str(Path(args.canonical_output).resolve()) if args.canonical_output else None,
        "minimum_duration": min(row["duration"] for row in annotations),
        "maximum_duration": max(row["duration"] for row in annotations),
        "model_type": getattr(config, "model_type", None),
        "processor_class": type(processor).__name__,
        "position_encoding_mode": args.position_encoding_mode,
        "temporal_encoding_fingerprint": (
            temporal_manifest["fingerprint"] if temporal_manifest is not None else None
        ),
        "video_sampling": {
            "fps": args.fps,
            "min_frames": args.min_frames,
            "max_frames": args.max_frames,
            "video_total_token_num": args.total_tokens,
        },
        "processor_smoke": processor_smoke,
        "environment": _package_versions(),
        "model_artifacts": model_artifact_hashes(args.model_path, not args.skip_model_hash),
    }
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
