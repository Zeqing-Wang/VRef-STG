"""Verify VRef-STG-55K and VRef Bench against their release manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .selected import sha256_file


def _rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _safe_file(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe relative path: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise FileNotFoundError(resolved)
    return resolved


def verify(data_root: Path, bench_root: Path, *, full_media: bool = False,
           workers: int = 4) -> dict:
    data_root, bench_root = data_root.resolve(), bench_root.resolve()
    data_manifest = json.loads((data_root / "manifest.json").read_text())
    bench_manifest = json.loads((bench_root / "manifest.json").read_text())
    train = data_root / "train.jsonl"
    if sha256_file(train) != data_manifest["train_sha256"]:
        raise ValueError("55K annotation SHA256 mismatch")
    if sha256_file(data_root / data_manifest["video_durations"]) != data_manifest["video_durations_sha256"]:
        raise ValueError("55K duration index SHA256 mismatch")
    train_ids: set[str] = set()
    used_media: set[str] = set()
    negatives = 0
    for row in _rows(train):
        sample_id = row["id"]
        if sample_id in train_ids:
            raise ValueError(f"duplicate training ID: {sample_id}")
        train_ids.add(sample_id)
        negatives += row.get("metadata", {}).get("negative_sample") is True
        for message in row["messages"]:
            for part in message.get("content", []):
                kind = part.get("type")
                if kind in {"video", "image"}:
                    relative = part[kind]
                    prefix = "videos/" if kind == "video" else "references/"
                    if not relative.startswith(prefix):
                        raise ValueError(f"{sample_id}: invalid {kind} path")
                    used_media.add(relative)
    if len(train_ids) != 54_844 or negatives != 9_141:
        raise ValueError(f"training count mismatch: {len(train_ids)} rows, {negatives} negatives")

    expected_media: dict[str, tuple[int, str]] = {}
    for row in _rows(data_root / "media_sha256.jsonl"):
        relative = row["path"]
        if relative in expected_media:
            raise ValueError(f"duplicate media ledger path: {relative}")
        expected_media[relative] = (int(row["size"]), row["sha256"])
    if used_media != set(expected_media):
        raise ValueError(f"training media ledger mismatch: missing={len(used_media-set(expected_media))}, "
                         f"extra={len(set(expected_media)-used_media)}")
    if sha256_file(data_root / "media_sha256.jsonl") != data_manifest["media_ledger_sha256"]:
        raise ValueError("55K media ledger SHA256 mismatch")

    selected: dict[str, dict] = {}
    for model in ("qwen3", "qwen35"):
        path = data_root / "selected" / f"{model}.jsonl"
        selection_manifest = json.loads(path.with_suffix(".manifest.json").read_text())
        selection_sha = sha256_file(path)
        if selection_sha != data_manifest["selected_sha256"][model] or selection_sha != selection_manifest["sha256"]:
            raise ValueError(f"{model} selection SHA256 mismatch")
        ids: set[str] = set()
        order = hashlib.sha256()
        selection_media: set[str] = set()
        for row in _rows(path):
            sample_id = row["id"]
            if sample_id not in train_ids or sample_id in ids:
                raise ValueError(f"{model}: unknown or duplicate selected ID {sample_id}")
            ids.add(sample_id)
            order.update(sample_id.encode() + b"\n")
            for field, relative_field in (("video_path", "video_relative_path"),
                                          ("reference_image_path", "reference_image_relative_path")):
                if row[field] != row[relative_field] or row[field] not in used_media:
                    raise ValueError(f"{model}: invalid portable media path for {sample_id}")
                selection_media.add(row[field])
        if (len(ids) != 12_000 or len(ids) != selection_manifest["rows"]
                or len(ids) != selection_manifest["unique_ids"]
                or len(selection_media) != selection_manifest["unique_media"]
                or order.hexdigest() != data_manifest["selected_id_order_sha256"][model]
                or order.hexdigest() != selection_manifest["id_order_sha256"]):
            raise ValueError(f"{model}: selected count or order mismatch")
        selected[model] = {"rows": len(ids), "id_order_sha256": order.hexdigest()}

    bench_media: dict[str, str] = {}
    for public in ("positive", "negative"):
        path = bench_root / bench_manifest["outputs"][public]
        if sha256_file(path) != bench_manifest["output_sha256"][public]:
            raise ValueError(f"VRef Bench {public} annotation SHA256 mismatch")
        ids: set[str] = set()
        for row in _rows(path):
            if row.get("benchmark_version") != public or not row["id"].startswith(public + "__"):
                raise ValueError(f"VRef Bench {public} has an invalid split label")
            if row["id"] in ids:
                raise ValueError(f"duplicate VRef Bench {public} ID")
            ids.add(row["id"])
            for key, sha_key in (("video", "video_sha256"), ("image", "reference_sha256")):
                relative = row[key]
                expected = row["metadata"][sha_key]
                if relative in bench_media and bench_media[relative] != expected:
                    raise ValueError(f"conflicting media SHA256 for {relative}")
                bench_media[relative] = expected
        if len(ids) != 325:
            raise ValueError(f"VRef Bench {public} has {len(ids)} rows")

    def check_train(item: tuple[str, tuple[int, str]]) -> None:
        relative, (size, expected) = item
        path = _safe_file(data_root, relative)
        if path.stat().st_size != size:
            raise ValueError(f"wrong size: {relative}")
        if full_media and sha256_file(path) != expected:
            raise ValueError(f"wrong SHA256: {relative}")

    def check_bench(item: tuple[str, str]) -> None:
        relative, expected = item
        path = _safe_file(bench_root, relative)
        if full_media and sha256_file(path) != expected:
            raise ValueError(f"wrong SHA256: {relative}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, _ in enumerate(pool.map(check_train, expected_media.items()), 1):
            if index % 5000 == 0:
                print(f"55K media checked: {index}/{len(expected_media)}", flush=True)
        for _ in pool.map(check_bench, bench_media.items()):
            pass
    return {
        "status": "pass", "full_media_sha256": full_media,
        "train_rows": len(train_ids), "train_negatives": negatives,
        "train_unique_videos": sum(path.startswith("videos/") for path in expected_media),
        "train_unique_images": sum(path.startswith("references/") for path in expected_media),
        "selected": selected, "bench_rows": {"positive": 325, "negative": 325},
        "bench_unique_media": len(bench_media),
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=repo.parent / "VRef-STG-55K")
    parser.add_argument("--bench-root", type=Path, default=repo.parent / "VRef-Bench")
    parser.add_argument("--full-media", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    report = verify(args.data_root, args.bench_root, full_media=args.full_media,
                    workers=args.workers)
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
