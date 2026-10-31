"""Make the published RLVR selection portable, then materialize local paths."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert(source: Path, output: Path, data_root: Path, mode: str) -> dict:
    """Keep row order and all selection fields; change only the two active paths."""
    root = data_root.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    seen: set[str] = set()
    ids = hashlib.sha256()
    checked_media: set[str] = set()
    count = 0
    try:
        with source.open(encoding="utf-8") as reader, temporary.open("w", encoding="utf-8") as writer:
            for count, line in enumerate(reader, 1):
                row = json.loads(line)
                sample_id = row.get("id")
                if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                    raise ValueError(f"line {count}: missing or duplicate ID")
                seen.add(sample_id)
                ids.update(sample_id.encode("utf-8") + b"\n")
                for field, relative_field, prefix in (
                    ("video_path", "video_relative_path", "videos"),
                    ("reference_image_path", "reference_image_relative_path", "references"),
                ):
                    relative = row.get(relative_field)
                    if not isinstance(relative, str):
                        raise ValueError(f"{sample_id}: missing {relative_field}")
                    supplied = Path(relative)
                    if supplied.is_absolute() or ".." in supplied.parts or not supplied.parts or supplied.parts[0] != prefix:
                        raise ValueError(f"{sample_id}: unsafe {relative_field}: {relative}")
                    path = (root / supplied).resolve()
                    if not path.is_relative_to(root) or not path.is_file():
                        raise FileNotFoundError(f"{sample_id}: missing media {path}")
                    checked_media.add(relative)
                    row[field] = relative if mode == "portable" else str(path)
                writer.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        if count != 12_000:
            raise ValueError(f"expected 12000 rows, found {count}")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "mode": mode,
        "rows": count,
        "unique_ids": len(seen),
        "id_order_sha256": ids.hexdigest(),
        "unique_media": len(checked_media),
        "input_sha256": sha256_file(source),
        "output_sha256": sha256_file(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("portable", "materialize"), required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.input, args.output, args.data_root, args.mode), indent=2))


if __name__ == "__main__":
    main()
