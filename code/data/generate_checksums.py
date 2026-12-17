#!/usr/bin/env python3
"""Generate SHA-256 checksums for the core public data files."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path


CHECKSUM_FILES = (
    "DiaGNumQA_diabetes_guideline_questions_v1.json",
    "DiaGNumQA_diabetes_guideline_questions_v1.jsonl",
    "data_dictionary.csv",
    "source_registry.csv",
    "source_identifier_aliases.csv",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    return parser.parse_args()


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> None:
    args = parse_args()
    lines: list[str] = []
    for name in CHECKSUM_FILES:
        path = args.data_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        lines.append(f"{digest(path)}  {name}")

    output = args.data_dir / "dataset_checksums.sha256"
    temporary = output.with_name(f".{output.name}.tmp")
    with temporary.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")
    os.replace(temporary, output)
    print(f"wrote {len(lines)} checksums to {output}")


if __name__ == "__main__":
    main()
