#!/usr/bin/env python3
"""Build the public source registry from the manuscript's Supplementary Table 1."""

import argparse
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from dataset_schema import load_json_records
from validate_dataset import REGISTRY_FIELDS, validate_source_registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplementary-table", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    with args.supplementary_table.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != REGISTRY_FIELDS:
            parser.error("Unexpected Supplementary Table 1 header")
        rows = list(reader)
    validate_source_registry(rows, load_json_records(args.dataset))

    # Preserve the published table's encoding, quoting and line endings.
    data = args.supplementary_table.read_bytes()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(data)
        temp.chmod(0o644)
        os.replace(temp, args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Wrote {len(rows)} sources from Supplementary Table 1.")


if __name__ == "__main__":
    main()
