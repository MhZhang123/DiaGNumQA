#!/usr/bin/env python3
"""Validate that public JSON and JSONL files contain identical records."""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset_schema import (
    DatasetValidationError,
    atomic_write_json,
    atomic_write_jsonl,
    load_json_records,
    load_jsonl_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True, type=Path)
    parser.add_argument("--input-jsonl", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    json_records = load_json_records(args.input_json)
    jsonl_records = load_jsonl_records(args.input_jsonl)
    if json_records != jsonl_records:
        raise DatasetValidationError("input JSON and JSONL records differ")

    for index, record in enumerate(json_records):
        if not isinstance(record, dict) or "content" in record:
            raise DatasetValidationError(
                f"record {index}: must be a public object without content"
            )

    atomic_write_json(args.output_json, json_records)
    atomic_write_jsonl(args.output_jsonl, jsonl_records)
    print(f"exported {len(json_records)} identical records")


if __name__ == "__main__":
    main()
