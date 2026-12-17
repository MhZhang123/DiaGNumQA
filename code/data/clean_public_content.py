#!/usr/bin/env python3
"""Create the public JSON/JSONL records by removing internal source content."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from dataset_schema import (
    DatasetValidationError,
    atomic_write_json,
    atomic_write_jsonl,
    canonicalize_source_record,
    load_json_records,
    normalize_context,
    validate_public_record,
)


EXPECTED_RECORD_COUNT = 1232


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--source-registry", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_records = load_json_records(args.input)
    if len(source_records) != EXPECTED_RECORD_COUNT:
        raise DatasetValidationError(
            f"expected {EXPECTED_RECORD_COUNT} source records, got {len(source_records)}"
        )

    registry_titles: dict[str, str] = {}
    source_aliases: dict[str, str] = {}
    if args.source_registry:
        with args.source_registry.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                registry_titles[row["DOI/URL"]] = row["Guideline/Document title"]
        aliases_path = args.source_registry.with_name("source_identifier_aliases.csv")
        if aliases_path.is_file():
            with aliases_path.open(encoding="utf-8-sig", newline="") as stream:
                source_aliases = {
                    row["source_url"]: row["DOI/URL"] for row in csv.DictReader(stream)
                }

    public_records = []
    for index, record in enumerate(source_records):
        public_record = canonicalize_source_record(
            record,
            index,
            validate_context=False,
        )
        source_id = public_record["DOI/URL"]
        public_record["DOI/URL"] = source_aliases.get(source_id, source_id)
        if args.source_registry and public_record["DOI/URL"] not in registry_titles:
            raise ValueError(f"Unregistered source for {public_record['question_id']}")
        public_record["context"] = normalize_context(
            public_record["context"],
            registry_titles.get(public_record["DOI/URL"]),
        )
        validate_public_record(public_record, index)
        public_records.append(public_record)
    ids = [record["question_id"] for record in public_records]
    duplicates = [item for item, count in Counter(ids).items() if count > 1]
    if duplicates:
        raise DatasetValidationError(f"duplicate question_id values: {duplicates[:10]}")

    atomic_write_json(args.output_json, public_records)
    atomic_write_jsonl(args.output_jsonl, public_records)
    print(f"wrote {len(public_records)} records to {args.output_json} and {args.output_jsonl}")


if __name__ == "__main__":
    main()
