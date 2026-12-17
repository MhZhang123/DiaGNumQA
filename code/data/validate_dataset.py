#!/usr/bin/env python3
"""Validate schema, content removal, registry linkage, and cross-file consistency."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from dataset_schema import (
    DatasetValidationError,
    EXPECTED_REGIONS,
    EXPECTED_STAGES,
    PUBLIC_FIELDS,
    load_json_records,
    load_jsonl_records,
    validate_public_record,
)


EXPECTED_RECORD_COUNT = 1232
EXPECTED_SOURCE_COUNT = 54
REGISTRY_FIELDS = ["Rank", "Guideline/Document title", "Region", "Year", "DOI/URL", "Question count"]
FORBIDDEN_TAGS = re.compile(r"<(table|tr|td|th)\b", re.IGNORECASE)
MINIMAL_CONTEXT_PATTERN = re.compile(
    r"^.+\s\|\s[A-Za-z]+\d{3}[A-Za-z0-9]*$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    import csv

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    return fields, rows


def verify_checksums(data_dir: Path) -> list[dict[str, str]]:
    checksum_path = data_dir / "dataset_checksums.sha256"
    entries: list[dict[str, str]] = []
    for line in checksum_path.read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        path = data_dir / name
        hasher = hashlib.sha256(path.read_bytes()).hexdigest()
        if hasher != digest:
            raise DatasetValidationError(f"checksum mismatch for {name}")
        entries.append({"file": name, "sha256": digest})
    return entries


def validate_source_registry(rows: list[dict[str, str]], records: list[dict]) -> None:
    if len(rows) != EXPECTED_SOURCE_COUNT:
        raise DatasetValidationError(f"expected {EXPECTED_SOURCE_COUNT} sources")
    if [row["Rank"] for row in rows] != [str(i) for i in range(1, len(rows) + 1)]:
        raise DatasetValidationError("source ranks must be consecutive and ordered")
    by_id = {row["DOI/URL"]: row for row in rows}
    if len(by_id) != len(rows) or any(
        set(row) != set(REGISTRY_FIELDS) or not all(row.values()) for row in rows
    ):
        raise DatasetValidationError("source rows must be complete with unique identifiers")
    counts = Counter(record["DOI/URL"] for record in records)
    if set(counts) != set(by_id) or len(records) != EXPECTED_RECORD_COUNT:
        raise DatasetValidationError("question identifiers or counts differ from registry")
    for source_id, row in by_id.items():
        if int(row["Question count"]) != counts[source_id]:
            raise DatasetValidationError(f"{source_id}: incorrect question count")
    for record in records:
        source = by_id[record["DOI/URL"]]
        title, _, locator = record["context"].rpartition(" | ")
        if (title != source["Guideline/Document title"] or not locator
                or record["country/region"] != source["Region"]
                or record["year"] != int(source["Year"])):
            raise DatasetValidationError(f"{record['question_id']}: inconsistent source metadata")


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir
    json_path = data_dir / "DiaGNumQA_diabetes_guideline_questions_v1.json"
    jsonl_path = data_dir / "DiaGNumQA_diabetes_guideline_questions_v1.jsonl"
    dictionary_path = data_dir / "data_dictionary.csv"
    registry_path = data_dir / "source_registry.csv"

    json_records = load_json_records(json_path)
    jsonl_records = load_jsonl_records(jsonl_path)
    if json_records != jsonl_records:
        raise DatasetValidationError("JSON and JSONL records differ")
    if len(json_records) != EXPECTED_RECORD_COUNT:
        raise DatasetValidationError(
            f"expected {EXPECTED_RECORD_COUNT} records, got {len(json_records)}"
        )

    for index, record in enumerate(json_records):
        validate_public_record(record, index)
        if not MINIMAL_CONTEXT_PATTERN.fullmatch(record["context"]):
            raise DatasetValidationError(
                f"{record['question_id']}: context is not minimal source metadata"
            )
        if len(record["context"]) > 500:
            raise DatasetValidationError(
                f"{record['question_id']}: context exceeds 500 characters"
            )
        if FORBIDDEN_TAGS.search(record["fill_question"]) or FORBIDDEN_TAGS.search(
            record["context"]
        ):
            raise DatasetValidationError(
                f"{record['question_id']}: HTML table tag found in public text"
            )

    ids = [record["question_id"] for record in json_records]
    duplicate_ids = [item for item, count in Counter(ids).items() if count > 1]
    if duplicate_ids:
        raise DatasetValidationError(f"duplicate question_id values: {duplicate_ids[:10]}")

    stages = Counter(record["stage"] for record in json_records)
    regions = Counter(record["country/region"] for record in json_records)
    years = Counter(record["year"] for record in json_records)
    if set(stages) != set(EXPECTED_STAGES):
        raise DatasetValidationError(f"unexpected stage values: {sorted(stages)}")
    if set(regions) != set(EXPECTED_REGIONS):
        raise DatasetValidationError(
            f"unexpected country/region values: {sorted(regions)}"
        )
    if set(years) != {2024, 2025, 2026}:
        raise DatasetValidationError(f"unexpected year values: {sorted(years)}")

    registry_fields, registry_rows = load_csv(registry_path)
    if registry_fields != REGISTRY_FIELDS:
        raise DatasetValidationError(
            f"source_registry fields differ from Supplementary Table 1 contract: {registry_fields}"
        )
    validate_source_registry(registry_rows, json_records)

    dictionary_fields, dictionary_rows = load_csv(dictionary_path)
    expected_dictionary_fields = [
        "file",
        "field",
        "parent_field",
        "type",
        "required",
        "description",
        "allowed_values_or_structure",
        "notes",
    ]
    if dictionary_fields != expected_dictionary_fields:
        raise DatasetValidationError("data_dictionary.csv has an unexpected field contract")
    dictionary_names = {row["field"] for row in dictionary_rows}
    required_names = set(PUBLIC_FIELDS) | {"type", "value", "unit", "operator"}
    if not required_names.issubset(dictionary_names):
        raise DatasetValidationError(
            f"data dictionary is missing fields: {sorted(required_names - dictionary_names)}"
        )

    checksum_entries = verify_checksums(data_dir)
    checks = [
        {"name": "record_count", "status": "pass", "value": len(json_records)},
        {"name": "unique_question_id", "status": "pass", "value": len(set(ids))},
        {"name": "content_field_removed", "status": "pass", "value": True},
        {"name": "json_jsonl_identical", "status": "pass", "value": True},
        {"name": "stage_values", "status": "pass", "value": dict(sorted(stages.items()))},
        {"name": "region_values", "status": "pass", "value": dict(sorted(regions.items()))},
        {"name": "year_values", "status": "pass", "value": dict(sorted(years.items()))},
        {"name": "source_registry_rows", "status": "pass", "value": len(registry_rows)},
        {"name": "source_registry_linkage", "status": "pass", "value": True},
        {"name": "checksums", "status": "pass", "value": checksum_entries},
    ]

    report = {
        "schema_version": "v1",
        "record_count": len(json_records),
        "source_count": len(registry_rows),
        "checks": checks,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_name(f".{args.report.name}.tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(args.report)

    print(
        f"validated {len(json_records)} records, "
        f"{len(registry_rows)} sources, and {len(checksum_entries)} checksums"
    )


if __name__ == "__main__":
    main()
