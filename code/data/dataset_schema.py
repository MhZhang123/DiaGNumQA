"""Shared schema and atomic writers for the public DiaGNumQA dataset."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any


SOURCE_FIELDS = {
    "fill_question",
    "numerical_gt",
    "context",
    "content",
    "question_id",
    "year",
    "country/region",
    "DOI/URL",
    "stage",
}

PUBLIC_FIELDS = (
    "question_id",
    "fill_question",
    "numerical_gt",
    "context",
    "year",
    "country/region",
    "DOI/URL",
    "stage",
)

EXPECTED_STAGES = ("Diagnosis", "Treatment", "Follow-up")
EXPECTED_REGIONS = ("China", "United States", "Europe")
SOURCE_STAGE_MAP = {
    "诊断": "Diagnosis",
    "治疗": "Treatment",
    "随访": "Follow-up",
}
SOURCE_REGION_MAP = {
    "中国": "China",
    "美国": "United States",
    "欧洲": "Europe",
}
QUESTION_ID_PATTERN = re.compile(r"\d{3}-[tf]\d{5}")
ANSWER_TYPES = ("point", "interval", "threshold")
ANSWER_OPERATORS = (">", ">=", "<", "<=")
CONTEXT_LOCATOR_PATTERN = re.compile(
    r"(?P<code>[A-Za-z]+\d{3}[A-Za-z0-9]*)\s*:\s*"
)
MINIMAL_CONTEXT_PATTERN = re.compile(
    r"^.+\s\|\s[A-Za-z]+\d{3}[A-Za-z0-9]*$"
)


class DatasetValidationError(ValueError):
    """Raised when a record does not satisfy the public release schema."""


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def validate_numerical_gt(answer: Any, question_id: str = "<unknown>") -> None:
    if not isinstance(answer, dict):
        raise DatasetValidationError(f"{question_id}: numerical_gt must be an object")

    answer_type = answer.get("type")
    if answer_type not in ANSWER_TYPES:
        raise DatasetValidationError(
            f"{question_id}: invalid numerical_gt.type {answer_type!r}"
        )

    unit = answer.get("unit")
    if not isinstance(unit, str) or not unit.strip():
        raise DatasetValidationError(f"{question_id}: numerical_gt.unit is required")

    value = answer.get("value")
    if answer_type == "interval":
        if (
            not isinstance(value, list)
            or len(value) != 2
            or not all(_finite_number(item) for item in value)
            or float(value[0]) > float(value[1])
        ):
            raise DatasetValidationError(
                f"{question_id}: interval value must contain two ascending finite numbers"
            )
        expected_keys = {"type", "unit", "value"}
    else:
        if not _finite_number(value):
            raise DatasetValidationError(
                f"{question_id}: {answer_type} value must be a finite number"
            )
        expected_keys = {"type", "unit", "value"}

    if answer_type == "threshold":
        operator = answer.get("operator")
        if operator not in ANSWER_OPERATORS:
            raise DatasetValidationError(
                f"{question_id}: invalid threshold operator {operator!r}"
            )
        expected_keys.add("operator")

    actual_keys = set(answer)
    if actual_keys != expected_keys:
        raise DatasetValidationError(
            f"{question_id}: numerical_gt keys must be {sorted(expected_keys)}, "
            f"got {sorted(actual_keys)}"
        )


def validate_public_record(record: Any, index: int = 0) -> None:
    if not isinstance(record, dict):
        raise DatasetValidationError(f"record {index}: must be an object")

    actual_fields = set(record)
    expected_fields = set(PUBLIC_FIELDS)
    if actual_fields != expected_fields:
        missing = sorted(expected_fields - actual_fields)
        extra = sorted(actual_fields - expected_fields)
        raise DatasetValidationError(
            f"record {index}: field mismatch; missing={missing}, extra={extra}"
        )

    question_id = record["question_id"]
    if not isinstance(question_id, str) or not QUESTION_ID_PATTERN.fullmatch(
        question_id
    ):
        raise DatasetValidationError(
            f"record {index}: invalid question_id {question_id!r}"
        )

    for field in ("fill_question", "context", "DOI/URL"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise DatasetValidationError(f"{question_id}: {field} is required")

    if not MINIMAL_CONTEXT_PATTERN.fullmatch(record["context"]):
        raise DatasetValidationError(
            f"{question_id}: context must be source title plus a locator code only"
        )
    if len(record["context"]) > 500:
        raise DatasetValidationError(
            f"{question_id}: context is too long for minimal source metadata"
        )

    if record["year"] not in (2024, 2025, 2026):
        raise DatasetValidationError(f"{question_id}: invalid year {record['year']!r}")
    if record["country/region"] not in EXPECTED_REGIONS:
        raise DatasetValidationError(
            f"{question_id}: invalid country/region {record['country/region']!r}"
        )
    if record["stage"] not in EXPECTED_STAGES:
        raise DatasetValidationError(f"{question_id}: invalid stage {record['stage']!r}")

    validate_numerical_gt(record["numerical_gt"], question_id)


def canonicalize_source_record(
    record: Any,
    index: int = 0,
    validate_context: bool = True,
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise DatasetValidationError(f"source record {index}: must be an object")

    if set(record) != SOURCE_FIELDS:
        missing = sorted(SOURCE_FIELDS - set(record))
        extra = sorted(set(record) - SOURCE_FIELDS)
        raise DatasetValidationError(
            f"source record {index}: field mismatch; missing={missing}, extra={extra}"
        )

    question_id = record["question_id"]
    if not isinstance(question_id, str) or not QUESTION_ID_PATTERN.fullmatch(
        question_id
    ):
        raise DatasetValidationError(
            f"source record {index}: invalid question_id {question_id!r}"
        )

    for field in ("fill_question", "context", "content", "DOI/URL"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise DatasetValidationError(f"{question_id}: source {field} is required")

    try:
        year = int(record["year"])
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError(
            f"{question_id}: year is not an integer-like value"
        ) from exc

    region = SOURCE_REGION_MAP.get(record["country/region"])
    stage = SOURCE_STAGE_MAP.get(record["stage"])
    if region is None:
        raise DatasetValidationError(
            f"{question_id}: unsupported source region {record['country/region']!r}"
        )
    if stage is None:
        raise DatasetValidationError(
            f"{question_id}: unsupported source stage {record['stage']!r}"
        )

    public: dict[str, Any] = {
        "question_id": question_id,
        "fill_question": record["fill_question"],
        "numerical_gt": record["numerical_gt"],
        "context": record["context"],
        "year": year,
        "country/region": region,
        "DOI/URL": record["DOI/URL"],
        "stage": stage,
    }
    if validate_context:
        validate_public_record(public, index)
    else:
        validate_numerical_gt(public["numerical_gt"], public["question_id"])
    return public


def normalize_context(context: str, registry_title: str | None = None) -> str:
    """Reduce an internal context to a title and opaque in-document locator."""

    match = CONTEXT_LOCATOR_PATTERN.search(context)
    if not match:
        raise DatasetValidationError("context does not contain a locator code")

    title = context[: match.start()].strip()
    title = re.sub(r"\s*\|\s*$", "", title).strip()
    if not title:
        raise DatasetValidationError("context does not contain a source title")

    final_title = registry_title.strip() if registry_title else title
    if not final_title:
        raise DatasetValidationError("source title is empty")
    return f"{final_title} | {match.group('code')}"


def load_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list):
        raise DatasetValidationError(f"{path}: top-level value must be an array")
    return records


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise DatasetValidationError(f"{path}:{line_number}: blank JSONL line")
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    f"{path}:{line_number}: invalid JSON ({exc.msg})"
                ) from exc
    return records


def _temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp")


def atomic_write_json(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(path)
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(records, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(path)
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
    os.replace(temporary, path)


def atomic_write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(path)
    with temporary.open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
