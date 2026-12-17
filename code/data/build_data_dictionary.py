#!/usr/bin/env python3
"""Build the public data dictionary for the question and source files."""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset_schema import PUBLIC_FIELDS, atomic_write_csv


DICTIONARY_FIELDS = [
    "file",
    "field",
    "parent_field",
    "type",
    "required",
    "description",
    "allowed_values_or_structure",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def rows() -> list[dict[str, str]]:
    question_file = "DiaGNumQA_diabetes_guideline_questions_v1.json"
    registry_file = "source_registry.csv"
    return [
        {
            "file": question_file,
            "field": "question_id",
            "parent_field": "",
            "type": "string",
            "required": "yes",
            "description": "Stable unique question identifier.",
            "allowed_values_or_structure": "Three-digit source index, a t or f marker, and a five-digit item number (for example, 002-t00001).",
            "notes": "Unique across all 1,232 records.",
        },
        {
            "file": question_file,
            "field": "fill_question",
            "parent_field": "",
            "type": "string",
            "required": "yes",
            "description": "Clinician-authored English numerical question presented to the model.",
            "allowed_values_or_structure": "Non-empty free text with one answer request and explicit units/comparison context where needed.",
            "notes": "This is the only question text exposed for inference.",
        },
        {
            "file": question_file,
            "field": "numerical_gt",
            "parent_field": "",
            "type": "object",
            "required": "yes",
            "description": "Structured reference numerical answer.",
            "allowed_values_or_structure": "Object with type, value, unit, and operator when applicable.",
            "notes": "Only value is used for exact numerical scoring.",
        },
        {
            "file": question_file,
            "field": "type",
            "parent_field": "numerical_gt",
            "type": "string",
            "required": "yes",
            "description": "Form of the reference answer.",
            "allowed_values_or_structure": "point | interval | threshold",
            "notes": "Answer schema only; not an analytical or clinical stratum.",
        },
        {
            "file": question_file,
            "field": "value",
            "parent_field": "numerical_gt",
            "type": "number | array[number]",
            "required": "yes",
            "description": "Finite reference value or ordered interval endpoints.",
            "allowed_values_or_structure": "point/threshold: number; interval: two ascending numbers.",
            "notes": "Scoring compares this value numerically; 7 and 7.0 are equivalent.",
        },
        {
            "file": question_file,
            "field": "unit",
            "parent_field": "numerical_gt",
            "type": "string",
            "required": "yes",
            "description": "Contextual unit metadata.",
            "allowed_values_or_structure": "Non-empty unit string stated or constrained by the question.",
            "notes": "Units are not independently scored.",
        },
        {
            "file": question_file,
            "field": "operator",
            "parent_field": "numerical_gt",
            "type": "string",
            "required": "yes for threshold",
            "description": "Comparison operator for a threshold answer.",
            "allowed_values_or_structure": "> | >= | < | <=",
            "notes": "Present only for numerical_gt.type=threshold; not independently scored.",
        },
        {
            "file": question_file,
            "field": "context",
            "parent_field": "",
            "type": "string",
            "required": "yes",
            "description": "Source title and minimal in-document locator.",
            "allowed_values_or_structure": "Source-registry title, followed by ' | ', followed by an opaque locator such as T001P01 or F002.",
            "notes": "No guideline full text, table title text, figure legend, or original source table is included.",
        },
        {
            "file": question_file,
            "field": "year",
            "parent_field": "",
            "type": "integer",
            "required": "yes",
            "description": "Year assigned to the selected source version.",
            "allowed_values_or_structure": "2024 | 2025 | 2026",
            "notes": "Consistent within each DOI/URL.",
        },
        {
            "file": question_file,
            "field": "country/region",
            "parent_field": "",
            "type": "string",
            "required": "yes",
            "description": "Regional guideline family.",
            "allowed_values_or_structure": "China | United States | Europe",
            "notes": "The source registry uses the same English region labels.",
        },
        {
            "file": question_file,
            "field": "DOI/URL",
            "parent_field": "",
            "type": "string",
            "required": "yes",
            "description": "Persistent identifier or exact public source URL.",
            "allowed_values_or_structure": "DOI or exact URL; must match one source_registry.csv row.",
            "notes": "No underlying source document is redistributed.",
        },
        {
            "file": question_file,
            "field": "stage",
            "parent_field": "",
            "type": "string",
            "required": "yes",
            "description": "Primary clinical task encoded by the question.",
            "allowed_values_or_structure": "Diagnosis | Treatment | Follow-up",
            "notes": "The former Chinese labels map in this order to the public English labels.",
        },
        {
            "file": registry_file,
            "field": "Rank",
            "parent_field": "",
            "type": "integer",
            "required": "yes",
            "description": "Source row number in the Supplementary Table 1 contract.",
            "allowed_values_or_structure": "1 through 54",
            "notes": "Field name is intentionally identical to Supplementary Table 1.",
        },
        {
            "file": registry_file,
            "field": "Guideline/Document title",
            "parent_field": "",
            "type": "string",
            "required": "yes",
            "description": "Source title recorded in Supplementary Table 1.",
            "allowed_values_or_structure": "Non-empty title.",
            "notes": "Field name is intentionally identical to Supplementary Table 1.",
        },
        {
            "file": registry_file,
            "field": "Region",
            "parent_field": "",
            "type": "string",
            "required": "yes",
            "description": "Source region recorded in Supplementary Table 1.",
            "allowed_values_or_structure": "China | United States | Europe",
            "notes": "Uses the same region labels as the question records.",
        },
        {
            "file": registry_file,
            "field": "Year",
            "parent_field": "",
            "type": "integer",
            "required": "yes",
            "description": "Source year recorded in Supplementary Table 1.",
            "allowed_values_or_structure": "2024 | 2025 | 2026",
            "notes": "Consistent with the year assigned to matching question records.",
        },
        {
            "file": registry_file,
            "field": "DOI/URL",
            "parent_field": "",
            "type": "string",
            "required": "yes",
            "description": "Source DOI or exact URL.",
            "allowed_values_or_structure": "Unique DOI or exact URL; matches DOI/URL in the question file.",
            "notes": "54 unique source identifiers.",
        },
        {
            "file": registry_file,
            "field": "Question count",
            "parent_field": "",
            "type": "integer",
            "required": "yes",
            "description": "Number of question records linked to the source.",
            "allowed_values_or_structure": "Positive integer; all rows sum to 1,232.",
            "notes": "Recomputed from the public question file during validation.",
        },
    ]


def main() -> None:
    args = parse_args()
    atomic_write_csv(args.output, DICTIONARY_FIELDS, rows())
    print(f"wrote {len(rows())} dictionary entries")


if __name__ == "__main__":
    main()
