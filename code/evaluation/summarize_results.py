#!/usr/bin/env python3
"""Summarize selected model-output JSON files into one metrics table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


EXPECTED_TASKS = {"diagnosis": 449, "treatment": 400, "follow-up": 383}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, object]] = []
    for path in sorted(args.output_root.rglob("EXP_*_results.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        metadata = document["metadata"]
        summary = document["summary"]
        relative = path.relative_to(args.output_root).as_posix()
        by_task = summary["by_task"]
        rows.append(
            {
                "model": metadata["model_registration"],
                "served_model": metadata["served_model"],
                "prompt_mode": metadata["mode"],
                "provider": metadata["provider"],
                "thinking_enabled": metadata.get("thinking_enabled"),
                "reasoning_effort": metadata.get("reasoning_effort"),
                "questions": summary["question_count"],
                "correct": summary["correct_count"],
                "accuracy": summary["correct_count"] / summary["question_count"],
                "parse_success": summary["parse_success_count"],
                "request_errors": summary["request_error_count"],
                "diagnosis_correct": by_task["diagnosis"]["correct"],
                "treatment_correct": by_task["treatment"]["correct"],
                "follow_up_correct": by_task["follow-up"]["correct"],
                "source_file": relative,
            }
        )
    fields = list(rows[0]) if rows else ["model"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} model/prompt rows")


if __name__ == "__main__":
    main()
