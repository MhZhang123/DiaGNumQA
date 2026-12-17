#!/usr/bin/env python3
"""Audit selected model outputs for completeness, IDs, tasks, and scores."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_TASKS = {"diagnosis": 449, "treatment": 400, "follow-up": 383}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audited: list[dict[str, object]] = []
    result_paths = set(args.output_root.rglob("results.json"))
    result_paths.update(args.output_root.rglob("EXP_*_results.json"))
    for path in sorted(result_paths):
        document = json.loads(path.read_text(encoding="utf-8"))
        metadata = document["metadata"]
        summary = document["summary"]
        rows = document["results"]
        ids = {row["question_id"] for row in rows}
        task_counts = {task: item["count"] for task, item in summary["by_task"].items()}
        checks = {
            "question_count_1232": summary.get("question_count") == 1232,
            "completed_count_1232": summary.get("completed_count") == 1232,
            "row_count_1232": len(rows) == 1232,
            "unique_ids_complete": ids == set(range(1, 1233)),
            "task_counts_match": task_counts == EXPECTED_TASKS,
            "no_request_errors": summary.get("request_error_count") == 0,
            "score_sum_matches": summary.get("correct_count")
            == sum(row["ts_cem_score"] for row in rows),
            "manifest_matches": (
                metadata.get("prompt_mode") == rows[0].get("prompt_mode")
                and metadata.get("model_registration") == rows[0].get("model")
            ),
        }
        audited.append(
            {
                "file": path.relative_to(args.output_root).as_posix(),
                "model": metadata.get("model_registration"),
                "prompt_mode": metadata.get("mode"),
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "audited_runs": len(audited),
        "all_passed": all(item["passed"] for item in audited),
        "runs": audited,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_name(f".{args.report.name}.tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(args.report)
    if not report["all_passed"]:
        raise SystemExit("One or more selected model outputs failed the audit")
    print(f"audited {len(audited)} complete model/prompt runs")


if __name__ == "__main__":
    main()
