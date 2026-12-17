#!/usr/bin/env python3
"""Recompute parsing and scoring for archived model outputs without API calls."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import prompts
from ts_cem import TSCEMEvaluator

import evaluate_openai_compatible as evaluation


EXPECTED_RUNS = 27
EXPECTED_QUESTIONS = 1232
EXPECTED_TASKS = {
    "diagnosis": 449,
    "treatment": 400,
    "follow-up": 383,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "data/DiaGNumQA_diabetes_guideline_questions_v1.json",
    )
    parser.add_argument(
        "--selected-root",
        type=Path,
        default=Path(__file__).resolve().parents[3]
        / "model_outputs/selected",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_public_records(path: Path) -> dict[str, dict[str, Any]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if len(records) != EXPECTED_QUESTIONS:
        raise ValueError(f"Expected {EXPECTED_QUESTIONS} public records, got {len(records)}")
    mapping = {record["question_id"]: record for record in records}
    if len(mapping) != len(records):
        raise ValueError("Public dataset contains duplicate question IDs")
    return mapping


def parse_archived_response(
    response: str,
    mode: str,
    provider_archive: str,
) -> tuple[Any, str | None]:
    """Apply the same parser sequence as the public evaluation workflow."""

    _, _, prediction, error = evaluation.parse_model_response(
        response,
        mode,
        provider_archive != "local_vllm",
    )
    return prediction, error


def bool_equal(archived: Any, recomputed: bool) -> bool:
    return bool(archived) == recomputed


def verify_metric_table(
    path: Path,
    expected_rows: int,
) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} rows, got {len(rows)}")
    return rows


def compare_metric_rows(
    baseline: list[dict[str, str]],
    stage: list[dict[str, str]],
    parsing: list[dict[str, str]],
    summaries: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, str]]:
    mismatches: list[dict[str, str]] = []
    if len(baseline) != EXPECTED_RUNS or len(parsing) != EXPECTED_RUNS:
        raise ValueError("Metric table cardinality mismatch")
    if len(stage) != EXPECTED_RUNS * 3:
        raise ValueError("Stage metric cardinality mismatch")

    for row in baseline:
        key = (row["model"], row["prompt_mode"])
        summary = summaries.get(key)
        if summary is None:
            raise ValueError(f"baseline_metrics.csv has no matching archived run: {key}")
        checks = {
            "questions": int(row["questions"]) == EXPECTED_QUESTIONS,
            "correct": int(row["correct"]) == summary["correct_count"],
            "parse_success": int(row["parse_success"])
            == summary["parse_success_count"],
            "request_errors": int(row["request_errors"])
            == summary["request_error_count"],
            "diagnosis_correct": int(row["diagnosis_correct"])
            == summary["by_task"]["diagnosis"]["correct"],
            "treatment_correct": int(row["treatment_correct"])
            == summary["by_task"]["treatment"]["correct"],
            "follow_up_correct": int(row["follow_up_correct"])
            == summary["by_task"]["follow-up"]["correct"],
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            mismatches.append(
                {
                    "table": "baseline_metrics.csv",
                    "model": key[0],
                    "prompt_mode": key[1],
                    "fields": failed,
                }
            )

    for row in parsing:
        key = (row["model"], row["prompt_mode"])
        summary = summaries.get(key)
        if summary is None:
            raise ValueError(f"parsing_metrics.csv has no matching archived run: {key}")
        if int(row["parse_success"]) != summary["parse_success_count"]:
            mismatches.append(
                {
                    "table": "parsing_metrics.csv",
                    "model": key[0],
                    "prompt_mode": key[1],
                    "fields": ["parse_success"],
                }
            )
        if int(row["parse_failure"]) != EXPECTED_QUESTIONS - summary["parse_success_count"]:
            mismatches.append(
                {
                    "table": "parsing_metrics.csv",
                    "model": key[0],
                    "prompt_mode": key[1],
                    "fields": ["parse_failure"],
                }
            )
        if int(row["request_errors"]) != summary["request_error_count"]:
            mismatches.append(
                {
                    "table": "parsing_metrics.csv",
                    "model": key[0],
                    "prompt_mode": key[1],
                    "fields": ["request_errors"],
                }
            )

    for row in stage:
        key = (row["model"], row["prompt_mode"])
        summary = summaries.get(key)
        if summary is None:
            raise ValueError(f"stage_metrics.csv has no matching archived run: {key}")
        task = row["task"]
        archived_task = summary["by_task"].get(task)
        if archived_task is None:
            raise ValueError(f"stage_metrics.csv has unknown task {task!r} for {key}")
        checks = {
            "questions": int(row["questions"]) == archived_task["count"],
            "correct": int(row["correct"]) == archived_task["correct"],
            "parse_success": int(row["parse_success"]) == archived_task["parse_success"],
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            mismatches.append(
                {
                    "table": "stage_metrics.csv",
                    "model": key[0],
                    "prompt_mode": key[1],
                    "task": task,
                    "fields": failed,
                }
            )
    return mismatches


def main() -> None:
    args = parse_args()
    public_by_id = load_public_records(args.dataset)
    result_files = sorted(args.selected_root.glob("*/*/results.json"))
    if len(result_files) != EXPECTED_RUNS:
        raise ValueError(
            f"Expected {EXPECTED_RUNS} archived result files, got {len(result_files)}"
        )

    evaluator = TSCEMEvaluator()
    run_results: list[dict[str, Any]] = []
    summaries: dict[tuple[str, str], dict[str, Any]] = {}
    total_rows = 0
    total_mismatches = 0

    for result_path in result_files:
        document = json.loads(result_path.read_text(encoding="utf-8"))
        metadata = document["metadata"]
        model = metadata["model"]
        mode = metadata["prompt_mode"]
        archived_rows = document["results"]
        archived_summary = document["summary"]
        if len(archived_rows) != EXPECTED_QUESTIONS:
            raise ValueError(
                f"{result_path}: expected {EXPECTED_QUESTIONS} rows, got {len(archived_rows)}"
            )

        row_mismatches: list[dict[str, Any]] = []
        recomputed_correct = 0
        recomputed_parse_success = 0
        task_counts: dict[str, dict[str, int]] = {
            task: {"count": 0, "correct": 0, "parse_success": 0, "errors": 0}
            for task in prompts.TASKS.values()
        }

        seen_ids: set[int] = set()
        for archived in archived_rows:
            source_question_id = archived["source_question_id"]
            public = public_by_id.get(source_question_id)
            if public is None:
                raise ValueError(
                    f"{result_path}: unknown source_question_id {source_question_id!r}"
                )
            numeric_id = archived["question_id"]
            if numeric_id in seen_ids:
                raise ValueError(
                    f"{result_path}: duplicate numeric question_id {numeric_id}"
                )
            seen_ids.add(numeric_id)

            response = archived.get("response", "")
            prediction, parse_error = parse_archived_response(
                response,
                mode,
                metadata.get("provider_archive", ""),
            )
            recomputed_parse = prediction is not None
            comparison = evaluator.compare(public["numerical_gt"], prediction)
            recomputed_score = int(comparison.score)
            archived_prediction = archived.get(
                "prediction_json", archived.get("numerical_pred")
            )
            archived_parse = bool(archived.get("json_parse_success"))
            archived_score = int(archived.get("ts_cem_score", 0))
            archived_value_match = bool(archived.get("ts_cem_value_match"))

            row_record = {
                "model": model,
                "prompt_mode": mode,
                "question_id": source_question_id,
                "archived_parse_success": archived_parse,
                "recomputed_parse_success": recomputed_parse,
                "archived_ts_cem_score": archived_score,
                "recomputed_ts_cem_score": recomputed_score,
                "archived_ts_cem_value_match": archived_value_match,
                "recomputed_ts_cem_value_match": bool(comparison.value_match),
                "archived_parse_error": archived.get("answer_parse_error"),
                "recomputed_parse_error": parse_error,
            }
            mismatches = []
            if not bool_equal(archived_parse, recomputed_parse):
                mismatches.append("parse_success")
            if archived_score != recomputed_score:
                mismatches.append("ts_cem_score")
            if not bool_equal(archived_value_match, comparison.value_match):
                mismatches.append("ts_cem_value_match")
            if archived_prediction is not None and prediction is not None:
                prediction_comparison = evaluator.compare(
                    {"value": archived_prediction["value"]},
                    prediction,
                )
                if not prediction_comparison.value_match:
                    mismatches.append("extracted_value")
            elif (archived_prediction is None) != (prediction is None):
                mismatches.append("prediction_presence")

            row_record["fields_mismatched"] = mismatches
            row_mismatches.append(row_record)
            if mismatches:
                total_mismatches += len(mismatches)

            recomputed_correct += recomputed_score
            recomputed_parse_success += int(recomputed_parse)
            task = prompts.TASKS[public["stage"]]
            task_counts[task]["count"] += 1
            task_counts[task]["correct"] += recomputed_score
            task_counts[task]["parse_success"] += int(recomputed_parse)
            task_counts[task]["errors"] += int(bool(archived.get("error")))
            total_rows += 1

        if seen_ids != set(range(1, EXPECTED_QUESTIONS + 1)):
            raise ValueError(f"{result_path}: numeric question IDs are not 1..1232")

        recomputed_by_task = {
            task: {
                "count": values["count"],
                "correct": values["correct"],
                "parse_success": values["parse_success"],
            }
            for task, values in task_counts.items()
        }
        summary_checks = {
            "question_count": archived_summary.get("question_count")
            == EXPECTED_QUESTIONS,
            "completed_count": archived_summary.get("completed_count")
            == EXPECTED_QUESTIONS,
            "correct_count": archived_summary.get("correct_count")
            == recomputed_correct,
            "parse_success_count": archived_summary.get("parse_success_count")
            == recomputed_parse_success,
            "request_error_count": archived_summary.get("request_error_count")
            == sum(bool(row.get("error")) for row in archived_rows),
            "by_task": all(
                archived_summary.get("by_task", {}).get(task, {}).get("count")
                == recomputed_by_task[task]["count"]
                and archived_summary.get("by_task", {}).get(task, {}).get("correct")
                == recomputed_by_task[task]["correct"]
                and archived_summary.get("by_task", {}).get(task, {}).get("parse_success")
                == recomputed_by_task[task]["parse_success"]
                for task in recomputed_by_task
            ),
        }
        failed_summary_checks = [
            name for name, passed in summary_checks.items() if not passed
        ]

        run_results.append(
            {
                "model": model,
                "prompt_mode": mode,
                "result_file": result_path.relative_to(args.selected_root.parent).as_posix(),
                "question_count": len(archived_rows),
                "archived_correct_count": archived_summary.get("correct_count"),
                "recomputed_correct_count": recomputed_correct,
                "archived_parse_success_count": archived_summary.get("parse_success_count"),
                "recomputed_parse_success_count": recomputed_parse_success,
                "summary_fields_mismatched": failed_summary_checks,
                "row_mismatch_count": sum(bool(row["fields_mismatched"]) for row in row_mismatches),
                "field_mismatch_count": sum(
                    len(row["fields_mismatched"]) for row in row_mismatches
                ),
                "row_details": [
                    row for row in row_mismatches if row["fields_mismatched"]
                ],
            }
        )
        summaries[(model, mode)] = {
            "correct_count": recomputed_correct,
            "parse_success_count": recomputed_parse_success,
            "request_error_count": sum(bool(row.get("error")) for row in archived_rows),
            "by_task": recomputed_by_task,
        }

    if total_rows != EXPECTED_RUNS * EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_RUNS * EXPECTED_QUESTIONS} archived rows, got {total_rows}"
        )

    metrics_dir = args.output.parent
    baseline = verify_metric_table(metrics_dir / "baseline_metrics.csv", EXPECTED_RUNS)
    stage = verify_metric_table(
        metrics_dir / "stage_metrics.csv", EXPECTED_RUNS * 3
    )
    parsing = verify_metric_table(metrics_dir / "parsing_metrics.csv", EXPECTED_RUNS)
    metric_mismatches = compare_metric_rows(baseline, stage, parsing, summaries)

    run_mismatch_count = sum(
        bool(result["summary_fields_mismatched"]) or bool(result["row_mismatch_count"])
        for result in run_results
    )
    report = {
        "schema_version": "reproducibility-v1",
        "mode": "archived_response_rescoring",
        "parser_revision": "diagnumqa_public_parser_v2_historical_topology",
        "cot_fallback_rule": (
            "enabled for hosted runs; disabled for provider_archive=local_vllm"
        ),
        "api_calls_made": 0,
        "expected_runs": EXPECTED_RUNS,
        "observed_runs": len(result_files),
        "expected_rows_per_run": EXPECTED_QUESTIONS,
        "observed_rows_total": total_rows,
        "row_field_mismatch_count": total_mismatches,
        "runs_with_mismatch": run_mismatch_count,
        "metric_table_mismatch_count": len(metric_mismatches),
        "metric_table_mismatches": metric_mismatches,
        "metric_tables_checked": [
            "baseline_metrics.csv",
            "stage_metrics.csv",
            "parsing_metrics.csv",
        ],
        "status": (
            "zero_deviation"
            if run_mismatch_count == 0
            and total_mismatches == 0
            and not metric_mismatches
            else "deviation"
        ),
        "runs": run_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(args.output)

    print(
        json.dumps(
            {
                "status": report["status"],
                "runs": len(result_files),
                "rows": total_rows,
                "runs_with_mismatch": run_mismatch_count,
                "row_field_mismatch_count": total_mismatches,
                "metric_table_mismatch_count": len(metric_mismatches),
            },
            ensure_ascii=False,
        )
    )
    if report["status"] != "zero_deviation":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
