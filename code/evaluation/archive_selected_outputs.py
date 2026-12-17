#!/usr/bin/env python3
"""Clean and archive the nine-model, three-prompt selected DiaGNumQA outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import prompts
from ts_cem import TSCEMEvaluator


ARCHIVE_SCHEMA_VERSION = "selected-v1"
PUBLIC_DATASET_RELATIVE = "data/DiaGNumQA_diabetes_guideline_questions_v1.json"
ORIGINAL_DATASET_RELATIVE = "dataset/2026年11月15日专注糖尿病.json"
MODES = ("zero-shot-direct", "zero-shot-cot", "one-shot-cot")
TASKS = ("diagnosis", "treatment", "follow-up")

MODEL_SPECS: dict[str, dict[str, str]] = {
    "Gemma-3-27B-IT": {
        "slug": "gemma-3-27b-it",
        "provider": "local_vllm",
        "selected_configuration": "standard_full",
    },
    "MedGemma-27B-Text-IT": {
        "slug": "medgemma-27b-text-it",
        "provider": "local_vllm",
        "selected_configuration": "standard_full",
    },
    "HuatuoGPT-3-32B": {
        "slug": "huatuogpt-3-32b",
        "provider": "local_vllm",
        "selected_configuration": "thinking_disabled_matched",
    },
    "Qwen3-32B-AWQ": {
        "slug": "qwen3-32b-awq",
        "provider": "local_vllm",
        "selected_configuration": "thinking_disabled_matched",
    },
    "Lingshu-7B": {
        "slug": "lingshu-7b",
        "provider": "local_vllm",
        "selected_configuration": "standard_full",
    },
    "Qwen2.5-VL-7B-Instruct": {
        "slug": "qwen2-5-vl-7b-instruct",
        "provider": "local_vllm",
        "selected_configuration": "standard_full",
    },
    "DeepSeek-V4.1-Flash-1017": {
        "slug": "deepseek-v4-1-flash",
        "provider": "hosted_deepseek",
        "selected_configuration": "thinking_disabled",
    },
    "GPT-6.1-Sol": {
        "slug": "gpt-6-1-sol",
        "provider": "hosted_gpt_gateway",
        "selected_configuration": "reasoning_effort_low",
    },
    "Qwen4-Max": {
        "slug": "qwen4-max",
        "provider": "hosted_dashscope_batch",
        "selected_configuration": "thinking_disabled",
    },
}

SELECTED_SOURCE_PATTERNS: dict[tuple[str, str], str] = {
    ("Gemma-3-27B-IT", "zero-shot-direct"): "gemma-3-27b-it-full_*.json",
    ("Gemma-3-27B-IT", "zero-shot-cot"): "zero-shot-cot/Gemma-3-27B-IT/EXP_*.json",
    ("Gemma-3-27B-IT", "one-shot-cot"): "one-shot-cot/Gemma-3-27B-IT/EXP_*.json",
    ("MedGemma-27B-Text-IT", "zero-shot-direct"): "medgemma-27b-text-it-full_*.json",
    ("MedGemma-27B-Text-IT", "zero-shot-cot"): "zero-shot-cot/MedGemma-27B-Text-IT/EXP_*.json",
    ("MedGemma-27B-Text-IT", "one-shot-cot"): "one-shot-cot/MedGemma-27B-Text-IT/EXP_*.json",
    ("HuatuoGPT-3-32B", "zero-shot-direct"): "thinking-disabled-matched/zero-shot-direct/HuatuoGPT-3-32B/EXP_*.json",
    ("HuatuoGPT-3-32B", "zero-shot-cot"): "zero-shot-cot/HuatuoGPT-3-32B/EXP_*.json",
    ("HuatuoGPT-3-32B", "one-shot-cot"): "one-shot-cot/HuatuoGPT-3-32B/EXP_*.json",
    ("Qwen3-32B-AWQ", "zero-shot-direct"): "thinking-disabled-matched/zero-shot-direct/Qwen3-32B-AWQ/EXP_*.json",
    ("Qwen3-32B-AWQ", "zero-shot-cot"): "zero-shot-cot/Qwen3-32B-AWQ/EXP_*.json",
    ("Qwen3-32B-AWQ", "one-shot-cot"): "one-shot-cot/Qwen3-32B-AWQ/EXP_*.json",
    ("Lingshu-7B", "zero-shot-direct"): "lingshu-7b-full_*_repaired.json",
    ("Lingshu-7B", "zero-shot-cot"): "zero-shot-cot/Lingshu-7B/EXP_*.json",
    ("Lingshu-7B", "one-shot-cot"): "one-shot-cot/Lingshu-7B/EXP_*.json",
    ("Qwen2.5-VL-7B-Instruct", "zero-shot-direct"): "qwen2.5-vl-7b-instruct-full_*_repaired.json",
    ("Qwen2.5-VL-7B-Instruct", "zero-shot-cot"): "zero-shot-cot/Qwen2.5-VL-7B-Instruct/EXP_*.json",
    ("Qwen2.5-VL-7B-Instruct", "one-shot-cot"): "one-shot-cot/Qwen2.5-VL-7B-Instruct/EXP_*.json",
    ("DeepSeek-V4.1-Flash-1017", "zero-shot-direct"): "deepseek-v4.1-flash/thinking-disabled/zero-shot-direct/EXP_*.json",
    ("DeepSeek-V4.1-Flash-1017", "zero-shot-cot"): "deepseek-v4.1-flash/thinking-disabled/zero-shot-cot/EXP_*.json",
    ("DeepSeek-V4.1-Flash-1017", "one-shot-cot"): "deepseek-v4.1-flash/thinking-disabled/one-shot-cot/EXP_*.json",
    ("GPT-6.1-Sol", "zero-shot-direct"): "gpt-6.1-sol-reasoning-effort/reasoning-effort-low/zero-shot-direct/EXP_*.json",
    ("GPT-6.1-Sol", "zero-shot-cot"): "gpt-6.1-sol-reasoning-effort/reasoning-effort-low/zero-shot-cot/EXP_*.json",
    ("GPT-6.1-Sol", "one-shot-cot"): "gpt-6.1-sol-reasoning-effort/reasoning-effort-low/one-shot-cot/EXP_*.json",
    ("Qwen4-Max", "zero-shot-direct"): "qwen4-max-batch/thinking-disabled/zero-shot-direct/EXP_*_BATCH_results.json",
    ("Qwen4-Max", "zero-shot-cot"): "qwen4-max-batch/thinking-disabled/zero-shot-cot/EXP_*_BATCH_results.json",
    ("Qwen4-Max", "one-shot-cot"): "qwen4-max-batch/thinking-disabled/one-shot-cot/EXP_*_BATCH_results.json",
}

SAFE_METADATA_KEYS = (
    "created_at", "experiment_id", "fingerprint", "protocol",
    "question_count", "temperature", "temperature_effective",
    "max_output_tokens", "max_completion_tokens", "thinking_budget",
    "thinking_enabled", "reasoning_effort", "client_extra_body",
    "direct_format_retries", "direct_system_prompt", "cot_system_prompt",
    "system_prompt", "examples", "one_shot_examples", "scoring",
    "model", "served_model", "model_registration", "provider",
    "prompt_mode", "mode", "sampling", "prompt_style",
    "reasoning_content_available", "reasoning_content_limitation",
    "provider_reasoning_content_available", "response_model_ids",
)

RESULT_FIELDS = [
    "question_id", "source_question_id", "model", "prompt_mode", "task",
    "year", "country_region", "source_reference", "question",
    "ground_truth_json", "ground_truth_value", "prediction_json",
    "prediction_value", "json_parse_success", "ts_cem_score",
    "ts_cem_reason", "ts_cem_value_match", "cot_reasoning",
    "provider_reasoning", "cot_reasoning_present", "final_answer_text",
    "response", "finish_reason", "prompt_tokens", "completion_tokens",
    "duration_sec", "answer_parse_error", "error", "example_id", "prompt",
    "thinking_enabled", "thinking_content", "thinking_present",
    "thinking_source", "thinking_attempts_json", "completion_truncated",
    "attempt_count", "api_response_model", "total_tokens",
    "reasoning_tokens", "reasoning_effort",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Public v1 JSON used to normalize IDs, tasks, and reference answers",
    )
    parser.add_argument("--source-results", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        required=True,
        help="Directory for baseline_metrics.csv, stage_metrics.csv, parsing_metrics.csv",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    os.replace(temporary, path)


def atomic_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def resolve_one(results_root: Path, pattern: str) -> Path:
    matches = sorted(results_root.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one source match for {pattern}, found {len(matches)}: "
            + ", ".join(path.name for path in matches)
        )
    return matches[0]


def clean_metadata(
    original: dict[str, Any],
    model: str,
    mode: str,
    source_path: Path,
    public_dataset_path: Path,
) -> dict[str, Any]:
    spec = MODEL_SPECS[model]
    original_dataset_path = Path(original["source_file"]) if original.get("source_file") else None
    source_dataset_hash = original.get("source_sha256")
    if not source_dataset_hash and original_dataset_path and original_dataset_path.is_file():
        source_dataset_hash = sha256(original_dataset_path)
    metadata: dict[str, Any] = {
        key: original[key]
        for key in SAFE_METADATA_KEYS
        if key in original and original[key] is not None
    }
    metadata["archive_schema_version"] = ARCHIVE_SCHEMA_VERSION
    metadata["model"] = model
    metadata["model_slug"] = spec["slug"]
    metadata["model_registration"] = model
    metadata["provider_archive"] = spec["provider"]
    metadata["selected_configuration"] = spec["selected_configuration"]
    metadata["prompt_mode"] = mode
    metadata["mode"] = mode
    metadata["endpoint_removed"] = True
    metadata["source_path_removed"] = True
    metadata["evaluation_csv_path_removed"] = True
    metadata["source_dataset_original_name"] = ORIGINAL_DATASET_RELATIVE
    metadata["source_dataset_original_sha256"] = source_dataset_hash
    metadata["public_dataset_file"] = PUBLIC_DATASET_RELATIVE
    metadata["public_dataset_sha256"] = sha256(public_dataset_path)
    metadata["internal_source_fields_removed"] = [
        "content", "context", "category", "stage-reason",
    ]
    return metadata


def normalize_rows(
    rows: list[dict[str, Any]],
    public_records: list[dict[str, Any]],
    model: str,
    mode: str,
) -> list[dict[str, Any]]:
    public_by_id = {record["question_id"]: (index, record) for index, record in enumerate(public_records, 1)}
    if len(public_by_id) != len(public_records):
        raise RuntimeError("Public dataset contains duplicate question IDs")

    normalized: list[dict[str, Any]] = []
    for original_index, row in enumerate(rows, 1):
        source_question_id = row.get("source_question_id") or row.get("question_id")
        if not isinstance(source_question_id, str):
            source_question_id = str(source_question_id)
        if source_question_id not in public_by_id:
            raise RuntimeError(
                f"Row {original_index} has unknown question ID {source_question_id!r}"
            )
        index, public = public_by_id[source_question_id]
        response = row.get("response", row.get("model_answer", ""))
        prediction = row.get("numerical_pred")
        comparison = TSCEMEvaluator().compare(public["numerical_gt"], prediction)
        recomputed_score = int(comparison.score)
        archived_score = int(row["ts_cem_score"])
        if archived_score != recomputed_score:
            raise RuntimeError(
                f"{source_question_id}: archived score {archived_score} differs from "
                f"recomputed score {recomputed_score}"
            )
        prompt = row.get("prompt")
        if prompt is None:
            if mode != "zero-shot-direct":
                raise RuntimeError(f"{source_question_id}: missing CoT prompt")
            prompt = prompts.direct_prompt(public["fill_question"])

        normalized.append(
            {
                "question_id": index,
                "source_question_id": source_question_id,
                "model": model,
                "prompt_mode": mode,
                "task": prompts.TASKS[public["stage"]],
                "year": public["year"],
                "country_region": public["country/region"],
                "source_reference": public["DOI/URL"],
                "question": public["fill_question"],
                "ground_truth_json": public["numerical_gt"],
                "ground_truth_value": json.dumps(
                    public["numerical_gt"].get("value"), ensure_ascii=False
                ),
                "prediction_json": prediction,
                "prediction_value": json.dumps(
                    prediction.get("value") if prediction else None,
                    ensure_ascii=False,
                ),
                "json_parse_success": bool(row.get("json_parse_success")),
                "ts_cem_score": archived_score,
                "ts_cem_reason": row.get("ts_cem_reason", comparison.reason),
                "ts_cem_value_match": bool(comparison.value_match),
                "cot_reasoning": row.get("cot_reasoning", ""),
                "provider_reasoning": row.get("provider_reasoning", ""),
                "cot_reasoning_present": bool(row.get("cot_reasoning_present")),
                "final_answer_text": row.get("final_answer_text", ""),
                "response": response,
                "finish_reason": row.get("finish_reason"),
                "prompt_tokens": row.get("prompt_tokens"),
                "completion_tokens": row.get("completion_tokens"),
                "duration_sec": row.get("duration_sec"),
                "answer_parse_error": row.get("answer_parse_error"),
                "error": row.get("error"),
                "example_id": row.get("example_id"),
                "prompt": prompt,
                "thinking_enabled": row.get("thinking_enabled"),
                "thinking_content": row.get("thinking_content", ""),
                "thinking_present": bool(row.get("thinking_present")),
                "thinking_source": row.get("thinking_source", "none"),
                "thinking_attempts_json": json.dumps(
                    row.get("thinking_attempts", []), ensure_ascii=False
                ),
                "completion_truncated": bool(row.get("completion_truncated")),
                "attempt_count": row.get("attempt_count", 1),
                "api_response_model": row.get("api_response_model"),
                "total_tokens": row.get("total_tokens"),
                "reasoning_tokens": row.get("reasoning_tokens"),
                "reasoning_effort": row.get("reasoning_effort"),
            }
        )

    ids = [row["question_id"] for row in normalized]
    duplicates = [item for item, count in Counter(ids).items() if count > 1]
    if duplicates:
        raise RuntimeError(f"Archived rows contain duplicate numeric IDs: {duplicates[:20]}")
    if set(ids) != set(range(1, len(public_records) + 1)):
        raise RuntimeError("Archived rows do not contain 1..1232 exactly once")
    return normalized


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, Any] = {}
    for task in TASKS:
        selected = [row for row in rows if row["task"] == task]
        by_task[task] = {
            "count": len(selected),
            "correct": sum(row["ts_cem_score"] for row in selected),
            "parse_success": sum(row["json_parse_success"] for row in selected),
            "errors": sum(bool(row["error"]) for row in selected),
        }
    return {
        "archive_schema_version": ARCHIVE_SCHEMA_VERSION,
        "question_count": len(rows),
        "completed_count": len(rows),
        "correct_count": sum(row["ts_cem_score"] for row in rows),
        "parse_success_count": sum(row["json_parse_success"] for row in rows),
        "request_error_count": sum(bool(row["error"]) for row in rows),
        "completion_truncated_count": sum(
            bool(row["completion_truncated"]) for row in rows
        ),
        "thinking_present_count": sum(row["thinking_present"] for row in rows),
        "by_task": by_task,
    }


def sanitize_text(text: str, source_results: Path, source_project: Path) -> str:
    replacements = {
        str(source_results): "[SOURCE_RESULTS]",
        str(source_project): "[SOURCE_PROJECT]",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def sanitize_json_value(value: Any, source_results: Path, source_project: Path) -> Any:
    if isinstance(value, str):
        return sanitize_text(value, source_results, source_project)
    if isinstance(value, list):
        return [sanitize_json_value(item, source_results, source_project) for item in value]
    if isinstance(value, dict):
        return {
            sanitize_json_value(key, source_results, source_project): sanitize_json_value(
                item, source_results, source_project
            )
            for key, item in value.items()
        }
    return value


def copy_auxiliary(source_results: Path, output_root: Path) -> list[str]:
    auxiliary = output_root / "auxiliary"
    auxiliary.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    file_specs = {
        "local_zero_shot_direct/six_model_summary.csv": source_results / "zero-shot-direct-comparison/six_model_summary.csv",
        "local_zero_shot_direct/six_model_comparison.json": source_results / "zero-shot-direct-comparison/six_model_comparison.json",
        "local_zero_shot_direct/six_model_comparison.md": source_results / "zero-shot-direct-comparison/six_model_comparison.md",
        "local_zero_shot_direct/paired_comparisons.csv": source_results / "zero-shot-direct-comparison/paired_comparisons.csv",
        "local_cot_runs/six_model_summary.csv": source_results / "cot_12_runs_summary.csv",
        "local_cot_runs/six_model_summary.md": source_results / "cot_12_runs_summary.md",
        "deepseek_configuration_comparison/six_runs_summary.csv": source_results / "deepseek-v4.1-flash/six_runs_summary.csv",
        "deepseek_configuration_comparison/six_runs_summary.md": source_results / "deepseek-v4.1-flash/six_runs_summary.md",
        "deepseek_configuration_comparison/paired_comparison.csv": source_results / "deepseek-v4.1-flash/thinking_paired_comparison/deepseek_thinking_paired_comparison.csv",
        "deepseek_configuration_comparison/by_prompt.csv": source_results / "deepseek-v4.1-flash/thinking_paired_comparison/deepseek_thinking_by_prompt.csv",
        "gpt_configuration_comparison/six_runs_summary.csv": source_results / "gpt-6.1-sol-reasoning-effort/six_runs_summary.csv",
        "gpt_configuration_comparison/six_runs_summary.md": source_results / "gpt-6.1-sol-reasoning-effort/six_runs_summary.md",
        "qwen_configuration_comparison/six_runs_summary.csv": source_results / "qwen4-max-batch/six_runs_summary.csv",
        "qwen_configuration_comparison/six_runs_summary.md": source_results / "qwen4-max-batch/six_runs_summary.md",
        "qwen_configuration_comparison/integrity_audit.json": source_results / "qwen4-max-batch/six_runs_integrity_audit_20261123.json",
    }
    for relative, source in file_specs.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        target = auxiliary / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix.lower() == ".json":
            value = json.loads(source.read_text(encoding="utf-8-sig"))
            atomic_json(target, sanitize_json_value(value, source_results, source_results.parent))
        else:
            text = source.read_text(encoding="utf-8-sig")
            target.write_text(
                sanitize_text(text, source_results, source_results.parent),
                encoding="utf-8",
                newline="\n",
            )
        copied.append(relative)

    directory_specs = {
        "fine_tuning_paired_bootstrap": source_results / "fine-tuning-paired-bootstrap",
        "thinking_toggle_paired_bootstrap": source_results / "thinking-toggle-paired-bootstrap",
        "thinking_toggle_comparison": source_results / "thinking-toggle-comparison",
    }
    for relative, source in directory_specs.items():
        if not source.is_dir():
            raise NotADirectoryError(source)
        target = auxiliary / relative
        target.mkdir(parents=True, exist_ok=True)
        for source_file in source.rglob("*"):
            if not source_file.is_file():
                continue
            relative_file = source_file.relative_to(source)
            output_file = target / relative_file
            output_file.parent.mkdir(parents=True, exist_ok=True)
            if source_file.suffix.lower() == ".json":
                value = json.loads(source_file.read_text(encoding="utf-8-sig"))
                atomic_json(
                    output_file,
                    sanitize_json_value(value, source_results, source_results.parent),
                )
            elif source_file.suffix.lower() in {".csv", ".md", ".txt"}:
                text = source_file.read_text(encoding="utf-8-sig")
                output_file.write_text(
                    sanitize_text(text, source_results, source_results.parent),
                    encoding="utf-8",
                    newline="\n",
                )
            else:
                shutil.copy2(source_file, output_file)
            copied.append(f"{relative}/{relative_file.as_posix()}")
    return sorted(copied)


def write_checksums(root: Path, output: Path) -> None:
    lines: list[str] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path == output:
            continue
        lines.append(f"{sha256(path)}  {path.relative_to(root).as_posix()}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    os.replace(temporary, output)


def main() -> None:
    args = parse_args()
    public_records = json.loads(args.dataset.read_text(encoding="utf-8"))
    if len(public_records) != 1232:
        raise RuntimeError("Public dataset must contain 1,232 records")

    selected_root = args.output_root / "selected"
    selected_root.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    parsing_rows: list[dict[str, Any]] = []

    for model, spec in MODEL_SPECS.items():
        for mode in MODES:
            source_path = resolve_one(
                args.source_results,
                SELECTED_SOURCE_PATTERNS[(model, mode)],
            )
            document = json.loads(source_path.read_text(encoding="utf-8"))
            if set(document) < {"metadata", "results"}:
                raise RuntimeError(f"{source_path}: missing metadata/results")
            rows = normalize_rows(document["results"], public_records, model, mode)
            summary = summarize_rows(rows)
            metadata = clean_metadata(
                document["metadata"], model, mode, source_path, args.dataset
            )
            metadata["source_result_relative_path"] = source_path.relative_to(
                args.source_results
            ).as_posix()
            archived = {
                "metadata": metadata,
                "summary": summary,
                "results": rows,
            }
            output_dir = selected_root / spec["slug"] / mode
            output_dir.mkdir(parents=True, exist_ok=True)
            json_path = output_dir / "results.json"
            csv_path = output_dir / "results.csv"
            atomic_json(json_path, archived)
            atomic_csv(csv_path, RESULT_FIELDS, rows)

            overall = {
                "model": model,
                "model_slug": spec["slug"],
                "provider": spec["provider"],
                "selected_configuration": spec["selected_configuration"],
                "prompt_mode": mode,
                "questions": summary["question_count"],
                "correct": summary["correct_count"],
                "accuracy_percent": 100
                * summary["correct_count"]
                / summary["question_count"],
                "parse_success": summary["parse_success_count"],
                "parse_success_percent": 100
                * summary["parse_success_count"]
                / summary["question_count"],
                "request_errors": summary["request_error_count"],
                "diagnosis_correct": summary["by_task"]["diagnosis"]["correct"],
                "treatment_correct": summary["by_task"]["treatment"]["correct"],
                "follow_up_correct": summary["by_task"]["follow-up"]["correct"],
                "result_file": f"model_outputs/selected/{spec['slug']}/{mode}/results.json",
                "source_dataset_sha256": metadata["source_dataset_original_sha256"],
                "public_dataset_sha256": metadata["public_dataset_sha256"],
            }
            metric_rows.append(overall)
            parsing_rows.append(
                {
                    "model": model,
                    "model_slug": spec["slug"],
                    "provider": spec["provider"],
                    "prompt_mode": mode,
                    "questions": summary["question_count"],
                    "parse_success": summary["parse_success_count"],
                    "parse_failure": summary["question_count"]
                    - summary["parse_success_count"],
                    "parse_success_percent": 100
                    * summary["parse_success_count"]
                    / summary["question_count"],
                    "request_errors": summary["request_error_count"],
                    "completion_truncated": summary["completion_truncated_count"],
                }
            )
            for task in TASKS:
                task_summary = summary["by_task"][task]
                stage_rows.append(
                    {
                        "model": model,
                        "model_slug": spec["slug"],
                        "provider": spec["provider"],
                        "prompt_mode": mode,
                        "task": task,
                        "questions": task_summary["count"],
                        "correct": task_summary["correct"],
                        "accuracy_percent": 100
                        * task_summary["correct"]
                        / task_summary["count"],
                        "parse_success": task_summary["parse_success"],
                        "parse_success_percent": 100
                        * task_summary["parse_success"]
                        / task_summary["count"],
                        "errors": task_summary["errors"],
                    }
                )
            manifest_rows.append(
                {
                    "model": model,
                    "model_slug": spec["slug"],
                    "provider": spec["provider"],
                    "selected_configuration": spec["selected_configuration"],
                    "prompt_mode": mode,
                    "archive_schema_version": ARCHIVE_SCHEMA_VERSION,
                    "source_result_relative_path": metadata[
                        "source_result_relative_path"
                    ],
                    "source_dataset_original_name": metadata[
                        "source_dataset_original_name"
                    ],
                    "source_dataset_original_sha256": metadata[
                        "source_dataset_original_sha256"
                    ],
                    "public_dataset_file": PUBLIC_DATASET_RELATIVE,
                    "public_dataset_sha256": metadata["public_dataset_sha256"],
                    "archived_result_json": json_path.relative_to(
                        args.output_root
                    ).as_posix(),
                    "archived_result_csv": csv_path.relative_to(
                        args.output_root
                    ).as_posix(),
                }
            )
            print(f"archived {model} / {mode}: {summary['correct_count']}/1232")

    if len(manifest_rows) != 27:
        raise RuntimeError(f"Expected 27 archived runs, got {len(manifest_rows)}")
    metadata_dir = args.output_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    manifest_fields = list(manifest_rows[0])
    atomic_csv(
        metadata_dir / "model_run_manifest.csv", manifest_fields, manifest_rows
    )

    baseline_fields = list(metric_rows[0])
    atomic_csv(
        args.metrics_dir / "baseline_metrics.csv", baseline_fields, metric_rows
    )
    stage_fields = list(stage_rows[0])
    atomic_csv(args.metrics_dir / "stage_metrics.csv", stage_fields, stage_rows)
    parsing_fields = list(parsing_rows[0])
    atomic_csv(
        args.metrics_dir / "parsing_metrics.csv", parsing_fields, parsing_rows
    )
    copied = copy_auxiliary(args.source_results, args.output_root)
    auxiliary_manifest = {
        "archive_schema_version": ARCHIVE_SCHEMA_VERSION,
        "purpose": "Non-primary configuration comparisons and supplementary analyses",
        "excluded": [
            "checkpoint files",
            "server logs",
            "server paths",
            "unselected raw runs",
        ],
        "files": copied,
    }
    atomic_json(args.output_root / "auxiliary/manifest.json", auxiliary_manifest)
    write_checksums(selected_root, selected_root / "checksums.sha256")
    write_checksums(args.output_root / "auxiliary", args.output_root / "auxiliary/checksums.sha256")
    print(
        f"archived {len(manifest_rows)} selected runs, {len(copied)} auxiliary files, "
        f"and wrote three metric tables"
    )


if __name__ == "__main__":
    main()
