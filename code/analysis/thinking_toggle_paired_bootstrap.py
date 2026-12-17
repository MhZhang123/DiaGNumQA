#!/usr/bin/env python3
"""Compare thinking on versus off with question-paired bootstrap intervals."""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = REPO_ROOT / "data/DiaGNumQA_diabetes_guideline_questions_v1.json"
RESULTS = REPO_ROOT / "model_outputs/selected_original_layout"
ON = RESULTS / "thinking-enabled"
OFF = RESULTS / "thinking-disabled-matched"
OUTPUT = REPO_ROOT / "evaluation/analysis/thinking_toggle_paired_bootstrap"
MODELS = ("Qwen3-32B-AWQ", "HuatuoGPT-3-32B")
MODES = ("zero-shot-direct", "zero-shot-cot", "one-shot-cot")
TASKS = {"诊断": "Diagnosis", "治疗": "Treatment", "随访": "Follow-up"}
TASK_COUNTS = {"Diagnosis": 449, "Treatment": 400, "Follow-up": 383}


def percentile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return sorted_values[lower] + (position - lower) * (sorted_values[upper] - sorted_values[lower])


def bootstrap_ci(question_differences, repetitions, seed):
    rng = random.Random(seed)
    n = len(question_differences)
    estimates = []
    for _ in range(repetitions):
        estimates.append(100 * sum(rng.choices(question_differences, k=n)) / n)
    estimates.sort()
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def load_run(root, model, mode, dataset, expected_thinking):
    directory = root / mode / model
    files = list(directory.glob("EXP_*_results.json"))
    if len(files) != 1:
        raise ValueError(f"Expected exactly one result JSON in {directory}; found {len(files)}")
    path = files[0]
    document = json.loads(path.read_text(encoding="utf-8"))
    manifest, summary, records = document["metadata"], document["summary"], document["results"]
    if manifest["thinking_enabled"] is not expected_thinking:
        raise ValueError(f"Wrong thinking setting in {path}")
    if manifest["client_extra_body"]["chat_template_kwargs"]["enable_thinking"] is not expected_thinking:
        raise ValueError(f"Wrong API thinking parameter in {path}")
    if manifest["source_sha256"] != hashlib.sha256(dataset.read_bytes()).hexdigest():
        raise ValueError(f"Dataset digest mismatch in {path}")
    if manifest["max_output_tokens"] != 4096 or manifest["temperature"] != 0:
        raise ValueError(f"Generation settings mismatch in {path}")
    if summary.get("scoring_parser_revision") != "thinking_final_json_fallback_v2":
        raise ValueError(f"Scoring parser mismatch in {path}")
    if len(records) != 1232 or summary["completed_count"] != 1232 or summary["request_error_count"]:
        raise ValueError(f"Incomplete or failed run in {path}")
    by_id = {record["question_id"]: record for record in records}
    if set(by_id) != set(range(1, 1233)):
        raise ValueError(f"Missing or duplicate question ID in {path}")
    if expected_thinking and summary["thinking_present_count"] != 1232:
        raise ValueError(f"Missing thinking in enabled run {path}")
    if not expected_thinking and summary["thinking_present_count"]:
        raise ValueError(f"Unexpected thinking in disabled run {path}")
    if summary["correct_count"] != sum(record["ts_cem_score"] for record in records):
        raise ValueError(f"Score count mismatch in {path}")
    return manifest, summary, by_id, path


def compare_protocol(on_manifest, off_manifest, model, mode):
    ignored = {"experiment_id", "fingerprint", "created_at", "thinking_enabled", "client_extra_body"}
    on_common = {key: value for key, value in on_manifest.items() if key not in ignored}
    off_common = {key: value for key, value in off_manifest.items() if key not in ignored}
    if on_common != off_common:
        changed = [key for key in set(on_common) | set(off_common)
                   if on_common.get(key) != off_common.get(key)]
        raise ValueError(f"Protocol differs for {model}/{mode}: {changed}")
    on_body = on_manifest["client_extra_body"]
    off_body = off_manifest["client_extra_body"]
    if on_body != {"chat_template_kwargs": {"enable_thinking": True}}:
        raise ValueError(f"Unexpected on API options for {model}/{mode}")
    if off_body != {"chat_template_kwargs": {"enable_thinking": False}}:
        raise ValueError(f"Unexpected off API options for {model}/{mode}")


def summarize(selected, repetitions, seed):
    n = len(selected)
    comparisons = n * len(MODELS) * len(MODES)
    keys = ("on_correct", "off_correct", "on_only_correct", "off_only_correct",
            "both_correct", "both_wrong", "on_parse_failures", "off_parse_failures",
            "on_truncated", "off_truncated")
    totals = {key: sum(item[key] for item in selected) for key in keys}
    assert totals["on_only_correct"] + totals["off_only_correct"] + totals["both_correct"] + totals["both_wrong"] == comparisons
    assert totals["on_correct"] == totals["on_only_correct"] + totals["both_correct"]
    assert totals["off_correct"] == totals["off_only_correct"] + totals["both_correct"]
    delta = 100 * (totals["on_correct"] - totals["off_correct"]) / comparisons
    per_question = [(item["on_correct"] - item["off_correct"]) / 6 for item in selected]
    assert math.isclose(delta, 100 * sum(per_question) / n, abs_tol=1e-12)
    low, high = bootstrap_ci(per_question, repetitions, seed)
    return {
        "questions": n,
        "paired_comparisons": comparisons,
        **totals,
        "on_accuracy_percent": 100 * totals["on_correct"] / comparisons,
        "off_accuracy_percent": 100 * totals["off_correct"] / comparisons,
        "delta_percentage_points": delta,
        "ci_95_low_percentage_points": low,
        "ci_95_high_percentage_points": high,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--on", type=Path, default=ON)
    parser.add_argument("--off", type=Path, default=OFF)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repetitions", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=260829)
    args = parser.parse_args()
    if args.repetitions < 1000:
        parser.error("At least 1,000 bootstrap repetitions are required")
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if len(dataset) != 1232 or len({q["question_id"] for q in dataset}) != 1232:
        raise ValueError("Expected 1,232 unique dataset questions")
    if {task: sum(TASKS[q["stage"]] == task for q in dataset) for task in TASK_COUNTS} != TASK_COUNTS:
        raise ValueError("Task counts do not match expected diagnosis/treatment/follow-up counts")

    runs, sources = {}, {}
    for model in MODELS:
        for mode in MODES:
            on_manifest, on_summary, on_records, on_path = load_run(args.on, model, mode, args.dataset, True)
            off_manifest, off_summary, off_records, off_path = load_run(args.off, model, mode, args.dataset, False)
            compare_protocol(on_manifest, off_manifest, model, mode)
            runs[(model, mode)] = (on_records, off_records)
            sources[f"{model}/{mode}"] = {"on": str(on_path), "off": str(off_path)}

    question_rows = []
    for index, question in enumerate(dataset, 1):
        row = {
            "question_index": index,
            "source_question_id": question["question_id"],
            "task": TASKS[question["stage"]],
            **{key: 0 for key in (
                "on_correct", "off_correct", "on_only_correct", "off_only_correct",
                "both_correct", "both_wrong", "on_parse_failures", "off_parse_failures",
                "on_truncated", "off_truncated")},
        }
        for model in MODELS:
            model_key = "qwen3" if model.startswith("Qwen3") else "huatuogpt3"
            for mode in MODES:
                on_record, off_record = (records[index] for records in runs[(model, mode)])
                for side, record in (("on", on_record), ("off", off_record)):
                    if (record["source_question_id"] != question["question_id"]
                            or record["task"] != row["task"].lower()
                            or record["ground_truth_json"] != question["numerical_gt"]
                            or record["model"] != ("qwen3-32b" if model_key == "qwen3" else "huatuogpt3-32b")
                            or record["prompt_mode"] != mode
                            or record["thinking_enabled"] is not (side == "on")
                            or record["error"]):
                        raise ValueError(f"Per-question mismatch at {model}/{mode}, question {index}, {side}")
                if on_record["prompt"] != off_record["prompt"]:
                    raise ValueError(f"Prompt text differs at {model}/{mode}, question {index}")
                on_score, off_score = on_record["ts_cem_score"], off_record["ts_cem_score"]
                if on_score not in (0, 1) or off_score not in (0, 1):
                    raise ValueError(f"Nonbinary score at {model}/{mode}, question {index}")
                prefix = f"{model_key}_{mode.replace('-', '_')}"
                row[f"{prefix}_on_score"] = on_score
                row[f"{prefix}_off_score"] = off_score
                row[f"{prefix}_difference"] = on_score - off_score
                row["on_correct"] += on_score
                row["off_correct"] += off_score
                row["on_only_correct"] += on_score == 1 and off_score == 0
                row["off_only_correct"] += on_score == 0 and off_score == 1
                row["both_correct"] += on_score == 1 and off_score == 1
                row["both_wrong"] += on_score == 0 and off_score == 0
                row["on_parse_failures"] += not on_record["json_parse_success"]
                row["off_parse_failures"] += not off_record["json_parse_success"]
                row["on_truncated"] += on_record["completion_truncated"]
                row["off_truncated"] += off_record["completion_truncated"]
        row["paired_difference_mean"] = (row["on_correct"] - row["off_correct"]) / 6
        question_rows.append(row)

    summary_rows = []
    for group_index, task in enumerate(("Overall", *TASK_COUNTS)):
        selected = question_rows if task == "Overall" else [item for item in question_rows if item["task"] == task]
        summary_rows.append({"task": task, **summarize(selected, args.repetitions, args.seed + group_index)})

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "thinking_toggle_pooled_gain.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    with (args.output / "per_question_paired_differences.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(question_rows[0]))
        writer.writeheader()
        writer.writerows(question_rows)
    (args.output / "thinking_toggle_pooled_gain.json").write_text(json.dumps({
        "method": "Paired question-level percentile bootstrap, retaining six comparisons per question",
        "repetitions": args.repetitions, "seed": args.seed,
        "models": MODELS, "prompt_modes": MODES,
        "source_files": sources, "rows": summary_rows,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Pooled Gain From Thinking Mode",
        "",
        "The primary comparison pools two models and three English prompting modes with",
        "equal weight. Each question contributes six matched on-minus-off score differences.",
        "Both conditions use the same dataset, prompt text, 4,096-token output cap,",
        "temperature, answer parser, direct-prompt retry rule, and TS-CEM scoring.",
        "Only the thinking flag differs. Diagnosis, treatment, and follow-up are",
        "secondary descriptive subsets; no model or prompt-mode contrasts are tested.",
        "",
        "| Task | Questions | Thinking on | Thinking off | Delta (percentage points) | Paired bootstrap 95% CI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['task']} | {row['questions']:,} | "
            f"{row['on_correct']:,}/{row['paired_comparisons']:,} ({row['on_accuracy_percent']:.2f}%) | "
            f"{row['off_correct']:,}/{row['paired_comparisons']:,} ({row['off_accuracy_percent']:.2f}%) | "
            f"{row['delta_percentage_points']:+.2f} | "
            f"[{row['ci_95_low_percentage_points']:+.2f}, {row['ci_95_high_percentage_points']:+.2f}] |"
        )
    overall = summary_rows[0]
    lines += [
        "",
        f"Among {overall['paired_comparisons']:,} matched comparisons, thinking on alone was correct "
        f"in {overall['on_only_correct']:,} and thinking off alone in {overall['off_only_correct']:,}.",
        f"Answer parsing failed {overall['on_parse_failures']:,} times with thinking on and "
        f"{overall['off_parse_failures']:,} times with thinking off. Output was truncated "
        f"{overall['on_truncated']:,} versus {overall['off_truncated']:,} times, respectively.",
        "An unparseable final answer is scored incorrect in both conditions.",
        "",
        f"The 95% percentile limits use {args.repetitions:,} question-level resamples "
        f"with seed {args.seed}. The six comparisons for each sampled question stay together.",
        "The interval addresses variation across similar questions, conditional on these",
        "two models and three prompt modes. The observed difference on the fixed dataset",
        "is exact. The 7,392 comparisons are not independent questions.",
        "",
    ]
    (args.output / "thinking_toggle_pooled_gain.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary_rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
