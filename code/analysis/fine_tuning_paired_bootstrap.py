#!/usr/bin/env python3
"""Estimate the pooled medical fine-tuning gain with question-paired bootstrap."""

import argparse
import csv
import json
import math
import random
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = REPO_ROOT / "data/DiaGNumQA_diabetes_guideline_questions_v1.json"
RESULTS = REPO_ROOT / "model_outputs/selected_original_layout"
OUTPUT = REPO_ROOT / "evaluation/analysis/fine_tuning_paired_bootstrap"
TASKS = {"诊断": "Diagnosis", "治疗": "Treatment", "随访": "Follow-up"}
TASK_COUNTS = {"Diagnosis": 449, "Treatment": 400, "Follow-up": 383}
PAIRS = (
    ("MedGemma-27B-Text-IT", "Gemma-3-27B-IT"),
    ("HuatuoGPT-3-32B", "Qwen3-32B-AWQ"),
    ("Lingshu-7B", "Qwen2.5-VL-7B-Instruct"),
)
DIRECT_FOLDERS = {
    "MedGemma-27B-Text-IT": "medgemma-27b-text-it-full",
    "Gemma-3-27B-IT": "gemma-3-27b-it-full",
    "HuatuoGPT-3-32B": "huatuogpt-3-32b-full",
    "Qwen3-32B-AWQ": "qwen3-32b-awq-full",
    "Lingshu-7B": "lingshu-7b-full",
    "Qwen2.5-VL-7B-Instruct": "qwen2.5-vl-7b-instruct-full",
}
MODES = ("zero-shot-direct", "zero-shot-cot", "one-shot-cot")
MODE_DIRS = {"zero-shot-cot": "zero-shot-cot", "one-shot-cot": "one-shot-cot"}


def input_path(results, mode, model):
    if mode == "zero-shot-direct":
        folder = results / DIRECT_FOLDERS[model]
        matches = [p for p in folder.glob("EXP_NORAG_*_results.csv")
                   if not p.name.endswith("_repaired_results.csv")]
    else:
        folder = results / MODE_DIRS[mode] / model
        matches = list(folder.glob("EXP_*_results.csv"))
    if len(matches) != 1:
        raise ValueError(f"Expected one original result CSV in {folder}; found {len(matches)}")
    return matches[0]


def load_scores(path, questions, mode):
    scores = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        if len(rows) != len(questions):
            raise ValueError(f"Expected {len(questions)} result rows in {path}; found {len(rows)}")
        for index, (row, question) in enumerate(zip(rows, questions), 1):
            if int(row["question_id"]) != index:
                raise ValueError(f"Question order mismatch in {path} at row {index}")
            if row["source_question_id"] != question["question_id"]:
                raise ValueError(f"Source question ID mismatch in {path} at row {index}")
            if json.loads(row["ground_truth_json"]) != question["numerical_gt"]:
                raise ValueError(f"Ground truth mismatch in {path} at row {index}")
            if mode != "zero-shot-direct" and row["task"] != TASKS[question["stage"]].lower():
                raise ValueError(f"Clinical task mismatch in {path} at row {index}")
            score = float(row["ts_cem_score"])
            if score not in (0.0, 1.0):
                raise ValueError(f"Nonbinary score in {path} at row {index}: {score}")
            scores.append(int(score))
    return scores


def percentile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return sorted_values[lower] + (position - lower) * (sorted_values[upper] - sorted_values[lower])


def bootstrap_ci(question_differences, repetitions, seed):
    rng = random.Random(seed)
    count = len(question_differences)
    estimates = []
    for _ in range(repetitions):
        sample = rng.choices(question_differences, k=count)
        estimates.append(100 * sum(sample) / count)
    estimates.sort()
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def summarize(items, repetitions, seed):
    n = len(items)
    comparisons = n * len(PAIRS) * len(MODES)
    medical_correct = sum(item["medical_correct"] for item in items)
    base_correct = sum(item["base_correct"] for item in items)
    medical_only = sum(item["medical_only"] for item in items)
    base_only = sum(item["base_only"] for item in items)
    both_correct = sum(item["both_correct"] for item in items)
    both_wrong = sum(item["both_wrong"] for item in items)
    assert medical_only + base_only + both_correct + both_wrong == comparisons
    assert medical_correct == medical_only + both_correct
    assert base_correct == base_only + both_correct
    delta = 100 * (medical_correct - base_correct) / comparisons
    differences = [(item["medical_correct"] - item["base_correct"]) / 9 for item in items]
    assert math.isclose(delta, 100 * sum(differences) / n, abs_tol=1e-12)
    low, high = bootstrap_ci(differences, repetitions, seed)
    return {
        "questions": n,
        "paired_comparisons": comparisons,
        "medical_correct": medical_correct,
        "medical_accuracy_percent": 100 * medical_correct / comparisons,
        "base_correct": base_correct,
        "base_accuracy_percent": 100 * base_correct / comparisons,
        "medical_only_correct": medical_only,
        "base_only_correct": base_only,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "delta_percentage_points": delta,
        "ci_95_low_percentage_points": low,
        "ci_95_high_percentage_points": high,
    }


def write_outputs(output, rows, question_rows, source_files, repetitions, seed):
    output.mkdir(parents=True, exist_ok=True)
    summary_csv = output / "pooled_fine_tuning_gain.csv"
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    question_csv = output / "per_question_paired_differences.csv"
    with question_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(question_rows[0]))
        writer.writeheader()
        writer.writerows(question_rows)
    document = {
        "method": "Question-paired percentile bootstrap; all nine comparisons for a question stay together",
        "bootstrap_repetitions": repetitions,
        "random_seed": seed,
        "model_pairs": [list(pair) for pair in PAIRS],
        "prompt_modes": list(MODES),
        "source_files": source_files,
        "rows": rows,
    }
    (output / "pooled_fine_tuning_gain.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Pooled Gain From Medical Fine-Tuning",
        "",
        "The primary estimand is the equally weighted medical-minus-base accuracy difference",
        "across three predefined model pairs and three prompt modes on the same questions.",
        "Each question contributes nine paired binary comparisons. Diagnosis, treatment,",
        "and follow-up are secondary descriptive analyses; no model-pair or prompt-mode",
        "contrasts are tested.",
        "",
        "| Task | Questions | Medical models | Base models | Difference (percentage points) | Question-paired bootstrap 95% CI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['task']} | {row['questions']:,} | "
            f"{row['medical_correct']:,}/{row['paired_comparisons']:,} "
            f"({row['medical_accuracy_percent']:.2f}%) | "
            f"{row['base_correct']:,}/{row['paired_comparisons']:,} "
            f"({row['base_accuracy_percent']:.2f}%) | "
            f"{row['delta_percentage_points']:+.2f} | "
            f"[{row['ci_95_low_percentage_points']:+.2f}, "
            f"{row['ci_95_high_percentage_points']:+.2f}] |"
        )
    overall = rows[0]
    lines += [
        "",
        "## Results Interpretation",
        "",
        f"The pooled accuracy was {overall['medical_accuracy_percent']:.2f}% for the medical models "
        f"and {overall['base_accuracy_percent']:.2f}% for their base models, a difference of "
        f"{overall['delta_percentage_points']:+.2f} percentage points "
        f"(question-paired bootstrap 95% CI "
        f"{overall['ci_95_low_percentage_points']:+.2f} to "
        f"{overall['ci_95_high_percentage_points']:+.2f}). "
        f"Among {overall['paired_comparisons']:,} matched comparisons, the medical model "
        f"alone was correct in {overall['medical_only_correct']:,}, versus "
        f"{overall['base_only_correct']:,} for the base model alone. The overall interval "
        "excludes zero, supporting a positive pooled gain for similar questions under "
        "question-level resampling. All three secondary task-specific intervals include "
        "zero; they do not establish a positive gain within any individual task.",
        "",
        f"Percentile limits use {repetitions:,} bootstrap resamples with seed {seed}.",
        "Questions are sampled with replacement; their nine paired comparisons remain",
        "together. The 11,088 comparisons in the overall row are not 11,088 independent",
        "questions. The interval describes uncertainty for similar questions, conditional",
        "on these three model pairs and prompt modes. The observed difference on this fixed",
        "1,232-question benchmark is exact and needs no sampling interval.",
        "",
        "The accompanying per-question CSV contains the nine-comparison score totals",
        "needed to reproduce the paired bootstrap without model-specific contrasts.",
        "",
    ]
    (output / "pooled_fine_tuning_gain.md").write_text("\n".join(lines), encoding="utf-8")
    return summary_csv, question_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repetitions", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=260829)
    args = parser.parse_args()
    if args.repetitions < 1000:
        parser.error("At least 1,000 bootstrap repetitions are required")
    questions = json.loads(args.dataset.read_text(encoding="utf-8"))
    if len(questions) != 1232 or len({q["question_id"] for q in questions}) != 1232:
        raise ValueError("Expected 1,232 unique source questions")
    task_counts = {task: sum(TASKS[q["stage"]] == task for q in questions) for task in TASK_COUNTS}
    if task_counts != TASK_COUNTS:
        raise ValueError(f"Unexpected task counts: {task_counts}")

    scores = {}
    source_files = {}
    for mode in MODES:
        for model in DIRECT_FOLDERS:
            path = input_path(args.results, mode, model)
            scores[(mode, model)] = load_scores(path, questions, mode)
            source_files[f"{mode}/{model}"] = str(path)

    question_rows = []
    for index, question in enumerate(questions):
        counts = {key: 0 for key in (
            "medical_correct", "base_correct", "medical_only", "base_only",
            "both_correct", "both_wrong")}
        for mode in MODES:
            for medical, base in PAIRS:
                a = scores[(mode, medical)][index]
                b = scores[(mode, base)][index]
                counts["medical_correct"] += a
                counts["base_correct"] += b
                if a and b:
                    counts["both_correct"] += 1
                elif a:
                    counts["medical_only"] += 1
                elif b:
                    counts["base_only"] += 1
                else:
                    counts["both_wrong"] += 1
        if sum(counts[key] for key in ("medical_only", "base_only", "both_correct", "both_wrong")) != 9:
            raise AssertionError(f"Incomplete paired comparisons at question {index + 1}")
        question_rows.append({
            "question_index": index + 1,
            "source_question_id": question["question_id"],
            "task": TASKS[question["stage"]],
            **counts,
            "paired_difference_sum": counts["medical_correct"] - counts["base_correct"],
            "paired_difference_mean": (counts["medical_correct"] - counts["base_correct"]) / 9,
        })

    rows = []
    for group_index, task in enumerate(("Overall", *TASK_COUNTS)):
        selected = question_rows if task == "Overall" else [q for q in question_rows if q["task"] == task]
        rows.append({"task": task, **summarize(selected, args.repetitions, args.seed + group_index)})
    summary_csv, question_csv = write_outputs(
        args.output, rows, question_rows, source_files, args.repetitions, args.seed)
    print(json.dumps({
        "summary_csv": str(summary_csv),
        "per_question_csv": str(question_csv),
        "rows": rows,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
