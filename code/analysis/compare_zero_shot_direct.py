#!/usr/bin/env python3
"""Audit and summarize six zero-shot direct numerical QA runs in English."""

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

from ts_cem import TSCEMEvaluator


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "model_outputs/selected_original_layout"
SOURCE = REPO_ROOT / "data/DiaGNumQA_diabetes_guideline_questions_v1.json"
TASKS = {"诊断": "Diagnosis", "治疗": "Treatment", "随访": "Follow-up"}
MODELS = (
    ("Qwen3-32B-AWQ", "qwen3-32b-awq-full", "Qwen3-32B-AWQ"),
    ("HuatuoGPT-3-32B", "huatuogpt-3-32b-full", "HuatuoGPT-3-32B"),
    ("Lingshu-7B", "lingshu-7b-full", "Lingshu-7B"),
    ("Qwen2.5-VL-7B-Instruct", "qwen2.5-vl-7b-instruct-full", "Qwen2.5-VL-7B-Instruct"),
    ("Gemma-3-27B-IT", "gemma-3-27b-it-full", "Gemma-3-27B-IT"),
    ("MedGemma-27B-Text-IT", "medgemma-27b-text-it-full", "MedGemma-27B-Text-IT"),
)
PAIRS = (
    ("Qwen3-32B-AWQ", "HuatuoGPT-3-32B"),
    ("Qwen2.5-VL-7B-Instruct", "Lingshu-7B"),
    ("Gemma-3-27B-IT", "MedGemma-27B-Text-IT"),
)


def wilson(correct, total, z=1.959963984540054):
    if not total:
        return (None, None)
    p = correct / total
    denominator = 1 + z * z / total
    middle = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (middle - half, middle + half)


def percentage(numerator, denominator):
    return f"{100 * numerator / denominator:.2f}%" if denominator else "N/A"


def rate_record(items):
    correct = sum(item["correct"] for item in items)
    count = len(items)
    low, high = wilson(correct, count)
    return {
        "n": count,
        "correct": correct,
        "accuracy": correct / count if count else None,
        "wilson_95_low": low,
        "wilson_95_high": high,
        "parse_failures": sum(not item["parsed"] for item in items),
        "request_errors": sum(bool(item["request_error"]) for item in items),
    }


def exact_mcnemar_p(left_only, right_only):
    discordant = left_only + right_only
    if not discordant:
        return 1.0
    tail = sum(math.comb(discordant, index) for index in range(min(left_only, right_only) + 1))
    return min(1.0, 2 * tail / (2 ** discordant))


def cluster_bootstrap_difference(left_items, right_items, repetitions=10000, seed=260829):
    clusters = defaultdict(lambda: [0, 0])
    for left, right in zip(left_items, right_items):
        key = left["source_reference"]
        clusters[key][0] += right["correct"] - left["correct"]
        clusters[key][1] += 1
    values = list(clusters.values())
    rng = random.Random(seed)
    estimates = []
    for _ in range(repetitions):
        sample = rng.choices(values, k=len(values))
        estimates.append(100 * sum(value[0] for value in sample) / sum(value[1] for value in sample))
    estimates.sort()
    return estimates[int(0.025 * repetitions)], estimates[int(0.975 * repetitions)], len(values)


def read_run(results_dir, source, model_name, folder, served_name, evaluator):
    run_dir = results_dir / folder
    csv_files = [path for path in run_dir.glob("EXP_NORAG_*_results.csv")
                 if not path.name.endswith("_repaired_results.csv")]
    if len(csv_files) != 1:
        raise ValueError(f"Expected one original CSV in {run_dir}; found {len(csv_files)}")
    csv_path = csv_files[0]
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(source):
        raise ValueError(f"{model_name}: {len(rows)} rows versus {len(source)} source questions")
    items = []
    for position, (row, question) in enumerate(zip(rows, source), 1):
        if int(row["question_id"]) != position or row["source_question_id"] != question["question_id"]:
            raise ValueError(f"{model_name}: ID/order mismatch at question {position}")
        if row["question"] != question["fill_question"]:
            raise ValueError(f"{model_name}: prompt question text mismatch at question {position}")
        truth = json.loads(row["ground_truth_json"])
        if truth != question["numerical_gt"]:
            raise ValueError(f"{model_name}: ground truth mismatch at question {position}")
        prediction = json.loads(row["prediction_json"]) if row["prediction_json"].strip() else None
        if prediction == {}:
            prediction = None
        detail = evaluator.compare(truth, prediction)
        recorded_score = int(float(row["ts_cem_score"]))
        if int(detail.score) != recorded_score:
            raise ValueError(f"{model_name}: recomputed score differs at question {position}")
        parsed = row["json_parse_success"].strip().lower() == "true"
        if parsed != (prediction is not None and not evaluator.validate_answer(prediction)):
            raise ValueError(f"{model_name}: parse flag differs at question {position}")
        items.append({
            "source_index": position - 1,
            "source_question_id": question["question_id"],
            "task": TASKS[question["stage"]],
            "source_reference": question.get("DOI/URL", ""),
            "question": question["fill_question"],
            "truth": truth,
            "prediction": prediction,
            "response": row["response"],
            "correct": recorded_score,
            "parsed": parsed,
            "reason": detail.reason,
            "request_error": row["error"],
            "duration_sec": float(row["duration_sec"]) if row["duration_sec"] else None,
        })
    exports = list(results_dir.glob(folder + "_*.json"))
    if len(exports) != 1:
        raise ValueError(f"{model_name}: expected one full JSON export")
    export = json.loads(exports[0].read_text(encoding="utf-8"))
    metadata = export["metadata"]
    if metadata.get("model") != served_name or metadata.get("question_count") != len(source):
        raise ValueError(f"{model_name}: exported metadata mismatch")
    if metadata.get("source_file") != str(SOURCE):
        raise ValueError(f"{model_name}: source file metadata mismatch")
    if len(export["results"]) != len(source):
        raise ValueError(f"{model_name}: exported result count mismatch")
    repaired_path = next(iter(run_dir.glob("EXP_NORAG_*_repaired_results.csv")), None)
    repair = None
    if repaired_path:
        with repaired_path.open(encoding="utf-8-sig", newline="") as stream:
            repaired_rows = list(csv.DictReader(stream))
        if len(repaired_rows) != len(source):
            raise ValueError(f"{model_name}: repaired CSV length mismatch")
        changed = [
            position for position, (original, fixed) in enumerate(zip(rows, repaired_rows), 1)
            if original["response"] != fixed["response"]
        ]
        if any(rows[position - 1]["json_parse_success"].lower() == "true" for position in changed):
            raise ValueError(f"{model_name}: repaired response changed an originally parsed row")
        repair = {
            "file": str(repaired_path),
            "changed_question_ids": changed,
            "correct": sum(int(float(row["ts_cem_score"])) for row in repaired_rows),
            "parsed": sum(row["json_parse_success"].lower() == "true" for row in repaired_rows),
        }
    return {"name": model_name, "folder": folder, "csv": str(csv_path), "export": str(exports[0]),
            "items": items, "repair": repair, "metadata": metadata}


def summarize_run(run):
    items = run["items"]
    errors = [item for item in items if not item["correct"]]
    by_task = {task: rate_record([item for item in items if item["task"] == task]) for task in TASKS.values()}
    return {
        "overall": rate_record(items),
        "by_task": by_task,
        "wrong_answer_breakdown": {
            "wrong_with_numeric_prediction": sum(item["parsed"] for item in errors),
            "parse_failure": sum(not item["parsed"] for item in errors),
            "request_error": sum(bool(item["request_error"]) for item in errors),
        },
        "post_run_repair": run["repair"],
    }


def model_report(run, summary, total):
    overall = summary["overall"]
    interval = overall["wilson_95_low"], overall["wilson_95_high"]
    lines = [
        f"# {run['name']}: Zero-shot Direct Prompting",
        "",
        f"Primary source: `{run['csv']}`",
        f"Dataset: `{SOURCE}` ({total} questions, original order)",
        "Prompt: English numerical direct answer; no supplied source passage or demonstration.",
        "Metric: value-only exact match from TS_CEM; units and inequality direction are not scored.",
        "",
        "## Overall",
        "",
        f"- Correct: {overall['correct']}/{overall['n']} ({percentage(overall['correct'], overall['n'])}).",
        f"- 95% Wilson CI: {percentage(interval[0], 1)} to {percentage(interval[1], 1)} (descriptive, assuming independent questions).",
        f"- Valid numerical predictions: {overall['n'] - overall['parse_failures']}/{overall['n']}; parse failures: {overall['parse_failures']}; request errors: {overall['request_errors']}.",
        "",
        "## Clinical task",
        "",
        "| Task | Correct / N | Accuracy | Parse failures |",
        "|---|---:|---:|---:|",
    ]
    for task, stats in summary["by_task"].items():
        lines.append(f"| {task} | {stats['correct']}/{stats['n']} | {percentage(stats['correct'], stats['n'])} | {stats['parse_failures']} |")
    ranked_tasks = sorted(summary["by_task"].items(), key=lambda entry: entry[1]["accuracy"])
    weakest_task, weakest_stats = ranked_tasks[0]
    strongest_task, strongest_stats = ranked_tasks[-1]
    lines += [
        "",
        f"The highest observed task accuracy is {strongest_task} "
        f"({percentage(strongest_stats['correct'], strongest_stats['n'])}); the lowest is "
        f"{weakest_task} ({percentage(weakest_stats['correct'], weakest_stats['n'])}). "
        "This within-model contrast is descriptive because the task subsets contain different questions.",
    ]
    breakdown = summary["wrong_answer_breakdown"]
    lines += [
        "", "## Error profile", "",
        f"- Wrong answers with a valid numerical prediction: {breakdown['wrong_with_numeric_prediction']}.",
        f"- Parse failures: {breakdown['parse_failure']}; request errors: {breakdown['request_error']}.",
        "- The accompanying `zero_shot_direct_errors.csv` lists every incorrect item, its raw response, expected value, prediction, and source reference.",
    ]
    if run["repair"]:
        repair = run["repair"]
        lines += [
            "", "## Post-run format repair", "",
            f"A separate follow-up pass changed {len(repair['changed_question_ids'])} malformed original responses "
            f"(question numbers {', '.join(map(str, repair['changed_question_ids']))}). "
            f"Its result was {repair['correct']}/{total} correct and {repair['parsed']}/{total} parsed. "
            "The primary analysis above uses the original run to keep comparisons aligned. "
            "The repair pass is an additional model call and is not the original direct response.",
        ]
    lines += [
        "", "## Interpretation", "",
        "These are closed-book responses to numerical clinical questions, including source material from 2026. "
        "Accuracy reflects the model, deployment configuration, prompt, parser, and evaluation metric together. "
        "The dataset contains questions clustered by source document, so the Wilson CI is descriptive rather than a study-level uncertainty estimate.",
        "",
    ]
    return "\n".join(lines)


def paired_result(left, right):
    left_items, right_items = left["items"], right["items"]
    left_only = sum(a["correct"] and not b["correct"] for a, b in zip(left_items, right_items))
    right_only = sum(b["correct"] and not a["correct"] for a, b in zip(left_items, right_items))
    both = sum(a["correct"] and b["correct"] for a, b in zip(left_items, right_items))
    neither = len(left_items) - left_only - right_only - both
    cluster_low, cluster_high, source_count = cluster_bootstrap_difference(left_items, right_items)
    return {
        "left": left["name"], "right": right["name"],
        "left_only": left_only, "right_only": right_only,
        "both_correct": both, "both_wrong": neither,
        "right_minus_left_percentage_points": 100 * (right_only - left_only) / len(left_items),
        "source_cluster_bootstrap_95_low_pp": cluster_low,
        "source_cluster_bootstrap_95_high_pp": cluster_high,
        "source_document_count": source_count,
        "mcnemar_exact_two_sided_p": exact_mcnemar_p(left_only, right_only),
    }


def write_error_csv(path, run):
    fields = ["source_index", "source_question_id", "task", "source_reference",
              "question", "expected_value", "predicted_value", "parsed", "score_reason", "raw_response", "request_error"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in run["items"]:
            if item["correct"]:
                continue
            writer.writerow({
                "source_index": item["source_index"],
                "source_question_id": item["source_question_id"],
                "task": item["task"],
                "source_reference": item["source_reference"],
                "question": item["question"],
                "expected_value": json.dumps(item["truth"]["value"], ensure_ascii=False),
                "predicted_value": json.dumps(item["prediction"]["value"], ensure_ascii=False) if item["prediction"] else "",
                "parsed": item["parsed"],
                "score_reason": item["reason"],
                "raw_response": item["response"],
                "request_error": item["request_error"],
            })


def write_comparison(path, summaries, pairs, cross, generated):
    lines = [
        "# Six-model Zero-shot Direct Prompting comparison", "",
        f"Generated: {generated}",
        f"Dataset: `{SOURCE}`; {cross['question_count']} matched questions.",
        "Primary source: each model's original `EXP_NORAG_*_results.csv`, before any post-run format repair.",
        "Same numerical direct prompt and TS_CEM value-only exact-match score; no retrieval and no demonstration.",
        "", "## Overall results", "",
        "| Model | Correct / 1,232 | Accuracy | 95% Wilson CI | Parse failures |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in sorted(summaries.items(), key=lambda entry: -entry[1]["overall"]["correct"]):
        overall = stats["overall"]
        interval = f"{percentage(overall['wilson_95_low'], 1)}–{percentage(overall['wilson_95_high'], 1)}"
        lines.append(f"| {name} | {overall['correct']}/{overall['n']} | {percentage(overall['correct'], overall['n'])} | {interval} | {overall['parse_failures']} |")
    lines += [
        "", "## By clinical task", "",
        "| Model | Diagnosis (n=449) | Treatment (n=400) | Follow-up (n=383) |",
        "|---|---:|---:|---:|",
    ]
    for name, stats in summaries.items():
        values = [stats["by_task"][task] for task in TASKS.values()]
        cells = [f"{value['correct']}/{value['n']} ({percentage(value['correct'], value['n'])})" for value in values]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Stage-specific differences within matched pairs", "",
        "| First model | Second model | Diagnosis | Treatment | Follow-up |",
        "|---|---|---:|---:|---:|",
    ]
    for pair in pairs:
        differences = [
            100 * (summaries[pair["right"]]["by_task"][task]["accuracy"] -
                   summaries[pair["left"]]["by_task"][task]["accuracy"])
            for task in TASKS.values()
        ]
        lines.append(f"| {pair['left']} | {pair['right']} | " +
                     " | ".join(f"{difference:+.2f} pp" for difference in differences) + " |")
    lines += ["", "Positive values favor the second model. These stage-specific differences are descriptive."]
    lines += [
        "", "## Matched model pairs", "",
        "| First model | Second model | First only | Second only | Both correct | Both wrong | Second minus first | Source-cluster bootstrap 95% CI | Exact McNemar p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in pairs:
        lines.append(
            f"| {pair['left']} | {pair['right']} | {pair['left_only']} | {pair['right_only']} | "
            f"{pair['both_correct']} | {pair['both_wrong']} | "
            f"{pair['right_minus_left_percentage_points']:+.2f} pp | "
            f"[{pair['source_cluster_bootstrap_95_low_pp']:+.2f}, {pair['source_cluster_bootstrap_95_high_pp']:+.2f}] pp | "
            f"{pair['mcnemar_exact_two_sided_p']:.4g} |"
        )
    lines += [
        "", "The bootstrap resamples 53 source documents with replacement (10,000 draws, seed 260829) "
        "and preserves all questions within each sampled document. The p values are exploratory and unadjusted; "
        "questions share source documents, so the independence assumption for a conventional McNemar test may be violated. "
        "The 32B comparison also mixes AWQ and online FP8 quantization, preventing a clean attribution to medical fine-tuning.",
        "All three source-cluster bootstrap CIs include zero; the small overall pairwise advantages are not robust evidence of superiority.",
        "", "## Cross-model overlap", "",
        f"- Correct for all six models: {cross['all_six_correct']} questions.",
        f"- Wrong for all six models: {cross['all_six_wrong']} questions.",
        f"- Correct for at least one model: {cross['at_least_one_correct']} questions.",
        "- Questions wrong for all six by task: " + ", ".join(
            f"{task} {count}/{cross['task_totals'][task]} "
            f"({percentage(count, cross['task_totals'][task])})"
            for task, count in cross["all_six_wrong_by_task"].items()) + ".",
        "- These counts describe complementarity on this dataset; they do not imply an available combined system.",
        "", "## Format-repair sensitivity", "",
        "| Model | Original correct | Post-run repaired correct | Changed answers |",
        "|---|---:|---:|---:|",
    ]
    for name, stats in summaries.items():
        repair = stats["post_run_repair"]
        if repair:
            lines.append(f"| {name} | {stats['overall']['correct']} | {repair['correct']} | {len(repair['changed_question_ids'])} |")
    lines += [
        "", "Post-run repair was a separate model call on malformed responses. It is excluded from the primary table.",
        "", "## Interpretation and limits", "",
        "The six configurations range from 37.09% to 49.68% exact match. The table shows observed performance "
        "on this predominantly English, closed-book, numerical question set (two questions contain Chinese drug-name parentheticals); "
        "it does not establish clinical safety or general medical ability. "
        "The questions include 2026 source material that may postdate model training. "
        "This evaluator compares the numeric `value` only, using a small floating-point tolerance; "
        "it does not score units, inequality direction, or reasoning quality. "
        "The evaluation script can make format-only retries after malformed responses, and the separate 7B repair "
        "pass adds further calls. Prompt condition, serving settings, and quantization should be recorded in any paper table.",
        "", "## Files", "",
        "Each model's subdirectory contains `zero_shot_direct_analysis.md`, `zero_shot_direct_summary.json`, "
        "and `zero_shot_direct_errors.csv`. This directory contains the combined CSV/JSON summary and paired-comparison CSV.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8"))
    if len(source) != 1232:
        raise ValueError(f"Expected 1,232 questions; found {len(source)}")
    if Counter(question["stage"] for question in source) != Counter({"诊断": 449, "治疗": 400, "随访": 383}):
        raise ValueError("Clinical task distribution differs from the evaluated dataset")
    evaluator = TSCEMEvaluator()
    runs = {
        name: read_run(args.results_dir, source, name, folder, served, evaluator)
        for name, folder, served in MODELS
    }
    summaries = {name: summarize_run(run) for name, run in runs.items()}
    cross = {
        "question_count": len(source),
        "all_six_correct": sum(all(run["items"][index]["correct"] for run in runs.values()) for index in range(len(source))),
        "all_six_wrong": sum(not any(run["items"][index]["correct"] for run in runs.values()) for index in range(len(source))),
    }
    cross["at_least_one_correct"] = len(source) - cross["all_six_wrong"]
    common_wrong = [index for index in range(len(source))
                    if not any(run["items"][index]["correct"] for run in runs.values())]
    cross["all_six_wrong_by_task"] = {
        task: sum(TASKS[source[index]["stage"]] == task for index in common_wrong)
        for task in TASKS.values()
    }
    cross["task_totals"] = {
        task: sum(TASKS[question["stage"]] == task for question in source)
        for task in TASKS.values()
    }
    pairs = [paired_result(runs[left], runs[right]) for left, right in PAIRS]
    generated = datetime.now().astimezone().isoformat()

    for name, run in runs.items():
        folder = args.results_dir / run["folder"]
        summary = {"model": name, "source_csv": run["csv"], "source_export": run["export"],
                   "generated_at": generated, **summaries[name]}
        (folder / "zero_shot_direct_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (folder / "zero_shot_direct_analysis.md").write_text(
            model_report(run, summaries[name], len(source)), encoding="utf-8"
        )
        write_error_csv(folder / "zero_shot_direct_errors.csv", run)

    comparison_dir = args.results_dir / "zero-shot-direct-comparison"
    comparison_dir.mkdir(exist_ok=True)
    document = {"generated_at": generated, "source_dataset": str(args.source),
                "primary_rule": "original full-run CSV before post-run repairs",
                "models": summaries, "paired_comparisons": pairs, "overlap": cross}
    (comparison_dir / "six_model_comparison.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (comparison_dir / "six_model_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "correct", "total", "accuracy", "wilson_95_low", "wilson_95_high",
                         "parse_failures", "request_errors", "diagnosis_correct", "treatment_correct",
                         "follow_up_correct"])
        for name, stats in summaries.items():
            overall = stats["overall"]
            writer.writerow([name, overall["correct"], overall["n"], overall["accuracy"],
                             overall["wilson_95_low"], overall["wilson_95_high"],
                             overall["parse_failures"], overall["request_errors"],
                             *[stats["by_task"][task]["correct"] for task in TASKS.values()]])
    with (comparison_dir / "paired_comparisons.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    write_comparison(comparison_dir / "six_model_comparison.md", summaries, pairs, cross, generated)
    print(json.dumps({"models": {name: stats["overall"]["correct"] for name, stats in summaries.items()},
                      "pairs": pairs, "overlap": cross, "output": str(comparison_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
