import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "model_outputs"
DATA_FILE = ROOT / "data" / "DiaGNumQA_diabetes_guideline_questions_v1.json"


def test_selected_outputs_are_complete_when_present():
    selected = OUTPUT_ROOT / "selected"
    if not selected.exists():
        assert not selected.exists()
        return

    result_files: list[Path] = []
    for mode in ("zero-shot-direct", "zero-shot-cot", "one-shot-cot"):
        result_files.extend(selected.glob(f"*/{mode}/results.json"))
    result_files.sort()
    if not result_files:
        assert not result_files
        return
    assert len(result_files) == 27
    forbidden_fields = {"content", "context", "category", "stage-reason"}
    public = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    by_id = {record["question_id"]: record for record in public}

    for result_file in result_files:
        document = json.loads(result_file.read_text(encoding="utf-8"))
        assert set(document) == {"metadata", "summary", "results"}
        assert document["metadata"]["endpoint_removed"] is True
        assert document["metadata"]["source_path_removed"] is True
        assert len(document["results"]) == 1232
        for row in document["results"]:
            assert not forbidden_fields.intersection(row)
            reference = by_id[row["source_question_id"]]
            assert row["ground_truth_json"] == reference["numerical_gt"]
            assert row["question"] == reference["fill_question"]
            assert row["source_reference"] == reference["DOI/URL"]


def test_metric_tables_and_manifest_when_present():
    metrics_dir = ROOT / "evaluation"
    baseline = metrics_dir / "baseline_metrics.csv"
    if not baseline.exists():
        assert not baseline.exists()
        return

    with baseline.open(encoding="utf-8-sig", newline="") as stream:
        baseline_rows = list(csv.DictReader(stream))
    assert len(baseline_rows) == 27
    assert {row["prompt_mode"] for row in baseline_rows} == {
        "zero-shot-direct", "zero-shot-cot", "one-shot-cot"
    }
    assert all(int(row["questions"]) == 1232 for row in baseline_rows)
    assert all(int(row["request_errors"]) == 0 for row in baseline_rows)

    for name, expected_rows in {
        "stage_metrics.csv": 81,
        "parsing_metrics.csv": 27,
    }.items():
        with (metrics_dir / name).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == expected_rows

    manifest_path = OUTPUT_ROOT / "metadata" / "model_run_manifest.csv"
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    assert len(manifest_rows) == 27
    assert all(row["public_dataset_sha256"] for row in manifest_rows)


def test_auxiliary_files_have_no_server_paths_when_present():
    auxiliary = OUTPUT_ROOT / "auxiliary"
    if not auxiliary.exists():
        assert not auxiliary.exists()
        return
    for path in auxiliary.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".json", ".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8-sig")
        assert "/data/zhangmh" not in text
        assert "vibecoding.siteshuntech.com" not in text
