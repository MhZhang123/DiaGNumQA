import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATASET_PATH = DATA_DIR / "DiaGNumQA_diabetes_guideline_questions_v1.json"
VALIDATOR = ROOT / "code" / "data" / "validate_dataset.py"


def test_dataset_schema_is_skeleton_pending():
    if not DATASET_PATH.exists():
        assert not DATASET_PATH.exists()
        return

    records = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    assert len(records) == 1232
    assert records
    assert all("content" not in record for record in records)


def test_validator_passes_when_data_is_present():
    if not DATASET_PATH.exists():
        return
    subprocess.run(
        [sys.executable, str(VALIDATOR), "--data-dir", str(DATA_DIR)],
        check=True,
    )


def test_json_and_jsonl_are_identical_without_content():
    json_path = DATA_DIR / "DiaGNumQA_diabetes_guideline_questions_v1.json"
    jsonl_path = DATA_DIR / "DiaGNumQA_diabetes_guideline_questions_v1.jsonl"
    if not json_path.exists() or not jsonl_path.exists():
        return

    records = json.loads(json_path.read_text(encoding="utf-8"))
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert records == lines
    assert len(records) == 1232
    assert all("content" not in record for record in records)
    assert all(record["stage"] in {"Diagnosis", "Treatment", "Follow-up"} for record in records)
