from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_integrity_report_when_present():
    report_path = ROOT / "evaluation" / "integrity_report.json"
    if not report_path.exists():
        assert not report_path.exists()
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == "v1"
    assert report["record_count"] == 1232
    assert report["source_count"] == 54
    assert all(check["status"] == "pass" for check in report["checks"])
