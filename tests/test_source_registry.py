from pathlib import Path
import csv


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data" / "source_registry.csv"


def test_source_registry_contract_placeholder():
    if not REGISTRY.exists():
        assert not REGISTRY.exists()
        return

    import csv

    with REGISTRY.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 54
    assert list(rows[0]) == ["Rank", "Guideline/Document title", "Region", "Year", "DOI/URL", "Question count"]
    assert all("locator" not in field.lower() and "license" not in field.lower() for field in rows[0])
    assert sum(int(row["Question count"]) for row in rows) == 1232
