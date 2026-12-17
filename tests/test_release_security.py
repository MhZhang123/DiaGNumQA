import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_no_private_paths_or_endpoint_values_in_release_code():
    forbidden = [
        re.compile("/data/" + "zhangmh"),
        re.compile(r"/home/"),
        re.compile(r"/root/"),
        re.compile(r"https?://"),
        re.compile(r"(?i)\bapi[_-]?key\s*=\s*[\"'][^\"']+"),
        re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{10,}"),
        re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{10,}"),
    ]
    scan_roots = [ROOT / "code", ROOT / "prompts"]
    for scan_root in scan_roots:
        for path in scan_root.rglob("*"):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix.lower() in {".pyc", ".pyo"}:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for pattern in forbidden:
                assert not pattern.search(text), f"{path}: {pattern.pattern}"


def test_environment_example_has_names_not_values():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        assert "=" in line
        name, value = line.split("=", 1)
        assert name.strip()
        assert value == "" or "://" not in value
