#!/usr/bin/env python3
"""Audit the public repository for secrets, paths, copyright fragments, and bulk files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TEXT_SUFFIXES = {
    ".csv", ".cff", ".env", ".html", ".json", ".md", ".py",
    ".sha256", ".txt", ".toml", ".tsv", ".xml", ".yaml", ".yml",
}
SKIP_SUFFIXES = {
    ".bin", ".gif", ".gz", ".jpg", ".jpeg", ".pdf", ".png",
    ".pyc", ".safetensors", ".sqlite", ".sqlite3", ".tar", ".tiff",
    ".zip",
}

SECRET_PATTERNS = {
    "api_key_assignment": re.compile(
        r"(?i)[\"']?api[_-]?key[\"']?\s*[:=]\s*[\"'][^\"']{8,}[\"']"
    ),
    "bearer_token": re.compile(
        r"(?i)bearer\s+[A-Za-z0-9._~-]{15,}"
    ),
    "openai_style_token": re.compile(
        r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"
    ),
    "aws_access_key": re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])"),
    "github_token": re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9_]{20,}"),
    "google_api_key": re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{30,}"),
    "jwt": re.compile(r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    "private_key_header": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "password_assignment": re.compile(
        r"(?i)[\"']?password[\"']?\s*[:=]\s*[\"'][^\"']{6,}[\"']"
    ),
}

PATH_PATTERNS = {
    # Keep the literal split so this audit file does not embed the path being audited.
    "source_server_path": re.compile("/data/" + "zhangmh"),
    "posix_sensitive_path": re.compile(
        r"(?<![A-Za-z0-9:/])/(?:data|home|root|mnt|tmp|workspace|var|opt|Users)"
        r"(?=[/\\\s\"'<>)]|$)"
        r"(?:/[^\s\"'<>)]+)?"
    ),
    "windows_path": re.compile(
        r"(?i)(?<![A-Za-z0-9])[A-Z]:\\(?![nrt])"
        r"(?:[^\s\"'<>\\/]+\\)+[^\s\"'<>\\/]+"
    ),
}

HTML_TABLE_PATTERN = re.compile(
    r"<\s*(table|tr|td|th)\b|\\begin\{(tabular|longtable)\}",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-guides", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--large-file-bytes",
        type=int,
        default=10 * 1024 * 1024,
        help="Flag regular files above this size (default: 10 MiB)",
    )
    parser.add_argument(
        "--fragment-words",
        type=int,
        default=12,
        help="Consecutive words treated as a long source fragment",
    )
    parser.add_argument(
        "--fragment-cjk-chars",
        type=int,
        default=30,
        help="Consecutive CJK characters treated as a long source fragment",
    )
    return parser.parse_args()


def is_scannable_text(path: Path) -> bool:
    if path.suffix.lower() in SKIP_SUFFIXES:
        return False
    return path.suffix.lower() in TEXT_SUFFIXES or not path.suffix


def iter_text_files(root: Path) -> list[Path]:
    return sorted(
        path for path in root.rglob("*")
        if path.is_file() and not path.is_symlink() and is_scannable_text(path)
    )


def normalize_english(value: str) -> list[str]:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return [token for token in value.split() if any(character.isalnum() for character in token)]


def add_source_fingerprints(
    fingerprints: set[str],
    path: Path,
    fragment_words: int,
    fragment_cjk_chars: int,
) -> tuple[int, int]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    normalized = unicodedata.normalize("NFKC", text)
    tokens = normalize_english(normalized)
    for start in range(0, max(0, len(tokens) - fragment_words + 1)):
        phrase = " ".join(tokens[start : start + fragment_words])
        fingerprints.add(hashlib.sha256(phrase.encode("utf-8")).hexdigest())

    cjk_chunks = re.findall(r"[\u3400-\u9fff\uf900-\ufaff]{%d,}" % fragment_cjk_chars, normalized)
    cjk_hashes = 0
    for chunk in cjk_chunks:
        for start in range(0, max(0, len(chunk) - fragment_cjk_chars + 1)):
            fingerprints.add(
                hashlib.sha256(
                    chunk[start : start + fragment_cjk_chars].encode("utf-8")
                ).hexdigest()
            )
            cjk_hashes += 1
    return len(tokens), cjk_hashes


def build_source_fingerprints(
    source_guides: Path,
    fragment_words: int,
    fragment_cjk_chars: int,
) -> dict[str, Any]:
    fingerprints: set[str] = set()
    files = sorted(
        path for path in source_guides.rglob("*")
        if path.is_file() and path.suffix.lower() == ".md"
    )
    token_total = 0
    cjk_total = 0
    for path in files:
        tokens, cjk_hashes = add_source_fingerprints(
            fingerprints, path, fragment_words, fragment_cjk_chars
        )
        token_total += tokens
        cjk_total += cjk_hashes
    return {
        "files": len(files),
        "english_tokens": token_total,
        "cjk_overlapping_chunks_scanned": cjk_total,
        "fingerprint_count": len(fingerprints),
        "english_fragment_words": fragment_words,
        "cjk_fragment_characters": fragment_cjk_chars,
    }


def text_line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def scan_fragment_values(
    value: Any,
    path: Path,
    field: str,
    fingerprints: set[str],
    fragment_words: int,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    if not isinstance(value, str) or not value.strip():
        return findings

    tokens = normalize_english(value)
    if len(tokens) < fragment_words:
        return findings
    for start in range(0, len(tokens) - fragment_words + 1):
        phrase = " ".join(tokens[start : start + fragment_words])
        if hashlib.sha256(phrase.encode("utf-8")).hexdigest() in fingerprints:
            findings.append(
                {
                    "file": path.as_posix(),
                    "field": field,
                    "fragment_type": "exact_multiword_source_match",
                    "word_count": fragment_words,
                }
            )
            break
    return findings


def iter_fragment_targets(
    root: Path,
) -> list[tuple[Path, str, Any]]:
    targets: list[tuple[Path, str, Any]] = []
    dataset = root / "data" / "DiaGNumQA_diabetes_guideline_questions_v1.json"
    if dataset.is_file():
        records = json.loads(dataset.read_text(encoding="utf-8"))
        relative = dataset.relative_to(root)
        for record in records:
            targets.append((relative, "fill_question", record.get("fill_question")))

    for path in sorted((root / "model_outputs" / "selected").glob("*/*/results.json")):
        relative = path.relative_to(root)
        document = json.loads(path.read_text(encoding="utf-8"))
        fields = (
            "question", "prompt", "response", "cot_reasoning",
            "provider_reasoning", "final_answer_text", "thinking_content",
        )
        for record in document.get("results", []):
            for field in fields:
                targets.append((relative, field, record.get(field)))
    return targets


def scan_target(
    root: Path,
    fingerprints: set[str],
    fragment_words: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    secret_findings: list[dict[str, Any]] = []
    path_findings: list[dict[str, Any]] = []
    html_findings: list[dict[str, Any]] = []
    fragment_findings: list[dict[str, Any]] = []
    fragment_targets = {
        (path.as_posix(), field): value
        for path, field, value in iter_fragment_targets(root)
    }

    for path in iter_text_files(root):
        relative = path.relative_to(root)
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, PermissionError):
            continue
        lines = text.splitlines()

        for line_number, line in enumerate(lines, 1):
            audit_test_file = relative.as_posix() in {
                "tests/test_release_security.py",
                "tests/test_model_outputs.py",
                "code/evaluation/security_audit.py",
            }
            for category, pattern in SECRET_PATTERNS.items():
                if pattern.search(line):
                    secret_findings.append(
                        {
                            "file": relative.as_posix(),
                            "line": line_number,
                            "category": category,
                        }
                    )
            for category, pattern in PATH_PATTERNS.items():
                if audit_test_file:
                    continue
                if pattern.search(line):
                    path_findings.append(
                        {
                            "file": relative.as_posix(),
                            "line": line_number,
                            "category": category,
                        }
                    )
            if HTML_TABLE_PATTERN.search(line):
                html_findings.append(
                    {
                        "file": relative.as_posix(),
                        "line": line_number,
                        "category": "html_or_latex_table_markup",
                    }
                )

        if relative.as_posix() == "data/source_registry.csv":
            continue

        direct_fields = [
            (key[1], value)
            for key, value in fragment_targets.items()
            if key[0] == relative.as_posix()
        ]
        if direct_fields:
            for field, value in direct_fields:
                fragment_findings.extend(
                    scan_fragment_values(
                        value, relative, field, fingerprints, fragment_words
                    )
                )
        elif relative.suffix.lower() in {".md", ".py", ".txt"}:
            fragment_findings.extend(
                scan_fragment_values(
                    text, relative, "document_text", fingerprints, fragment_words
                )
            )

    return secret_findings, path_findings, html_findings, fragment_findings


def find_large_files(root: Path, threshold: int) -> list[dict[str, Any]]:
    return [
        {
            "file": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "threshold_bytes": threshold,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and not path.is_symlink()
        and path.stat().st_size > threshold
    ]


def main() -> None:
    args = parse_args()
    corpus_info: dict[str, Any] = {
        "scanned": False,
        "reason": "source guide corpus not supplied",
    }
    fingerprints: set[str] = set()
    if args.source_guides:
        corpus_info = build_source_fingerprints(
            args.source_guides,
            args.fragment_words,
            args.fragment_cjk_chars,
        )
        corpus_info["scanned"] = True

    secrets, paths, html, fragments = scan_target(
        args.root, fingerprints, args.fragment_words
    )
    large = find_large_files(args.root, args.large_file_bytes)
    checks = {
        "secrets": len(secrets) == 0,
        "absolute_paths": len(paths) == 0,
        "html_or_latex_tables": len(html) == 0,
        "large_files": len(large) == 0,
        "original_guide_fragments": len(fragments) == 0,
    }
    report = {
        "schema_version": "security-audit-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": args.root.name,
        "status": "pass" if all(checks.values()) else "findings",
        "checks": checks,
        "large_file_threshold_bytes": args.large_file_bytes,
        "counts": {
            "secrets": len(secrets),
            "absolute_paths": len(paths),
            "html_or_latex_tables": len(html),
            "large_files": len(large),
            "original_guide_fragments": len(fragments),
        },
        "findings": {
            "secrets": secrets,
            "absolute_paths": paths,
            "html_or_latex_tables": html,
            "large_files": large,
            "original_guide_fragments": fragments,
        },
        "source_guide_corpus": corpus_info,
        "notes": [
            "Secret and fragment findings deliberately omit matched text.",
            "Bibliographic source_registry.csv and context locator fields are exempt from fragment scanning.",
            "Fragment matching uses exact 12-word English or 30-character CJK sequences.",
        ],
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
                "counts": report["counts"],
                "source_guide_corpus": report["source_guide_corpus"],
            },
            ensure_ascii=False,
        )
    )
    if report["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
