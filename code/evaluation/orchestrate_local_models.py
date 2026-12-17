#!/usr/bin/env python3
"""Run the six selected local-model baselines against user-supplied servers."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = Path(__file__).resolve().parents[1] / "model_registry.csv"
MODES = ("zero-shot-direct", "zero-shot-cot", "one-shot-cot")
EXPECTED_TASK_COUNTS = {"diagnosis": 449, "treatment": 400, "follow-up": 383}
LOCK = threading.Lock()
STATUS: dict[str, object] = {"started_at": None, "updated_at": None, "runs": {}, "failures": []}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_status(path: Path) -> None:
    with LOCK:
        STATUS["updated_at"] = now()
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(STATUS, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)


def update(path: Path, section: str, key: str, value: object) -> None:
    if section not in STATUS or not isinstance(STATUS[section], dict):
        STATUS[section] = {}
    with LOCK:
        assert isinstance(STATUS[section], dict)
        STATUS[section][key] = value
    save_status(path)


def read_registry() -> dict[str, dict[str, str]]:
    with REGISTRY_PATH.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {row["display_name"]: row for row in rows if row["scope"] == "local"}


def read_server_map(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"display_name", "base_url"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("server map must have display_name and base_url columns")
    return {row["display_name"]: row["base_url"].rstrip("/") for row in rows}


def verify_result(path: Path, model: str, mode: str) -> dict[str, object]:
    document = json.loads(path.read_text(encoding="utf-8"))
    manifest = document["metadata"]
    summary = document["summary"]
    rows = document["results"]
    expected_ids = set(range(1, 1233))
    if (
        manifest.get("model_registration") != model
        or manifest.get("prompt_mode") != mode
        or summary.get("completed_count") != 1232
        or summary.get("request_error_count") != 0
        or len(rows) != 1232
        or {row["question_id"] for row in rows} != expected_ids
    ):
        raise RuntimeError(f"Invalid archived run: {path}")
    actual_tasks = {task: value["count"] for task, value in summary["by_task"].items()}
    if actual_tasks != EXPECTED_TASK_COUNTS:
        raise RuntimeError(f"Unexpected task counts in {path}: {actual_tasks}")
    score_rows = sum(row["ts_cem_score"] for row in rows)
    if summary.get("correct_count") != score_rows:
        raise RuntimeError(f"Score mismatch in {path}")
    return {
        "state": "complete",
        "correct": summary["correct_count"],
        "parse_success": summary["parse_success_count"],
        "by_task": summary["by_task"],
        "result_json": path.name,
    }


def evaluate_model(
    registry: dict[str, str],
    servers: dict[str, str],
    model: str,
    args: argparse.Namespace,
    status_path: Path,
) -> None:
    spec = registry[model]
    base_url = servers[model].rstrip("/")
    for mode in MODES:
        key = f"{model}/{mode}"
        output_dir = args.output_root / spec["slug"] / mode
        output_dir.mkdir(parents=True, exist_ok=True)
        resume = ["--resume"] if args.resume and any(output_dir.iterdir()) else []
        command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "evaluate_openai_compatible.py"),
            "--input", str(args.input),
            "--model", model,
            "--served-model", spec["served_model"],
            "--base-url", base_url,
            "--provider", "vllm",
            "--mode", mode,
            "--output-dir", str(output_dir),
            "--workers", str(args.workers),
            "--max-output-tokens", args.max_output_tokens,
            "--extra-body-json", spec["extra_body_json"],
            *resume,
        ]
        update(status_path, "runs", key, {"state": "running", "output_dir": str(output_dir)})
        result = subprocess.run(command, check=False)
        if result.returncode:
            update(
                status_path,
                "runs",
                key,
                {"state": "failed", "exit_code": result.returncode},
            )
            raise RuntimeError(f"Evaluation failed for {key}")
        exports = list(output_dir.glob("EXP_*_results.json"))
        if len(exports) != 1:
            raise RuntimeError(f"Expected one result JSON for {key}, found {len(exports)}")
        verified = verify_result(exports[0], model, mode)
        update(status_path, "runs", key, verified)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "data/DiaGNumQA_diabetes_guideline_questions_v1.json",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--server-map", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(read_registry()),
        default=sorted(read_registry()),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--parallel-models", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.max_output_tokens < 1 or args.parallel_models < 1:
        parser.error("worker and model concurrency values must be positive")
    registry = read_registry()
    servers = read_server_map(args.server_map)
    missing = sorted(set(args.models) - set(servers))
    if missing:
        parser.error(f"server map lacks entries for: {', '.join(missing)}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    status_path = args.output_root / "local_orchestration_status.json"
    STATUS["started_at"] = now()
    save_status(status_path)
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.parallel_models) as pool:
        futures = {
            pool.submit(
                evaluate_model, registry, servers, model, args, status_path
            ): model
            for model in args.models
        }
        for future in as_completed(futures):
            model = futures[future]
            try:
                future.result()
            except Exception as exc:
                failures.append(model)
                update(
                    status_path,
                    "failures",
                    model,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )
    if failures:
        raise RuntimeError(f"Failed models: {', '.join(failures)}")
    STATUS["finished_at"] = now()
    STATUS["status"] = "complete"
    save_status(status_path)
    print(f"Completed {len(args.models) * len(MODES)} local-model runs.")


if __name__ == "__main__":
    main()
