#!/usr/bin/env python3
"""Run the selected GPT gateway baseline across three DiaGNumQA prompt modes."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
MODES = ("zero-shot-direct", "zero-shot-cot", "one-shot-cot")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REPO_ROOT / "data/DiaGNumQA_diabetes_guideline_questions_v1.json")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-registration", default="GPT-6.1-Sol")
    parser.add_argument("--served-model", default=os.environ.get("GPT_MODEL", "gpt-6.1-sol"))
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def run_mode(args: argparse.Namespace, evaluator: Path, base_url: str, mode: str) -> None:
    output_dir = args.output_root / f"reasoning-effort-{args.reasoning_effort}" / mode
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(evaluator),
        "--input", str(args.input),
        "--model", args.model_registration,
        "--served-model", args.served_model,
        "--base-url", base_url,
        "--provider", "gateway",
        "--api-key-env", "GPT_API_KEY",
        "--reasoning-effort", args.reasoning_effort,
        "--mode", mode,
        "--output-dir", str(output_dir),
        "--workers", str(args.workers),
        "--max-output-tokens", str(args.max_output_tokens),
    ]
    if args.resume:
        command.append("--resume")
    result = subprocess.run(command, check=False)
    if result.returncode:
        raise RuntimeError(f"{mode} exited with {result.returncode}")


def main() -> None:
    args = parse_args()
    base_url = os.environ.get("GPT_BASE_URL")
    if not base_url or not os.environ.get("GPT_API_KEY"):
        raise SystemExit("GPT_BASE_URL and GPT_API_KEY must be set")
    evaluator = Path(__file__).resolve().parents[1] / "evaluation" / "evaluate_openai_compatible.py"
    args.output_root.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=len(MODES)) as pool:
        futures = {pool.submit(run_mode, args, evaluator, base_url, mode): mode for mode in MODES}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                failures.append(f"{futures[future]}: {exc}")
    if failures:
        raise SystemExit("; ".join(failures))
    print("Completed the selected GPT runs.")


if __name__ == "__main__":
    main()
