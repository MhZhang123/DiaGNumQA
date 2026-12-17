#!/usr/bin/env python3
"""Run the selected DeepSeek baseline across the three DiaGNumQA prompt modes."""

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
    parser.add_argument("--model-registration", default="DeepSeek-V4.1-Flash-1017")
    parser.add_argument("--served-model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"))
    parser.add_argument("--thinking", choices=("disabled", "enabled"), default="disabled")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_url = os.environ.get("DEEPSEEK_BASE_URL")
    if not base_url or not os.environ.get("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_BASE_URL and DEEPSEEK_API_KEY must be set")
    evaluator = Path(__file__).resolve().parents[1] / "evaluation" / "evaluate_openai_compatible.py"
    command = [
        sys.executable,
        str(evaluator),
        "--input", str(args.input),
        "--model", args.model_registration,
        "--served-model", args.served_model,
        "--base-url", base_url,
        "--provider", "deepseek",
        "--api-key-env", "DEEPSEEK_API_KEY",
        "--output-dir", str(args.output_root / args.thinking),
        "--workers", str(args.workers),
        "--max-output-tokens", str(args.max_output_tokens),
    ]
    if args.thinking == "disabled":
        command.append("--disable-thinking")
    if args.resume:
        command.append("--resume")
    result = subprocess.run(command, check=False)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
