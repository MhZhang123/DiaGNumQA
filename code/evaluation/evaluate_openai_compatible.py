#!/usr/bin/env python3
"""Run one DiaGNumQA prompt mode against an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import re
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import prompts
from ts_cem import TSCEMEvaluator


MODES = ("zero-shot-direct", "zero-shot-cot", "one-shot-cot")
PROTOCOL_VERSION = prompts.PROTOCOL_VERSION
DIRECT_RETRY = prompts.DIRECT_RETRY_PROMPT
CSV_FIELDS = [
    "question_id", "source_index", "source_question_id", "model", "prompt_mode",
    "task", "year", "country_region", "source_reference", "question",
    "ground_truth_json", "ground_truth_value", "prediction_json",
    "prediction_value", "json_parse_success", "ts_cem_score", "ts_cem_reason",
    "ts_cem_value_match", "cot_reasoning", "provider_reasoning",
    "cot_reasoning_present", "final_answer_text", "response", "finish_reason",
    "prompt_tokens", "completion_tokens", "duration_sec", "answer_parse_error",
    "error", "example_id", "prompt", "thinking_enabled", "thinking_content",
    "thinking_present", "thinking_source", "thinking_attempts_json",
    "completion_truncated", "attempt_count", "api_response_model", "total_tokens",
    "reasoning_tokens", "reasoning_effort",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_questions(path: Path) -> list[dict[str, Any]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != 1232:
        raise ValueError("DiaGNumQA v1 input must contain 1,232 records")
    required = set(prompts.PUBLIC_FIELDS) if hasattr(prompts, "PUBLIC_FIELDS") else {
        "question_id", "fill_question", "numerical_gt", "context", "year",
        "country/region", "DOI/URL", "stage",
    }
    for index, record in enumerate(records, 1):
        if not isinstance(record, dict) or not required.issubset(record):
            raise ValueError(f"Record {index} is not a public DiaGNumQA record")
        if "content" in record:
            raise ValueError("The public input must not contain the internal content field")
        prompts.question_text(record)
        if record["stage"] not in prompts.TASKS:
            raise ValueError(f"Record {index} has an invalid stage")
    return records


def question_hash(question: dict[str, Any], mode: str) -> str:
    payload = {
        "protocol": PROTOCOL_VERSION,
        "mode": mode,
        "task": prompts.TASKS[question["stage"]],
        "question": prompts.question_text(question),
        "ground_truth": question["numerical_gt"],
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def separate_thinking(content: str, provider_reasoning: str) -> tuple[str, str, str]:
    content = content or ""
    provider_reasoning = provider_reasoning or ""
    tagged = re.search(r"<think>(.*?)</think>", content, flags=re.DOTALL | re.IGNORECASE)
    if tagged:
        answer = (content[: tagged.start()] + content[tagged.end() :]).strip()
        source = "provider_reasoning" if provider_reasoning else "think_tags"
        return answer, provider_reasoning or tagged.group(1).strip(), source
    end_tag = re.search(r"</think>", content, flags=re.IGNORECASE)
    if end_tag:
        source = "provider_reasoning" if provider_reasoning else "closing_think_tag"
        return content[end_tag.end() :].strip(), provider_reasoning or content[: end_tag.start()].strip(), source
    start_tag = re.search(r"<think>", content, flags=re.IGNORECASE)
    if start_tag:
        source = "provider_reasoning" if provider_reasoning else "unclosed_think_tag"
        return content[: start_tag.start()].strip(), provider_reasoning or content[start_tag.end() :].strip(), source
    source = "provider_reasoning" if provider_reasoning else "none"
    return content.strip(), provider_reasoning, source


def extract_direct_answer(content: str) -> tuple[dict[str, Any] | None, str | None]:
    text = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    pair = re.fullmatch(
        r"\(?\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*\)?", text
    )
    if pair:
        prediction = {"value": [float(pair.group(1)), float(pair.group(2))]}
        return prediction, None
    parsed = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for match in re.finditer(r"[\[{]", text):
            try:
                parsed, _ = decoder.raw_decode(text[match.start() :])
                break
            except json.JSONDecodeError:
                continue
    if isinstance(parsed, dict) and "value" not in parsed:
        return None, "JSON is missing the value field."
    value = parsed.get("value") if isinstance(parsed, dict) else parsed
    prediction = {"value": value}
    errors = TSCEMEvaluator().validate_answer(prediction)
    if errors:
        return None, "Invalid numerical value: " + ",".join(errors)
    return prediction, None


def extract_answer(response: str) -> tuple[str, str, dict[str, Any] | None, str | None]:
    """Extract only the JSON following the final marker; rationale is not scored."""

    if not isinstance(response, str) or not response.strip():
        return "", "", None, "empty_response"
    matches = list(re.finditer(r"(?im)^\s*Final answer\s*:\s*", response))
    if not matches:
        return response.strip(), "", None, "missing_final_answer_marker"
    marker = matches[-1]
    reasoning = response[: marker.start()].strip()
    if reasoning.lower().startswith("reasoning:"):
        reasoning = reasoning[len("reasoning:") :].strip()
    final_text = response[marker.end() :].strip()
    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```", final_text, flags=re.DOTALL | re.IGNORECASE
    )
    if fenced:
        final_text = fenced.group(1).strip()
    try:
        parsed = json.loads(final_text)
    except json.JSONDecodeError:
        return reasoning, final_text, None, "invalid_final_json"
    if not isinstance(parsed, dict) or set(parsed) != {"value"}:
        return reasoning, final_text, None, "invalid_final_schema"
    prediction = {"value": parsed["value"]}
    errors = TSCEMEvaluator().validate_answer(prediction)
    if errors:
        return reasoning, final_text, None, "invalid_final_value:" + ",".join(errors)
    return reasoning, final_text, prediction, None


def parse_model_response(
    response: str,
    mode: str,
    cot_direct_fallback: bool = True,
) -> tuple[str, str, dict[str, Any] | None, str | None]:
    """Apply the parser topology used by the corresponding historical run.

    Local vLLM CoT runs used ``cot_eval`` without a direct-answer fallback.
    Hosted thinking-mode runs used ``thinking_eval`` with that fallback.
    """

    if mode == "zero-shot-direct":
        answer_content = response.strip()
        prediction, parse_error = extract_direct_answer(answer_content)
        return "", answer_content, prediction, parse_error

    reasoning, final_text, prediction, parse_error = extract_answer(response)
    if (
        cot_direct_fallback
        and prediction is None
        and parse_error == "missing_final_answer_marker"
    ):
        answer_content = response.strip()
        prediction, direct_error = extract_direct_answer(answer_content)
        if prediction is not None:
            final_text, parse_error = answer_content, None
            del direct_error
    return reasoning, final_text, prediction, parse_error


def parse_extra_body(raw: str) -> dict[str, Any]:
    value = json.loads(raw or "{}")
    if not isinstance(value, dict):
        raise ValueError("--extra-body-json must decode to an object")
    return value


def make_manifest(args: argparse.Namespace, questions: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    provider = args.provider
    if provider == "gateway":
        protocol = "newapi_reasoning_effort_numerical_v1"
    elif provider == "deepseek":
        protocol = "deepseek_thinking_numerical_v1"
    else:
        protocol = "thinking_enabled_numerical_v1"
    specification = {
        "protocol": protocol,
        "mode": args.mode,
        "model_registration": args.model,
        "served_model": args.served_model,
        "provider": provider,
        "base_url": args.base_url,
        "input_name": args.input.name,
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "question_count": len(questions),
        "temperature": 0,
        "temperature_effective": (
            "ignored_in_thinking_mode" if provider == "deepseek" and args.thinking_enabled else 0
        ),
        "max_output_tokens": args.max_output_tokens,
        "thinking_enabled": None if provider == "gateway" else args.thinking_enabled,
        "reasoning_effort": args.reasoning_effort if provider == "gateway" else None,
        "client_extra_body": parse_extra_body(args.extra_body_json),
        "direct_system_prompt": (
            prompts.DIRECT_SYSTEM_PROMPT if args.mode == "zero-shot-direct" else None
        ),
        "cot_system_prompt": (
            prompts.COT_SYSTEM_PROMPT if args.mode != "zero-shot-direct" else None
        ),
        "one_shot_examples": (
            prompts.ONE_SHOT_EXAMPLES if args.mode == "one-shot-cot" else {}
        ),
        "scoring": "TS_CEM value_only_exact_match",
    }
    serialized = json.dumps(specification, ensure_ascii=False, sort_keys=True)
    return specification, hashlib.sha256(serialized.encode()).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def prepare_run(
    args: argparse.Namespace,
    specification: dict[str, Any],
    fingerprint: str,
) -> str:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if args.resume:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("fingerprint") != fingerprint:
            raise ValueError("Existing run uses a different dataset, model, or protocol")
        return manifest["experiment_id"]
    if any(args.output_dir.iterdir()):
        raise FileExistsError("Output directory is not empty; use --resume")
    thinking_tag = "THINKING" if args.thinking_enabled else "NO_THINKING"
    experiment_id = (
        f"EXP_{args.mode.upper().replace('-', '_')}_{thinking_tag}_"
        f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4].upper()}"
    )
    manifest = {
        "experiment_id": experiment_id,
        "fingerprint": fingerprint,
        "created_at": utc_now(),
        **specification,
    }
    atomic_json(manifest_path, manifest)
    return experiment_id


def read_checkpoint(
    path: Path,
    questions: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("rb+") as binary:
        raw = binary.read()
        if raw and not raw.endswith(b"\n"):
            last_newline = raw.rfind(b"\n")
            try:
                json.loads(raw[last_newline + 1 :].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                binary.truncate(last_newline + 1)
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed checkpoint at line {line_number}") from exc
            number = record["question_id"]
            if not isinstance(number, int) or not 1 <= number <= len(questions):
                raise ValueError(f"Invalid checkpoint question ID at line {line_number}")
            if record.get("question_hash") != question_hash(questions[number - 1], args.mode):
                raise ValueError(f"Checkpoint question mismatch at line {line_number}")
            if record.get("model") != args.model or record.get("prompt_mode") != args.mode:
                raise ValueError(f"Checkpoint model/mode mismatch at line {line_number}")
            if not record.get("error"):
                records[number] = record
    return records


def base_result(
    index: int,
    question: dict[str, Any],
    mode: str,
    model_name: str,
) -> dict[str, Any]:
    prompt, example_id, _ = prompts.prompt_and_messages(question, mode)
    task = prompts.TASKS[question["stage"]]
    return {
        "question_id": index,
        "source_index": index - 1,
        "source_question_id": question["question_id"],
        "question_hash": question_hash(question, mode),
        "model": model_name,
        "prompt_mode": mode,
        "task": task,
        "year": question["year"],
        "category": None,
        "country_region": question["country/region"],
        "source_reference": question["DOI/URL"],
        "question": prompts.question_text(question),
        "ground_truth_json": question["numerical_gt"],
        "prompt": prompt,
        "example_id": example_id,
        "response": "",
        "cot_reasoning": "",
        "cot_reasoning_present": False,
        "provider_reasoning": "",
        "thinking_enabled": False,
        "thinking_content": "",
        "thinking_present": False,
        "thinking_source": "none",
        "thinking_attempts": [],
        "final_answer_text": "",
        "numerical_pred": None,
        "json_parse_success": False,
        "answer_parse_error": None,
        "ts_cem_score": 0,
        "ts_cem_reason": "",
        "ts_cem_value_match": False,
        "finish_reason": None,
        "completion_truncated": False,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "reasoning_tokens": None,
        "api_response_model": None,
        "duration_sec": 0,
        "error": None,
    }


def request_options(args: argparse.Namespace, messages: list[dict[str, str]]) -> dict[str, Any]:
    options: dict[str, Any] = {
        "model": args.served_model,
        "messages": messages,
        "temperature": 0,
        "stream": False,
    }
    if args.provider == "gateway":
        options["max_completion_tokens"] = args.max_output_tokens
        options["reasoning_effort"] = args.reasoning_effort
    else:
        options["max_tokens"] = args.max_output_tokens
        extra_body = parse_extra_body(args.extra_body_json)
        if args.provider == "deepseek":
            extra_body["thinking"] = {"type": "enabled" if args.thinking_enabled else "disabled"}
            if args.thinking_enabled:
                options["reasoning_effort"] = "high"
        if extra_body:
            options["extra_body"] = extra_body
    return options


async def ask_one(
    index: int,
    question: dict[str, Any],
    args: argparse.Namespace,
    client: Any,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    prompt, example_id, messages = prompts.prompt_and_messages(question, args.mode)
    result = base_result(index, question, args.mode, args.model)
    result["prompt"] = prompt
    result["example_id"] = example_id
    result["thinking_enabled"] = (
        None if args.provider == "gateway" else args.thinking_enabled
    )
    result["reasoning_effort"] = (
        args.reasoning_effort if args.provider == "gateway" else None
    )
    started = time.monotonic()
    async with semaphore:
        attempts = 3 if args.mode == "zero-shot-direct" else 1
        for attempt in range(attempts):
            try:
                reply = await client.chat.completions.create(
                    **request_options(args, messages)
                )
                choice = reply.choices[0]
                message = choice.message
                content = message.content or ""
                provider_reasoning = (
                    getattr(message, "reasoning", None)
                    or (message.model_extra or {}).get("reasoning")
                    or (message.model_extra or {}).get("reasoning_content")
                    or ""
                )
                answer_content, thinking, thinking_source = separate_thinking(
                    content, provider_reasoning
                )
                if args.mode == "zero-shot-direct":
                    visible_reasoning = ""
                    final_text = answer_content
                    prediction, parse_error = extract_direct_answer(answer_content)
                else:
                    visible_reasoning, final_text, prediction, parse_error = parse_model_response(
                        answer_content,
                        args.mode,
                        args.provider != "vllm",
                    )
                result["thinking_attempts"].append(
                    {
                        "attempt": attempt + 1,
                        "thinking_content": thinking,
                        "thinking_source": thinking_source,
                        "response": content,
                        "answer_content": answer_content,
                        "finish_reason": choice.finish_reason,
                        "parse_error": parse_error,
                    }
                )
                result["response"] = content
                result["provider_reasoning"] = provider_reasoning
                result["cot_reasoning"] = visible_reasoning
                result["cot_reasoning_present"] = bool(visible_reasoning or thinking)
                result["final_answer_text"] = final_text
                result["numerical_pred"] = prediction
                result["answer_parse_error"] = parse_error
                result["finish_reason"] = choice.finish_reason
                result["completion_truncated"] |= choice.finish_reason == "length"
                result["api_response_model"] = reply.model
                if reply.usage:
                    result["prompt_tokens"] = reply.usage.prompt_tokens
                    result["completion_tokens"] = reply.usage.completion_tokens
                    result["total_tokens"] = reply.usage.total_tokens
                    details = getattr(reply.usage, "completion_tokens_details", None)
                    result["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)
                if prediction is not None or args.mode != "zero-shot-direct":
                    break
                if attempt < attempts - 1:
                    messages.append({"role": "assistant", "content": answer_content})
                    messages.append(
                        {
                            "role": "user",
                            "content": prompts.DIRECT_RETRY_PROMPT.format(
                                reason=parse_error or "No valid numerical value was found."
                            ),
                        }
                    )
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"[:500]
                break
    result["duration_sec"] = round(time.monotonic() - started, 3)
    result["thinking_content"] = "\n\n".join(
        f"[Attempt {item['attempt']}]\n{item['thinking_content']}"
        for item in result["thinking_attempts"]
        if item["thinking_content"]
    )
    result["thinking_present"] = bool(result["thinking_content"])
    result["thinking_source"] = ",".join(
        sorted(
            {
                item["thinking_source"]
                for item in result["thinking_attempts"]
                if item["thinking_content"]
            }
        )
    ) or ("not_returned_by_gateway" if args.provider == "gateway" else "none")
    result["thinking_attempts_json"] = json.dumps(
        result["thinking_attempts"], ensure_ascii=False
    )
    result["json_parse_success"] = result["numerical_pred"] is not None
    comparison = TSCEMEvaluator().compare(
        question["numerical_gt"], result["numerical_pred"]
    )
    result["ts_cem_score"] = int(comparison.score)
    result["ts_cem_reason"] = comparison.reason
    result["ts_cem_value_match"] = bool(comparison.value_match)
    return result


def csv_row(record: dict[str, Any]) -> dict[str, Any]:
    row = {key: record.get(key) for key in CSV_FIELDS}
    row["ground_truth_json"] = json.dumps(
        record["ground_truth_json"], ensure_ascii=False
    )
    row["ground_truth_value"] = json.dumps(
        record["ground_truth_json"].get("value"), ensure_ascii=False
    )
    row["prediction_json"] = json.dumps(
        record["numerical_pred"], ensure_ascii=False
    )
    row["prediction_value"] = json.dumps(
        record["numerical_pred"].get("value") if record["numerical_pred"] else None,
        ensure_ascii=False,
    )
    return row


def rescore_record(
    record: dict[str, Any],
    question: dict[str, Any],
    cot_direct_fallback: bool = True,
) -> None:
    answer_content, _, _ = separate_thinking(
        record["response"], record["provider_reasoning"]
    )
    if record["prompt_mode"] == "zero-shot-direct":
        record["final_answer_text"] = answer_content
        prediction, parse_error = extract_direct_answer(answer_content)
        record["cot_reasoning"] = ""
        record["cot_reasoning_present"] = bool(record["thinking_content"])
    else:
        visible_reasoning, final_text, prediction, parse_error = parse_model_response(
            answer_content,
            record["prompt_mode"],
            cot_direct_fallback,
        )
        record["cot_reasoning"] = visible_reasoning
        record["cot_reasoning_present"] = bool(
            visible_reasoning or record["thinking_content"]
        )
    record["final_answer_text"] = final_text
    record["numerical_pred"] = prediction
    record["answer_parse_error"] = parse_error
    record["json_parse_success"] = prediction is not None
    comparison = TSCEMEvaluator().compare(
        question["numerical_gt"], prediction
    )
    record["ts_cem_score"] = int(comparison.score)
    record["ts_cem_reason"] = comparison.reason
    record["ts_cem_value_match"] = bool(comparison.value_match)


def write_results(
    args: argparse.Namespace,
    experiment_id: str,
    questions: list[dict[str, Any]],
    records: dict[int, dict[str, Any]],
    manifest: dict[str, Any],
) -> tuple[dict[str, Any], Path, Path]:
    ordered = [records[index] for index in range(1, len(questions) + 1) if index in records]
    cot_direct_fallback = manifest.get("provider") != "vllm"
    for record in ordered:
        rescore_record(
            record,
            questions[record["question_id"] - 1],
            cot_direct_fallback,
        )
    base = args.output_dir / f"{experiment_id}_results"
    csv_path = base.with_suffix(".csv")
    json_path = base.with_suffix(".json")
    csv_temp = args.output_dir / f".{experiment_id}_results.csv.tmp"
    json_temp = args.output_dir / f".{experiment_id}_results.json.tmp"
    with csv_temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_row(record) for record in ordered)
    os.replace(csv_temp, csv_path)
    by_task: dict[str, Any] = {}
    for task in prompts.TASKS.values():
        selected = [record for record in ordered if record["task"] == task]
        by_task[task] = {
            "count": len(selected),
            "correct": sum(record["ts_cem_score"] for record in selected),
            "parse_success": sum(record["json_parse_success"] for record in selected),
            "thinking_present": sum(record["thinking_present"] for record in selected),
        }
    summary = {
        "scoring_parser_revision": "diagnumqa_public_parser_v2_historical_topology",
        "question_count": len(questions),
        "completed_count": len(ordered),
        "correct_count": sum(record["ts_cem_score"] for record in ordered),
        "parse_success_count": sum(record["json_parse_success"] for record in ordered),
        "thinking_present_count": sum(record["thinking_present"] for record in ordered),
        "completion_truncated_count": sum(
            record["completion_truncated"] for record in ordered
        ),
        "request_error_count": sum(bool(record["error"]) for record in ordered),
        "prompt_tokens_recorded": sum(record.get("prompt_tokens") or 0 for record in ordered),
        "completion_tokens_recorded": sum(
            record.get("completion_tokens") or 0 for record in ordered
        ),
        "api_response_models": sorted(
            {
                record.get("api_response_model")
                for record in ordered
                if record.get("api_response_model")
            }
        ),
        "by_task": by_task,
        "finished_at": utc_now(),
    }
    document = {"metadata": manifest, "summary": summary, "results": ordered}
    json_temp.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(json_temp, json_path)
    return summary, csv_path, json_path


async def run(
    args: argparse.Namespace,
    questions: list[dict[str, Any]],
    experiment_id: str,
) -> None:
    from openai import AsyncOpenAI

    checkpoint = args.output_dir / "checkpoint_results.jsonl"
    records = read_checkpoint(checkpoint, questions, args) if args.resume else {}
    pending = [
        (index, question)
        for index, question in enumerate(questions, 1)
        if index not in records
    ]
    print(f"Resumed {len(records)}; pending {len(pending)}", flush=True)
    needs_key = args.provider in {"deepseek", "gateway"}
    api_key = os.environ.get(args.api_key_env) if needs_key else "not-needed"
    if needs_key and not api_key:
        raise RuntimeError(f"Missing API key environment variable {args.api_key_env}")
    semaphore = asyncio.Semaphore(args.workers)
    async with AsyncOpenAI(
        api_key=api_key,
        base_url=args.base_url,
        timeout=300,
        max_retries=0,
    ) as client:
        tasks = [
            ask_one(index, question, args, client, semaphore)
            for index, question in pending
        ]
        with checkpoint.open("a", encoding="utf-8") as stream:
            for number, task in enumerate(asyncio.as_completed(tasks), 1):
                record = await task
                records[record["question_id"]] = record
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                if number % 25 == 0 or number == len(tasks):
                    print(f"Completed {len(records)}/{len(questions)}", flush=True)
    manifest = json.loads(
        (args.output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    summary, csv_path, json_path = write_results(
        args, experiment_id, questions, records, manifest
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"CSV: {csv_path}\nJSON: {json_path}", flush=True)
    if summary["completed_count"] != len(questions) or summary["request_error_count"]:
        raise RuntimeError("Run is incomplete; inspect errors and resume")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument(
        "--provider",
        choices=("vllm", "openai-compatible", "deepseek", "gateway"),
        default="openai-compatible",
    )
    parser.add_argument("--api-key-env", default="DIAGNUMQA_MODEL_API_KEY")
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        default="high",
    )
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-output-tokens", type=int, default=3072)
    parser.add_argument("--extra-body-json", default="{}")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send the selected protocol with provider thinking disabled",
    )
    args = parser.parse_args()
    args.thinking_enabled = not args.disable_thinking
    if args.workers < 1 or args.max_output_tokens < 1:
        parser.error("workers and max-output-tokens must be positive")
    parse_extra_body(args.extra_body_json)
    questions = load_questions(args.input)
    specification, fingerprint = make_manifest(args, questions)
    if args.validate_only:
        task_counts = Counter(prompts.TASKS[q["stage"]] for q in questions)
        sample_prompt, _, _ = prompts.prompt_and_messages(questions[0], args.mode)
        print(
            json.dumps(
                {
                    "question_count": len(questions),
                    "task_counts": task_counts,
                    "thinking_enabled": args.thinking_enabled,
                    "fingerprint": fingerprint,
                    "sample_prompt": sample_prompt,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    experiment_id = prepare_run(args, specification, fingerprint)
    asyncio.run(run(args, questions, experiment_id))


if __name__ == "__main__":
    main()
