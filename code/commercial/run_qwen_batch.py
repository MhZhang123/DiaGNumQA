#!/usr/bin/env python3
"""Run resumable Qwen4-Max Batch evaluations for three prompt modes and two thinking states."""

import argparse
import csv
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
import evaluate_openai_compatible as evaluation


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = REPO_ROOT / "data/DiaGNumQA_diabetes_guideline_questions_v1.json"
RESULTS = REPO_ROOT / "model_outputs/qwen4-max-batch"
MODEL = os.environ.get("QWEN_MODEL", "qwen4-max")
BASE_URL = os.environ.get("QWEN_BASE_URL", "")
MODES = ("zero-shot-direct", "zero-shot-cot", "one-shot-cot")
STATES = (False,)
MAX_COMPLETION_TOKENS = 4096
THINKING_BUDGET = 2048
POLL_SECONDS = 60
PRICE_INPUT_CNY_PER_M = 5.0
PRICE_OUTPUT_CNY_PER_M = 15.0


def now():
    return datetime.now(timezone.utc).isoformat()


def json_dump_atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_key(enabled, mode):
    return f"{'thinking-enabled' if enabled else 'thinking-disabled'}/{mode}"


def run_dir(enabled, mode):
    return RESULTS / ("thinking-enabled" if enabled else "thinking-disabled") / mode


def request_body(question, mode, enabled, max_tokens=MAX_COMPLETION_TOKENS):
    _, _, messages = evaluation.prompt_and_messages(question, mode)
    body = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "max_completion_tokens": max_tokens,
        "enable_thinking": enabled,
    }
    if enabled:
        body["thinking_budget"] = min(THINKING_BUDGET, max_tokens - 1)
    return body


def request_line(custom_id, body):
    return {"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body}


def load_state(path, resume):
    if path.exists():
        if not resume:
            raise RuntimeError(f"Checkpoint exists at {path}; use --resume to continue without duplicating completed work")
        return json.loads(path.read_text(encoding="utf-8"))
    if resume:
        raise RuntimeError(f"No checkpoint exists at {path}; start a new run without --resume")
    return {
        "created_at": now(), "updated_at": now(), "dataset": str(DATASET),
        "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "model": MODEL, "base_url": BASE_URL, "batch_endpoint": "/v1/chat/completions",
        "max_completion_tokens": MAX_COMPLETION_TOKENS, "thinking_budget": THINKING_BUDGET,
        "reasoning_content_available_in_batch": False,
        "pricing_reference": "Batch File, Beijing: CNY 5/M input and CNY 15/M output tokens (checked 2026-11-22)",
        "runs": {}, "created_jobs": [], "status": "preparing",
    }


def save_state(state):
    state["updated_at"] = now()
    json_dump_atomic(RESULTS / "batch_resume_state.json", state)


def append_event(path, event):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_events(path):
    latest = {}
    if not path.exists():
        return latest
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            key = (event["question_id"], event["attempt"])
            latest[key] = event
    return latest


def response_text(event):
    return event.get("content") if event.get("status_code") == 200 else ""


def parse_content(mode, content):
    if mode == "zero-shot-direct":
        prediction, error = evaluation.extract_direct_answer(content)
        return "", content.strip(), prediction, error
    reasoning, final_text, prediction, error = evaluation.extract_answer(content)
    if prediction is None and error == "missing_final_answer_marker":
        prediction, direct_error = evaluation.extract_direct_answer(content)
        if prediction is not None:
            return "", content.strip(), prediction, None
    return reasoning, final_text, prediction, error


def determine_pending(enabled, mode, questions, events):
    pending = []
    has_api_errors = False
    for index, question in enumerate(questions, 1):
        if mode == "zero-shot-direct":
            for attempt in range(1, 4):
                event = events.get((index, attempt))
                if event is None:
                    pending.append((index, attempt, question, None))
                    break
                if event.get("status_code") != 200:
                    has_api_errors = True
                    pending.append((index, attempt, question, event))
                    break
                prediction = parse_content(mode, response_text(event))[2]
                if prediction is not None:
                    break
                if attempt == 3:
                    break
        else:
            event = events.get((index, 1))
            if event is None:
                pending.append((index, 1, question, None))
            elif event.get("status_code") != 200:
                has_api_errors = True
                pending.append((index, 1, question, event))
    return pending, has_api_errors


def make_messages(question, mode, previous_events, attempt, question_index):
    _, _, messages = evaluation.prompt_and_messages(question, mode)
    if mode != "zero-shot-direct" or attempt == 1:
        return messages
    for number in range(1, attempt):
        event = previous_events[(question_index, number)]
        prior_content = response_text(event)
        _, _, _, error = parse_content(mode, prior_content)
        messages.append({"role": "assistant", "content": prior_content})
        messages.append({"role": "user", "content": evaluation.DIRECT_RETRY.format(reason=error or "No valid numerical value was found.")})
    return messages


def build_body(question, mode, enabled, attempt, previous_events, question_index):
    body = request_body(question, mode, enabled)
    body["messages"] = make_messages(question, mode, previous_events, attempt, question_index)
    return body


def read_batch_output(raw_text, expected_ids):
    rows = {}
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        custom_id = item.get("custom_id")
        if custom_id not in expected_ids:
            raise ValueError(f"Unexpected Batch custom_id: {custom_id}")
        rows[custom_id] = item
    return rows


def normalize_batch_row(item, question_id, attempt):
    response = item.get("response") or {}
    status_code = response.get("status_code")
    body = response.get("body") or {}
    error = item.get("error")
    if status_code != 200:
        message = error or body.get("error") or response.get("status_code") or "Missing successful response"
        error_text = json.dumps(message, ensure_ascii=False) if not isinstance(message, str) else message
        return {"question_id": question_id, "attempt": attempt, "status_code": status_code,
                "api_error": error_text, "content": "", "api_response_model": body.get("model"),
                "usage": body.get("usage"), "finish_reason": None, "request_id": response.get("request_id")}
    choices = body.get("choices") or []
    if not choices:
        return {"question_id": question_id, "attempt": attempt, "status_code": status_code,
                "api_error": "Successful Batch row contained no choices", "content": "",
                "api_response_model": body.get("model"), "usage": body.get("usage"),
                "finish_reason": None, "request_id": response.get("request_id")}
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    return {"question_id": question_id, "attempt": attempt, "status_code": status_code,
            "api_error": None, "content": content, "api_response_model": body.get("model"),
            "usage": body.get("usage"), "finish_reason": choices[0].get("finish_reason"),
            "request_id": response.get("request_id")}


def checkpoint_event(state, run, event):
    append_event(Path(run["events_path"]), event)
    state["updated_at"] = now()


def get_job_metadata(job):
    if isinstance(job, dict):
        return job.get("metadata") or {}
    return getattr(job, "metadata", None) or job.model_dump().get("metadata", {})


def find_or_create_batch(client, state, run, enabled, mode, pending, job_number):
    folder = run_dir(enabled, mode)
    folder.mkdir(parents=True, exist_ok=True)
    events = read_events(Path(run["events_path"]))
    short_state = "on" if enabled else "off"
    job_record = next((job for job in run["jobs"] if job.get("job_number") == job_number), None)
    if job_record is None:
        filename = f"batch_input_{short_state}_{mode}_job{job_number:02d}.jsonl"
        input_path = folder / filename
        request_ids = {}
        with input_path.open("w", encoding="utf-8") as stream:
            for index, attempt, question, _ in pending:
                custom_id = f"q{index:04d}-a{attempt}"
                body = build_body(question, mode, enabled, attempt, events, index)
                stream.write(json.dumps(request_line(custom_id, body), ensure_ascii=False) + "\n")
                request_ids[custom_id] = {"question_id": index, "attempt": attempt}
        resume_key = f"{run_key(enabled, mode)}-job{job_number:02d}-{uuid.uuid4().hex[:8]}"
        job_record = {"job_number": job_number, "resume_key": resume_key, "input_path": str(input_path),
                      "request_ids": request_ids, "request_count": len(request_ids),
                      "submitted_at": now(), "processed": False, "status": "uploading"}
        run["jobs"].append(job_record)
        save_state(state)
    input_path = Path(job_record["input_path"])
    if not input_path.exists():
        request_ids = {}
        with input_path.open("w", encoding="utf-8") as stream:
            for index, attempt, question, _ in pending:
                custom_id = f"q{index:04d}-a{attempt}"
                body = build_body(question, mode, enabled, attempt, events, index)
                stream.write(json.dumps(request_line(custom_id, body), ensure_ascii=False) + "\n")
                request_ids[custom_id] = {"question_id": index, "attempt": attempt}
        job_record["request_ids"] = request_ids
        job_record["request_count"] = len(request_ids)
    request_ids = job_record["request_ids"]
    resume_key = job_record["resume_key"]

    file_id = None
    if input_path.stat().st_size == 0:
        raise ValueError(f"Refusing to upload an empty batch file: {input_path}")
    file_id = job_record.get("input_file_id")
    if not file_id:
        with input_path.open("rb") as stream:
            uploaded = client.files.create(file=stream, purpose="batch")
        file_id = uploaded.id
        job_record["input_file_id"] = file_id
        job_record["status"] = "creating_batch"
        save_state(state)

    matches = []
    try:
        listed = client.batches.list(limit=100)
        matches = [item for item in listed.data if get_job_metadata(item).get("resume_key") == resume_key]
    except Exception:
        matches = []
    if job_record.get("batch_id"):
        batch = client.batches.retrieve(job_record["batch_id"])
    elif matches:
        batch = matches[0]
    else:
        batch = client.batches.create(
            input_file_id=file_id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"ds_name": f"qwen4max-{short_state}-{mode}-j{job_number:02d}",
                      "ds_description": "Full-dataset numerical medical benchmark; resumable checkpointed evaluation",
                      "resume_key": resume_key},
        )
    job_record["batch_id"] = batch.id
    job_record["status"] = batch.status
    job_record["created_at"] = now()
    save_state(state)
    print(f"Submitted {run_key(enabled, mode)} job {job_number}: {batch.id} ({len(request_ids)} requests)", flush=True)


def download_file_text(client, file_id):
    response = client.files.content(file_id)
    if hasattr(response, "text"):
        return response.text
    if hasattr(response, "read"):
        content = response.read()
        return content.decode("utf-8") if isinstance(content, bytes) else content
    content = getattr(response, "content", b"")
    return content.decode("utf-8") if isinstance(content, bytes) else str(content)


def process_completed_job(client, state, enabled, mode, run, job, batch):
    job["status"] = batch.status
    job["output_file_id"] = getattr(batch, "output_file_id", None)
    job["error_file_id"] = getattr(batch, "error_file_id", None)
    job["request_counts"] = getattr(batch, "request_counts", None).model_dump() if getattr(batch, "request_counts", None) else None
    if job["output_file_id"]:
        raw = download_file_text(client, job["output_file_id"])
        output_path = Path(job["input_path"]).with_name(Path(job["input_path"]).stem + "_output.jsonl")
        output_path.write_text(raw, encoding="utf-8")
        job["output_path"] = str(output_path)
        expected_ids = set(job["request_ids"])
        rows = read_batch_output(raw, expected_ids)
        events_path = Path(run["events_path"])
        prior_events = read_events(events_path)
        for custom_id, mapping in job["request_ids"].items():
            key = (mapping["question_id"], mapping["attempt"])
            if key in prior_events and prior_events[key].get("status_code") == 200:
                continue
            item = rows.get(custom_id)
            if item is None:
                event = {"question_id": mapping["question_id"], "attempt": mapping["attempt"],
                         "status_code": None, "api_error": "Request missing from Batch output file",
                         "content": "", "batch_id": job["batch_id"], "custom_id": custom_id}
            else:
                event = normalize_batch_row(item, mapping["question_id"], mapping["attempt"])
                event["batch_id"] = job["batch_id"]
                event["custom_id"] = custom_id
            checkpoint_event(state, run, event)
            prior_events[key] = event
        job["output_processed_at"] = now()
    if job["error_file_id"]:
        raw_errors = download_file_text(client, job["error_file_id"])
        error_path = Path(job["input_path"]).with_name(Path(job["input_path"]).stem + "_errors.jsonl")
        error_path.write_text(raw_errors, encoding="utf-8")
        job["error_path"] = str(error_path)
        prior_events = read_events(Path(run["events_path"]))
        for line in raw_errors.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            custom_id = item.get("custom_id")
            mapping = job["request_ids"].get(custom_id)
            if not mapping:
                continue
            key = (mapping["question_id"], mapping["attempt"])
            if key in prior_events and prior_events[key].get("status_code") == 200:
                continue
            event = {"question_id": mapping["question_id"], "attempt": mapping["attempt"],
                     "status_code": None, "api_error": json.dumps(item.get("error", item), ensure_ascii=False),
                     "content": "", "batch_id": job["batch_id"], "custom_id": custom_id}
            checkpoint_event(state, run, event)
    job["processed"] = True
    job["processed_at"] = now()
    save_state(state)


def current_attempts(mode, events):
    by_question = {}
    for (qid, attempt), event in events.items():
        by_question.setdefault(qid, {})[attempt] = event
    return by_question


def finalize_run(enabled, mode, questions, run, events):
    folder = run_dir(enabled, mode)
    key = run_key(enabled, mode)
    records = {}
    by_question = current_attempts(mode, events)
    for index, question in enumerate(questions, 1):
        question_events = by_question.get(index, {})
        ordered = [question_events[n] for n in sorted(question_events)]
        success_events = [event for event in ordered if event.get("status_code") == 200]
        if not success_events:
            continue
        if mode == "zero-shot-direct":
            selected = None
            prediction = None
            parse_error = None
            for event in success_events:
                selected = event
                prediction, parse_error = evaluation.extract_direct_answer(event.get("content", ""))
                if prediction is not None:
                    break
            if selected is None:
                continue
            visible_reasoning, final_text = "", selected.get("content", "").strip()
        else:
            selected = success_events[0]
            visible_reasoning, final_text, prediction, parse_error = parse_content(mode, selected.get("content", ""))

        record = evaluation.base_result(index, question, mode, "qwen4-max")
        record["response"] = selected.get("content", "")
        record["provider_reasoning"] = ""
        record["cot_reasoning"] = visible_reasoning
        record["cot_reasoning_present"] = bool(visible_reasoning)
        record["final_answer_text"] = final_text
        record["numerical_pred"] = prediction
        record["json_parse_success"] = prediction is not None
        record["answer_parse_error"] = parse_error
        record["finish_reason"] = selected.get("finish_reason")
        record["prompt_tokens"] = sum((event.get("usage") or {}).get("prompt_tokens", 0) for event in success_events) or None
        record["completion_tokens"] = sum((event.get("usage") or {}).get("completion_tokens", 0) for event in success_events) or None
        record["duration_sec"] = 0
        record["error"] = None
        comp = evaluation.TSCEMEvaluator().compare(question["numerical_gt"], prediction)
        record.update({
            "ts_cem_score": int(comp.score), "ts_cem_reason": comp.reason,
            "ts_cem_value_match": bool(comp.value_match),
            "thinking_enabled": enabled,
            "thinking_content": "",
            "thinking_present": False,
            "thinking_source": "not_returned_by_batch" if enabled else "disabled",
            "thinking_attempts": [{
                "attempt": event["attempt"], "thinking_content": "",
                "thinking_source": "not_returned_by_batch" if enabled else "disabled",
                "response": event.get("content", ""), "answer_content": event.get("content", ""),
                "finish_reason": event.get("finish_reason"), "parse_error": parse_content(mode, event.get("content", ""))[3]
                              if mode != "zero-shot-direct" else evaluation.extract_direct_answer(event.get("content", ""))[1],
                "api_error": None, "usage": event.get("usage"), "batch_id": event.get("batch_id"),
            } for event in ordered if event.get("status_code") == 200],
            "completion_truncated": selected.get("finish_reason") == "length",
            "attempt_count": len(success_events),
            "api_response_model": selected.get("api_response_model"),
            "total_tokens": sum((event.get("usage") or {}).get("total_tokens", 0) for event in success_events) or None,
            "reasoning_tokens": None,
        })
        records[index] = record

    if len(records) != 1232:
        raise RuntimeError(f"Cannot finalize {key}: only {len(records)}/1,232 questions have successful model responses")
    manifest = {
        "experiment_id": f"EXP_{mode.upper().replace('-', '_')}_{'THINKING' if enabled else 'NO_THINKING'}_BATCH",
        "created_at": run.get("started_at", now()), "protocol": "qwen4_max_batch_numerical_v1",
        "provider": "Alibaba Cloud Model Studio Batch File", "model_registration": "qwen4-max",
        "served_model": MODEL, "response_model_ids": sorted({r.get("api_response_model") for r in records.values()}),
        "base_url": BASE_URL, "source_file": str(DATASET),
        "source_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(), "question_count": 1232,
        "prompt_mode": mode, "temperature": 0, "temperature_effective": 0,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "thinking_enabled": enabled,
        "batch_request_parameters": {"enable_thinking": enabled,
                                     "thinking_budget": THINKING_BUDGET if enabled else None},
        "reasoning_content_available": False,
        "reasoning_content_limitation": "Batch result files omit message.reasoning_content; visible CoT in message.content is retained.",
        "batch_jobs": [{k: job.get(k) for k in ("batch_id", "input_file_id", "output_file_id", "error_file_id", "status", "request_count")}
                       for job in run["jobs"]],
        "scoring": "TS_CEM value_only_exact_match", "direct_format_retries": 3,
    }
    args = type("Args", (), {"output_dir": folder, "mode": mode})()
    summary, csv_path, json_path = evaluation.write_results(args, manifest["experiment_id"], questions, records, manifest)
    run["final_result_json"] = str(json_path)
    run["final_result_csv"] = str(csv_path)
    run["summary"] = summary
    run["status"] = "complete"
    run["completed_at"] = now()
    print(f"Verified {key}: {summary['correct_count']}/1232, result {json_path}", flush=True)


def create_job_if_needed(client, state, enabled, mode, questions, run, resume_errors):
    events = read_events(Path(run["events_path"]))
    pending, has_errors = determine_pending(enabled, mode, questions, events)
    if has_errors and not resume_errors:
        run["status"] = "paused_for_resume"
        run["pending_requests"] = len(pending)
        run["latest_errors"] = [e.get("api_error") for e in events.values() if e.get("status_code") != 200][-20:]
        save_state(state)
        return False
    if not pending:
        if not run.get("status") == "complete":
            finalize_run(enabled, mode, questions, run, events)
            save_state(state)
        return False
    job_number = len(run["jobs"]) + 1
    find_or_create_batch(client, state, run, enabled, mode, pending, job_number)
    run["status"] = "submitted"
    run["pending_requests"] = len(pending)
    save_state(state)
    return True


def download_if_terminal(client, state, enabled, mode, run, job):
    batch = client.batches.retrieve(job["batch_id"])
    job["status"] = batch.status
    job["request_counts"] = getattr(batch, "request_counts", None).model_dump() if getattr(batch, "request_counts", None) else None
    job["output_file_id"] = getattr(batch, "output_file_id", None)
    job["error_file_id"] = getattr(batch, "error_file_id", None)
    job["last_checked_at"] = now()
    save_state(state)
    if batch.status == "completed" or batch.status in ("failed", "expired", "cancelled"):
        if job["output_file_id"] or job["error_file_id"]:
            process_completed_job(client, state, enabled, mode, run, job, batch)
        else:
            job["processed"] = True
            job["terminal_error"] = getattr(batch, "errors", None).model_dump() if getattr(batch, "errors", None) else batch.status
            save_state(state)
        return True
    return False


def write_summary(state):
    rows = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    for enabled in STATES:
        for mode in MODES:
            run = state["runs"].get(run_key(enabled, mode), {})
            events_path = run.get("events_path")
            if events_path:
                for event in read_events(Path(events_path)).values():
                    if event.get("status_code") == 200:
                        usage = event.get("usage") or {}
                        total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                        total_completion_tokens += int(usage.get("completion_tokens") or 0)
            if not run.get("summary"):
                continue
            summary = run["summary"]
            rows.append({"model": "Qwen4-Max", "thinking": "enabled" if enabled else "disabled",
                         "prompt_mode": mode, "questions": summary["question_count"],
                         "correct": summary["correct_count"], "accuracy_percent": 100 * summary["correct_count"] / summary["question_count"],
                         "diagnosis_correct": summary["by_task"]["diagnosis"]["correct"],
                         "treatment_correct": summary["by_task"]["treatment"]["correct"],
                         "follow_up_correct": summary["by_task"]["follow-up"]["correct"],
                         "parsed": summary["parse_success_count"], "truncated": summary["completion_truncated_count"],
                         "result_json": run.get("final_result_json")})
    estimated_cost = (total_prompt_tokens * PRICE_INPUT_CNY_PER_M +
                      total_completion_tokens * PRICE_OUTPUT_CNY_PER_M) / 1_000_000
    json_dump_atomic(RESULTS / "batch_usage_estimate.json", {
        "successful_request_prompt_tokens": total_prompt_tokens,
        "successful_request_completion_tokens": total_completion_tokens,
        "estimated_batch_file_cost_cny_before_credits": round(estimated_cost, 4),
        "input_price_cny_per_million": PRICE_INPUT_CNY_PER_M,
        "output_price_cny_per_million": PRICE_OUTPUT_CNY_PER_M,
        "note": "Estimate from API usage; actual billing may differ due account credits, billing rules, or returned usage fields.",
    })
    if rows:
        with (RESULTS / "six_runs_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# Qwen4-Max Batch Evaluation", "",
             "The six full-dataset Batch File runs use the same 1,232 English questions, established prompts,",
             "temperature=0, max_completion_tokens=4,096 and TS-CEM scoring.",
             "Thinking content availability: Batch output omits hidden reasoning_content. Visible reasoning",
             "written into the answer body by CoT prompts is retained in the detailed result files.", "",
             "| Thinking | Prompt mode | Correct / 1,232 | Accuracy | Diagnosis / 449 | Treatment / 400 | Follow-up / 383 | Parsed | Truncated |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['thinking']} | {row['prompt_mode']} | {row['correct']}/1,232 | {row['accuracy_percent']:.2f}% | "
                     f"{row['diagnosis_correct']}/449 | {row['treatment_correct']}/400 | {row['follow_up_correct']}/383 | "
                     f"{row['parsed']}/1,232 | {row['truncated']} |")
    if len(rows) < 6:
        lines += ["", f"Progress: {len(rows)}/6 runs finalized. Re-run with `--resume` to continue pending work without resubmitting completed questions."]
    lines.append("")
    (RESULTS / "six_runs_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Continue pending or failed requests from saved Batch IDs and per-question checkpoints")
    parser.add_argument("--poll-seconds", type=int, default=POLL_SECONDS)
    args = parser.parse_args()
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY must be supplied through the process environment")
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=BASE_URL, timeout=300, max_retries=2)
    available = {item.id for item in client.models.list().data}
    if MODEL not in available:
        raise RuntimeError(f"Qwen4-Max was not listed on the Batch endpoint; available IDs include {sorted(available)[:20]}")
    questions = evaluation.load_questions(DATASET)
    if len(questions) != 1232:
        raise ValueError(f"Expected 1,232 questions; found {len(questions)}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    state_path = RESULTS / "batch_resume_state.json"
    state = load_state(state_path, args.resume)
    if state["dataset_sha256"] != hashlib.sha256(DATASET.read_bytes()).hexdigest():
        raise RuntimeError("Dataset changed since this run started; refusing to mix checkpoints")
    for enabled in STATES:
        for mode in MODES:
            key = run_key(enabled, mode)
            run = state["runs"].setdefault(key, {
                "started_at": now(), "status": "pending", "jobs": [],
                "events_path": str(run_dir(enabled, mode) / "checkpoint_events.jsonl"),
            })
            Path(run["events_path"]).parent.mkdir(parents=True, exist_ok=True)
    state["status"] = "resuming" if args.resume else "submitting"
    if args.resume:
        for run in state["runs"].values():
            for job in run.get("jobs", []):
                if job.get("terminal_error"):
                    job["terminal_error_resolved"] = True
    save_state(state)

    # Submit a first full batch per condition unless an earlier Batch ID/checkpoint exists.
    for enabled in STATES:
        for mode in MODES:
            run = state["runs"][run_key(enabled, mode)]
            if run.get("status") == "complete":
                continue
            if not run["jobs"]:
                pending = [(index, 1, question, None) for index, question in enumerate(questions, 1)]
                find_or_create_batch(client, state, run, enabled, mode, pending, 1)
            for job in run["jobs"]:
                if not job.get("batch_id") and not job.get("processed"):
                    pending, _ = determine_pending(enabled, mode, questions, read_events(Path(run["events_path"])))
                    find_or_create_batch(client, state, run, enabled, mode, pending, job["job_number"])

    pause_for_errors = False
    while True:
        active = []
        for enabled in STATES:
            for mode in MODES:
                run = state["runs"][run_key(enabled, mode)]
                if run.get("status") == "complete":
                    continue
                for job in run["jobs"]:
                    if not job.get("processed") and job.get("batch_id"):
                        is_terminal = download_if_terminal(client, state, enabled, mode, run, job)
                        if not is_terminal:
                            active.append((enabled, mode, job))
                save_state(state)
        if active:
            print(f"Batch jobs still running: {len(active)}; next check in {args.poll_seconds}s", flush=True)
            time.sleep(max(10, args.poll_seconds))
            continue

        added_job = False
        pending_work = False
        for enabled in STATES:
            for mode in MODES:
                run = state["runs"][run_key(enabled, mode)]
                if run.get("status") == "complete":
                    continue
                if any(job.get("terminal_error") and not job.get("terminal_error_resolved") for job in run["jobs"]):
                    run["status"] = "paused_for_resume"
                    run["pending_requests"] = 1232 - len(read_events(Path(run["events_path"])))
                    state["status"] = "paused_for_resume"
                    save_state(state)
                    pause_for_errors = True
                    continue
                events = read_events(Path(run["events_path"]))
                pending, has_errors = determine_pending(enabled, mode, questions, events)
                if has_errors and not args.resume:
                    run["status"] = "paused_for_resume"
                    run["pending_requests"] = len(pending)
                    run["latest_errors"] = [e.get("api_error") for e in events.values() if e.get("status_code") != 200][-20:]
                    pause_for_errors = True
                    pending_work = True
                    continue
                if pending:
                    pending_work = True
                    job_number = len(run["jobs"]) + 1
                    find_or_create_batch(client, state, run, enabled, mode, pending, job_number)
                    run["status"] = "submitted"
                    run["pending_requests"] = len(pending)
                    added_job = True
                else:
                    finalize_run(enabled, mode, questions, run, events)
                    run["pending_requests"] = 0
                save_state(state)
        write_summary(state)
        if added_job:
            args.resume = False
            continue
        if pause_for_errors:
            state["status"] = "paused_for_resume"
            save_state(state)
            print("Some requests did not succeed. Successful question checkpoints are saved; after resolving billing or API errors, rerun this script with --resume.", flush=True)
            return
        if not pending_work and all(run.get("status") == "complete" for run in state["runs"].values()):
            state["status"] = "complete"
            state["finished_at"] = now()
            save_state(state)
            write_summary(state)
            print("All six Qwen4-Max Batch runs completed and were verified.", flush=True)
            return
        state["status"] = "paused_for_resume"
        save_state(state)
        print("Work remains pending. Rerun with --resume to continue from saved checkpoints.", flush=True)
        return


if __name__ == "__main__":
    main()
