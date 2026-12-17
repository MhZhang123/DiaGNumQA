"""Exact English prompt protocol used by the released DiaGNumQA evaluation."""

from __future__ import annotations

import json
import re
from typing import Any


PROTOCOL_VERSION = "visible_cot_numerical_v1"
TASKS = {
    "Diagnosis": "diagnosis",
    "Treatment": "treatment",
    "Follow-up": "follow-up",
}
FINAL_MARKER = "Final answer:"

COT_SYSTEM_PROMPT = (
    "You are a careful clinical assistant. Respond in English. Show a concise, "
    "explicit step-by-step explanation under 'Reasoning:'. Then end with exactly "
    "one line beginning 'Final answer:' followed by a JSON object containing "
    "only the numeric 'value' field. Use {\"value\": number} for a single "
    "number or {\"value\": [lower, upper]} for a range. Do not put units, "
    "operators, comparison symbols, or extra fields in that JSON."
)
DIRECT_SYSTEM_PROMPT = (
    "Return only a JSON object with a numerical value field; no type, unit, or operator."
)
DIRECT_RETRY_PROMPT = (
    "The previous response could not be parsed as a numerical value.\n"
    "Error: {reason}\n\n"
    "Re-output the answer strictly in this format:\n"
    "  {{\"value\":<number>}} or {{\"value\":[<lower>,<upper>]}}\n\n"
    "Do not include type, unit, operator, or explanation.\n"
    "Return only one line of JSON:"
)

ONE_SHOT_EXAMPLES = {
    "diagnosis": {
        "id": "synthetic-diagnosis-v1",
        "question": (
            "In a synthetic screening protocol, an index score of 12 or higher "
            "triggers review. A patient's index score is 15. How many points "
            "above the threshold is the score? Enter only the number."
        ),
        "reasoning": (
            "The threshold is 12 and the observed score is 15. Subtracting 12 "
            "from 15 gives 3 points."
        ),
        "value": 3,
    },
    "treatment": {
        "id": "synthetic-treatment-v1",
        "question": (
            "In a synthetic treatment schedule, the prescribed dose is 20 mg "
            "per day for 5 days. What is the total prescribed dose in mg? "
            "Enter only the number."
        ),
        "reasoning": (
            "The daily dose is 20 mg and the duration is 5 days. Multiplying "
            "20 by 5 gives 100 mg."
        ),
        "value": 100,
    },
    "follow-up": {
        "id": "synthetic-follow-up-v1",
        "question": (
            "In a synthetic follow-up schedule, visits occur at weeks 3 and 8. "
            "How many weeks separate the visits? Enter only the number."
        ),
        "reasoning": (
            "The visits occur at weeks 3 and 8. Subtracting 3 from 8 gives an "
            "interval of 5 weeks."
        ),
        "value": 5,
    },
}


def normalize_question_text(text: str) -> str:
    """Remove parenthetical source-language glosses and reject non-English text."""

    normalized = re.sub(r"\s*\([\u4e00-\u9fff]+\)", "", text)
    if re.search(r"[\u4e00-\u9fff]", normalized):
        raise ValueError("The public question text must be English.")
    return normalized


def question_text(question: dict[str, Any]) -> str:
    return normalize_question_text(question["fill_question"])


def direct_prompt(question_text_value: str) -> str:
    return f"""You are a highly rigorous clinical medicine expert. Answer the following clinical question using your medical knowledge. Return only the requested numerical value.

{question_text_value}

[Output format]
Return exactly one line of JSON containing only the value field.
For one number: {{"value":<number>}}
For a range: {{"value":[<lower number>,<upper number>]}}
Do not include type, unit, operator, comparison symbols, explanations, or other fields. The question already specifies the units and comparison direction.

Final JSON output:"""


def cot_prompt(question: dict[str, Any], mode: str) -> tuple[str, str | None]:
    task = TASKS[question["stage"]]
    instruction = (
        f"Clinical task: {task}.\n"
        "Work through the clinical facts step by step in English. Keep the "
        "explanation concise and show it under 'Reasoning:'. The final line "
        "must be 'Final answer:' followed by valid JSON with only a numeric "
        "value. For a range, use [lower, upper].\n"
    )
    if mode == "one-shot-cot":
        example = ONE_SHOT_EXAMPLES[task]
        demonstration = (
            "Here is one synthetic formatting example unrelated to the test set:\n"
            f"Question: {example['question']}\n"
            f"Reasoning: {example['reasoning']}\n"
            f"Final answer: {json.dumps({'value': example['value']})}\n\n"
        )
        example_id = example["id"]
    elif mode == "zero-shot-cot":
        demonstration = ""
        example_id = None
    else:
        raise ValueError(f"CoT prompt does not support mode {mode!r}")
    prompt = (
        instruction
        + demonstration
        + f"Now answer this {task} question:\n{question_text(question)}\n\nReasoning:"
    )
    return prompt, example_id


def build_prompt(question: dict[str, Any], mode: str) -> str:
    if mode == "zero-shot-direct":
        return direct_prompt(question_text(question))
    prompt, _ = cot_prompt(question, mode)
    return prompt


def system_prompt(mode: str) -> str:
    return DIRECT_SYSTEM_PROMPT if mode == "zero-shot-direct" else COT_SYSTEM_PROMPT


def prompt_and_messages(
    question: dict[str, Any], mode: str
) -> tuple[str, str | None, list[dict[str, str]]]:
    prompt = build_prompt(question, mode)
    if mode == "one-shot-cot":
        example_id = ONE_SHOT_EXAMPLES[TASKS[question["stage"]]]["id"]
    else:
        example_id = None
    messages = [
        {"role": "system", "content": system_prompt(mode)},
        {"role": "user", "content": prompt},
    ]
    return prompt, example_id, messages
