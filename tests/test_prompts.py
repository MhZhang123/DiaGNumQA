import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "prompts"
sys.path.insert(0, str(ROOT / "code" / "evaluation"))

import prompts


def test_archived_templates_match_runtime_prompts():
    direct_user = (PROMPT_DIR / "zero_shot_direct_v1.user.txt").read_text(encoding="utf-8").rstrip("\r\n")
    assert direct_user == prompts.direct_prompt("{question}")

    question = {
        "stage": "Treatment",
        "fill_question": "What is the value? Enter only the number.",
    }
    task = prompts.TASKS[question["stage"]]
    example = prompts.ONE_SHOT_EXAMPLES[task]
    demonstration = (
        "Here is one synthetic formatting example unrelated to the test set:\n"
        f"Question: {example['question']}\n"
        f"Reasoning: {example['reasoning']}\n"
        f"Final answer: {json.dumps({'value': example['value']})}\n\n"
    )
    runtime_cot, _ = prompts.cot_prompt(question, "one-shot-cot")
    one_shot_user = (PROMPT_DIR / "one_shot_cot_v1.user.txt").read_text(encoding="utf-8").rstrip("\r\n")
    archived_cot = (
        one_shot_user.replace("{task}", task)
        .replace("{demonstration}", demonstration)
        .replace("{question}", prompts.question_text(question))
    )
    assert runtime_cot == archived_cot


def test_system_and_example_files_match_runtime_values():
    assert (PROMPT_DIR / "zero_shot_direct_v1.system.txt").read_text(encoding="utf-8").rstrip("\r\n") == prompts.DIRECT_SYSTEM_PROMPT
    assert (PROMPT_DIR / "zero_shot_cot_v1.system.txt").read_text(encoding="utf-8").rstrip("\r\n") == prompts.COT_SYSTEM_PROMPT
    assert (PROMPT_DIR / "one_shot_cot_v1.system.txt").read_text(encoding="utf-8").rstrip("\r\n") == prompts.COT_SYSTEM_PROMPT
    archived_examples = json.loads((PROMPT_DIR / "one_shot_cot_v1.example.json").read_text(encoding="utf-8"))
    assert archived_examples == prompts.ONE_SHOT_EXAMPLES


def test_prompts_do_not_expose_ground_truth_or_source_text():
    question = {
        "question_id": "002-t00001",
        "stage": "Treatment",
        "fill_question": "What is the value? Enter only the number.",
        "numerical_gt": {"type": "point", "value": 42, "unit": "mg"},
        "context": "A source | T001P01",
    }
    for mode in ("zero-shot-direct", "zero-shot-cot", "one-shot-cot"):
        prompt = prompts.build_prompt(question, mode)
        assert "42" not in prompt
        assert "A source" not in prompt
        assert question["question_id"] not in prompt
