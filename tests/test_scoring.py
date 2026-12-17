from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "evaluation"))

import evaluate_openai_compatible as evaluator
from ts_cem import TSCEMEvaluator


def test_scoring_module_placeholder():
    scorer = ROOT / "code" / "evaluation" / "ts_cem.py"
    if not scorer.exists():
        assert not scorer.exists()
        return

    text = scorer.read_text(encoding="utf-8")
    assert "TSCEMEvaluator" in text


def test_direct_parser_accepts_json_and_pair_but_rejects_rationale_numbers():
    parsed, error = evaluator.extract_direct_answer('{"value": 7.0}')
    assert error is None
    assert parsed == {"value": 7.0}
    parsed, error = evaluator.extract_direct_answer("(30, 49)")
    assert error is None
    assert parsed == {"value": [30.0, 49.0]}
    parsed, error = evaluator.extract_direct_answer("The value is 42.")
    assert parsed is None
    assert error is not None


def test_cot_parser_uses_only_final_answer_json():
    response = "Reasoning: The wrong intermediate number is 999.\nFinal answer: {\"value\": 8}"
    reasoning, final_text, prediction, error = evaluator.extract_answer(response)
    assert error is None
    assert reasoning == "The wrong intermediate number is 999."
    assert prediction == {"value": 8}
    assert final_text == '{"value": 8}'


def test_cot_fallback_follows_historical_run_topology():
    response = 'The answer is {"value": 8}'
    with_fallback = evaluator.parse_model_response(response, "zero-shot-cot", True)
    without_fallback = evaluator.parse_model_response(response, "zero-shot-cot", False)
    assert with_fallback[2] == {"value": 8}
    assert without_fallback[2] is None
    assert without_fallback[3] == "missing_final_answer_marker"


def test_value_exact_match_ignores_numeric_representation():
    scorer = TSCEMEvaluator()
    assert scorer.compare({"value": 7}, {"value": 7.0}).score == 1.0
    assert scorer.compare({"value": [30, 49]}, {"value": [30.0, 49.0]}).score == 1.0
    assert scorer.compare({"value": 7}, {"value": 8}).score == 0.0
