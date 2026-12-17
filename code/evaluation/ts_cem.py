# -*- coding: utf-8 -*-
"""Value-only exact match for numerical answers.

The dataset may retain ``type``, ``unit`` and ``operator`` as question metadata,
but only ``value`` is scored. The historical class and result names remain for
callers that already import TS_CEM.

The module is dependency-free and can be imported by the evaluation workflow:

    from TS_CEM import TSCEMEvaluator
    evaluator = TSCEMEvaluator()
    detail = evaluator.compare(ground_truth, prediction)
    score = detail.exact  # bool, or evaluator.evaluate(...) -> 0.0/1.0
"""

from __future__ import annotations

import math
import random
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


ANSWER_TYPES = ("point", "interval", "threshold")
OPERATORS = (">", ">=", "<", "<=")


@dataclass(frozen=True)
class UnitSpec:
    """Canonical unit metadata.

    ``factor`` converts a value into the canonical unit for its dimension.
    Semantic labels use factor 1.0 and are only equivalent to their aliases.
    """

    canonical: str
    dimension: str
    factor: float


@dataclass(frozen=True)
class CanonicalAnswer:
    answer_type: str
    value: Any
    unit: str
    operator: Optional[str]


@dataclass(frozen=True)
class TSCEMResult:
    """Auditable comparison of one ground-truth/prediction pair."""

    exact: bool
    ground_truth_valid: bool
    prediction_valid: bool
    type_match: Optional[bool]
    unit_match: Optional[bool]
    value_match: bool
    operator_match: Optional[bool]
    reason: str
    ground_truth_type: Optional[str] = None
    prediction_type: Optional[str] = None
    ground_truth_unit: Optional[str] = None
    prediction_unit: Optional[str] = None

    @property
    def score(self) -> float:
        return 1.0 if self.exact else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "exact": self.exact,
            "score": self.score,
            "ground_truth_valid": self.ground_truth_valid,
            "prediction_valid": self.prediction_valid,
            "type_match": self.type_match,
            "unit_match": self.unit_match,
            "value_match": self.value_match,
            "operator_match": self.operator_match,
            "reason": self.reason,
            "ground_truth_type": self.ground_truth_type,
            "prediction_type": self.prediction_type,
            "ground_truth_unit": self.ground_truth_unit,
            "prediction_unit": self.prediction_unit,
        }


def _unit_key(value: Any) -> str:
    """Normalize typography without applying clinical equivalence."""
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFKC", value).strip()
    text = text.replace("\u00b5", "u").replace("\u03bc", "u")
    text = text.replace("\u2103", "degc").replace("\u00b0", "deg")
    text = text.replace("\u00d7", "x").replace("\u00b2", "2").replace("\u00b3", "3")
    text = text.casefold()
    text = re.sub(r"\s+", "", text)
    return text


def _spec(canonical: str, dimension: str, factor: float, *aliases: str) -> Tuple[UnitSpec, Tuple[str, ...]]:
    return UnitSpec(canonical, dimension, factor), aliases


# Retained for callers that import the old unit helpers. Unit factors are not
# applied by the value-only evaluator.
_UNIT_DEFINITIONS: Tuple[Tuple[UnitSpec, Tuple[str, ...]], ...] = (
    _spec("%", "percent", 1.0, "%", "percent", "percentage", "\uff05"),
    _spec("mg/dL", "mass_concentration", 1.0, "mg/dl", "mg/dL"),
    _spec("mmol/L", "molar_concentration", 1.0, "mmol/l", "mmol/L"),
    _spec("mg/g creatinine", "mass_per_mass", 1.0, "mg/g creatinine"),
    _spec("mg", "mass", 1.0, "mg"),
    _spec("mg", "mass", 1000.0, "g", "gram", "grams"),
    _spec("mg", "mass", 1_000_000.0, "kg", "kilogram", "kilograms"),
    _spec("mm", "length", 0.001, "um", "micrometer", "micrometers", "micron"),
    _spec("mm", "length", 1.0, "mm", "millimeter", "millimeters"),
    _spec("mm", "length", 10.0, "cm", "centimeter", "centimeters"),
    _spec("mm", "length", 1000.0, "m", "meter", "meters"),
    _spec("mmHg", "pressure", 1.0, "mmhg", "mm Hg", "mm-Hg"),
    _spec("degC", "temperature", 1.0, "degc", "c", "celsius", "degrees c"),
    _spec("kcal/d", "energy_per_time", 1.0, "kcal/d", "kcal/day"),
    _spec("mL/min/1.73m2", "gfr", 1.0, "ml/min/1.73 m2", "mL/min/1.73 m²", "ml/min/1.73m2"),
    _spec("/mm3", "count_per_volume", 1.0, "/mm3", "/mm³"),
    _spec("U", "international_unit", 1.0, "u", "U", "unit", "units",
          "units (short-acting insulin, subcutaneous)"),
    _spec("beats/min", "heart_rate", 1.0, "beats/min", "bpm"),
    _spec("breaths/min", "respiratory_rate", 1.0, "breaths/min"),
    _spec("min", "time", 1.0, "min", "minute", "minutes"),
    _spec("min", "time", 60.0, "h", "hour", "hours"),
    _spec("min", "time", 1440.0, "d", "day", "days"),
    _spec("min", "time", 10080.0, "week", "weeks"),
    _spec("month", "calendar_duration", 1.0, "month", "months", "\u4e2a\u6708"),
    _spec("month", "calendar_duration", 12.0, "year", "years", "yr", "yrs", "\u5e74"),
    # Semantic/count units.  Equal words are aliases; different concepts do
    # not become equivalent merely because both contain a number.
    _spec("quadrant", "quadrant_count", 1.0, "quadrant", "quadrants",
          "retinal quadrants"),
    _spec("point", "score_point", 1.0, "point", "points"),
    _spec("grade", "grade", 1.0, "grade", "grades"),
    _spec("scale step", "scale_step", 1.0, "scale step", "ETDRS scale step",
          "ETDRS scale steps"),
    _spec("group", "group", 1.0, "group"),
    _spec("stage", "stage", 1.0, "stage", "stages"),
    _spec("time", "time_count", 1.0, "time", "times"),
    _spec("hemorrhage", "hemorrhage_count", 1.0, "hemorrhage", "hemorrhages",
          "intraretinal hemorrhages per quadrant"),
    _spec("spot", "spot_count", 1.0, "spot", "spots"),
    _spec("medication", "medication_count", 1.0, "medication", "medications"),
    _spec("antihypertensive medication class", "medication_class_count", 1.0,
          "antihypertensive medication class", "antihypertensive medication classes"),
    _spec("letter", "letter_count", 1.0, "letter", "letters"),
    _spec("decimal", "decimal", 1.0, "decimal"),
    _spec("HR", "hazard_ratio", 1.0, "hr"),
    _spec("characteristic", "characteristic_count", 1.0, "characteristic", "characteristics"),
    _spec("Snellen denominator (20/x)", "snellen_denominator", 1.0,
          "snellen denominator (20/x)", "snellen denominator(20/x)"),
    _spec("weeks of gestation", "gestational_week", 1.0, "week of gestation", "weeks of gestation"),
    _spec("weeks postpartum", "postpartum_week", 1.0, "week postpartum", "weeks postpartum"),
    _spec("years of age", "age_year", 1.0, "year of age", "years of age"),
)

UNIT_REGISTRY: Dict[str, UnitSpec] = {}
for _unit_spec, _aliases in _UNIT_DEFINITIONS:
    for _alias in _aliases:
        UNIT_REGISTRY[_unit_key(_alias)] = _unit_spec


def canonicalize_unit(unit: Any) -> Optional[UnitSpec]:
    """Return a registered unit or ``None`` for an unknown unit string."""
    return UNIT_REGISTRY.get(_unit_key(unit))


def _is_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _close(a: float, b: float, rel_tol: float, abs_tol: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)


class TSCEMEvaluator:
    """Compare only numeric ``value`` fields, retaining legacy report keys."""

    UNIT_REGISTRY = UNIT_REGISTRY

    def __init__(self, rel_tol: float = 1e-9, abs_tol: float = 1e-12,
                 alpha_fp: Optional[float] = None, alpha_fn: Optional[float] = None):
        # ``alpha_fp``/``alpha_fn`` are accepted for source compatibility with
        # the retired MNDS constructor; this evaluator returns a binary match.
        del alpha_fp, alpha_fn
        self.rel_tol = rel_tol
        self.abs_tol = abs_tol

    def validate_answer(self, answer: Any) -> List[str]:
        value = answer.get("value") if isinstance(answer, Mapping) else answer
        if value is None:
            return ["missing_value"]
        if _is_number(value):
            return []
        if isinstance(value, (list, tuple)) and len(value) == 2 and all(_is_number(v) for v in value):
            return []
        return ["invalid_value"]

    def compare(self, ground_truth: Any, prediction: Any) -> TSCEMResult:
        gt_errors = self.validate_answer(ground_truth)
        pred_errors = self.validate_answer(prediction)
        gt_type = ground_truth.get("type") if isinstance(ground_truth, Mapping) else None
        pred_type = prediction.get("type") if isinstance(prediction, Mapping) else None
        gt_unit = ground_truth.get("unit") if isinstance(ground_truth, Mapping) else None
        pred_unit = prediction.get("unit") if isinstance(prediction, Mapping) else None
        if gt_errors:
            return TSCEMResult(False, False, not pred_errors, None, None, False, None,
                                "ground_truth_invalid:" + ",".join(gt_errors), gt_type, pred_type, gt_unit, pred_unit)
        if pred_errors:
            return TSCEMResult(False, True, False, None, None, False, None,
                                "prediction_invalid:" + ",".join(pred_errors), gt_type, pred_type, gt_unit, pred_unit)
        gt_value = ground_truth.get("value") if isinstance(ground_truth, Mapping) else ground_truth
        pred_value = prediction.get("value") if isinstance(prediction, Mapping) else prediction
        if isinstance(gt_value, (list, tuple)) or isinstance(pred_value, (list, tuple)):
            value_match = (
                isinstance(gt_value, (list, tuple))
                and isinstance(pred_value, (list, tuple))
                and all(_close(a, b, self.rel_tol, self.abs_tol) for a, b in zip(gt_value, pred_value))
            )
        else:
            value_match = _close(gt_value, pred_value, self.rel_tol, self.abs_tol)
        return TSCEMResult(value_match, True, True, None, None, value_match, None,
                           "exact_match" if value_match else "value_mismatch",
                           gt_type, pred_type, gt_unit, pred_unit)

    def evaluate(self, ground_truth: Any, prediction: Any) -> float:
        """Return 1.0 when the numeric value matches, otherwise 0.0."""
        return self.compare(ground_truth, prediction).score

    def summarize(self, results: Iterable[Mapping[str, Any]], group_key: Optional[str] = None,
                  bootstrap: int = 0, seed: int = 0) -> Dict[str, Any]:
        """Summarize result records using all non-skipped questions as denominator.

        ``group_key`` optionally names a result field (for example a content
        hash) used for clustered bootstrap.  With ``bootstrap=0`` no interval
        is calculated.
        """
        all_results = list(results)
        records = [r for r in all_results if not r.get("skipped")]
        details: List[TSCEMResult] = []
        for record in records:
            details.append(self.compare(record.get("numerical_gt"), record.get("numerical_pred")))
        by_type: Dict[str, Dict[str, Any]] = {}
        for answer_type in ANSWER_TYPES:
            selected = [(r, d) for r, d in zip(records, details)
                        if isinstance(r.get("numerical_gt"), Mapping)
                        and r["numerical_gt"].get("type") == answer_type]
            correct = sum(d.exact for _, d in selected)
            by_type[answer_type] = {
                "count": len(selected),
                "correct": correct,
                "rate": correct / len(selected) if selected else None,
            }
        total = len(records)
        correct_total = sum(d.exact for d in details)
        rates = [v["rate"] for v in by_type.values() if v["rate"] is not None]
        summary: Dict[str, Any] = {
            "metric": "value_only_exact_match",
            "version": "2.0",
            "total_questions": len(all_results),
            "evaluated_questions": total,
            "correct_questions": correct_total,
            "ts_cem_micro": correct_total / total if total else 0.0,
            "ts_cem_macro": sum(rates) / len(rates) if rates else 0.0,
            "parse_failures": sum(
                r.prediction_valid is False
                and r.reason == "prediction_invalid:missing_value"
                for r in details
            ),
            "schema_failures": sum(
                r.prediction_valid is False
                and r.reason != "prediction_invalid:missing_value"
                for r in details
            ),
            "unit_mismatch": 0,
            "operator_mismatch": 0,
            "by_type": by_type,
        }
        if bootstrap:
            summary["ts_cem_micro_ci95"] = self.bootstrap_ci(records, group_key, bootstrap, seed)
        return summary

    def bootstrap_ci(self, records: Sequence[Mapping[str, Any]], group_key: Optional[str] = None,
                     n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05) -> Dict[str, float]:
        """Percentile bootstrap CI for micro value match, optionally clustered."""
        if not records:
            return {"low": 0.0, "high": 0.0, "estimate": 0.0, "n_resamples": 0}
        groups: Dict[Any, List[Mapping[str, Any]]] = {}
        if group_key:
            for record in records:
                groups.setdefault(record.get(group_key, "__missing__"), []).append(record)
        else:
            groups = {i: [record] for i, record in enumerate(records)}
        group_values = list(groups.values())
        rng = random.Random(seed)
        estimates: List[float] = []
        for _ in range(max(1, n_resamples)):
            sample = [record for _ in range(len(group_values)) for record in rng.choice(group_values)]
            estimates.append(self._micro_score(sample))
        estimates.sort()
        low_idx = max(0, min(len(estimates) - 1, int((alpha / 2) * len(estimates))))
        high_idx = max(0, min(len(estimates) - 1, int((1 - alpha / 2) * len(estimates)) - 1))
        return {"low": estimates[low_idx], "high": estimates[high_idx],
                "estimate": self._micro_score(records), "n_resamples": len(estimates)}

    def _micro_score(self, records: Sequence[Mapping[str, Any]]) -> float:
        if not records:
            return 0.0
        return sum(self.evaluate(r.get("numerical_gt"), r.get("numerical_pred")) for r in records) / len(records)


def evaluate_pair(ground_truth: Mapping[str, Any], prediction: Mapping[str, Any]) -> TSCEMResult:
    """Convenience function for one comparison."""
    return TSCEMEvaluator().compare(ground_truth, prediction)


# The alias makes this module a drop-in replacement for callers that imported
# the old evaluator class name; the score now compares values only.
MedicalNumericalEvaluator = TSCEMEvaluator


if __name__ == "__main__":
    evaluator = TSCEMEvaluator()
    examples = [
        ({"type": "point", "value": 100, "unit": "mg/dl"},
         {"value": 100}),
        ({"type": "interval", "value": [100, 125], "unit": "mg/dl"},
         {"value": [100, 125]}),
        ({"type": "threshold", "value": 126, "unit": "mg/dl", "operator": ">="},
         {"type": "point", "value": 126, "unit": "unknown", "operator": "<"}),
    ]
    for ground_truth, prediction in examples:
        print(evaluator.compare(ground_truth, prediction).to_dict())
