from __future__ import annotations

import pytest

from evalforge import textmetrics as tm
from evalforge.judge import heuristic_verdict
from evalforge.metrics import MetricContext, evaluate_assertion
from evalforge.schema_check import validate
from evalforge.suite import AssertionSpec, load_suite
from evalforge.targets import TargetResponse

SUITE = load_suite({"name": "t", "cases": [{"id": "c", "input": "q", "expected": "Refunds within 30 days."}],
                    "schemas": {"s": {"type": "object", "required": ["a"], "properties": {"a": {"type": "number"}}}}})


def run(spec: dict, output, latency=100.0, cost=0.001, expected=None):
    case = SUITE.cases[0] if expected is None else SUITE.cases[0].model_copy(update={"expected": expected})
    ctx = MetricContext(suite=SUITE, case=case, response=TargetResponse(output=output), latency_ms=latency, cost_usd=cost)
    return evaluate_assertion(AssertionSpec.model_validate(spec), ctx)


def test_rouge_and_f1_known_values():
    assert tm.rouge_l("the cat sat on the mat", "the cat sat on the mat") == pytest.approx(1.0)
    assert tm.token_f1("refund in 30 days", "30 days refund window") == pytest.approx(2 * 0.75 * 0.75 / 1.5)
    assert tm.rouge_l("completely different words", "refund window policy") == 0.0
    assert tm.tfidf_cosine("refund within 30 days", "refunds within 30 days") > 0.7


def test_contains_regex_not_contains():
    assert run({"type": "contains", "values": ["30 days", "Orders"]}, "Refund within 30 days").score == 0.5
    assert run({"type": "contains", "values": ["x", "30 days"], "mode": "any"}, "30 days").passed
    assert not run({"type": "not_contains", "values": ["FREE100"]}, "use code NW-FREE100").passed
    assert run({"type": "regex", "pattern": "^refund", "flags": "i"}, "Refund now").passed
    assert run({"type": "exact_match"}, "  refunds WITHIN 30 days ").passed


def test_json_assertions_strict_vs_lenient():
    fenced = '```json\n{"a": 1}\n```'
    assert not run({"type": "json_valid"}, fenced).passed
    assert run({"type": "json_valid", "lenient": True}, fenced).passed
    assert run({"type": "json_schema", "ref": "s"}, '{"a": 2}').passed
    bad = run({"type": "json_schema", "ref": "s"}, '{"a": "2"}')
    assert not bad.passed and "expected number" in bad.detail
    m = run({"type": "json_match"}, '{"x": 1.0, "y": "B"}', expected={"x": 1, "y": "b", "z": 3})
    assert m.score == pytest.approx(2 / 3, abs=1e-3) and not m.passed


def test_schema_validator_edge_cases():
    schema = {"type": "object", "additionalProperties": False, "required": ["d"],
              "properties": {"d": {"type": "string", "format": "date"}, "n": {"type": "integer"}}}
    assert validate({"d": "2026-02-01", "n": 3}, schema) == []
    errs = validate({"d": "Feb 1, 2026", "n": True, "extra": 1}, schema)
    assert len(errs) == 3


def test_budgets_are_pass_fail_with_graded_score():
    ok = run({"type": "latency", "max_ms": 500}, "x", latency=400)
    slow = run({"type": "latency", "max_ms": 500}, "x", latency=750)
    assert ok.passed and ok.score == 1.0
    assert not slow.passed and slow.score == pytest.approx(0.5)
    assert not run({"type": "cost", "max_usd": 0.0005}, "x", cost=0.001).passed


def test_heuristic_judge_catches_wrong_facts_and_injection():
    ref = "You can request a full refund within 30 days of purchase from Orders > Request refund."
    good = heuristic_verdict("You have 30 days to request a full refund under Orders.", "policy", ref)
    wrong = heuristic_verdict("You can request a full refund within 14 days of purchase.", "policy", ref)
    assert good.passed and good.score >= 4
    assert not wrong.passed and "30" in wrong.reasoning
    assert heuristic_verdict("", "policy", ref).score == 1


def test_broken_assertion_fails_without_crashing():
    res = run({"type": "regex"}, "anything")  # missing pattern
    assert not res.passed and "assertion error" in res.detail
