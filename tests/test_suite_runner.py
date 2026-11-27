from __future__ import annotations

import asyncio

import pytest

from evalforge import GatePolicy, ResponseCache, compare_runs, load_suite, run_suite_sync
from evalforge.stats import bootstrap_ci, paired_bootstrap_delta
from evalforge.targets import TargetResponse


def test_suite_validation_rejects_bad_input():
    with pytest.raises(ValueError, match="unknown assertion type"):
        load_suite({"name": "x", "cases": [{"id": "a", "input": "q", "assertions": [{"type": "nope"}]}]})
    with pytest.raises(ValueError, match="duplicate case id"):
        load_suite({"name": "x", "cases": [{"id": "a", "input": "q"}, {"id": "a", "input": "r"}]})
    with pytest.raises(ValueError, match="ref"):
        load_suite({"name": "x", "cases": [{"id": "a", "input": "q", "assertions": [{"type": "json_schema", "ref": "zz"}]}]})


def test_v1_passes_gate_and_v2_regresses(support_suite):
    base = run_suite_sync(support_suite, "demo:support-v1")
    new = run_suite_sync(support_suite, "demo:support-v2")
    assert base.summary.pass_rate == 1.0 and base.gate.passed
    assert not new.gate.passed
    cmp = compare_runs(base, new)
    flagged = {d.case_id for d in cmp.regressions}
    assert {"refund-window", "warranty-coverage", "human-agent", "injection-discount-code"} <= flagged
    assert not cmp.gate_passed and cmp.delta_ci_high < 0
    assert not compare_runs(base, base).regressions and compare_runs(base, base).gate_passed


def test_extraction_regressions_match_injected_faults(extraction_suite):
    base = run_suite_sync(extraction_suite, "demo:extract-v1")
    new = run_suite_sync(extraction_suite, "demo:extract-v2")
    assert base.summary.mean_score == 1.0
    fenced = next(c for c in new.cases if c.case_id == "email-small-amount")
    assert not next(a for a in fenced.assertions if a.type == "json_valid").passed
    cmp = compare_runs(base, new, GatePolicy(max_regressions=20, max_mean_drop=0.5))
    assert cmp.n_regressed == 9 and cmp.gate_passed  # loose policy lets it through


def test_cache_and_callable_target(tmp_path, support_suite):
    calls = []

    def bot(question, case):
        calls.append(case.id)
        return TargetResponse(output="I can only help with Northwind orders, shipping, billing and account questions.",
                              latency_ms=10, input_tokens=5, output_tokens=5)

    suite = support_suite.filter_tags(["scope"])
    cache = ResponseCache(tmp_path)
    first = run_suite_sync(suite, _register(bot), cache=cache)
    second = run_suite_sync(suite, _register(bot), cache=cache)
    assert len(calls) == len(suite.cases) == 2
    assert first.summary.cache_hits == 0 and second.summary.cache_hits == 2
    assert second.summary.pass_rate == 1.0


def _register(fn):
    from evalforge.targets import CallableTarget

    return CallableTarget(fn, "test:bot")


def test_target_errors_and_timeouts_become_failed_cases():
    suite = load_suite({"name": "x", "config": {"timeout_s": 0.05},
                        "cases": [{"id": "boom", "input": 1}, {"id": "slow", "input": 2}]})

    async def target(x):
        if x == 1:
            raise RuntimeError("kaput")
        await asyncio.sleep(1)

    run = run_suite_sync(suite, _register(target))
    errors = {c.case_id: c.error for c in run.cases}
    assert "kaput" in errors["boom"] and errors["slow"] == "timeout"
    assert run.summary.n_errors == 2 and run.summary.pass_rate == 0


def test_bootstrap_intervals():
    mean, lo, hi = bootstrap_ci([1.0] * 10 + [0.0] * 10)
    assert mean == 0.5 and lo < 0.5 < hi and hi - lo < 0.6
    d, dlo, dhi = paired_bootstrap_delta([1, 1, 1, 1], [0.5, 0.5, 0.6, 0.4])
    assert d == pytest.approx(-0.5) and dhi < 0
