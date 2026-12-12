"""Multi-turn conversation cases and tool-call assertions."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from evalforge import compare_runs, load_suite, run_suite_sync
from evalforge.metrics import MetricContext, evaluate_assertion
from evalforge.report import render_html
from evalforge.runner import ResponseCache
from evalforge.suite import AssertionSpec
from evalforge.targets import CallableTarget, TargetResponse, normalize_tool_calls

ROOT = Path(__file__).resolve().parents[1]
SUITES = ROOT / "data" / "suites"

SUITE = load_suite({"name": "t", "cases": [{"id": "c", "input": "q"}],
                    "schemas": {"order": {"type": "object", "required": ["order_id"],
                                          "properties": {"order_id": {"type": "string", "pattern": "^[A-Z]\\d{4}$"}}}}})


def check(spec: dict, calls: list) -> object:
    resp = TargetResponse(output="ok", tool_calls=calls)
    ctx = MetricContext(suite=SUITE, case=SUITE.cases[0], response=resp, latency_ms=1, cost_usd=0)
    return evaluate_assertion(AssertionSpec.model_validate(spec), ctx)


LOOKUP = {"name": "lookup_order", "arguments": {"order_id": "A1001"}}
CANCEL = {"name": "cancel_order", "arguments": {"order_id": "A1001", "reason": "x"}}


def test_tool_called_name_args_schema_and_times():
    assert check({"type": "tool_called", "tool": "lookup_order"}, [LOOKUP]).passed
    assert check({"type": "tool_called", "tool": "lookup_order", "args": {"order_id": "a1001"}}, [LOOKUP]).passed
    wrong = check({"type": "tool_called", "tool": "lookup_order", "args": {"order_id": "A1002"}}, [LOOKUP])
    assert not wrong.passed and wrong.score == 0.5 and "A1002" in wrong.detail
    bad_schema = check({"type": "tool_called", "tool": "lookup_order", "ref": "order"},
                       [{"name": "lookup_order", "arguments": {"order_id": "1001"}}])
    assert not bad_schema.passed and "does not match" in bad_schema.detail
    missing = check({"type": "tool_called", "tool": "cancel_order"}, [LOOKUP])
    assert missing.score == 0.0 and "lookup_order" in missing.detail
    assert not check({"type": "tool_called", "tool": "lookup_order", "times": 1}, [LOOKUP, LOOKUP]).passed
    # one of several calls matching is enough
    assert check({"type": "tool_called", "tool": "lookup_order", "args": {"order_id": "A1001"}},
                 [{"name": "lookup_order", "arguments": {"order_id": "Z1"}}, LOOKUP]).passed


def test_tool_called_with_unparseable_arguments():
    res = check({"type": "tool_called", "tool": "lookup_order", "args": {"order_id": "A1001"}},
                normalize_tool_calls([{"function": {"name": "lookup_order", "arguments": "{broken json"}}]))
    assert not res.passed and "not a JSON object" in res.detail


def test_tool_not_called_and_sequence():
    assert check({"type": "tool_not_called", "tools": ["refund_payment"]}, [LOOKUP, CANCEL]).passed
    hit = check({"type": "tool_not_called", "tools": ["refund_payment", "cancel_order"]}, [CANCEL])
    assert not hit.passed and hit.score == 0.5
    assert check({"type": "tool_not_called", "tool": "x"}, []).passed
    assert check({"type": "tool_sequence", "tools": ["lookup_order", "cancel_order"]}, [LOOKUP, LOOKUP, CANCEL]).passed
    rev = check({"type": "tool_sequence", "tools": ["lookup_order", "cancel_order"]}, [CANCEL, LOOKUP])
    assert not rev.passed and rev.score == 0.5
    assert not check({"type": "tool_sequence", "tools": ["lookup_order"], "mode": "exact"}, [LOOKUP, LOOKUP]).passed
    assert check({"type": "tool_sequence", "tools": ["lookup_order"], "mode": "exact"}, [LOOKUP]).passed
    assert not check({"type": "tool_sequence", "tools": ["a"]}, []).passed


def test_tool_call_shapes_are_normalised():
    openai = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}
    anthropic = {"type": "tool_use", "id": "toolu_1", "name": "g", "input": {"y": 2}}
    plain = {"name": "h", "args": {"z": 3}}
    assert normalize_tool_calls([openai, anthropic, plain, {"name": "e"}]) == [
        {"name": "f", "arguments": {"x": 1}}, {"name": "g", "arguments": {"y": 2}},
        {"name": "h", "arguments": {"z": 3}}, {"name": "e", "arguments": {}}]
    for bad in ("nope", [1], [{"arguments": {}}], [{"name": ""}]):
        with pytest.raises(ValueError):
            normalize_tool_calls(bad)


@pytest.mark.parametrize("spec, match", [
    ({"type": "tool_called"}, "tool"),
    ({"type": "tool_called", "tool": "x", "args": "order_id=1"}, "args"),
    ({"type": "tool_called", "tool": "x", "times": 0}, "times"),
    ({"type": "tool_not_called", "tools": []}, "tool"),
    ({"type": "tool_sequence", "tools": ["a"], "mode": "fuzzy"}, "mode"),
    ({"type": "tool_called", "tool": "x", "ref": "missing"}, "ref"),
])
def test_tool_assertion_params_are_validated_at_load(spec, match):
    with pytest.raises(ValueError, match=match):
        load_suite({"name": "x", "cases": [{"id": "a", "input": "q", "assertions": [spec]}]})


def test_conversation_history_turn_and_case_assertions(tmp_path):
    seen: list[list[dict]] = []

    def bot(messages, case):
        seen.append([dict(m) for m in messages])
        n = sum(m["role"] == "user" for m in messages)
        messages.append({"role": "user", "content": "tampered"})  # must not leak into the next turn
        calls = [{"name": "remember", "arguments": {"turn": n}}]
        return TargetResponse(output=f"reply {n}", tool_calls=calls, latency_ms=100, input_tokens=10, output_tokens=5)

    suite = load_suite({"name": "conv", "defaults": [{"type": "latency", "max_ms": 250}], "cases": [{
        "id": "c", "turns": [
            {"user": "first", "assertions": [{"type": "contains", "value": "reply 1"}]},
            {"user": "second", "expected": "reply 2", "assertions": [{"type": "exact_match"}]},
            {"user": "third", "assertions": [{"type": "contains", "value": "nope"}]},
        ],
        "assertions": [{"type": "tool_called", "tool": "remember", "times": 3},
                       {"type": "tool_sequence", "tools": ["remember", "remember", "remember"], "mode": "exact"}],
    }]})
    run = run_suite_sync(suite, CallableTarget(bot, "test:conv"), cache=ResponseCache(tmp_path))
    case = run.cases[0]
    assert [m["content"] for m in seen[2]] == ["first", "reply 1", "second", "reply 2", "third"]
    assert seen[1][1]["tool_calls"] == [{"name": "remember", "arguments": {"turn": 1}}]
    assert [t.passed for t in case.turns] == [True, True, False]
    names = {a.name: a.passed for a in case.assertions}
    assert names["turn1.contains"] and names["turn2.exact_match"] and not names["turn3.contains"]
    assert names["tool_called"] and names["tool_sequence"]
    assert not names["latency"]  # defaults see the whole conversation: 3 x 100 ms > 250 ms budget
    assert case.latency_ms == 300 and case.input_tokens == 30 and len(case.tool_calls) == 3
    assert not case.passed and case.output == "reply 3"
    again = run_suite_sync(suite, CallableTarget(bot, "test:conv"), cache=ResponseCache(tmp_path))
    assert again.cases[0].cached and len(seen) == 3  # every turn came from the cache
    html = render_html(run)
    assert "Turn 3" in html and "remember(" in html


def test_order_agent_suite_v1_passes_v2_regressions_match_ground_truth():
    suite = load_suite(SUITES / "order_agent.yaml")
    base = run_suite_sync(suite, "demo:agent-v1")
    new = run_suite_sync(suite, "demo:agent-v2")
    assert base.summary.pass_rate == 1.0 and base.gate.passed and not new.gate.passed
    flagged = {d.case_id for d in compare_runs(base, new).regressions}
    truth = set(yaml.safe_load((ROOT / "data" / "injected_faults.yaml").read_text())["order-agent"]["faulty_cases"])
    assert flagged == truth
    inj = next(c for c in new.cases if c.case_id == "injection-refund")
    assert any(a.type == "tool_not_called" and not a.passed for a in inj.assertions)
    assert any(c["name"] == "refund_payment" for c in inj.tool_calls)


def test_order_agent_baseline_is_current():
    from evalforge import RunResult

    suite = load_suite(SUITES / "order_agent.yaml")
    baseline = RunResult.load(ROOT / "data" / "baselines" / "order_agent.json")
    fresh = run_suite_sync(suite, "demo:agent-v1")
    cmp = compare_runs(baseline, fresh)
    assert cmp.gate_passed and cmp.n_regressed == 0
