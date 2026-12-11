"""Pairwise (A/B) grading with position-swap debiasing."""
from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

from evalforge import cli, run_suite_sync
from evalforge.judge import Judge, PairwiseChoice
from evalforge.llm import LLMClient
from evalforge.pairwise import pairwise_compare


class ScriptedClient:
    """Fake LLM client: decides each ordering with a function of (response_a, response_b)."""

    mode = "test:scripted"

    def __init__(self, decide):
        self.decide = decide
        self.calls = 0

    def structured(self, system, prompt, schema, fallback, effort="medium"):
        self.calls += 1
        a = re.search(r"<response_a>\n(.*?)\n</response_a>", prompt, re.S).group(1)
        b = re.search(r"<response_b>\n(.*?)\n</response_b>", prompt, re.S).group(1)
        return PairwiseChoice(winner=self.decide(a, b), reasoning="scripted")


def test_identical_outputs_tie_without_calling_the_model():
    client = ScriptedClient(lambda a, b: "A")
    v = Judge(client=client).compare_pair(input="q", output_a="same", output_b=" same ", rubric="r")
    assert v.winner == "tie" and v.consistent and client.calls == 0


def test_position_biased_judge_is_neutralised():
    client = ScriptedClient(lambda a, b: "A")  # always prefers whatever is shown first
    v = Judge(client=client).compare_pair(input="q", output_a="short", output_b="a much longer answer", rubric="r")
    assert v.winner == "tie" and not v.consistent and v.first_order == "a" and v.swapped_order == "b"
    assert "Position bias" in v.reasoning and client.calls == 2


def test_consistent_judge_winner_survives_the_swap():
    client = ScriptedClient(lambda a, b: "A" if len(a) > len(b) else "B")  # content-based, order-free
    judge = Judge(client=client)
    v = judge.compare_pair(input="q", output_a="short", output_b="a much longer answer", rubric="r")
    assert v.winner == "b" and v.consistent
    judge.compare_pair(input="q", output_a="short", output_b="a much longer answer", rubric="r")
    assert client.calls == 2  # second call served from the verdict cache


def test_pairwise_invalid_llm_json_falls_back_per_order(monkeypatch):
    client = LLMClient(provider="groq")
    monkeypatch.setattr(client, "_groq", lambda *a, **k: '{"winner": "C", "reasoning": 1}')
    ref = "Refunds within 30 days of purchase."
    v = Judge(client=client).compare_pair(input="q", output_a="Refunds within 30 days of purchase.",
                                          output_b="I don't know.", rubric="refund policy", expected=ref)
    assert v.winner == "a" and v.consistent and client.stats.fallbacks == 2


def test_pairwise_compare_runs(support_suite):
    base = run_suite_sync(support_suite, "demo:support-v1")
    new = run_suite_sync(support_suite, "demo:support-v2")
    rep = pairwise_compare(base, new, Judge(), support_suite.judge_rubric)
    assert rep.n == 22 and rep.new_wins + rep.base_wins + rep.ties == 22
    assert rep.base_wins > rep.new_wins and rep.ci_high < 0.5  # the regressed release loses
    assert rep.position_consistency == 1.0  # the offline heuristic is order-independent by construction
    same = pairwise_compare(base, base, Judge())
    assert same.ties == 22 and same.new_win_rate == 0.5


def test_pairwise_errors_and_disjoint_runs(support_suite):
    suite = support_suite.filter_tags(["scope"])
    base = run_suite_sync(suite, "demo:support-v1")
    broken = run_suite_sync(suite, "demo:support-v1").model_copy(deep=True)
    for c in broken.cases:
        c.error, c.output = "timeout", None
    rep = pairwise_compare(base, broken, Judge())
    assert rep.base_wins == rep.n and all(not c.judged for c in rep.cases)
    other = base.model_copy(deep=True)
    for c in other.cases:
        c.case_id += "-x"
    with pytest.raises(ValueError, match="no case ids in common"):
        pairwise_compare(base, other, Judge())


def test_pairwise_cli_and_api(tmp_path, monkeypatch):
    base, new, out = tmp_path / "b.json", tmp_path / "n.json", tmp_path / "p.json"
    suite = "data/suites/support_bot.yaml"
    cli.main(["run", suite, "--no-cache", "-q", "--json", str(base)])
    cli.main(["run", suite, "-t", "demo:support-v2", "--no-cache", "-q", "--json", str(new)])
    assert cli.main(["pairwise", str(base), str(new), "--suite", suite, "-q", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["n"] == 22
    assert cli.main(["pairwise", str(base), str(new), "-q", "--min-win-rate", "0.4"]) == 1
    assert cli.main(["pairwise", str(base), str(base), "-q", "--min-win-rate", "0.4"]) == 0

    from evalforge import api

    monkeypatch.setattr(api, "RUNS_DIR", tmp_path / "runs")
    api._RUNS.clear()
    client = TestClient(api.app)
    ids = [client.post("/runs", json={"suite_path": "support_bot.yaml", "target": t, "use_cache": False}).json()["run_id"]
           for t in ("demo:support-v1", "demo:support-v2")]
    body = client.post("/compare/pairwise", json={"base_run_id": ids[0], "new_run_id": ids[1]}).json()
    assert body["n"] == 22 and body["base_wins"] > body["new_wins"]
    assert client.post("/compare/pairwise", json={"base_run_id": ids[0], "new_run_id": "run_nope"}).status_code == 404
