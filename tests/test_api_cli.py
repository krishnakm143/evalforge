from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from evalforge import cli
from evalforge.suite import load_suite
from evalforge.targets import HTTPTarget


@pytest.fixture
def client(tmp_path, monkeypatch):
    from evalforge import api

    monkeypatch.setattr(api, "RUNS_DIR", tmp_path / "runs")
    api._RUNS.clear()
    return TestClient(api.app)


def test_health_and_suites(client):
    assert client.get("/health").json()["status"] == "ok"
    names = {s["name"] for s in client.get("/suites").json()}
    assert names == {"support-bot-qa", "invoice-json-extraction", "order-agent"}


def test_run_lifecycle_report_and_compare(client):
    r1 = client.post("/runs", json={"suite_path": "json_extraction.yaml", "use_cache": False})
    r2 = client.post("/runs", json={"suite_path": "json_extraction.yaml", "target": "demo:extract-v2", "use_cache": False})
    assert r1.status_code == 202
    id1, id2 = r1.json()["run_id"], r2.json()["run_id"]
    run = client.get(f"/runs/{id1}").json()
    assert run["status"] == "completed" and run["result"]["summary"]["pass_rate"] == 1.0
    html = client.get(f"/runs/{id2}/report.html")
    assert html.status_code == 200 and "<!doctype html>" in html.text and "email-thousands" in html.text
    cmp = client.post("/compare", json={"base_run_id": id1, "new_run_id": id2}).json()
    assert cmp["n_regressed"] == 9 and cmp["gate_passed"] is False


def test_api_guards(client):
    assert client.get("/runs/run_missing").status_code == 404
    assert client.post("/runs", json={"suite_path": "../../pyproject.toml"}).status_code == 400
    assert client.post("/runs", json={"suite_path": "support_bot.yaml", "target": "os:system"}).status_code == 403
    inline = {"name": "inline", "target": "demo:echo",
              "cases": [{"id": "a", "input": "hello", "expected": "hello", "assertions": [{"type": "exact_match"}]}]}
    rid = client.post("/runs", json={"suite": inline}).json()["run_id"]
    assert client.get(f"/runs/{rid}").json()["result"]["summary"]["pass_rate"] == 1.0


def test_cli_run_compare_exit_codes(tmp_path, capsys):
    base, new, html = tmp_path / "b.json", tmp_path / "n.json", tmp_path / "cmp.html"
    suite = "data/suites/json_extraction.yaml"
    assert cli.main(["run", suite, "--no-cache", "-q", "--json", str(base)]) == 0
    assert cli.main(["run", suite, "-t", "demo:extract-v2", "--no-cache", "-q", "--json", str(new)]) == 1
    assert cli.main(["compare", str(base), str(new), "--html", str(html), "-q"]) == 1
    assert cli.main(["compare", str(base), str(base), "-q"]) == 0
    assert "Regression gate failed" in html.read_text()
    assert cli.main(["run", "missing.yaml"]) == 2
    assert json.loads(base.read_text())["summary"]["n_cases"] == 16


def test_http_target_via_mock_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(200, json={"output": body["input"].upper(), "usage": {"input_tokens": 3, "output_tokens": 2}})

    from evalforge.runner import run_suite_sync

    suite = load_suite({"name": "h", "cases": [{"id": "a", "input": "hi", "expected": "HI",
                                                "assertions": [{"type": "exact_match", "normalize": False, "case_sensitive": True}]}]})
    run = run_suite_sync(suite, HTTPTarget("http://bot.local/chat", transport=httpx.MockTransport(handler)))
    assert run.summary.pass_rate == 1.0 and run.cases[0].input_tokens == 3
