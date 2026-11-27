"""FastAPI service: submit eval runs, poll results, fetch HTML reports, compare runs.

Runs execute as background tasks and are persisted as JSON under ``EVALFORGE_RUNS_DIR`` so they
survive restarts. Python-callable targets are disabled by default (they import arbitrary code);
set ``EVALFORGE_ALLOW_CALLABLE=1`` to enable them on a trusted deployment.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import __version__
from .compare import Comparison, GatePolicy, compare_runs
from .judge import Judge
from .report import render_comparison_html, render_html
from .results import RunResult
from .runner import ResponseCache, run_suite
from .suite import Suite, load_suite

SUITES_DIR = Path(os.getenv("EVALFORGE_SUITES_DIR", "data/suites")).resolve()
RUNS_DIR = Path(os.getenv("EVALFORGE_RUNS_DIR", ".evalforge_runs"))
ALLOW_CALLABLE = os.getenv("EVALFORGE_ALLOW_CALLABLE", "").lower() in {"1", "true"}

app = FastAPI(
    title="EvalForge",
    version=__version__,
    description="Regression testing for LLM apps: YAML suites, deterministic + LLM-as-judge metrics, CI gates.",
)


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite_path: str | None = Field(None, description="suite file name/path relative to the suites directory")
    suite: dict[str, Any] | str | None = Field(None, description="inline suite (mapping or YAML text)")
    target: str | None = Field(None, description="target spec; defaults to the suite's target")
    concurrency: int | None = Field(None, ge=1, le=64)
    use_cache: bool = True
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_source(self) -> RunRequest:
        if (self.suite_path is None) == (self.suite is None):
            raise ValueError("provide exactly one of 'suite_path' or 'suite'")
        return self


class RunStatus(BaseModel):
    run_id: str
    status: Literal["queued", "running", "completed", "failed"]
    suite: str
    target: str | None
    error: str | None = None
    result: RunResult | None = None


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_run_id: str
    new_run_id: str
    policy: GatePolicy = Field(default_factory=GatePolicy)


_RUNS: dict[str, RunStatus] = {}


def _resolve_suite(req: RunRequest) -> Suite:
    if req.suite is not None:
        return load_suite(req.suite)
    path = (SUITES_DIR / str(req.suite_path)).resolve()
    if not path.is_relative_to(SUITES_DIR):  # no path traversal out of the suites directory
        raise HTTPException(400, "suite_path must stay inside the suites directory")
    if not path.exists():
        raise HTTPException(404, f"suite not found: {req.suite_path}")
    return load_suite(path)


def _get(run_id: str) -> RunStatus:
    if run_id in _RUNS:
        return _RUNS[run_id]
    path = RUNS_DIR / f"{Path(run_id).name}.json"
    if path.exists():
        result = RunResult.load(path)
        status = RunStatus(run_id=run_id, status="completed", suite=result.suite, target=result.target, result=result)
        _RUNS[run_id] = status
        return status
    raise HTTPException(404, f"run {run_id!r} not found")


async def _execute(run_id: str, suite: Suite, req: RunRequest) -> None:
    status = _RUNS[run_id]
    status.status = "running"
    try:
        result = await run_suite(
            suite, req.target, concurrency=req.concurrency,
            cache=ResponseCache() if req.use_cache else None, judge=Judge(), allow_callables=ALLOW_CALLABLE,
        )
        result.run_id = run_id
        result.save(RUNS_DIR / f"{run_id}.json")
        status.result, status.target, status.status = result, result.target, "completed"
    except Exception as exc:
        status.status, status.error = "failed", f"{type(exc).__name__}: {exc}"


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": __version__, "judge": Judge().mode, "runs_in_memory": len(_RUNS)}


@app.get("/suites")
def list_suites() -> list[dict[str, Any]]:
    out = []
    for path in sorted(SUITES_DIR.glob("*.y*ml")):
        suite = load_suite(path)
        out.append({"path": path.name, "name": suite.name, "cases": len(suite.cases), "target": suite.target})
    return out


@app.post("/runs", status_code=202, response_model=RunStatus, response_model_exclude={"result"})
def create_run(req: RunRequest, background: BackgroundTasks) -> RunStatus:
    try:
        suite = _resolve_suite(req).filter_tags(req.tags)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"invalid suite: {exc}") from exc
    target = req.target or suite.target
    if target is None:
        raise HTTPException(422, "no target given and suite does not define one")
    if not ALLOW_CALLABLE and not target.startswith(("demo:", "http://", "https://")):
        raise HTTPException(403, "python callable targets are disabled on this server")
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    _RUNS[run_id] = RunStatus(run_id=run_id, status="queued", suite=suite.name, target=target)
    background.add_task(_execute, run_id, suite, req)
    return _RUNS[run_id]


@app.get("/runs")
def list_runs() -> list[dict[str, Any]]:
    return [
        {"run_id": r.run_id, "status": r.status, "suite": r.suite, "target": r.target,
         "pass_rate": r.result.summary.pass_rate if r.result else None}
        for r in _RUNS.values()
    ]


@app.get("/runs/{run_id}", response_model=RunStatus)
def get_run(run_id: str) -> RunStatus:
    return _get(run_id)


@app.get("/runs/{run_id}/report.html", response_class=HTMLResponse)
def get_report(run_id: str) -> HTMLResponse:
    status = _get(run_id)
    if status.result is None:
        raise HTTPException(409, f"run is {status.status}")
    return HTMLResponse(render_html(status.result))


def _completed(run_id: str) -> RunResult:
    status = _get(run_id)
    if status.result is None:
        raise HTTPException(409, f"run {run_id} is {status.status}")
    return status.result


@app.post("/compare", response_model=Comparison)
def compare(req: CompareRequest) -> Comparison:
    return compare_runs(_completed(req.base_run_id), _completed(req.new_run_id), req.policy)


@app.post("/compare/report.html", response_class=HTMLResponse)
def compare_report(req: CompareRequest) -> HTMLResponse:
    cmp = compare_runs(_completed(req.base_run_id), _completed(req.new_run_id), req.policy)
    return HTMLResponse(render_comparison_html(cmp))
