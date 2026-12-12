"""Run result models (the JSON written by ``evalforge run --json`` and served by the API)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .metrics import AssertionResult
from .stats import bootstrap_ci, percentile


class TurnResult(BaseModel):
    """One turn of a multi-turn case: the user message, the target's reply and that turn's checks."""

    index: int
    user: str
    expected: Any = None
    output: Any = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    cached: bool = False
    passed: bool = True
    assertions: list[AssertionResult] = Field(default_factory=list)


class CaseResult(BaseModel):
    case_id: str
    tags: list[str] = Field(default_factory=list)
    input: Any = None
    expected: Any = None
    output: Any = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cached: bool = False
    error: str | None = None
    score: float = 0.0
    passed: bool = False
    assertions: list[AssertionResult] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    turns: list[TurnResult] = Field(default_factory=list)


class SliceStats(BaseModel):
    n: int
    pass_rate: float
    mean_score: float


class RunSummary(BaseModel):
    n_cases: int
    n_passed: int
    n_errors: int
    pass_rate: float
    mean_score: float
    ci_low: float
    ci_high: float
    mean_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    cache_hits: int
    by_tag: dict[str, SliceStats] = Field(default_factory=dict)
    by_metric: dict[str, SliceStats] = Field(default_factory=dict)


class GateResult(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    run_id: str
    suite: str
    suite_fingerprint: str
    target: str
    judge_mode: str
    started_at: str
    duration_s: float
    concurrency: int
    summary: RunSummary
    gate: GateResult
    cases: list[CaseResult]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> RunResult:
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def _slice(scores: list[float], passes: list[bool]) -> SliceStats:
    n = len(scores)
    return SliceStats(n=n, pass_rate=round(sum(passes) / n, 4), mean_score=round(sum(scores) / n, 4))


def summarize(cases: list[CaseResult], seed: int = 0) -> RunSummary:
    scores = [c.score for c in cases]
    mean, lo, hi = bootstrap_ci(scores, seed=seed)
    lat = [c.latency_ms for c in cases if c.error is None]
    tags: dict[str, list[CaseResult]] = defaultdict(list)
    mets: dict[str, list[AssertionResult]] = defaultdict(list)
    for c in cases:
        for t in c.tags:
            tags[t].append(c)
        for a in c.assertions:
            mets[a.type].append(a)
    return RunSummary(
        n_cases=len(cases),
        n_passed=sum(c.passed for c in cases),
        n_errors=sum(c.error is not None for c in cases),
        pass_rate=round(sum(c.passed for c in cases) / len(cases), 4) if cases else 0.0,
        mean_score=round(mean, 4),
        ci_low=round(lo, 4),
        ci_high=round(hi, 4),
        mean_latency_ms=round(sum(lat) / len(lat), 1) if lat else 0.0,
        p95_latency_ms=round(percentile(lat, 95), 1),
        total_cost_usd=round(sum(c.cost_usd for c in cases), 6),
        cache_hits=sum(c.cached for c in cases),
        by_tag={t: _slice([c.score for c in cs], [c.passed for c in cs]) for t, cs in sorted(tags.items())},
        by_metric={m: _slice([a.score for a in rs], [a.passed for a in rs]) for m, rs in sorted(mets.items())},
    )
