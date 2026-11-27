"""Concurrent suite runner with an on-disk response cache."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .judge import Judge
from .metrics import MetricContext, evaluate_assertion
from .results import CaseResult, GateResult, RunResult, RunSummary, summarize
from .suite import Case, GateConfig, Suite
from .targets import Target, TargetResponse, resolve_target
from .textmetrics import to_text


class ResponseCache:
    """Caches target responses (not scores) keyed by target id + case input.

    Re-running a suite after editing assertions or thresholds therefore costs nothing, while a
    new target version or a changed input always produces a fresh call.
    """

    def __init__(self, directory: str | Path = ".evalforge_cache"):
        self.dir = Path(directory)

    @staticmethod
    def key(target_id: str, case_input: Any) -> str:
        blob = json.dumps([target_id, case_input], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> TargetResponse | None:
        path = self.dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            return TargetResponse(**json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, TypeError):
            return None

    def put(self, key: str, response: TargetResponse) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"{key}.{uuid.uuid4().hex}.tmp"
        tmp.write_text(json.dumps(asdict(response), default=str), encoding="utf-8")
        tmp.replace(self.dir / f"{key}.json")  # atomic: concurrent runs never read half a file


def _estimate_tokens(value: Any) -> int:
    return max(1, math.ceil(len(to_text(value)) / 4))


def score_case(suite: Suite, case: Case, resp: TargetResponse, latency_ms: float, judge: Judge | None,
               cached: bool) -> CaseResult:
    in_tok = resp.input_tokens if resp.input_tokens is not None else _estimate_tokens(case.input)
    out_tok = resp.output_tokens if resp.output_tokens is not None else _estimate_tokens(resp.output)
    cost = resp.cost_usd if resp.cost_usd is not None else suite.cost.estimate(in_tok, out_tok)
    ctx = MetricContext(suite=suite, case=case, response=resp, latency_ms=latency_ms, cost_usd=cost, judge=judge)
    results = [evaluate_assertion(spec, ctx) for spec in suite.assertions_for(case)]
    total_w = sum(r.weight for r in results)
    score = sum(r.score * r.weight for r in results) / total_w if total_w else 1.0
    return CaseResult(
        case_id=case.id, tags=case.tags, input=case.input, expected=case.expected, output=resp.output,
        latency_ms=round(latency_ms, 1), input_tokens=in_tok, output_tokens=out_tok, cost_usd=round(cost, 8),
        cached=cached, score=round(score, 4), passed=all(r.passed for r in results), assertions=results,
    )


def check_gate(summary: RunSummary, gate: GateConfig) -> GateResult:
    reasons: list[str] = []
    if gate.min_pass_rate is not None and summary.pass_rate < gate.min_pass_rate:
        reasons.append(f"pass rate {summary.pass_rate:.1%} < required {gate.min_pass_rate:.1%}")
    if gate.min_mean_score is not None and summary.mean_score < gate.min_mean_score:
        reasons.append(f"mean score {summary.mean_score:.3f} < required {gate.min_mean_score:.3f}")
    return GateResult(passed=not reasons, reasons=reasons)


async def run_suite(
    suite: Suite,
    target: Target | str | None = None,
    *,
    concurrency: int | None = None,
    cache: ResponseCache | None = None,
    judge: Judge | None = None,
    gate: GateConfig | None = None,
    on_case: Callable[[CaseResult], None] | None = None,
    allow_callables: bool = True,
) -> RunResult:
    spec = target if target is not None else suite.target
    if spec is None:
        raise ValueError("no target given and suite does not define 'target'")
    tgt = resolve_target(spec, allow_callables=allow_callables) if isinstance(spec, str) else spec
    judge = judge or Judge()
    limit = concurrency or suite.config.concurrency
    sem = asyncio.Semaphore(limit)
    started = datetime.now(UTC)
    t0 = time.perf_counter()

    async def one(case: Case) -> CaseResult:
        async with sem:
            key = ResponseCache.key(tgt.id, case.input)
            resp = cache.get(key) if cache else None
            cached = resp is not None
            if resp is None:
                start = time.perf_counter()
                try:
                    resp = await asyncio.wait_for(tgt.acall(case.input, case), suite.config.timeout_s)
                except Exception as exc:  # timeouts, HTTP errors, target bugs -> a failed case, not a crash
                    msg = "timeout" if isinstance(exc, TimeoutError) else f"{type(exc).__name__}: {exc}"
                    result = CaseResult(case_id=case.id, tags=case.tags, input=case.input,
                                        expected=case.expected, error=msg,
                                        latency_ms=round((time.perf_counter() - start) * 1000, 1))
                    if on_case:
                        on_case(result)
                    return result
                if resp.latency_ms is None:
                    resp.latency_ms = (time.perf_counter() - start) * 1000
                if cache:
                    cache.put(key, resp)
        # scoring (incl. a possible blocking judge call) happens outside the target semaphore
        result = await asyncio.to_thread(score_case, suite, case, resp, float(resp.latency_ms or 0), judge, cached)
        if on_case:
            on_case(result)
        return result

    cases = list(await asyncio.gather(*(one(c) for c in suite.cases)))
    summary = summarize(cases)
    return RunResult(
        run_id=f"run_{started.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:6]}",
        suite=suite.name,
        suite_fingerprint=suite.fingerprint(),
        target=tgt.id,
        judge_mode=judge.mode,
        started_at=started.isoformat(timespec="seconds"),
        duration_s=round(time.perf_counter() - t0, 3),
        concurrency=limit,
        summary=summary,
        gate=check_gate(summary, gate or suite.gate),
        cases=cases,
    )


def run_suite_sync(suite: Suite, target: Target | str | None = None, **kwargs: Any) -> RunResult:
    return asyncio.run(run_suite(suite, target, **kwargs))
