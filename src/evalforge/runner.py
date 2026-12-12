"""Concurrent suite runner with an on-disk response cache."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .judge import Judge
from .metrics import AssertionResult, MetricContext, evaluate_assertion
from .results import CaseResult, GateResult, RunResult, RunSummary, TurnResult, summarize
from .suite import Case, GateConfig, Suite
from .targets import Target, TargetResponse, coerce_response, resolve_target
from .textmetrics import json_safe, to_text

log = logging.getLogger(__name__)


class _TurnError(Exception):
    def __init__(self, index: int, cause: BaseException):
        super().__init__(f"turn {index}: {cause}")
        self.index, self.cause = index, cause


class ResponseCache:
    """Caches target responses (not scores) keyed by target id + case input.

    Re-running a suite after editing assertions or thresholds therefore costs nothing, while a
    new target version or a changed input always produces a fresh call.
    """

    def __init__(self, directory: str | Path = ".evalforge_cache"):
        self.dir = Path(directory)

    @staticmethod
    def key(target_id: str, case_input: Any) -> str:
        try:
            blob = json.dumps([target_id, case_input], sort_keys=True, default=str)
        except TypeError:  # mixed-type mapping keys cannot be sorted
            blob = json.dumps([target_id, case_input], default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def get(self, key: str) -> TargetResponse | None:
        path = self.dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            return TargetResponse(**json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, TypeError, OSError):  # corrupt or foreign cache file -> treat as a miss
            return None

    def put(self, key: str, response: TargetResponse) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"{key}.{uuid.uuid4().hex}.tmp"
        tmp.write_text(json.dumps(asdict(response), default=str), encoding="utf-8")
        tmp.replace(self.dir / f"{key}.json")  # atomic: concurrent runs never read half a file


def _estimate_tokens(value: Any) -> int:
    return max(1, math.ceil(len(to_text(value)) / 4))


def _usage(suite: Suite, sent: Any, resp: TargetResponse) -> tuple[int, int, float]:
    in_tok = resp.input_tokens if resp.input_tokens is not None else _estimate_tokens(sent)
    out_tok = resp.output_tokens if resp.output_tokens is not None else _estimate_tokens(resp.output)
    cost = resp.cost_usd if resp.cost_usd is not None else suite.cost.estimate(in_tok, out_tok)
    return in_tok, out_tok, cost


def _combine(results: list[AssertionResult]) -> tuple[float, bool]:
    total_w = sum(r.weight for r in results)
    score = sum(r.score * r.weight for r in results) / total_w if total_w else 1.0
    return round(score, 4), all(r.passed for r in results)


def score_case(suite: Suite, case: Case, resp: TargetResponse, latency_ms: float, judge: Judge | None,
               cached: bool) -> CaseResult:
    in_tok, out_tok, cost = _usage(suite, case.input, resp)
    ctx = MetricContext(suite=suite, case=case, response=resp, latency_ms=latency_ms, cost_usd=cost, judge=judge)
    results = [evaluate_assertion(spec, ctx) for spec in suite.assertions_for(case)]
    score, passed = _combine(results)
    return CaseResult(
        case_id=case.id, tags=case.tags, input=case.input, expected=case.expected, output=json_safe(resp.output),
        latency_ms=round(latency_ms, 1), input_tokens=in_tok, output_tokens=out_tok, cost_usd=round(cost, 8),
        cached=cached, score=score, passed=passed, assertions=results, tool_calls=json_safe(resp.tool_calls),
    )


@dataclass
class _Turn:
    sent: list[dict[str, Any]]
    response: TargetResponse
    latency_ms: float
    cached: bool


def score_conversation(suite: Suite, case: Case, turns: list[_Turn], judge: Judge | None) -> CaseResult:
    """Turn assertions see one reply; case assertions and defaults see the whole conversation."""
    assert case.turns is not None
    turn_results: list[TurnResult] = []
    flat: list[AssertionResult] = []
    in_total = out_total = 0
    cost_total = latency_total = 0.0
    all_calls: list[dict[str, Any]] = []
    for i, (spec_turn, t) in enumerate(zip(case.turns, turns, strict=True), 1):
        in_tok, out_tok, cost = _usage(suite, t.sent, t.response)
        in_total, out_total, cost_total = in_total + in_tok, out_total + out_tok, cost_total + cost
        latency_total += t.latency_ms
        all_calls += t.response.tool_calls
        ctx = MetricContext(suite=suite, case=case, response=t.response, latency_ms=t.latency_ms, cost_usd=cost,
                            judge=judge, input=t.sent, expected=spec_turn.expected)
        results = [evaluate_assertion(spec, ctx) for spec in spec_turn.assertions]
        for r in results:
            flat.append(r.model_copy(update={"name": f"turn{i}.{r.name}"}))
        turn_results.append(TurnResult(
            index=i, user=spec_turn.user, expected=spec_turn.expected, output=json_safe(t.response.output),
            tool_calls=json_safe(t.response.tool_calls), latency_ms=round(t.latency_ms, 1), cost_usd=round(cost, 8),
            cached=t.cached, passed=all(r.passed for r in results), assertions=results,
        ))
    final = TargetResponse(output=turns[-1].response.output, tool_calls=all_calls)
    ctx = MetricContext(suite=suite, case=case, response=final, latency_ms=latency_total, cost_usd=cost_total,
                        judge=judge, input=turns[-1].sent, expected=case.final_expected, tool_calls=all_calls)
    flat += [evaluate_assertion(spec, ctx) for spec in suite.assertions_for(case)]
    score, passed = _combine(flat)
    return CaseResult(
        case_id=case.id, tags=case.tags, input=[t.user for t in case.turns], expected=case.final_expected,
        output=json_safe(final.output), latency_ms=round(latency_total, 1), input_tokens=in_total,
        output_tokens=out_total, cost_usd=round(cost_total, 8), cached=all(t.cached for t in turns),
        score=score, passed=passed, assertions=flat, tool_calls=json_safe(all_calls), turns=turn_results,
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

    async def call(payload: Any, case: Case) -> tuple[TargetResponse, bool]:
        """One target call through the cache; raises on target failure or timeout."""
        key = ResponseCache.key(tgt.id, payload)
        resp = cache.get(key) if cache else None
        if resp is not None:
            return resp, True
        start = time.perf_counter()
        resp = await asyncio.wait_for(tgt.acall(payload, case), suite.config.timeout_s)
        if not isinstance(resp, TargetResponse):  # a custom Target returning a bare value
            resp = coerce_response(resp)
        if resp.latency_ms is None:
            resp.latency_ms = (time.perf_counter() - start) * 1000
        if cache:
            try:
                cache.put(key, resp)
            except (OSError, TypeError, ValueError) as exc:  # a full disk or odd output must not fail the case
                log.warning("response cache write failed: %s", exc)
        return resp, False

    def failed(case: Case, msg: str, latency_ms: float, partial: list[TurnResult] | None = None) -> CaseResult:
        return CaseResult(case_id=case.id, tags=case.tags, input=case.input if case.turns is None else
                          [t.user for t in case.turns], expected=case.final_expected, error=msg,
                          latency_ms=round(latency_ms, 1), turns=partial or [])

    def describe(exc: BaseException) -> str:
        return "timeout" if isinstance(exc, TimeoutError) else f"{type(exc).__name__}: {str(exc)[:500]}"

    async def one(case: Case) -> CaseResult:
        turns: list[_Turn] = []
        async with sem:
            start = time.perf_counter()  # after the semaphore: queueing time is not the target's latency
            try:
                if case.turns is None:
                    resp, cached = await call(case.input, case)
                else:
                    history: list[dict[str, Any]] = []
                    for i, turn in enumerate(case.turns, 1):
                        history.append({"role": "user", "content": turn.user})
                        sent = [dict(m) for m in history]  # a target mutating its input can't rewrite history
                        try:
                            resp, cached = await call(sent, case)
                        except Exception as exc:
                            raise _TurnError(i, exc) from exc
                        turns.append(_Turn(sent, resp, float(resp.latency_ms or 0), cached))
                        reply: dict[str, Any] = {"role": "assistant", "content": resp.output
                                                 if isinstance(resp.output, str) else to_text(resp.output)}
                        if resp.tool_calls:
                            reply["tool_calls"] = json_safe(resp.tool_calls)
                        history.append(reply)
            except _TurnError as exc:  # timeouts, HTTP errors, target bugs -> a failed case, not a crash
                partial = [TurnResult(index=j, user=t.sent[-1]["content"], output=json_safe(t.response.output),
                                      latency_ms=round(t.latency_ms, 1)) for j, t in enumerate(turns, 1)]
                return _report(failed(case, f"turn {exc.index}: {describe(exc.cause)}",
                                      (time.perf_counter() - start) * 1000, partial))
            except Exception as exc:
                return _report(failed(case, describe(exc), (time.perf_counter() - start) * 1000))
        # scoring (incl. a possible blocking judge call) happens outside the target semaphore
        try:
            if case.turns is None:
                result = await asyncio.to_thread(score_case, suite, case, resp, float(resp.latency_ms or 0),
                                                 judge, cached)
            else:
                result = await asyncio.to_thread(score_conversation, suite, case, turns, judge)
        except Exception as exc:  # a scoring bug must not take the other cases down with it
            result = failed(case, f"scoring failed: {describe(exc)}", (time.perf_counter() - start) * 1000)
        return _report(result)

    def _report(result: CaseResult) -> CaseResult:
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
