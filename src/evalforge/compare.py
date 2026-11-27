"""Baseline comparison: per-case regressions, paired-bootstrap mean delta, and the CI gate verdict."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .results import RunResult
from .stats import paired_bootstrap_delta

Status = Literal["regressed", "degraded", "improved", "unchanged", "added", "removed"]


class CaseDelta(BaseModel):
    case_id: str
    status: Status
    base_score: float | None
    new_score: float | None
    delta: float | None
    base_passed: bool | None
    new_passed: bool | None
    reasons: list[str] = Field(default_factory=list)


class GatePolicy(BaseModel):
    threshold: float = Field(default=0.2, ge=0, le=1, description="per-case score drop that counts as a regression")
    warn_threshold: float = Field(
        default=0.05, ge=0, le=1, description="smaller drop reported as 'degraded' (visible, but not gating)"
    )
    max_mean_drop: float = Field(default=0.02, ge=0, le=1, description="allowed drop in suite mean score")
    max_regressions: int = Field(default=0, ge=0, description="allowed number of regressed cases")
    require_significance: bool = Field(
        default=False, description="only fail the mean-drop rule when the bootstrap CI excludes zero"
    )


class Comparison(BaseModel):
    suite: str
    base_run_id: str
    new_run_id: str
    base_target: str
    new_target: str
    base_mean: float
    new_mean: float
    mean_delta: float
    delta_ci_low: float
    delta_ci_high: float
    base_pass_rate: float
    new_pass_rate: float
    base_p95_latency_ms: float
    new_p95_latency_ms: float
    base_cost_usd: float
    new_cost_usd: float
    metric_deltas: dict[str, float]
    tag_deltas: dict[str, float]
    policy: GatePolicy
    n_regressed: int
    n_degraded: int
    n_improved: int
    cases: list[CaseDelta]
    gate_passed: bool
    gate_reasons: list[str]

    @property
    def regressions(self) -> list[CaseDelta]:
        return [c for c in self.cases if c.status == "regressed"]

    @property
    def improvements(self) -> list[CaseDelta]:
        return [c for c in self.cases if c.status == "improved"]


def compare_runs(base: RunResult, new: RunResult, policy: GatePolicy | None = None) -> Comparison:
    policy = policy or GatePolicy()
    base_by_id = {c.case_id: c for c in base.cases}
    new_by_id = {c.case_id: c for c in new.cases}
    deltas: list[CaseDelta] = []
    paired_base: list[float] = []
    paired_new: list[float] = []

    for cid in [*base_by_id, *(k for k in new_by_id if k not in base_by_id)]:
        b, n = base_by_id.get(cid), new_by_id.get(cid)
        if b is None or n is None:
            deltas.append(CaseDelta(
                case_id=cid, status="added" if b is None else "removed",
                base_score=b.score if b else None, new_score=n.score if n else None, delta=None,
                base_passed=b.passed if b else None, new_passed=n.passed if n else None,
            ))
            continue
        paired_base.append(b.score)
        paired_new.append(n.score)
        delta = round(n.score - b.score, 4)
        reasons: list[str] = []
        if b.passed and not n.passed:
            reasons.append("pass -> fail")
        if n.error and not b.error:
            reasons.append(f"error: {n.error}")
        if delta <= -policy.threshold:
            reasons.append(f"score {b.score:.3f} -> {n.score:.3f}")
        if reasons:
            status: Status = "regressed"
            base_asserts = {a.name: a for a in b.assertions}
            for a in n.assertions:
                prev = base_asserts.get(a.name)
                if prev and prev.passed and not a.passed:
                    reasons.append(f"{a.name}: {a.detail}")
        elif (n.passed and not b.passed) or delta >= policy.warn_threshold:
            status = "improved"
        elif delta <= -policy.warn_threshold:
            status = "degraded"
            reasons.append(f"score {b.score:.3f} -> {n.score:.3f} (still passing)")
        else:
            status = "unchanged"
        deltas.append(CaseDelta(case_id=cid, status=status, base_score=b.score, new_score=n.score, delta=delta,
                                base_passed=b.passed, new_passed=n.passed, reasons=reasons))

    mean_delta, lo, hi = paired_bootstrap_delta(paired_base, paired_new) if paired_base else (0.0, 0.0, 0.0)
    n_reg = sum(d.status == "regressed" for d in deltas)
    gate_reasons: list[str] = []
    if n_reg > policy.max_regressions:
        gate_reasons.append(f"{n_reg} regressed case(s) > allowed {policy.max_regressions}")
    if -mean_delta > policy.max_mean_drop and (not policy.require_significance or hi < 0):
        gate_reasons.append(
            f"mean score dropped {-mean_delta:.3f} (95% CI {lo:+.3f}..{hi:+.3f}) > allowed {policy.max_mean_drop:.3f}"
        )

    def _deltas(a: dict, b: dict) -> dict[str, float]:
        return {k: round(b[k].mean_score - a[k].mean_score, 4) for k in sorted(set(a) & set(b))}

    return Comparison(
        suite=new.suite,
        base_run_id=base.run_id,
        new_run_id=new.run_id,
        base_target=base.target,
        new_target=new.target,
        base_mean=base.summary.mean_score,
        new_mean=new.summary.mean_score,
        mean_delta=round(mean_delta, 4),
        delta_ci_low=round(lo, 4),
        delta_ci_high=round(hi, 4),
        base_pass_rate=base.summary.pass_rate,
        new_pass_rate=new.summary.pass_rate,
        base_p95_latency_ms=base.summary.p95_latency_ms,
        new_p95_latency_ms=new.summary.p95_latency_ms,
        base_cost_usd=base.summary.total_cost_usd,
        new_cost_usd=new.summary.total_cost_usd,
        metric_deltas=_deltas(base.summary.by_metric, new.summary.by_metric),
        tag_deltas=_deltas(base.summary.by_tag, new.summary.by_tag),
        policy=policy,
        n_regressed=n_reg,
        n_degraded=sum(d.status == "degraded" for d in deltas),
        n_improved=sum(d.status == "improved" for d in deltas),
        cases=deltas,
        gate_passed=not gate_reasons,
        gate_reasons=gate_reasons,
    )
