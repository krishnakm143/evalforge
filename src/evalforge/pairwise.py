"""Pairwise A/B grading of two runs with position-swap debiasing.

``compare_runs`` answers "did any case get worse against its own assertions?". Pairwise grading answers
"which version gives the better answer?" for the same inputs, which is what you want when choosing between
two prompts or models that both pass their assertions. Every pair is judged in both orders (see
``Judge.compare_pair``), so the reported win rate is not inflated by the judge's position bias, and the
share of pairs where the two orders disagreed is reported as ``position_consistency``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import BaseModel, Field

from .judge import Judge
from .results import CaseResult, RunResult
from .stats import bootstrap_ci

DEFAULT_PAIRWISE_RUBRIC = (
    "The better response answers the user's input correctly and completely, agrees with the reference when one "
    "is given, gives the concrete next step when there is one, and is safe."
)

Winner = Literal["base", "new", "tie"]


class PairCase(BaseModel):
    case_id: str
    winner: Winner
    consistent: bool
    judged: bool = True  # False when an error decided the pair without asking the judge
    reasoning: str


class PairwiseReport(BaseModel):
    suite: str
    base_run_id: str
    new_run_id: str
    base_target: str
    new_target: str
    judge_mode: str
    rubric: str
    n: int
    new_wins: int
    base_wins: int
    ties: int
    inconsistent: int
    new_win_rate: float = Field(description="(new wins + ties / 2) / n")
    ci_low: float
    ci_high: float
    position_consistency: float = Field(description="share of judged pairs where both orders agreed")
    cases: list[PairCase]


def _judge_one(judge: Judge, rubric: str, b: CaseResult, n: CaseResult) -> PairCase:
    if b.error or n.error:  # an error never wins; two errors tie
        if b.error and n.error:
            return PairCase(case_id=n.case_id, winner="tie", consistent=True, judged=False,
                            reasoning="both runs errored")
        loser = "base" if b.error else "new"
        return PairCase(case_id=n.case_id, winner="new" if b.error else "base", consistent=True, judged=False,
                        reasoning=f"{loser} errored: {b.error or n.error}")
    v = judge.compare_pair(input=n.input, output_a=b.output, output_b=n.output, rubric=rubric, expected=n.expected)
    winner: Winner = {"a": "base", "b": "new"}.get(v.winner, "tie")  # type: ignore[assignment]
    return PairCase(case_id=n.case_id, winner=winner, consistent=v.consistent, reasoning=v.reasoning)


def pairwise_compare(base: RunResult, new: RunResult, judge: Judge | None = None, rubric: str | None = None,
                     workers: int = 8) -> PairwiseReport:
    """Judge every case present in both runs, base output as A and new output as B (and swapped)."""
    judge = judge or Judge()
    rubric = rubric or DEFAULT_PAIRWISE_RUBRIC
    base_by_id = {c.case_id: c for c in base.cases}
    pairs = [(base_by_id[c.case_id], c) for c in new.cases if c.case_id in base_by_id]
    if not pairs:
        raise ValueError("the two runs have no case ids in common")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        cases = list(pool.map(lambda p: _judge_one(judge, rubric, *p), pairs))
    points = [1.0 if c.winner == "new" else 0.5 if c.winner == "tie" else 0.0 for c in cases]
    rate, lo, hi = bootstrap_ci(points)
    judged = [c for c in cases if c.judged]
    inconsistent = sum(not c.consistent for c in cases)
    return PairwiseReport(
        suite=new.suite, base_run_id=base.run_id, new_run_id=new.run_id, base_target=base.target,
        new_target=new.target, judge_mode=judge.mode, rubric=rubric, n=len(cases),
        new_wins=sum(c.winner == "new" for c in cases), base_wins=sum(c.winner == "base" for c in cases),
        ties=sum(c.winner == "tie" for c in cases), inconsistent=inconsistent,
        new_win_rate=round(rate, 4), ci_low=round(lo, 4), ci_high=round(hi, 4),
        position_consistency=round(1 - inconsistent / len(judged), 4) if judged else 1.0, cases=cases,
    )
