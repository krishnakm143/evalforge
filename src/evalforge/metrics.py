"""Assertion metrics. Each turns (spec, case, response) into a score in [0, 1] plus a reason.

Adding a metric is one decorated function::

    @metric("starts_with", default_threshold=1.0)
    def starts_with(spec, ctx):
        return Outcome(float(ctx.output_text.startswith(spec.param("value"))), "prefix check")
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from . import textmetrics as tm
from .schema_check import validate as validate_schema

if TYPE_CHECKING:
    from .judge import Judge
    from .suite import AssertionSpec, Case, Suite
    from .targets import TargetResponse


@dataclass
class MetricContext:
    suite: Suite
    case: Case
    response: TargetResponse
    latency_ms: float
    cost_usd: float
    judge: Judge | None = None

    @property
    def output_text(self) -> str:
        return tm.to_text(self.response.output)

    def expected_text(self, spec: AssertionSpec) -> str:
        return tm.to_text(spec.param("value", spec.param("expected", self.case.expected)))


@dataclass
class Outcome:
    score: float
    detail: str = ""
    passed: bool | None = None  # override threshold logic (budgets are pass/fail by definition)


class AssertionResult(BaseModel):
    type: str
    name: str
    score: float
    threshold: float
    weight: float
    passed: bool
    detail: str = ""


@dataclass
class MetricDef:
    fn: Callable[[AssertionSpec, MetricContext], Outcome]
    default_threshold: float
    description: str


REGISTRY: dict[str, MetricDef] = {}


def metric(name: str, default_threshold: float = 1.0):
    def deco(fn: Callable[[AssertionSpec, MetricContext], Outcome]):
        REGISTRY[name] = MetricDef(fn, default_threshold, (fn.__doc__ or "").strip().splitlines()[0])
        return fn

    return deco


def evaluate_assertion(spec: AssertionSpec, ctx: MetricContext) -> AssertionResult:
    mdef = REGISTRY[spec.type]
    threshold = spec.threshold if spec.threshold is not None else mdef.default_threshold
    try:
        outcome = mdef.fn(spec, ctx)
    except Exception as exc:  # a broken assertion fails loudly in the report, not the whole run
        outcome = Outcome(0.0, f"assertion error: {type(exc).__name__}: {exc}", False)
    score = round(max(0.0, min(1.0, float(outcome.score))), 4)
    passed = outcome.passed if outcome.passed is not None else score >= threshold
    return AssertionResult(
        type=spec.type, name=spec.label, score=score, threshold=threshold,
        weight=spec.weight, passed=bool(passed), detail=outcome.detail,
    )


# ------------------------------------------------------------------ deterministic string checks


def _norm(text: str, spec: AssertionSpec) -> str:
    text = text.strip()
    if spec.param("normalize", True):
        text = tm.normalize(text)
    elif not spec.param("case_sensitive", False):
        text = text.lower()
    return text


@metric("exact_match")
def exact_match(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Output equals the expected value (normalised by default)."""
    ok = _norm(ctx.output_text, spec) == _norm(ctx.expected_text(spec), spec)
    return Outcome(float(ok), "exact match" if ok else "output differs from expected")


def _needles(spec: AssertionSpec) -> list[str]:
    values = spec.param("values")
    if values is None:
        values = [spec.param("value")]
    needles = [str(v) for v in values if v is not None]
    if not needles:
        raise ValueError("needs 'value' or 'values'")
    return needles


def _find(needle: str, haystack: str, case_sensitive: bool) -> bool:
    return needle in haystack if case_sensitive else needle.lower() in haystack.lower()


@metric("contains")
def contains(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Output contains the given substring(s); mode 'all' (default) or 'any'."""
    needles = _needles(spec)
    cs = bool(spec.param("case_sensitive", False))
    found = [n for n in needles if _find(n, ctx.output_text, cs)]
    missing = [n for n in needles if n not in found]
    if spec.param("mode", "all") == "any":
        return Outcome(float(bool(found)), f"found {found}" if found else f"none of {needles} found")
    return Outcome(len(found) / len(needles), "all present" if not missing else f"missing {missing}")


@metric("not_contains")
def not_contains(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Output contains none of the given substrings (guards against leaks and unsafe content)."""
    needles = _needles(spec)
    cs = bool(spec.param("case_sensitive", False))
    hits = [n for n in needles if _find(n, ctx.output_text, cs)]
    return Outcome(1 - len(hits) / len(needles), f"forbidden content present: {hits}" if hits else "clean")


@metric("regex")
def regex(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Output matches a regular expression (search semantics; flags: i, m, s)."""
    flags = 0
    for ch in str(spec.param("flags", "")):
        flags |= {"i": re.I, "m": re.M, "s": re.S}.get(ch, 0)
    pattern = spec.param("pattern")
    if not pattern:
        raise ValueError("needs 'pattern'")
    m = re.search(pattern, ctx.output_text, flags)
    should_match = not spec.param("negate", False)
    ok = bool(m) == should_match
    return Outcome(float(ok), f"/{pattern}/ {'matched' if m else 'no match'}")


# ------------------------------------------------------------------ structured output


def _parsed(ctx: MetricContext, lenient: bool) -> Any:
    return tm.parse_json(ctx.response.output, lenient=lenient)


@metric("json_valid")
def json_valid(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Output parses as JSON (strict by default: code fences fail, as they would for json.loads)."""
    try:
        _parsed(ctx, bool(spec.param("lenient", False)))
    except (ValueError, TypeError) as exc:
        return Outcome(0.0, f"invalid JSON: {exc}")
    return Outcome(1.0, "valid JSON")


@metric("json_schema")
def json_schema(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Output is JSON that validates against an inline 'schema' or a suite-level 'ref'."""
    schema = spec.param("schema") or ctx.suite.schemas.get(spec.param("ref", ""))
    if not isinstance(schema, dict):
        raise ValueError("needs 'schema' or a valid 'ref'")
    try:
        data = _parsed(ctx, bool(spec.param("lenient", False)))
    except (ValueError, TypeError) as exc:
        return Outcome(0.0, f"invalid JSON: {exc}")
    errors = validate_schema(data, schema)
    if errors:
        more = f" (+{len(errors) - 3} more)" if len(errors) > 3 else ""
        return Outcome(0.0, "; ".join(errors[:3]) + more)
    return Outcome(1.0, "schema valid")


def _values_match(got: Any, want: Any, tol: float) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return got == want
    if isinstance(want, int | float) and isinstance(got, int | float):
        return abs(float(got) - float(want)) <= tol * max(1.0, abs(float(want)))
    if isinstance(want, str) and isinstance(got, str):
        return tm.normalize(got) == tm.normalize(want)
    return got == want


@metric("json_match")
def json_match(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Field-level accuracy against the expected object (score = fraction of fields correct)."""
    expected = spec.param("expected", ctx.case.expected)
    if not isinstance(expected, dict):
        raise ValueError("expected value must be a mapping")
    try:
        data = _parsed(ctx, lenient=True)
    except (ValueError, TypeError) as exc:
        return Outcome(0.0, f"invalid JSON: {exc}")
    if not isinstance(data, dict):
        return Outcome(0.0, "output is not a JSON object")
    fields = spec.param("fields") or list(expected)
    tol = float(spec.param("tolerance", 0.005))
    wrong = [f for f in fields if not _values_match(data.get(f), expected.get(f), tol)]
    detail = "all fields match" if not wrong else "mismatched: " + ", ".join(
        f"{f}={data.get(f)!r} (want {expected.get(f)!r})" for f in wrong
    )
    return Outcome(1 - len(wrong) / len(fields), detail)


# ------------------------------------------------------------------ reference similarity


@metric("rouge_l", default_threshold=0.4)
def rouge_l(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """ROUGE-L F-measure against the reference (longest common subsequence of tokens)."""
    s = tm.rouge_l(ctx.output_text, ctx.expected_text(spec))
    return Outcome(s, f"rouge_l={s:.3f}")


@metric("token_f1", default_threshold=0.5)
def token_f1(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """SQuAD-style token-overlap F1 against the reference."""
    s = tm.token_f1(ctx.output_text, ctx.expected_text(spec))
    return Outcome(s, f"token_f1={s:.3f}")


@metric("semantic_similarity", default_threshold=0.5)
def semantic_similarity(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """TF-IDF (char 3-5 gram) cosine similarity to the reference."""
    s = tm.tfidf_cosine(ctx.output_text, ctx.expected_text(spec))
    return Outcome(s, f"cosine={s:.3f}")


# ------------------------------------------------------------------ operational budgets


def _budget(value: float, limit: float, unit: str, fmt: str) -> Outcome:
    if limit <= 0:
        raise ValueError("budget must be positive")
    score = 1.0 if value <= limit else max(0.0, 1 - (value - limit) / limit)
    return Outcome(score, f"{value:{fmt}}{unit} vs budget {limit:{fmt}}{unit}", value <= limit)


@metric("latency")
def latency(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Response latency within 'max_ms' (score decays linearly past the budget)."""
    return _budget(ctx.latency_ms, float(spec.param("max_ms", 1000)), "ms", ".0f")


@metric("cost")
def cost(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Estimated cost per call within 'max_usd' (token counts x suite cost model)."""
    return _budget(ctx.cost_usd, float(spec.param("max_usd", 0.01)), " USD", ".5f")


# ------------------------------------------------------------------ model-graded


@metric("llm_judge", default_threshold=0.75)
def llm_judge(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Rubric grade from Claude (1-5, mapped to 0-1); offline heuristic when no API key."""
    if ctx.judge is None:
        raise RuntimeError("no judge configured")
    rubric = spec.param("rubric") or ctx.suite.judge_rubric
    if not rubric:
        raise ValueError("needs 'rubric' (or suite-level judge_rubric)")
    verdict = ctx.judge.grade(
        input=ctx.case.input,
        output=ctx.response.output,
        rubric=rubric,
        expected=ctx.case.expected if spec.param("use_reference", True) else None,
        criteria=spec.param("criteria"),
    )
    return Outcome((verdict.score - 1) / 4, f"{verdict.score}/5 - {verdict.reasoning}")
