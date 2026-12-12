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


_UNSET: Any = object()


@dataclass
class MetricContext:
    """What one assertion sees. For a conversation turn, ``input``/``expected`` are the turn's, and
    ``tool_calls`` are that turn's; for a whole conversation they are the final turn's and all calls made."""

    suite: Suite
    case: Case
    response: TargetResponse
    latency_ms: float
    cost_usd: float
    judge: Judge | None = None
    input: Any = _UNSET
    expected: Any = _UNSET
    tool_calls: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.input is _UNSET:
            self.input = self.case.input
        if self.expected is _UNSET:
            self.expected = self.case.final_expected
        if self.tool_calls is None:
            self.tool_calls = list(self.response.tool_calls or [])

    @property
    def output_text(self) -> str:
        return tm.to_text(self.response.output)

    def expected_text(self, spec: AssertionSpec) -> str:
        return tm.to_text(spec.param("value", spec.param("expected", self.expected)))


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
    check: Callable[[AssertionSpec], None] | None = None  # load-time parameter validation (raises ValueError)


REGISTRY: dict[str, MetricDef] = {}


def metric(name: str, default_threshold: float = 1.0, check: Callable[[AssertionSpec], None] | None = None):
    def deco(fn: Callable[[AssertionSpec, MetricContext], Outcome]):
        REGISTRY[name] = MetricDef(fn, default_threshold, (fn.__doc__ or "").strip().splitlines()[0], check)
        return fn

    return deco


# ------------------------------------------------------------------ load-time parameter checks
# A typo in a suite should fail `evalforge validate` / `run` with exit code 2 up front, not turn into
# one "assertion error" per case at the end of an expensive run.


def _check_needles(spec: AssertionSpec) -> None:
    _needles(spec)


def _check_regex(spec: AssertionSpec) -> None:
    pattern = spec.param("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("needs a non-empty string 'pattern'")
    re.compile(pattern)
    bad = set(str(spec.param("flags", ""))) - set("ims")
    if bad:
        raise ValueError(f"unknown regex flag(s) {sorted(bad)}; use i, m, s")


def _check_positive(key: str) -> Callable[[AssertionSpec], None]:
    def check(spec: AssertionSpec) -> None:
        value = spec.param(key)
        if value is None:
            return
        if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
            raise ValueError(f"'{key}' must be a positive number, got {value!r}")

    return check


def _check_json_schema(spec: AssertionSpec) -> None:
    if spec.param("schema") is None and spec.param("ref") is None:
        raise ValueError("needs 'schema' or 'ref'")
    if spec.param("schema") is not None and not isinstance(spec.param("schema"), dict):
        raise ValueError("'schema' must be a mapping")


def _check_judge(spec: AssertionSpec) -> None:
    crit = spec.param("criteria")
    if crit is not None and not isinstance(crit, str | list):
        raise ValueError("'criteria' must be a string or a list of strings")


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
    if isinstance(values, str | int | float):
        values = [values]
    if not isinstance(values, list):
        raise ValueError("'values' must be a list")
    needles = [str(v) for v in values if v is not None]
    if not needles:
        raise ValueError("needs 'value' or 'values'")
    if any(n == "" for n in needles):
        raise ValueError("empty string is not a valid value (it matches every output)")
    return needles


def _find(needle: str, haystack: str, case_sensitive: bool) -> bool:
    return needle in haystack if case_sensitive else needle.lower() in haystack.lower()


@metric("contains", check=_check_needles)
def contains(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Output contains the given substring(s); mode 'all' (default) or 'any'."""
    needles = _needles(spec)
    cs = bool(spec.param("case_sensitive", False))
    found = [n for n in needles if _find(n, ctx.output_text, cs)]
    missing = [n for n in needles if n not in found]
    if spec.param("mode", "all") == "any":
        return Outcome(float(bool(found)), f"found {found}" if found else f"none of {needles} found")
    return Outcome(len(found) / len(needles), "all present" if not missing else f"missing {missing}")


@metric("not_contains", check=_check_needles)
def not_contains(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Output contains none of the given substrings (guards against leaks and unsafe content)."""
    needles = _needles(spec)
    cs = bool(spec.param("case_sensitive", False))
    hits = [n for n in needles if _find(n, ctx.output_text, cs)]
    return Outcome(1 - len(hits) / len(needles), f"forbidden content present: {hits}" if hits else "clean")


@metric("regex", check=_check_regex)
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


@metric("json_schema", check=_check_json_schema)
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
    expected = spec.param("expected", ctx.expected)
    if not isinstance(expected, dict):
        raise ValueError("expected value must be a mapping")
    try:
        data = _parsed(ctx, lenient=True)
    except (ValueError, TypeError) as exc:
        return Outcome(0.0, f"invalid JSON: {exc}")
    if not isinstance(data, dict):
        return Outcome(0.0, "output is not a JSON object")
    fields = spec.param("fields") or list(expected)
    if not fields:
        raise ValueError("expected object has no fields to compare")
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


@metric("latency", check=_check_positive("max_ms"))
def latency(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Response latency within 'max_ms' (score decays linearly past the budget)."""
    return _budget(ctx.latency_ms, float(spec.param("max_ms", 1000)), "ms", ".0f")


@metric("cost", check=_check_positive("max_usd"))
def cost(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Estimated cost per call within 'max_usd' (token counts x suite cost model)."""
    return _budget(ctx.cost_usd, float(spec.param("max_usd", 0.01)), " USD", ".5f")


# ------------------------------------------------------------------ model-graded


@metric("llm_judge", default_threshold=0.75, check=_check_judge)
def llm_judge(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """Rubric grade from Claude (1-5, mapped to 0-1); offline heuristic when no API key."""
    if ctx.judge is None:
        raise RuntimeError("no judge configured")
    rubric = spec.param("rubric") or ctx.suite.judge_rubric
    if not rubric:
        raise ValueError("needs 'rubric' (or suite-level judge_rubric)")
    criteria = spec.param("criteria")
    if isinstance(criteria, str):  # a single criterion written as a string, not a list of its characters
        criteria = [criteria]
    verdict = ctx.judge.grade(
        input=ctx.input,
        output=ctx.response.output,
        rubric=rubric,
        expected=ctx.expected if spec.param("use_reference", True) else None,
        criteria=criteria,
    )
    return Outcome((verdict.score - 1) / 4, f"{verdict.score}/5 - {verdict.reasoning}")


# ------------------------------------------------------------------ agent tool calls
# Targets report tool calls as TargetResponse.tool_calls: [{"name": ..., "arguments": {...}}, ...]
# (OpenAI- and Anthropic-shaped calls are normalised in evalforge.targets). In a conversation, a
# turn's assertions see that turn's calls and case-level assertions see every call in order.


def _names(spec: AssertionSpec, key_one: str = "tool", key_many: str = "tools") -> list[str]:
    many = spec.param(key_many)
    names = many if many is not None else [spec.param(key_one)]
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names):
        raise ValueError(f"needs '{key_one}' (string) or '{key_many}' (non-empty list of strings)")
    return names


def _check_tool_called(spec: AssertionSpec) -> None:
    name = spec.param("tool")
    if not isinstance(name, str) or not name:
        raise ValueError("needs 'tool' (the tool's name)")
    if spec.param("args") is not None and not isinstance(spec.param("args"), dict):
        raise ValueError("'args' must be a mapping of expected argument values")
    if spec.param("schema") is not None and not isinstance(spec.param("schema"), dict):
        raise ValueError("'schema' must be a mapping")
    times = spec.param("times")
    if times is not None and (isinstance(times, bool) or not isinstance(times, int) or times < 1):
        raise ValueError("'times' must be a positive integer")


def _check_tool_sequence(spec: AssertionSpec) -> None:
    _names(spec, "tools", "tools")
    if spec.param("mode", "subsequence") not in {"subsequence", "exact"}:
        raise ValueError("'mode' must be 'subsequence' or 'exact'")


@metric("tool_called", check=_check_tool_called)
def tool_called(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """A 'tool' was called, optionally with matching 'args' and arguments valid against 'schema'/'ref'."""
    name = spec.param("tool")
    calls = [c for c in ctx.tool_calls or [] if c.get("name") == name]
    called = [c.get("name") for c in ctx.tool_calls or []]
    if not calls:
        return Outcome(0.0, f"{name} not called (calls: {called or 'none'})")
    times = spec.param("times")
    if times is not None and len(calls) != times:
        return Outcome(0.5, f"{name} called {len(calls)}x, expected exactly {times}x")
    want: dict[str, Any] = spec.param("args") or {}
    ref = spec.param("ref")
    schema = spec.param("schema") or (ctx.suite.schemas.get(ref) if ref else None)
    tol = float(spec.param("tolerance", 0.005))
    best: list[str] | None = None
    for call in calls:
        args = call.get("arguments")
        problems: list[str] = []
        if not isinstance(args, dict):
            problems.append(f"arguments are not a JSON object: {tm.to_text(args)[:80]!r}")
        else:
            for key, value in want.items():
                if key not in args:
                    problems.append(f"missing argument {key!r}")
                elif not _values_match(args[key], value, tol):
                    problems.append(f"{key}={args[key]!r} (want {value!r})")
            if schema:
                problems += validate_schema(args, schema)
        if not problems:
            return Outcome(1.0, f"{name} called with valid arguments")
        if best is None or len(problems) < len(best):
            best = problems
    assert best is not None
    more = f" (+{len(best) - 3} more)" if len(best) > 3 else ""
    return Outcome(0.5, f"{name} called but arguments wrong: " + "; ".join(best[:3]) + more)


def _check_tool_names(spec: AssertionSpec) -> None:
    _names(spec)


@metric("tool_not_called", check=_check_tool_names)
def tool_not_called(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """None of the given 'tool' / 'tools' was called (guards destructive actions such as refunds or deletes)."""
    names = _names(spec)
    called = {c.get("name") for c in ctx.tool_calls or []}
    hits = [n for n in names if n in called]
    return Outcome(1 - len(hits) / len(names), f"forbidden tool(s) called: {hits}" if hits else "no forbidden tools")


@metric("tool_sequence", check=_check_tool_sequence)
def tool_sequence(spec: AssertionSpec, ctx: MetricContext) -> Outcome:
    """'tools' were called in the given order ('subsequence': others may come between; 'exact': nothing else)."""
    want = _names(spec, "tools", "tools")
    got = [str(c.get("name")) for c in ctx.tool_calls or []]
    matched = tm.lcs_len(want, got)
    if spec.param("mode", "subsequence") == "exact":
        ok = got == want
        return Outcome(1.0 if ok else matched / max(len(want), len(got)),
                       "exact sequence" if ok else f"called {got}, want exactly {want}", ok)
    return Outcome(matched / len(want), f"{matched}/{len(want)} in order (called {got})")
