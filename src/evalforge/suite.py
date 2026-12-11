"""YAML test-suite format.

A suite is a list of cases. Each case has an ``input`` (string or structured), an optional
``expected`` reference, ``tags`` for slicing results, and ``assertions`` that turn the target's
output into scores in [0, 1]. Suite-level ``defaults`` assertions are applied to every case.

Example::

    name: support-bot-qa
    target: demo:support-v1
    config: {concurrency: 8}
    gate: {min_pass_rate: 0.9}
    defaults:
      - {type: latency, max_ms: 800}
    cases:
      - id: refund-window
        input: How long do I have to request a refund?
        expected: You can request a full refund within 30 days of purchase.
        tags: [billing]
        assertions:
          - {type: contains, value: "30 days"}
          - {type: llm_judge, rubric: "States the 30-day refund window"}
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class AssertionSpec(BaseModel):
    """One check on a case. Metric-specific parameters (``value``, ``max_ms``, ``rubric`` ...) are extras."""

    model_config = ConfigDict(extra="allow")

    type: str
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    weight: float = Field(default=1.0, ge=0.0)
    name: str | None = None

    def param(self, key: str, default: Any = None) -> Any:
        return (self.model_extra or {}).get(key, default)

    @property
    def label(self) -> str:
        return self.name or self.type


class Turn(BaseModel):
    """One user message in a scripted multi-turn conversation, with checks on the reply to it."""

    model_config = ConfigDict(extra="forbid")

    user: str = Field(min_length=1)
    expected: Any = None
    assertions: list[AssertionSpec] = Field(default_factory=list)


class Case(BaseModel):
    """A single-shot case (``input``) or a scripted conversation (``turns``).

    For a conversation the target is called once per turn with the whole history so far as a list of
    ``{"role": "user" | "assistant", "content": ...}`` messages, ending with the new user message. A turn's
    own ``assertions`` check that turn's reply; the case ``assertions`` and suite ``defaults`` check the
    conversation as a whole (final reply, total latency and cost, every tool call made).
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    input: Any = None
    turns: list[Turn] | None = None
    expected: Any = None
    tags: list[str] = Field(default_factory=list)
    assertions: list[AssertionSpec] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _input_or_turns(self) -> Case:
        if self.turns is not None:
            if not self.turns:
                raise ValueError(f"case {self.id!r}: 'turns' must not be empty")
            if self.input is not None:
                raise ValueError(f"case {self.id!r}: give either 'input' or 'turns', not both")
        elif self.input is None:
            raise ValueError(f"case {self.id!r}: needs 'input' (or 'turns' for a conversation)")
        return self

    @property
    def is_conversation(self) -> bool:
        return self.turns is not None

    @property
    def final_expected(self) -> Any:
        if self.expected is not None or not self.turns:
            return self.expected
        return self.turns[-1].expected


class SuiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concurrency: int = Field(default=8, ge=1, le=256)
    timeout_s: float = Field(default=30.0, gt=0)


class CostModel(BaseModel):
    """USD per million tokens; used when the target does not report its own cost."""

    model_config = ConfigDict(extra="forbid")

    input_per_mtok: float = 3.0
    output_per_mtok: float = 15.0

    def estimate(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


class GateConfig(BaseModel):
    """Absolute quality bar for ``evalforge run`` (exit code 1 when not met)."""

    model_config = ConfigDict(extra="forbid")

    min_pass_rate: float | None = Field(default=None, ge=0, le=1)
    min_mean_score: float | None = Field(default=None, ge=0, le=1)


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    target: str | None = None
    config: SuiteConfig = Field(default_factory=SuiteConfig)
    cost: CostModel = Field(default_factory=CostModel)
    gate: GateConfig = Field(default_factory=GateConfig)
    judge_rubric: str | None = None
    schemas: dict[str, dict[str, Any]] = Field(default_factory=dict)
    defaults: list[AssertionSpec] = Field(default_factory=list)
    cases: list[Case]

    @field_validator("cases")
    @classmethod
    def _non_empty(cls, cases: list[Case]) -> list[Case]:
        if not cases:
            raise ValueError("suite must contain at least one case")
        return cases

    @model_validator(mode="after")
    def _validate(self) -> Suite:
        from .metrics import REGISTRY  # local import: metrics depends on suite types

        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"duplicate case id: {case.id!r}")
            seen.add(case.id)
            specs = [*self.assertions_for(case), *(a for t in case.turns or [] for a in t.assertions)]
            for spec in specs:
                if spec.type not in REGISTRY:
                    raise ValueError(
                        f"case {case.id!r}: unknown assertion type {spec.type!r} (known: {', '.join(sorted(REGISTRY))})"
                    )
                ref = spec.param("ref")
                if ref is not None and ref not in self.schemas:
                    raise ValueError(f"case {case.id!r}: {spec.type} ref {ref!r} not defined under 'schemas'")
                check = REGISTRY[spec.type].check
                if check is not None:
                    try:
                        check(spec)
                    except (ValueError, TypeError, re.error) as exc:
                        raise ValueError(f"case {case.id!r}: {spec.label}: {exc}") from exc
        return self

    def assertions_for(self, case: Case) -> list[AssertionSpec]:
        return [*self.defaults, *case.assertions]

    def filter_tags(self, tags: list[str]) -> Suite:
        if not tags:
            return self
        wanted = set(tags)
        cases = [c for c in self.cases if wanted & set(c.tags)]
        if not cases:
            raise ValueError(f"no cases match tags {sorted(wanted)}")
        return self.model_copy(update={"cases": cases})

    def fingerprint(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]


MAX_SUITE_NODES = 200_000  # values after YAML alias expansion; stops "billion laughs" suites


class SuiteError(ValueError):
    """A suite that cannot be parsed or validated (CLI exit code 2, API status 422)."""


def _count_nodes(data: Any, limit: int) -> int:
    """Count values as they would be after alias expansion, memoised by object id so it stays linear."""
    memo: dict[int, int] = {}

    def walk(node: Any, depth: int) -> int:
        if depth > 100:
            raise SuiteError("suite is nested more than 100 levels deep")
        if not isinstance(node, dict | list):
            return 1
        key = id(node)
        if key not in memo:
            children = [*node.keys(), *node.values()] if isinstance(node, dict) else node
            memo[key] = 1 + sum(walk(c, depth + 1) for c in children)
            if memo[key] > limit:
                raise SuiteError(f"suite expands to more than {limit:,} values (YAML alias bomb or far too large)")
        return memo[key]

    return walk(data, 0)


def _parse_text(text: str, fmt: str) -> Any:
    try:
        return json.loads(text) if fmt == "json" else yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SuiteError(f"invalid YAML: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SuiteError(f"invalid JSON: {exc}") from exc


def _validate(data: Any) -> Suite:
    if not isinstance(data, dict):
        raise SuiteError("suite must be a mapping with 'name' and 'cases'")
    _count_nodes(data, MAX_SUITE_NODES)
    try:
        return Suite.model_validate(data)
    except ValidationError as exc:
        errors = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'suite'}: {e['msg']}" for e in exc.errors()[:5])
        more = f" (+{exc.error_count() - 5} more)" if exc.error_count() > 5 else ""
        raise SuiteError(f"invalid suite: {errors}{more}") from exc


def load_suite_text(text: str, fmt: str = "yaml") -> Suite:
    """Parse a suite from YAML (default) or JSON text. Never touches the filesystem (used by the API)."""
    return _validate(_parse_text(text, fmt))


def load_suite(source: str | Path | dict[str, Any]) -> Suite:
    """Load a suite from a YAML/JSON file path, an inline YAML string, or an already-parsed dict.

    A string is treated as a path when it names an existing file or looks like a single-line
    ``*.yaml`` / ``*.yml`` / ``*.json`` path; anything else is parsed as inline YAML. Services that accept
    suites from untrusted callers should use :func:`load_suite_text` so a string is never read as a path.
    """
    if isinstance(source, dict):
        return _validate(source)
    is_path = isinstance(source, Path) or (
        "\n" not in source and (source.endswith((".yaml", ".yml", ".json")) or os.path.isfile(source))
    )
    if not is_path:
        return load_suite_text(str(source))
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"suite file not found: {path}")
    text = path.read_text(encoding="utf-8-sig")  # tolerate a BOM from Windows editors
    return _validate(_parse_text(text, "json" if path.suffix == ".json" else "yaml"))
