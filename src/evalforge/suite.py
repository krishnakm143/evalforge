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
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AssertionSpec(BaseModel):
    """One check on a case. Metric-specific parameters (``value``, ``max_ms``, ``rubric`` ...) are extras."""

    model_config = ConfigDict(extra="allow")

    type: str
    threshold: float | None = None
    weight: float = Field(default=1.0, ge=0.0)
    name: str | None = None

    def param(self, key: str, default: Any = None) -> Any:
        return (self.model_extra or {}).get(key, default)

    @property
    def label(self) -> str:
        return self.name or self.type


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    input: Any
    expected: Any = None
    tags: list[str] = Field(default_factory=list)
    assertions: list[AssertionSpec] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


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
            for spec in self.assertions_for(case):
                if spec.type not in REGISTRY:
                    raise ValueError(
                        f"case {case.id!r}: unknown assertion type {spec.type!r} (known: {', '.join(sorted(REGISTRY))})"
                    )
                ref = spec.param("ref")
                if spec.type == "json_schema" and ref is not None and ref not in self.schemas:
                    raise ValueError(f"case {case.id!r}: json_schema ref {ref!r} not defined under 'schemas'")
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


def load_suite(source: str | Path | dict[str, Any]) -> Suite:
    """Load a suite from a YAML/JSON file path, an inline YAML string, or an already-parsed dict."""
    if isinstance(source, dict):
        data = source
    elif isinstance(source, Path) or ("\n" not in source and source.endswith((".yaml", ".yml", ".json"))):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"suite file not found: {path}")
        text = path.read_text(encoding="utf-8")
        data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    else:
        data = yaml.safe_load(source)
    if not isinstance(data, dict):
        raise ValueError("suite must be a mapping with 'name' and 'cases'")
    return Suite.model_validate(data)
