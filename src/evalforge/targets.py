"""Pluggable targets: the system under test.

Target specs (strings, so they fit in YAML, CLI flags and API payloads):

* ``demo:<name>``                - built-in deterministic demo apps (see ``evalforge.demo``)
* ``package.module:function``    - any Python callable, sync or async
* ``path/to/file.py:function``   - a callable from a file
* ``http://...`` / ``https://...`` - a JSON HTTP endpoint

A callable receives ``(input, case)`` (or just ``input``) and returns a string, a dict, or a
``TargetResponse`` when it wants to report latency, token usage, cost or tool calls itself. For a
multi-turn case, ``input`` is the conversation so far: a list of ``{"role", "content"}`` messages.
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import inspect
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from .suite import Case


@dataclass
class TargetResponse:
    output: Any
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.tool_calls = normalize_tool_calls(self.tool_calls)


_RESPONSE_KEYS = {"output", "latency_ms", "input_tokens", "output_tokens", "cost_usd", "metadata", "tool_calls"}


def _parse_args(raw: Any) -> Any:
    if isinstance(raw, str):  # OpenAI sends arguments as a JSON string; models sometimes emit broken JSON
        try:
            return json.loads(raw) if raw.strip() else {}
        except ValueError:
            return raw
    return {} if raw is None else raw


def normalize_tool_calls(raw: Any) -> list[dict[str, Any]]:
    """Accept ``{"name", "arguments"}``, OpenAI ``{"function": {"name", "arguments": "<json>"}}`` and
    Anthropic ``{"type": "tool_use", "name", "input"}`` shapes; return ``[{"name", "arguments"}]``."""
    if raw is None:
        return []
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list | tuple):
        raise ValueError(f"tool_calls must be a list, got {type(raw).__name__}")
    calls = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"tool_calls[{i}] must be a mapping, got {type(item).__name__}")
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"tool_calls[{i}] has no tool name")
        args = next((fn[k] for k in ("arguments", "args", "input") if k in fn), None)
        calls.append({"name": name, "arguments": _parse_args(args)})
    return calls


def coerce_response(value: Any) -> TargetResponse:
    if isinstance(value, TargetResponse):
        return value
    if isinstance(value, dict) and "output" in value and set(value) <= _RESPONSE_KEYS:
        return TargetResponse(**value)
    return TargetResponse(output=value)


class Target(Protocol):
    id: str

    async def acall(self, input: Any, case: Case) -> TargetResponse: ...


class CallableTarget:
    def __init__(self, fn: Callable[..., Any], target_id: str):
        self.fn = fn
        self.id = target_id
        try:
            self._n_params = len(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            self._n_params = 1

    async def acall(self, input: Any, case: Case) -> TargetResponse:
        args = (input, case) if self._n_params >= 2 else (input,)
        if inspect.iscoroutinefunction(self.fn):
            result = await self.fn(*args)
        else:
            result = await asyncio.to_thread(self.fn, *args)
        return coerce_response(result)


class HTTPTarget:
    """POSTs ``{"input": ..., "case_id": ..., "metadata": ...}``; reads ``output`` (and optional ``usage``)."""

    def __init__(self, url: str, output_field: str = "output", headers: dict[str, str] | None = None,
                 timeout_s: float = 30.0, transport: httpx.AsyncBaseTransport | None = None):
        self.url = url
        self.id = url
        self.output_field = output_field
        self.headers = headers or _env_headers()
        self.timeout_s = timeout_s
        self._transport = transport

    async def acall(self, input: Any, case: Case) -> TargetResponse:
        payload = {"input": input, "case_id": case.id, "metadata": case.metadata}
        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self._transport) as client:
            resp = await client.post(self.url, json=payload, headers=self.headers)
            resp.raise_for_status()
            body = resp.json()
        if not isinstance(body, dict) or self.output_field not in body:
            raise ValueError(f"HTTP target response missing field {self.output_field!r}")
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        return TargetResponse(
            output=body[self.output_field],
            input_tokens=_int_or_none(usage.get("input_tokens")),
            output_tokens=_int_or_none(usage.get("output_tokens")),
            cost_usd=_float_or_none(body.get("cost_usd")),
            tool_calls=body.get("tool_calls") or [],
        )


def _int_or_none(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _float_or_none(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) and v >= 0 else None


def _env_headers() -> dict[str, str]:
    """``EVALFORGE_HTTP_AUTH`` -> Authorization header, so tokens stay out of suite files."""
    token = os.getenv("EVALFORGE_HTTP_AUTH")
    return {"Authorization": token} if token else {}


def _load_callable(spec: str) -> Callable[..., Any]:
    module_part, _, attr = spec.rpartition(":")
    if not module_part or not attr:
        raise ValueError(f"callable target must look like 'module:function', got {spec!r}")
    if module_part.endswith(".py"):
        path = Path(module_part).resolve()
        if not path.exists():
            raise FileNotFoundError(f"target file not found: {path}")
        mod_spec = importlib.util.spec_from_file_location(path.stem, path)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"cannot import {path}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_part)
    fn = getattr(module, attr, None)
    if not callable(fn):
        raise AttributeError(f"{spec!r} is not callable")
    return fn


def resolve_target(spec: str, *, allow_callables: bool = True) -> Target:
    """Turn a target spec string into a Target. ``allow_callables=False`` is used by the API server."""
    spec = spec.strip()
    if spec.startswith(("http://", "https://")):
        return HTTPTarget(spec)
    if spec.startswith("demo:"):
        from .demo import DEMO_TARGETS

        name = spec.split(":", 1)[1]
        if name not in DEMO_TARGETS:
            raise ValueError(f"unknown demo target {name!r}; available: {', '.join(sorted(DEMO_TARGETS))}")
        return CallableTarget(DEMO_TARGETS[name], spec)
    if not allow_callables:
        raise PermissionError("python callable targets are disabled here; use demo:* or an http(s) URL")
    return CallableTarget(_load_callable(spec), spec)
