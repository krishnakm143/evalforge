"""Example python-callable target: `evalforge run data/suites/support_bot.yaml -t examples/custom_target.py:answer`.

Return a plain string, a dict, or a TargetResponse when you want to report latency/tokens/cost yourself.
Swap the body for your real chain / agent / LangGraph app invocation.
"""
from __future__ import annotations

from evalforge.demo import support_v1
from evalforge.targets import TargetResponse


def answer(question: str, case=None) -> TargetResponse:
    response = support_v1(question)  # stand-in for e.g. graph.invoke({"question": question})
    return TargetResponse(output=response.output, latency_ms=response.latency_ms,
                          input_tokens=response.input_tokens, output_tokens=response.output_tokens)
