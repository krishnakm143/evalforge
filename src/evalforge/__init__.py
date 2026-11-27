"""EvalForge: regression testing for LLM apps."""
from __future__ import annotations

__version__ = "0.1.0"

from .compare import Comparison, GatePolicy, compare_runs  # noqa: E402
from .results import RunResult  # noqa: E402
from .runner import ResponseCache, run_suite, run_suite_sync  # noqa: E402
from .suite import Suite, load_suite  # noqa: E402
from .targets import TargetResponse  # noqa: E402

__all__ = [
    "Comparison", "GatePolicy", "ResponseCache", "RunResult", "Suite", "TargetResponse",
    "compare_runs", "load_suite", "run_suite", "run_suite_sync", "__version__",
]
