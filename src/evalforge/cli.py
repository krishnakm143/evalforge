"""Command-line interface.

    evalforge run data/suites/support_bot.yaml --target demo:support-v2 --json new.json --html report.html
    evalforge compare base.json new.json --threshold 0.05
    evalforge pairwise base.json new.json --suite data/suites/support_bot.yaml
    evalforge targets | validate SUITE | report RUN.json --html out.html | serve

Exit codes: 0 = gate passed, 1 = gate failed (quality bar or regression), 2 = usage/config error.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

import yaml

from . import __version__
from .compare import GatePolicy, compare_runs
from .judge import Judge
from .metrics import REGISTRY
from .pairwise import pairwise_compare
from .report import (
    render_comparison_html,
    render_comparison_table,
    render_html,
    render_markdown,
    render_pairwise_markdown,
    render_pairwise_table,
    render_table,
)
from .results import RunResult
from .runner import ResponseCache, run_suite
from .suite import load_suite

EXIT_OK, EXIT_GATE, EXIT_ERROR = 0, 1, 2


def _write(path: str | None, text: str) -> None:
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        print(f"wrote {p}", file=sys.stderr)


def cmd_run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite).filter_tags([t for t in (args.tags or "").split(",") if t])
    gate = suite.gate.model_copy(update={
        k: v for k, v in {"min_pass_rate": args.min_pass_rate, "min_mean_score": args.min_mean_score}.items()
        if v is not None
    })
    cache = None if args.no_cache else ResponseCache(args.cache_dir)
    run = asyncio.run(run_suite(suite, args.target, concurrency=args.concurrency, cache=cache,
                                judge=Judge(), gate=gate))
    if not args.quiet:
        print(render_table(run, show_passed=not args.failures_only))
    if args.json:
        run.save(args.json)
        print(f"wrote {args.json}", file=sys.stderr)
    _write(args.html, render_html(run))
    _write(args.markdown, render_markdown(run))
    return EXIT_OK if run.gate.passed else EXIT_GATE


def cmd_compare(args: argparse.Namespace) -> int:
    base, new = RunResult.load(args.base), RunResult.load(args.new)
    if base.suite != new.suite:
        print(f"warning: comparing different suites ({base.suite} vs {new.suite})", file=sys.stderr)
    policy = GatePolicy(threshold=args.threshold, warn_threshold=args.warn_threshold, max_mean_drop=args.max_mean_drop,
                        max_regressions=args.max_regressions, require_significance=args.require_significance)
    cmp = compare_runs(base, new, policy)
    if not args.quiet:
        print(render_comparison_table(cmp))
    _write(args.json, cmp.model_dump_json(indent=2))
    _write(args.html, render_comparison_html(cmp))
    _write(args.markdown, render_markdown(new, cmp))
    return EXIT_OK if cmp.gate_passed else EXIT_GATE


def cmd_pairwise(args: argparse.Namespace) -> int:
    base, new = RunResult.load(args.base), RunResult.load(args.new)
    rubric = args.rubric or (load_suite(args.suite).judge_rubric if args.suite else None)
    report = pairwise_compare(base, new, Judge(), rubric=rubric)
    if not args.quiet:
        print(render_pairwise_table(report))
    _write(args.json, report.model_dump_json(indent=2))
    _write(args.markdown, render_pairwise_markdown(report))
    if args.min_win_rate is not None and report.new_win_rate < args.min_win_rate:
        print(f"gate: FAILED - new win rate {report.new_win_rate:.3f} < required {args.min_win_rate:.3f}",
              file=sys.stderr)
        return EXIT_GATE
    return EXIT_OK


def cmd_report(args: argparse.Namespace) -> int:
    run = RunResult.load(args.run)
    print(render_table(run))
    _write(args.html, render_html(run))
    _write(args.markdown, render_markdown(run))
    return EXIT_OK


def cmd_targets(_: argparse.Namespace) -> int:
    from .demo import DEMO_TARGETS

    print("built-in demo targets:")
    for name, fn in DEMO_TARGETS.items():
        print(f"  demo:{name:<12} {(fn.__doc__ or '').strip().splitlines()[0]}")
    print("\nalso: 'package.module:function', 'path/to/file.py:function', or an http(s):// URL")
    print("\nassertion types:")
    for name, mdef in sorted(REGISTRY.items()):
        print(f"  {name:<20} {mdef.description}")
    return EXIT_OK


def cmd_validate(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    n_assert = sum(len(suite.assertions_for(c)) + sum(len(t.assertions) for t in c.turns or [])
                   for c in suite.cases)
    n_conv = sum(c.is_conversation for c in suite.cases)
    conv = f" ({n_conv} multi-turn)" if n_conv else ""
    print(f"ok: {suite.name} - {len(suite.cases)} cases{conv}, {n_assert} assertions, "
          f"fingerprint {suite.fingerprint()}")
    return EXIT_OK


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("evalforge.api:app", host=args.host, port=args.port)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evalforge", description="Regression testing for LLM apps.")
    p.add_argument("--version", action="version", version=f"evalforge {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run a suite against a target")
    r.add_argument("suite")
    r.add_argument("-t", "--target", help="override the suite's target spec")
    r.add_argument("-c", "--concurrency", type=int)
    r.add_argument("--tags", help="comma-separated tag filter")
    r.add_argument("--json", help="write run JSON (use as a baseline later)")
    r.add_argument("--html", help="write self-contained HTML report")
    r.add_argument("--markdown", help="write Markdown summary (e.g. $GITHUB_STEP_SUMMARY)")
    r.add_argument("--no-cache", action="store_true")
    r.add_argument("--cache-dir", default=".evalforge_cache")
    r.add_argument("--min-pass-rate", type=float)
    r.add_argument("--min-mean-score", type=float)
    r.add_argument("--failures-only", action="store_true")
    r.add_argument("-q", "--quiet", action="store_true")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="compare a run against a baseline run")
    c.add_argument("base")
    c.add_argument("new")
    c.add_argument("--threshold", type=float, default=0.2, help="per-case score drop counted as a regression")
    c.add_argument("--warn-threshold", type=float, default=0.05, help="smaller drop reported as 'degraded'")
    c.add_argument("--max-mean-drop", type=float, default=0.02)
    c.add_argument("--max-regressions", type=int, default=0)
    c.add_argument("--require-significance", action="store_true",
                   help="mean-drop rule only fires when the paired-bootstrap CI excludes 0")
    c.add_argument("--json")
    c.add_argument("--html")
    c.add_argument("--markdown")
    c.add_argument("-q", "--quiet", action="store_true")
    c.set_defaults(func=cmd_compare)

    pw = sub.add_parser("pairwise", help="A/B-grade two runs case by case (position-swap debiased judge)")
    pw.add_argument("base")
    pw.add_argument("new")
    pw.add_argument("--rubric", help="what 'better' means (default: a generic correctness/helpfulness rubric)")
    pw.add_argument("--suite", help="take the rubric from this suite's judge_rubric")
    pw.add_argument("--min-win-rate", type=float, help="exit 1 when the new run's win rate is below this")
    pw.add_argument("--json")
    pw.add_argument("--markdown")
    pw.add_argument("-q", "--quiet", action="store_true")
    pw.set_defaults(func=cmd_pairwise)

    rep = sub.add_parser("report", help="re-render a saved run")
    rep.add_argument("run")
    rep.add_argument("--html")
    rep.add_argument("--markdown")
    rep.set_defaults(func=cmd_report)

    sub.add_parser("targets", help="list demo targets and assertion types").set_defaults(func=cmd_targets)
    v = sub.add_parser("validate", help="validate a suite file")
    v.add_argument("suite")
    v.set_defaults(func=cmd_validate)
    s = sub.add_parser("serve", help="start the API server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        return args.func(args)
    except (OSError, ValueError, ImportError, AttributeError, yaml.YAMLError) as exc:
        # OSError covers missing files, directories passed as files and permission problems;
        # pydantic's ValidationError (a malformed run JSON) is a ValueError
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
