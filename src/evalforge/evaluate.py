"""Measure EvalForge itself on the bundled data.

    python -m evalforge.evaluate [--data data] [--json metrics.json]

1. Suite runs: v1 vs v2 demo targets for both suites (pass rate, mean score with bootstrap CI).
2. Regression detector: precision / recall of flagged cases against injected-fault ground truth.
3. Judge calibration: agreement of the judge (Claude, or the offline heuristic) with human labels.
4. Runner throughput: wall-clock speed-up of concurrency=8 over sequential execution, and cache hits.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from pathlib import Path

import yaml
from sklearn.metrics import cohen_kappa_score

from .compare import compare_runs
from .judge import Judge
from .runner import ResponseCache, run_suite
from .suite import load_suite

SUITES = {"support-bot-qa": "support_bot.yaml", "invoice-json-extraction": "json_extraction.yaml"}


def _prf(flagged: set[str], truth: set[str]) -> dict[str, float]:
    tp = len(flagged & truth)
    p = tp / len(flagged) if flagged else 1.0
    r = tp / len(truth) if truth else 1.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
            "flagged": len(flagged), "faulty": len(truth)}


async def evaluate(data_dir: Path) -> dict:
    judge = Judge()
    faults = yaml.safe_load((data_dir / "injected_faults.yaml").read_text())
    out: dict = {"judge_mode": judge.mode, "suites": {}, "detector": {}}
    all_flagged: set[str] = set()
    all_truth: set[str] = set()
    for name, fname in SUITES.items():
        suite = load_suite(data_dir / "suites" / fname)
        v1, v2 = faults[name]["target_pair"]
        base = await run_suite(suite, v1, judge=judge)
        new = await run_suite(suite, v2, judge=judge)
        cmp = compare_runs(base, new)
        flagged = {d.case_id for d in cmp.regressions}
        truth = set(faults[name]["faulty_cases"])
        all_flagged |= {f"{name}/{c}" for c in flagged}
        all_truth |= {f"{name}/{c}" for c in truth}
        out["suites"][name] = {
            "cases": len(suite.cases),
            v1: {"pass_rate": base.summary.pass_rate, "mean": base.summary.mean_score,
                 "ci": [base.summary.ci_low, base.summary.ci_high], "p95_ms": base.summary.p95_latency_ms,
                 "cost_usd": base.summary.total_cost_usd},
            v2: {"pass_rate": new.summary.pass_rate, "mean": new.summary.mean_score,
                 "ci": [new.summary.ci_low, new.summary.ci_high], "p95_ms": new.summary.p95_latency_ms,
                 "cost_usd": new.summary.total_cost_usd},
            "mean_delta": cmp.mean_delta, "delta_ci": [cmp.delta_ci_low, cmp.delta_ci_high],
            "regressed": cmp.n_regressed, "degraded": cmp.n_degraded, "gate_passed": cmp.gate_passed,
        }
        out["detector"][name] = _prf(flagged, truth)
    out["detector"]["overall"] = _prf(all_flagged, all_truth)

    # judge calibration
    cal = yaml.safe_load((data_dir / "judge_calibration.yaml").read_text())
    human, pred = [], []
    for item in cal["items"]:
        v = judge.grade(input=item["input"], output=item["output"], rubric=cal["rubric"], expected=item["expected"])
        human.append(bool(item["human_pass"]))
        pred.append(v.passed)
    acc = sum(h == p for h, p in zip(human, pred, strict=True)) / len(human)
    out["judge_calibration"] = {"n": len(human), "accuracy": round(acc, 3),
                                "cohen_kappa": round(float(cohen_kappa_score(human, pred)), 3),
                                "false_pass": sum(p and not h for h, p in zip(human, pred, strict=True)),
                                "false_fail": sum(h and not p for h, p in zip(human, pred, strict=True))}

    # throughput + cache
    suite = load_suite(data_dir / "suites" / "support_bot.yaml")
    timings = {}
    for conc in (1, 8):
        t0 = time.perf_counter()
        await run_suite(suite, "demo:support-v1", concurrency=conc, judge=judge)
        timings[conc] = time.perf_counter() - t0
    with tempfile.TemporaryDirectory() as tmp:
        cache = ResponseCache(tmp)
        await run_suite(suite, "demo:support-v1", cache=cache, judge=judge)
        t0 = time.perf_counter()
        warm = await run_suite(suite, "demo:support-v1", cache=cache, judge=judge)
        warm_s = time.perf_counter() - t0
    out["runner"] = {"sequential_s": round(timings[1], 3), "concurrent8_s": round(timings[8], 3),
                     "speedup": round(timings[1] / timings[8], 2), "warm_cache_s": round(warm_s, 3),
                     "warm_cache_hits": warm.summary.cache_hits}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    res = asyncio.run(evaluate(Path(args.data)))
    print(f"judge mode: {res['judge_mode']}\n")
    for name, s in res["suites"].items():
        print(f"[{name}] {s['cases']} cases")
        for k, v in s.items():
            if isinstance(v, dict):
                print(f"  {k:<18} pass {v['pass_rate']:.1%}  mean {v['mean']:.3f} "
                      f"[{v['ci'][0]:.3f}-{v['ci'][1]:.3f}]  p95 {v['p95_ms']:.0f} ms  ${v['cost_usd']:.4f}")
        print(f"  delta {s['mean_delta']:+.3f} [{s['delta_ci'][0]:+.3f}..{s['delta_ci'][1]:+.3f}]  "
              f"regressed {s['regressed']}  degraded {s['degraded']}  gate {'PASS' if s['gate_passed'] else 'FAIL'}")
    print("\nregression detector vs injected faults:")
    for k, d in res["detector"].items():
        print(f"  {k:<24} precision {d['precision']:.3f}  recall {d['recall']:.3f}  f1 {d['f1']:.3f}  "
              f"({d['flagged']} flagged / {d['faulty']} faulty)")
    j = res["judge_calibration"]
    print(f"\njudge vs human labels (n={j['n']}): accuracy {j['accuracy']:.3f}  kappa {j['cohen_kappa']:.3f}  "
          f"false-pass {j['false_pass']}  false-fail {j['false_fail']}")
    r = res["runner"]
    print(f"\nrunner: sequential {r['sequential_s']:.2f}s  concurrency=8 {r['concurrent8_s']:.2f}s  "
          f"speed-up {r['speedup']:.1f}x  warm cache {r['warm_cache_s']:.2f}s ({r['warm_cache_hits']} hits)")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
