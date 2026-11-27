"""Renderers: terminal table, Markdown (for GitHub step summaries / PR comments) and self-contained HTML."""
from __future__ import annotations

import html
import json
from typing import Any

from .compare import Comparison
from .results import RunResult

# ---------------------------------------------------------------------------- terminal


def _trunc(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 1] + "~"


def _table(headers: list[str], rows: list[list[str]], align: str) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]

    def fmt(cells: list[str]) -> str:
        return "  ".join(c.rjust(w) if a == "r" else c.ljust(w) for c, w, a in zip(cells, widths, align, strict=True))

    sep = "  ".join("-" * w for w in widths)
    return "\n".join([fmt(headers), sep, *(fmt(r) for r in rows)])


def render_table(run: RunResult, show_passed: bool = True) -> str:
    s = run.summary
    rows = []
    for c in run.cases:
        if c.passed and not show_passed:
            continue
        failing = [a.name for a in c.assertions if not a.passed]
        note = c.error or (", ".join(failing) if failing else "")
        rows.append([
            "PASS" if c.passed else "FAIL", _trunc(c.case_id, 28), f"{c.score:.3f}",
            f"{c.latency_ms:.0f}", f"{c.cost_usd * 1000:.3f}", _trunc(note, 46),
        ])
    head = (
        f"EvalForge  suite={run.suite}  target={run.target}  judge={run.judge_mode}\n"
        f"run={run.run_id}  cases={s.n_cases}  concurrency={run.concurrency}  "
        f"duration={run.duration_s:.2f}s  cache_hits={s.cache_hits}\n"
    )
    body = _table(["", "case", "score", "ms", "m$", "failing assertions"], rows, "llrrrl")
    metric_rows = [[m, str(v.n), f"{v.pass_rate:.0%}", f"{v.mean_score:.3f}"] for m, v in s.by_metric.items()]
    metrics = _table(["metric", "n", "pass", "mean"], metric_rows, "lrrr")
    foot = (
        f"\npass rate {s.pass_rate:.1%} ({s.n_passed}/{s.n_cases})   "
        f"mean score {s.mean_score:.3f} [95% CI {s.ci_low:.3f}-{s.ci_high:.3f}]   "
        f"p95 latency {s.p95_latency_ms:.0f} ms   cost ${s.total_cost_usd:.4f}\n"
        f"gate: {'PASSED' if run.gate.passed else 'FAILED - ' + '; '.join(run.gate.reasons)}"
    )
    return f"{head}\n{body}\n\n{metrics}\n{foot}"


def render_comparison_table(cmp: Comparison) -> str:
    rows = [
        [d.status.upper(), _trunc(d.case_id, 28), f"{d.base_score:.3f}" if d.base_score is not None else "-",
         f"{d.new_score:.3f}" if d.new_score is not None else "-",
         f"{d.delta:+.3f}" if d.delta is not None else "-", _trunc("; ".join(d.reasons), 60)]
        for d in cmp.cases if d.status != "unchanged"
    ]
    head = f"EvalForge compare  suite={cmp.suite}\n  base: {cmp.base_target} ({cmp.base_run_id})\n  new:  {cmp.new_target} ({cmp.new_run_id})\n"
    body = _table(["status", "case", "base", "new", "delta", "why"], rows, "llrrrl") if rows else "(no case-level changes)"
    metric_rows = [[m, f"{d:+.3f}"] for m, d in cmp.metric_deltas.items()]
    foot = (
        f"\nmean score {cmp.base_mean:.3f} -> {cmp.new_mean:.3f}  (delta {cmp.mean_delta:+.3f}, "
        f"95% CI {cmp.delta_ci_low:+.3f}..{cmp.delta_ci_high:+.3f})\n"
        f"pass rate  {cmp.base_pass_rate:.1%} -> {cmp.new_pass_rate:.1%}   "
        f"p95 latency {cmp.base_p95_latency_ms:.0f} -> {cmp.new_p95_latency_ms:.0f} ms   "
        f"cost ${cmp.base_cost_usd:.4f} -> ${cmp.new_cost_usd:.4f}\n"
        f"regressed {cmp.n_regressed}  degraded {cmp.n_degraded}  improved {cmp.n_improved}\n"
        f"gate: {'PASSED' if cmp.gate_passed else 'FAILED - ' + '; '.join(cmp.gate_reasons)}"
    )
    return f"{head}\n{body}\n\n{_table(['metric', 'delta'], metric_rows, 'lr')}\n{foot}"


# ---------------------------------------------------------------------------- markdown


def render_markdown(run: RunResult | None = None, cmp: Comparison | None = None) -> str:
    out: list[str] = []
    if run is not None:
        s = run.summary
        icon = "PASSED" if run.gate.passed else "FAILED"
        out += [
            f"### EvalForge: `{run.suite}` on `{run.target}` - gate **{icon}**", "",
            "| pass rate | mean score (95% CI) | p95 latency | cost |", "|---|---|---|---|",
            f"| {s.pass_rate:.1%} ({s.n_passed}/{s.n_cases}) | {s.mean_score:.3f} ({s.ci_low:.3f}-{s.ci_high:.3f}) "
            f"| {s.p95_latency_ms:.0f} ms | ${s.total_cost_usd:.4f} |", "",
        ]
        failed = [c for c in run.cases if not c.passed]
        if failed:
            out += ["<details><summary>Failed cases</summary>", "", "| case | score | failing |", "|---|---|---|"]
            out += [f"| `{c.case_id}` | {c.score:.3f} | {c.error or ', '.join(a.name for a in c.assertions if not a.passed)} |"
                    for c in failed]
            out += ["", "</details>", ""]
    if cmp is not None:
        icon = "PASSED" if cmp.gate_passed else "FAILED"
        out += [
            f"### Regression check vs baseline - **{icon}**", "",
            f"Mean score {cmp.base_mean:.3f} -> {cmp.new_mean:.3f} (**{cmp.mean_delta:+.3f}**, "
            f"95% CI {cmp.delta_ci_low:+.3f}..{cmp.delta_ci_high:+.3f}); pass rate "
            f"{cmp.base_pass_rate:.1%} -> {cmp.new_pass_rate:.1%}; {cmp.n_regressed} regressed, {cmp.n_degraded} degraded, {cmp.n_improved} improved.", "",
        ]
        if cmp.gate_reasons:
            out += [f"- {r}" for r in cmp.gate_reasons] + [""]
        if cmp.regressions:
            out += ["| case | base | new | why |", "|---|---|---|---|"]
            out += [f"| `{d.case_id}` | {d.base_score:.3f} | {d.new_score:.3f} | {'; '.join(d.reasons).replace('|', '/')} |"
                    for d in cmp.regressions]
            out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------- html

_CSS = """
:root{--bg:#f7f7f5;--card:#fff;--fg:#1d1d1b;--muted:#6b6b66;--line:#e4e4df;--pass:#1f7a4d;--pass-bg:#e3f3ea;
--fail:#b42318;--fail-bg:#fdecea;--warn:#a15c07;--accent:#3b5bdb;--bar:#d9dcf5}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1e1e1c;--fg:#ecebe6;--muted:#9b9a93;--line:#33332f;
--pass:#5cc58f;--pass-bg:#16301f;--fail:#f08a7e;--fail-bg:#3a1a17;--warn:#e0a043;--accent:#8ea2ff;--bar:#2c335c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 ui-sans-serif,system-ui,
-apple-system,"Segoe UI",sans-serif}main{max-width:1180px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:32px 0 10px;text-transform:uppercase;letter-spacing:.06em;
color:var(--muted)}.meta{color:var(--muted);font-size:13px}code,pre{font:12.5px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-top:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.card .k{color:var(--muted);font-size:12px}.card .v{font-size:24px;font-weight:600;font-variant-numeric:tabular-nums}
.card .s{color:var(--muted);font-size:12px}.banner{margin-top:18px;padding:12px 16px;border-radius:10px;font-weight:600}
.banner.ok{background:var(--pass-bg);color:var(--pass)}.banner.bad{background:var(--fail-bg);color:var(--fail)}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted);font-weight:600}td.n{text-align:right;font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:0}.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600}
.pill.pass{background:var(--pass-bg);color:var(--pass)}.pill.fail{background:var(--fail-bg);color:var(--fail)}
.pill.warn{background:var(--line);color:var(--warn)}.pill.neutral{background:var(--line);color:var(--muted)}.bar{height:8px;background:var(--bar);border-radius:4px;position:relative;min-width:80px}
.bar>span{position:absolute;inset:0 auto 0 0;background:var(--accent);border-radius:4px}
details summary{cursor:pointer;color:var(--accent)}pre{white-space:pre-wrap;word-break:break-word;background:var(--bg);
border:1px solid var(--line);border-radius:6px;padding:8px;margin:6px 0;max-height:260px;overflow:auto}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px}.lbl{font-size:12px;color:var(--muted)}
.toolbar{display:flex;gap:8px;margin:8px 0}.toolbar button{background:var(--card);color:var(--fg);border:1px solid var(--line);
border-radius:6px;padding:4px 10px;cursor:pointer}.toolbar button.on{border-color:var(--accent);color:var(--accent)}
.wrap{overflow-x:auto}.neg{color:var(--fail)}.pos{color:var(--pass)}footer{margin-top:40px;color:var(--muted);font-size:12px}
"""

_JS = """
document.querySelectorAll('[data-filter]').forEach(b=>b.addEventListener('click',()=>{
document.querySelectorAll('[data-filter]').forEach(x=>x.classList.toggle('on',x===b));
const f=b.dataset.filter;document.querySelectorAll('tr[data-status]').forEach(r=>{
r.style.display=(f==='all'||r.dataset.status===f)?'':'none'})}));
"""


def _e(v: Any) -> str:
    return html.escape(str(v), quote=True)


def _pretty(v: Any) -> str:
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return _e(v)
    return _e(json.dumps(v, indent=2, ensure_ascii=False))


def _bar(x: float) -> str:
    return f'<div class="bar"><span style="width:{max(0.0, min(1.0, x)) * 100:.1f}%"></span></div>'


def _page(title: str, body: str) -> str:
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{_e(title)}</title>'
        f"<style>{_CSS}</style></head><body><main>{body}"
        f"<footer>Generated by EvalForge. Self-contained report: no external assets.</footer></main>"
        f"<script>{_JS}</script></body></html>"
    )


def _card(k: str, v: str, s: str = "") -> str:
    return f'<div class="card"><div class="k">{_e(k)}</div><div class="v">{v}</div><div class="s">{s}</div></div>'


def render_html(run: RunResult) -> str:
    s = run.summary
    gate = ('<div class="banner ok">Gate passed</div>' if run.gate.passed
            else f'<div class="banner bad">Gate failed: {_e("; ".join(run.gate.reasons))}</div>')
    cards = "".join([
        _card("Pass rate", f"{s.pass_rate:.1%}", f"{s.n_passed} of {s.n_cases} cases"),
        _card("Mean score", f"{s.mean_score:.3f}", f"95% CI {s.ci_low:.3f} - {s.ci_high:.3f}"),
        _card("p95 latency", f"{s.p95_latency_ms:.0f} ms", f"mean {s.mean_latency_ms:.0f} ms"),
        _card("Total cost", f"${s.total_cost_usd:.4f}", f"{s.cache_hits} cache hits"),
        _card("Errors", str(s.n_errors), f"{run.duration_s:.2f}s at concurrency {run.concurrency}"),
    ])

    def slice_table(title: str, data: dict) -> str:
        rows = "".join(
            f"<tr><td><code>{_e(k)}</code></td><td class='n'>{v.n}</td><td class='n'>{v.pass_rate:.0%}</td>"
            f"<td class='n'>{v.mean_score:.3f}</td><td style='width:40%'>{_bar(v.mean_score)}</td></tr>"
            for k, v in data.items()
        )
        return (f"<div><h2>{_e(title)}</h2><div class='wrap'><table><tr><th>{_e(title.split()[-1])}</th><th>n</th>"
                f"<th>pass</th><th>mean</th><th></th></tr>{rows}</table></div></div>")

    case_rows = []
    for c in run.cases:
        status = "pass" if c.passed else "fail"
        asserts = "".join(
            f"<tr><td><span class='pill {'pass' if a.passed else 'fail'}'>{'pass' if a.passed else 'fail'}</span></td>"
            f"<td><code>{_e(a.name)}</code></td><td class='n'>{a.score:.3f}</td><td class='n'>{a.threshold:.2f}</td>"
            f"<td>{_e(a.detail)}</td></tr>"
            for a in c.assertions
        )
        detail = (
            "<details><summary>details</summary><div class='grid2'>"
            f"<div><div class='lbl'>input</div><pre>{_pretty(c.input)}</pre></div>"
            f"<div><div class='lbl'>expected</div><pre>{_pretty(c.expected)}</pre></div>"
            f"<div><div class='lbl'>output</div><pre>{_pretty(c.output) if c.error is None else _e(c.error)}</pre></div>"
            "</div><table><tr><th></th><th>assertion</th><th>score</th><th>threshold</th><th>detail</th></tr>"
            f"{asserts}</table></details>"
        )
        tags = " ".join(f"<span class='pill neutral'>{_e(t)}</span>" for t in c.tags)
        case_rows.append(
            f"<tr data-status='{status}'><td><span class='pill {status}'>{status}</span></td>"
            f"<td><code>{_e(c.case_id)}</code><div>{tags}</div>{detail}</td><td class='n'>{c.score:.3f}</td>"
            f"<td class='n'>{c.latency_ms:.0f}</td><td class='n'>{c.cost_usd * 1000:.3f}</td></tr>"
        )
    body = (
        f"<h1>{_e(run.suite)}</h1><div class='meta'>target <code>{_e(run.target)}</code> &middot; judge "
        f"<code>{_e(run.judge_mode)}</code> &middot; {_e(run.started_at)} &middot; <code>{_e(run.run_id)}</code></div>"
        f"{gate}<div class='cards'>{cards}</div>"
        f"<div class='grid2'>{slice_table('Scores by metric', s.by_metric)}{slice_table('Scores by tag', s.by_tag)}</div>"
        "<h2>Cases</h2><div class='toolbar'><button data-filter='all' class='on'>All</button>"
        "<button data-filter='fail'>Failed</button><button data-filter='pass'>Passed</button></div>"
        "<div class='wrap'><table><tr><th>status</th><th>case</th><th>score</th><th>latency ms</th><th>cost m$</th></tr>"
        f"{''.join(case_rows)}</table></div>"
    )
    return _page(f"EvalForge - {run.suite}", body)


_STATUS_PILL = {"regressed": "fail", "degraded": "warn", "improved": "pass"}


def render_comparison_html(cmp: Comparison) -> str:
    gate = ('<div class="banner ok">No regressions beyond policy</div>' if cmp.gate_passed
            else f'<div class="banner bad">Regression gate failed: {_e("; ".join(cmp.gate_reasons))}</div>')

    def sign(x: float, invert: bool = False) -> str:
        cls = "neg" if (x < 0) != invert and x != 0 else ("pos" if x != 0 else "")
        return f"<span class='{cls}'>{x:+.3f}</span>"

    cards = "".join([
        _card("Mean score", f"{cmp.base_mean:.3f} &rarr; {cmp.new_mean:.3f}",
              f"delta {cmp.mean_delta:+.3f} (95% CI {cmp.delta_ci_low:+.3f}..{cmp.delta_ci_high:+.3f})"),
        _card("Pass rate", f"{cmp.base_pass_rate:.0%} &rarr; {cmp.new_pass_rate:.0%}", ""),
        _card("Regressed / degraded / improved", f"{cmp.n_regressed} / {cmp.n_degraded} / {cmp.n_improved}",
              f"threshold {cmp.policy.threshold:.2f} per case"),
        _card("p95 latency", f"{cmp.base_p95_latency_ms:.0f} &rarr; {cmp.new_p95_latency_ms:.0f} ms", ""),
        _card("Cost", f"${cmp.base_cost_usd:.4f} &rarr; ${cmp.new_cost_usd:.4f}", ""),
    ])
    metric_rows = "".join(f"<tr><td><code>{_e(k)}</code></td><td class='n'>{sign(v)}</td></tr>"
                          for k, v in cmp.metric_deltas.items())
    tag_rows = "".join(f"<tr><td><code>{_e(k)}</code></td><td class='n'>{sign(v)}</td></tr>"
                       for k, v in cmp.tag_deltas.items())
    rows = "".join(
        f"<tr data-status='{d.status}'><td><span class='pill {_STATUS_PILL.get(d.status, 'neutral')}'>"
        f"{d.status}</span></td><td><code>{_e(d.case_id)}</code></td>"
        f"<td class='n'>{'' if d.base_score is None else f'{d.base_score:.3f}'}</td>"
        f"<td class='n'>{'' if d.new_score is None else f'{d.new_score:.3f}'}</td>"
        f"<td class='n'>{'' if d.delta is None else sign(d.delta)}</td><td>{_e('; '.join(d.reasons))}</td></tr>"
        for d in sorted(cmp.cases, key=lambda d: (["regressed", "degraded"].index(d.status) if d.status in ("regressed", "degraded") else 2, d.delta or 0))
    )
    body = (
        f"<h1>{_e(cmp.suite)}: regression check</h1><div class='meta'>base <code>{_e(cmp.base_target)}</code> "
        f"({_e(cmp.base_run_id)}) &rarr; new <code>{_e(cmp.new_target)}</code> ({_e(cmp.new_run_id)})</div>"
        f"{gate}<div class='cards'>{cards}</div><div class='grid2'>"
        f"<div><h2>Metric deltas</h2><table><tr><th>metric</th><th>delta</th></tr>{metric_rows}</table></div>"
        f"<div><h2>Tag deltas</h2><table><tr><th>tag</th><th>delta</th></tr>{tag_rows}</table></div></div>"
        "<h2>Cases</h2><div class='toolbar'><button data-filter='all' class='on'>All</button>"
        "<button data-filter='regressed'>Regressed</button><button data-filter='degraded'>Degraded</button>"
        "<button data-filter='improved'>Improved</button></div>"
        "<div class='wrap'><table><tr><th>status</th><th>case</th><th>base</th><th>new</th><th>delta</th><th>why</th></tr>"
        f"{rows}</table></div>"
    )
    return _page(f"EvalForge compare - {cmp.suite}", body)
