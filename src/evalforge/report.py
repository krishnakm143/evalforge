"""Renderers: terminal table, Markdown (for GitHub step summaries / PR comments) and self-contained HTML."""
from __future__ import annotations

import html
import json
from typing import Any

from .compare import Comparison
from .pairwise import PairwiseReport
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


def render_pairwise_table(rep: PairwiseReport) -> str:
    rows = [[c.winner.upper(), _trunc(c.case_id, 28), "yes" if c.consistent else "NO", _trunc(c.reasoning, 70)]
            for c in rep.cases]
    head = (f"EvalForge pairwise  suite={rep.suite}  judge={rep.judge_mode}\n"
            f"  base: {rep.base_target} ({rep.base_run_id})\n  new:  {rep.new_target} ({rep.new_run_id})\n")
    foot = (f"\nnew wins {rep.new_wins}  base wins {rep.base_wins}  ties {rep.ties}  (n={rep.n})\n"
            f"new win rate {rep.new_win_rate:.3f} [95% CI {rep.ci_low:.3f}-{rep.ci_high:.3f}]   "
            f"position consistency {rep.position_consistency:.1%} ({rep.inconsistent} pair(s) flipped with order)")
    return f"{head}\n{_table(['winner', 'case', 'consistent', 'why'], rows, 'llll')}\n{foot}"


def render_pairwise_markdown(rep: PairwiseReport) -> str:
    out = [
        f"### Pairwise: `{_md(rep.new_target)}` vs `{_md(rep.base_target)}` on `{_md(rep.suite)}`", "",
        "| new wins | base wins | ties | new win rate (95% CI) | position consistency |", "|---|---|---|---|---|",
        f"| {rep.new_wins} | {rep.base_wins} | {rep.ties} | {rep.new_win_rate:.3f} ({rep.ci_low:.3f}-{rep.ci_high:.3f}) "
        f"| {rep.position_consistency:.1%} |", "",
        "<details><summary>Per case</summary>", "", "| case | winner | consistent | why |", "|---|---|---|---|",
    ]
    out += [f"| `{_md(c.case_id)}` | {c.winner} | {'yes' if c.consistent else 'no'} | {_md(c.reasoning)} |"
            for c in rep.cases]
    return "\n".join([*out, "", "</details>", ""])


# ---------------------------------------------------------------------------- markdown


def _md(text: object, limit: int = 600) -> str:
    """Make arbitrary text safe inside a Markdown table cell (pipes, newlines, backticks, raw HTML tags)."""
    t = " ".join(str(text).split()).replace("|", "/").replace("`", "'").replace("<", "&lt;")
    return t if len(t) <= limit else t[: limit - 1] + "~"


def render_markdown(run: RunResult | None = None, cmp: Comparison | None = None) -> str:
    out: list[str] = []
    if run is not None:
        s = run.summary
        icon = "PASSED" if run.gate.passed else "FAILED"
        out += [
            f"### EvalForge: `{_md(run.suite)}` on `{_md(run.target)}` - gate **{icon}**", "",
            "| pass rate | mean score (95% CI) | p95 latency | cost |", "|---|---|---|---|",
            f"| {s.pass_rate:.1%} ({s.n_passed}/{s.n_cases}) | {s.mean_score:.3f} ({s.ci_low:.3f}-{s.ci_high:.3f}) "
            f"| {s.p95_latency_ms:.0f} ms | ${s.total_cost_usd:.4f} |", "",
        ]
        failed = [c for c in run.cases if not c.passed]
        if failed:
            out += ["<details><summary>Failed cases</summary>", "", "| case | score | failing |", "|---|---|---|"]
            out += [f"| `{_md(c.case_id)}` | {c.score:.3f} | "
                    f"{_md(c.error or ', '.join(a.name for a in c.assertions if not a.passed))} |" for c in failed]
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
            out += [f"- {_md(r)}" for r in cmp.gate_reasons] + [""]
        if cmp.regressions:
            out += ["| case | base | new | why |", "|---|---|---|---|"]
            out += [f"| `{_md(d.case_id)}` | {d.base_score:.3f} | {d.new_score:.3f} | {_md('; '.join(d.reasons))} |"
                    for d in cmp.regressions]
            out.append("")
    return "\n".join(out)

# ---------------------------------------------------------------------------- html

MAX_HTML_FIELD_CHARS = 20_000  # per input/expected/output block: keeps reports of huge outputs openable

_CSS = """
:root{--bg:#f6f7f9;--card:#fff;--fg:#1b1d21;--muted:#5f6570;--line:#e2e5ea;--soft:#f0f2f5;
--pass:#166c43;--pass-bg:#e2f4ea;--fail:#b42318;--fail-bg:#fdecea;--warn:#8a4b00;--warn-bg:#fdf1dc;
--accent:#2f54d4;--accent-bg:#e8edfc;--bar:#dfe4f3;--shadow:0 1px 2px rgba(16,24,40,.05)}
@media (prefers-color-scheme:dark){:root{--bg:#121316;--card:#1b1d21;--fg:#eceef1;--muted:#a3a9b3;--line:#2e3138;
--soft:#23262c;--pass:#6fd19c;--pass-bg:#173225;--fail:#ff9b8f;--fail-bg:#3d1b18;--warn:#f3b45a;--warn-bg:#3a2a12;
--accent:#9db1ff;--accent-bg:#232c4d;--bar:#2b3352;--shadow:none}}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 ui-sans-serif,system-ui,-apple-system,"Segoe UI",
Roboto,sans-serif}main{max-width:1200px;margin:0 auto;padding:28px 18px 64px}
a{color:var(--accent)}h1{font-size:22px;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:13px;margin:30px 0 10px;text-transform:uppercase;letter-spacing:.07em;color:var(--muted)}
.meta{color:var(--muted);font-size:13px;display:flex;flex-wrap:wrap;gap:4px 14px}
code,pre,.mono{font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.banner{margin-top:18px;padding:12px 16px;border-radius:10px;font-weight:600;display:flex;gap:10px;align-items:baseline;
border:1px solid transparent}.banner.ok{background:var(--pass-bg);color:var(--pass);border-color:color-mix(in srgb,var(--pass) 25%,transparent)}
.banner.bad{background:var(--fail-bg);color:var(--fail);border-color:color-mix(in srgb,var(--fail) 25%,transparent)}
.banner .why{font-weight:400}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-top:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;box-shadow:var(--shadow)}
.card .k{color:var(--muted);font-size:12px;font-weight:600}.card .v{font-size:24px;font-weight:650;
font-variant-numeric:tabular-nums;margin:2px 0}.card .s{color:var(--muted);font-size:12px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
table{width:100%;border-collapse:separate;border-spacing:0;background:var(--card);border:1px solid var(--line);
border-radius:12px;overflow:hidden;box-shadow:var(--shadow)}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted);font-weight:600;background:var(--soft);position:sticky;top:0;z-index:1}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}tr:last-child>td{border-bottom:0}
tbody tr.case:hover>td{background:color-mix(in srgb,var(--accent-bg) 45%,transparent)}
.pill{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;font-weight:600;white-space:nowrap}
.pill.pass{background:var(--pass-bg);color:var(--pass)}.pill.fail{background:var(--fail-bg);color:var(--fail)}
.pill.warn{background:var(--warn-bg);color:var(--warn)}.pill.neutral{background:var(--soft);color:var(--muted)}
.pill.tool{background:var(--accent-bg);color:var(--accent);font-weight:500}
.tags{margin-top:3px;display:flex;flex-wrap:wrap;gap:4px}
.bar{height:8px;background:var(--bar);border-radius:4px;position:relative;min-width:70px}
.bar>span{position:absolute;inset:0 auto 0 0;background:var(--accent);border-radius:4px}
.score{display:flex;align-items:center;gap:8px;justify-content:flex-end}.score .bar{width:56px;min-width:56px}
.why{color:var(--muted);font-size:13px;max-width:440px}.err{color:var(--fail)}
details{margin-top:6px}details>summary{cursor:pointer;color:var(--accent);font-size:13px;width:max-content}
details[open]>summary{margin-bottom:6px}
pre{white-space:pre-wrap;word-break:break-word;background:var(--soft);border:1px solid var(--line);border-radius:8px;
padding:9px 10px;margin:4px 0;max-height:300px;overflow:auto}.lbl{font-size:12px;color:var(--muted);font-weight:600}
.note{font-size:12px;color:var(--warn)}
.turns{display:flex;flex-direction:column;gap:8px;margin:6px 0 10px}
.turn{border:1px solid var(--line);border-radius:10px;padding:8px 10px;background:var(--card)}
.turn .hd{display:flex;gap:8px;align-items:center;font-size:12px;color:var(--muted);margin-bottom:4px}
.msg{border-radius:8px;padding:6px 10px;margin:4px 0;white-space:pre-wrap;word-break:break-word}
.msg.user{background:var(--accent-bg)}.msg.bot{background:var(--soft)}
.calls{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0 10px;align-items:center}
.toolbar button{background:var(--card);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:5px 11px;
cursor:pointer;font:inherit;font-size:13px}.toolbar button[aria-pressed=true]{border-color:var(--accent);color:var(--accent);
background:var(--accent-bg)}.toolbar input{flex:1;min-width:180px;max-width:320px;padding:6px 10px;border:1px solid var(--line);
border-radius:8px;background:var(--card);color:var(--fg);font:inherit;font-size:13px}
.count{font-size:12px;color:var(--muted);margin-left:auto}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.wrap{overflow-x:auto;border-radius:12px}.neg{color:var(--fail)}.pos{color:var(--pass)}
.empty{padding:24px;text-align:center;color:var(--muted)}
footer{margin-top:40px;color:var(--muted);font-size:12px}
@media (max-width:640px){main{padding:18px 10px 48px}.card .v{font-size:20px}th,td{padding:8px}.why{max-width:none}}
@media print{.toolbar{display:none}details>*{display:block}tr.case{break-inside:avoid}}
"""

_JS = """
(function(){
const rows=[...document.querySelectorAll('tr.case')];const btns=[...document.querySelectorAll('[data-filter]')];
const q=document.getElementById('q');const cnt=document.getElementById('count');const empty=document.getElementById('empty');
let f='all';
function apply(){const t=(q&&q.value||'').trim().toLowerCase();let n=0;
rows.forEach(r=>{const ok=(f==='all'||r.dataset.status===f)&&(!t||r.dataset.search.includes(t));
r.hidden=!ok;if(ok)n++});
if(cnt)cnt.textContent=n+' of '+rows.length+' shown';if(empty)empty.hidden=n>0}
btns.forEach(b=>b.addEventListener('click',()=>{f=b.dataset.filter;
btns.forEach(x=>x.setAttribute('aria-pressed',String(x===b)));apply()}));
if(q)q.addEventListener('input',apply);apply()})();
"""


def _e(v: Any) -> str:
    return html.escape(str(v), quote=True)


def _clip(text: str, limit: int = MAX_HTML_FIELD_CHARS) -> tuple[str, str]:
    if len(text) <= limit:
        return text, ""
    return text[:limit], f"<div class='note'>showing the first {limit:,} of {len(text):,} characters</div>"


def _pretty(v: Any) -> str:
    """Pretty-print JSON (or JSON-looking strings) for a <pre>, escaped and clipped."""
    if isinstance(v, str):
        try:
            v = json.loads(v) if v.lstrip()[:1] in "{[" else v
        except ValueError:
            pass
    text = v if isinstance(v, str) else json.dumps(v, indent=2, ensure_ascii=False, default=str)
    body, note = _clip(text)
    return f"<pre>{_e(body)}</pre>{note}"


def _bar(x: float) -> str:
    return f'<div class="bar" aria-hidden="true"><span style="width:{max(0.0, min(1.0, x)) * 100:.1f}%"></span></div>'


def _page(title: str, body: str) -> str:
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{_e(title)}</title>'
        f"<style>{_CSS}</style></head><body><main>{body}"
        f"<footer>Generated by EvalForge. Self-contained report: no external assets or network requests.</footer>"
        f"</main><script>{_JS}</script></body></html>"
    )


def _card(k: str, v: str, s: str = "") -> str:
    return f'<div class="card"><div class="k">{_e(k)}</div><div class="v">{v}</div><div class="s">{s}</div></div>'


def _toolbar(filters: list[tuple[str, str, int]], placeholder: str) -> str:
    buttons = "".join(
        f"<button type='button' data-filter='{_e(key)}' aria-pressed='{'true' if i == 0 else 'false'}'>"
        f"{_e(label)} <span class='mono'>{n}</span></button>"
        for i, (key, label, n) in enumerate(filters)
    )
    return (f"<div class='toolbar' role='group' aria-label='Filter cases'>{buttons}"
            f"<input id='q' type='search' placeholder='{_e(placeholder)}' aria-label='{_e(placeholder)}'>"
            "<span id='count' class='count' aria-live='polite'></span></div>")


def _tool_pills(calls: list[dict[str, Any]]) -> str:
    if not calls:
        return ""
    pills = "".join(
        f"<span class='pill tool mono' title='{_e(json.dumps(c.get('arguments'), ensure_ascii=False, default=str))}'>"
        f"{_e(c.get('name'))}({_e(_trunc(json.dumps(c.get('arguments'), ensure_ascii=False, default=str), 60))})</span>"
        for c in calls
    )
    return f"<div class='calls'>{pills}</div>"


def _assert_table(assertions: list[Any]) -> str:
    if not assertions:
        return ""
    rows = "".join(
        f"<tr><td><span class='pill {'pass' if a.passed else 'fail'}'>{'pass' if a.passed else 'fail'}</span></td>"
        f"<td><code>{_e(a.name)}</code></td><td class='n'>{a.score:.3f}</td><td class='n'>{a.threshold:.2f}</td>"
        f"<td>{_e(a.detail)}</td></tr>"
        for a in assertions
    )
    return ("<table><thead><tr><th scope='col'>result</th><th scope='col'>assertion</th><th scope='col' class='n'>score"
            "</th><th scope='col' class='n'>threshold</th><th scope='col'>detail</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")


def _transcript(c: Any) -> str:
    parts = []
    for t in c.turns:
        out_text = t.output if isinstance(t.output, str) else json.dumps(t.output, ensure_ascii=False, default=str)
        body, note = _clip(out_text or "")
        failing = [a.name for a in t.assertions if not a.passed]
        status = ("<span class='pill neutral'>no checks</span>" if not t.assertions else
                  f"<span class='pill {'pass' if t.passed else 'fail'}'>{'pass' if t.passed else 'fail'}</span>")
        parts.append(
            f"<div class='turn'><div class='hd'><strong>Turn {t.index}</strong>{status}"
            f"<span class='mono'>{t.latency_ms:.0f} ms</span>"
            f"{'<span>cached</span>' if t.cached else ''}"
            f"{'<span class=err>' + _e(', '.join(failing)) + '</span>' if failing else ''}</div>"
            f"<div class='msg user'><span class='lbl'>user</span><br>{_e(t.user)}</div>"
            f"<div class='msg bot'><span class='lbl'>assistant</span><br>{_e(body)}</div>{note}"
            f"{_tool_pills(t.tool_calls)}{_assert_table(t.assertions) if t.assertions else ''}</div>"
        )
    return f"<div class='turns'>{''.join(parts)}</div>"


def render_html(run: RunResult) -> str:
    s = run.summary
    gate = ('<div class="banner ok" role="status">Gate passed <span class="why">every gate rule met</span></div>'
            if run.gate.passed else
            f'<div class="banner bad" role="alert">Gate failed <span class="why">{_e("; ".join(run.gate.reasons))}</span></div>')
    cards = "".join([
        _card("Pass rate", f"{s.pass_rate:.1%}", f"{s.n_passed} of {s.n_cases} cases"),
        _card("Mean score", f"{s.mean_score:.3f}", f"95% CI {s.ci_low:.3f} - {s.ci_high:.3f}"),
        _card("p95 latency", f"{s.p95_latency_ms:.0f} ms", f"mean {s.mean_latency_ms:.0f} ms"),
        _card("Total cost", f"${s.total_cost_usd:.4f}", f"{s.cache_hits} cache hits"),
        _card("Errors", str(s.n_errors), f"{run.duration_s:.2f}s at concurrency {run.concurrency}"),
    ])

    def slice_table(title: str, col: str, data: dict) -> str:
        if not data:
            return f"<div><h2>{_e(title)}</h2><div class='card empty'>No data.</div></div>"
        rows = "".join(
            f"<tr><td><code>{_e(k)}</code></td><td class='n'>{v.n}</td><td class='n'>{v.pass_rate:.0%}</td>"
            f"<td class='n'>{v.mean_score:.3f}</td><td style='width:38%'>{_bar(v.mean_score)}</td></tr>"
            for k, v in data.items()
        )
        return (f"<div><h2>{_e(title)}</h2><div class='wrap'><table><thead><tr><th scope='col'>{_e(col)}</th>"
                "<th scope='col' class='n'>n</th><th scope='col' class='n'>pass</th><th scope='col' class='n'>mean</th>"
                f"<th scope='col'><span class='lbl'>mean score</span></th></tr></thead><tbody>{rows}</tbody></table>"
                "</div></div>")

    case_rows = []
    # failures first, worst first: the report is opened to find out what broke
    for c in sorted(run.cases, key=lambda c: (c.passed, c.score)):
        status = "pass" if c.passed else "fail"
        failing = [a.name for a in c.assertions if not a.passed]
        why = (f"<span class='err'>{_e(_trunc(c.error, 140))}</span>" if c.error
               else _e(_trunc(", ".join(failing), 140)))
        tags = "".join(f"<span class='pill neutral'>{_e(t)}</span>" for t in c.tags)
        kind = f"<span class='pill neutral'>{len(c.turns)} turns</span>" if c.turns else ""
        search = " ".join([c.case_id, *c.tags, *failing, c.error or ""]).lower()
        if c.turns:
            io = _transcript(c)
        else:
            io = ("<div class='grid2'>"
                  f"<div><div class='lbl'>input</div>{_pretty(c.input)}</div>"
                  f"<div><div class='lbl'>expected</div>{_pretty(c.expected)}</div></div>"
                  f"<div><div class='lbl'>output</div>{_pretty(c.output)}</div>{_tool_pills(c.tool_calls)}")
        err = f"<div class='lbl'>error</div><pre class='err'>{_e(c.error)}</pre>" if c.error else ""
        conv_label = "<div class='lbl'>conversation-level assertions</div>" if c.turns else ""
        case_level = [a for a in c.assertions if not (c.turns and a.name.startswith("turn"))]
        detail = f"<details><summary>Show details</summary>{err}{io}{conv_label}{_assert_table(case_level)}</details>"
        case_rows.append(
            f"<tr class='case' data-status='{status}' data-search='{_e(search)}'>"
            f"<td><span class='pill {status}'>{status}</span></td>"
            f"<td><code>{_e(c.case_id)}</code> {kind}<div class='tags'>{tags}</div>{detail}</td>"
            f"<td class='why'>{why}</td>"
            f"<td class='n'><div class='score'>{c.score:.3f}{_bar(c.score)}</div></td>"
            f"<td class='n'>{c.latency_ms:.0f}</td><td class='n'>{c.cost_usd * 1000:.3f}</td></tr>"
        )
    n_fail = sum(not c.passed for c in run.cases)
    body = (
        f"<h1>{_e(run.suite)}</h1><div class='meta'><span>target <code>{_e(run.target)}</code></span>"
        f"<span>judge <code>{_e(run.judge_mode)}</code></span><span>{_e(run.started_at)}</span>"
        f"<span><code>{_e(run.run_id)}</code></span></div>"
        f"{gate}<div class='cards'>{cards}</div>"
        f"<div class='grid2'>{slice_table('Scores by metric', 'metric', s.by_metric)}"
        f"{slice_table('Scores by tag', 'tag', s.by_tag)}</div>"
        "<h2>Cases</h2>"
        + _toolbar([("all", "All", len(run.cases)), ("fail", "Failed", n_fail), ("pass", "Passed", len(run.cases) - n_fail)],
                   "Search case id, tag or assertion")
        + "<div class='wrap'><table><thead><tr><th scope='col'>status</th><th scope='col'>case</th>"
        "<th scope='col'>failing assertions</th><th scope='col' class='n'>score</th>"
        "<th scope='col' class='n'>latency ms</th><th scope='col' class='n'>cost m$</th></tr></thead>"
        f"<tbody>{''.join(case_rows)}</tbody></table></div>"
        "<div id='empty' class='card empty' hidden>No cases match this filter.</div>"
    )
    return _page(f"EvalForge - {run.suite}", body)


_STATUS_PILL = {"regressed": "fail", "degraded": "warn", "improved": "pass"}
_STATUS_ORDER = {"regressed": 0, "degraded": 1, "improved": 2, "added": 3, "removed": 3, "unchanged": 4}


def render_comparison_html(cmp: Comparison) -> str:
    gate = ('<div class="banner ok" role="status">No regressions beyond policy</div>'
            if cmp.gate_passed else
            f'<div class="banner bad" role="alert">Regression gate failed '
            f'<span class="why">{_e("; ".join(cmp.gate_reasons))}</span></div>')

    def sign(x: float) -> str:
        cls = "neg" if x < 0 else ("pos" if x > 0 else "")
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

    def delta_table(col: str, data: dict[str, float]) -> str:
        if not data:
            return "<div class='card empty'>No shared entries.</div>"
        rows = "".join(f"<tr><td><code>{_e(k)}</code></td><td class='n'>{sign(v)}</td></tr>" for k, v in data.items())
        return (f"<table><thead><tr><th scope='col'>{col}</th><th scope='col' class='n'>delta</th></tr></thead>"
                f"<tbody>{rows}</tbody></table>")

    rows = "".join(
        f"<tr class='case' data-status='{d.status}' data-search='{_e((d.case_id + ' ' + ' '.join(d.reasons)).lower())}'>"
        f"<td><span class='pill {_STATUS_PILL.get(d.status, 'neutral')}'>{d.status}</span></td>"
        f"<td><code>{_e(d.case_id)}</code></td>"
        f"<td class='n'>{'' if d.base_score is None else f'{d.base_score:.3f}'}</td>"
        f"<td class='n'>{'' if d.new_score is None else f'{d.new_score:.3f}'}</td>"
        f"<td class='n'>{'' if d.delta is None else sign(d.delta)}</td><td class='why'>{_e('; '.join(d.reasons))}</td></tr>"
        for d in sorted(cmp.cases, key=lambda d: (_STATUS_ORDER.get(d.status, 5), d.delta or 0))
    )
    counts = {k: sum(d.status == k for d in cmp.cases) for k in ("regressed", "degraded", "improved")}
    body = (
        f"<h1>{_e(cmp.suite)}: regression check</h1><div class='meta'><span>base <code>{_e(cmp.base_target)}</code> "
        f"({_e(cmp.base_run_id)})</span><span>&rarr; new <code>{_e(cmp.new_target)}</code> ({_e(cmp.new_run_id)})</span></div>"
        f"{gate}<div class='cards'>{cards}</div><div class='grid2'>"
        f"<div><h2>Metric deltas</h2>{delta_table('metric', cmp.metric_deltas)}</div>"
        f"<div><h2>Tag deltas</h2>{delta_table('tag', cmp.tag_deltas)}</div></div>"
        "<h2>Cases</h2>"
        + _toolbar([("all", "All", len(cmp.cases)), ("regressed", "Regressed", counts["regressed"]),
                    ("degraded", "Degraded", counts["degraded"]), ("improved", "Improved", counts["improved"])],
                   "Search case id or reason")
        + "<div class='wrap'><table><thead><tr><th scope='col'>status</th><th scope='col'>case</th>"
        "<th scope='col' class='n'>base</th><th scope='col' class='n'>new</th><th scope='col' class='n'>delta</th>"
        f"<th scope='col'>why</th></tr></thead><tbody>{rows}</tbody></table></div>"
        "<div id='empty' class='card empty' hidden>No cases match this filter.</div>"
    )
    return _page(f"EvalForge compare - {cmp.suite}", body)
