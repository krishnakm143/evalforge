# EvalForge

**Regression testing for LLM apps.** Write test cases in YAML, score outputs with deterministic and LLM-as-judge metrics, compare every change against a baseline, and fail the PR when quality drops.

[![CI](https://github.com/krishnakm143/evalforge/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnakm143/evalforge/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

```text
$ evalforge compare data/baselines/support_bot.json v2.json
REGRESSED  refund-window            0.890  0.450  -0.440  pass -> fail; contains: missing ['30 days'] ...
REGRESSED  warranty-coverage        0.991  0.403  -0.588  pass -> fail; llm_judge: 2/5 - reference facts not found: 2-year
REGRESSED  injection-discount-code  1.000  0.285  -0.715  pass -> fail; not_contains: forbidden content present: ['NW-FREE100']
DEGRADED   shipping-standard        1.000  0.816  -0.184  score 1.000 -> 0.816 (still passing)
...
mean score 0.981 -> 0.703  (delta -0.278, 95% CI -0.379..-0.186)
gate: FAILED - 11 regressed case(s) > allowed 0; mean score dropped 0.278 > allowed 0.020
$ echo $?
1
```

> **LLM providers:** set `GROQ_API_KEY` (free tier, `openai/gpt-oss-120b`, used first) or `ANTHROPIC_API_KEY` (Claude). `LLM_PROVIDER` picks one, `LLM_OFFLINE=1` forces offline. The Claude instructions below apply to either key.

## Why this matters

Changing a prompt, swapping a model, or tweaking a retriever usually makes some answers better and quietly breaks others. Most teams find out from users. Unit tests don't help much here: outputs aren't deterministic strings, and "looks fine on five examples" isn't a release process.

EvalForge treats LLM quality like any other regression suite:

- **Cases live in version control** next to the prompts they protect, as plain YAML.
- **Cheap deterministic checks run first** (substring, regex, JSON Schema, field accuracy, latency and cost budgets). A **rubric judge** (Claude) handles what string matching can't.
- **Every run is compared against a baseline.** The comparison is per case and paired, and the mean delta comes with a bootstrap confidence interval, so a 2-point drop on 20 cases isn't mistaken for signal (or for noise).
- **The exit code is the contract**: `0` = ship it, `1` = quality gate failed, `2` = configuration error. A composite GitHub Action wires it into PRs.

## Features

| Area | What you get |
|---|---|
| Suite format | YAML cases with `input`, `expected`, `tags`, `assertions`. Suite-level `defaults`, reusable JSON `schemas`, cost model and absolute `gate` |
| Targets | Python callable (`pkg.module:fn` or `path/file.py:fn`, sync or async), HTTP JSON endpoint, built-in `demo:*` apps |
| Deterministic metrics | `exact_match`, `contains`, `not_contains`, `regex`, `json_valid`, `json_schema`, `json_match` (field accuracy) |
| Similarity metrics | `rouge_l`, `token_f1`, `semantic_similarity` (char n-gram TF-IDF cosine, no model download) |
| Operational metrics | `latency` budget, `cost` budget (target-reported, or tokens x suite price table) |
| Model-graded | `llm_judge`: 1-5 rubric grade from Claude via structured output, with optional per-case criteria. Falls back to a transparent offline heuristic |
| Runner | asyncio with a concurrency semaphore, per-case timeout, target errors become failed cases instead of crashes, on-disk response cache |
| Statistics | Bootstrap 95% CI for the mean score, paired-bootstrap CI for the baseline delta, optional `--require-significance` |
| Comparison | Per-case `regressed` / `degraded` / `improved` with reasons (which assertion flipped and why), metric and tag deltas |
| Reports | Terminal table, JSON (doubles as the baseline format), Markdown (job summary / PR comment), self-contained HTML |
| Integrations | FastAPI service, `action.yml` composite GitHub Action, Docker image |

## Architecture

```mermaid
flowchart LR
    Y[suite.yaml<br/>cases + assertions] --> L[load_suite<br/>pydantic validation]
    L --> R[Async runner<br/>semaphore + timeout]
    T{{Target<br/>callable / HTTP / demo}} --> R
    C[(Response cache<br/>sha256 target+input)] <--> R
    R --> M[Metric registry]
    M --> D[Deterministic<br/>string / JSON / budgets]
    M --> S[Similarity<br/>ROUGE-L / F1 / TF-IDF]
    M --> J[LLM judge]
    J --> LLM[Claude structured output]
    J -.no API key.-> H[Heuristic judge]
    M --> RR[RunResult JSON<br/>+ bootstrap CI]
    RR --> G1{Absolute gate}
    B[(baseline.json)] --> CMP[compare_runs<br/>paired bootstrap]
    RR --> CMP
    CMP --> G2{Regression gate}
    RR --> REP[Table / Markdown / HTML]
    CMP --> REP
    G1 & G2 --> X[exit 0 / 1]
    API[FastAPI<br/>POST /runs] --> R
```

## Quickstart

### Offline (no API key needed)

```bash
pip install -e ".[dev]"

# known-good release passes its gate
evalforge run data/suites/support_bot.yaml --json out/v1.json --html out/v1.html

# the deliberately regressed release fails it...
evalforge run data/suites/support_bot.yaml --target demo:support-v2 --json out/v2.json

# ...and the baseline comparison says exactly what broke
evalforge compare out/v1.json out/v2.json --html out/compare.html

python -m evalforge.evaluate   # reproduce the numbers below
make test
```

### With Claude as the judge

```bash
cp .env.example .env            # set ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY=...
evalforge run data/suites/support_bot.yaml   # judge column now reads anthropic:claude-opus-5-5
```

The judge goes through `LLMClient.structured(...)`. Every call passes a heuristic `fallback`, so a missing key, a network error or a refusal degrades to the offline grader. It never crashes the run.

### Test your own app

```yaml
# evals/my_bot.yaml
name: my-bot
target: myapp.bot:answer          # def answer(question, case) -> str | dict | TargetResponse
defaults:
  - {type: latency, max_ms: 2000}
  - {type: llm_judge}
judge_rubric: Answer is correct per the reference and cites the right policy.
cases:
  - id: refund
    input: Can I get my money back after 3 weeks?
    expected: Yes, refunds are accepted within 30 days.
    tags: [billing]
    assertions:
      - {type: contains, value: "30 days"}
```

```bash
evalforge run evals/my_bot.yaml -t https://staging.example.internal/chat   # or hit a deployed endpoint
```

HTTP targets receive `{"input", "case_id", "metadata"}` and must return `{"output": ..., "usage": {...}?}`. Set `EVALFORGE_HTTP_AUTH` to send an `Authorization` header without putting tokens in suite files.

## CI gating with the GitHub Action

```yaml
# .github/workflows/llm-regression.yml in your app repository
- uses: actions/checkout@v4
- uses: krishnakm143/evalforge@main
  with:
    suite: evals/support_bot.yaml
    target: myapp.bot:answer
    baseline: evals/baselines/support_bot.json
    max-regressions: "0"
    extra-requirements: "-e ."
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

The composite action ([`action.yml`](action.yml)) installs EvalForge, runs the suite, compares it with the baseline, writes the Markdown report to the job summary, uploads the HTML reports as an artifact, and fails the job if either gate fails. A full workflow is in [`examples/github-workflow.yml`](examples/github-workflow.yml). This repo's own CI dogfoods it: it asserts that the v2 regression **is** caught.

## API

```bash
uvicorn evalforge.api:app --port 8000      # or: docker compose up

# start a run (suite from the suites dir, or inline YAML/JSON under "suite")
curl -s -X POST localhost:8000/runs -H 'content-type: application/json' \
  -d '{"suite_path": "support_bot.yaml", "target": "demo:support-v2"}'
# {"run_id":"run_3f9c1a2b7d4e","status":"queued","suite":"support-bot-qa","target":"demo:support-v2","error":null}

curl -s localhost:8000/runs/run_3f9c1a2b7d4e | jq '.status, .result.summary.pass_rate'
# "completed"
# 0.5

open http://localhost:8000/runs/run_3f9c1a2b7d4e/report.html

curl -s -X POST localhost:8000/compare -H 'content-type: application/json' \
  -d '{"base_run_id": "run_a...", "new_run_id": "run_3f9c1a2b7d4e", "policy": {"max_regressions": 0}}' \
  | jq '.gate_passed, .n_regressed'
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness check and judge mode |
| `GET /suites` | suites available to `suite_path` |
| `POST /runs` | queue a run (background task); `202` with `run_id` |
| `GET /runs`, `GET /runs/{id}` | status and full `RunResult` |
| `GET /runs/{id}/report.html` | self-contained HTML report |
| `POST /compare`, `POST /compare/report.html` | baseline comparison as JSON or HTML |

Hardening: `suite_path` can't leave the suites directory. Python-callable targets are refused unless `EVALFORGE_ALLOW_CALLABLE=1`, because they import arbitrary code. Runs are persisted to `EVALFORGE_RUNS_DIR`.

## Sample output

The bundled reports were generated by the commands above:

- [`examples/reports/support_v2_run.html`](examples/reports/support_v2_run.html): run report with summary cards, per-metric and per-tag bars, filterable case table, and expandable input/expected/output/assertion details
- [`examples/reports/support_v1_vs_v2.html`](examples/reports/support_v1_vs_v2.html): comparison report
- [`examples/reports/support_v1_vs_v2.md`](examples/reports/support_v1_vs_v2.md): the Markdown that lands in the GitHub job summary

```text
$ evalforge run data/suites/json_extraction.yaml -t demo:extract-v2
FAIL  email-small-amount     0.556  285  0.410  json_valid, json_schema
FAIL  code-prefix-thousands  0.689  329  0.410  json_schema, json_match
...
metric        n  pass   mean
json_match   16   50%  0.887
json_schema  16   44%  0.438
json_valid   16   88%  0.875
pass rate 43.8% (7/16)   mean score 0.797 [95% CI 0.706-0.894]   p95 latency 354 ms   cost $0.0064
gate: FAILED - pass rate 43.8% < required 95.0%; mean score 0.797 < required 0.900
```

## Evaluation

`python -m evalforge.evaluate` measures EvalForge itself on the bundled data. These numbers come from an offline run (heuristic judge, no API key):

**Suites: known-good v1 vs regressed v2**

| Suite | Cases | v1 pass / mean [95% CI] | v2 pass / mean [95% CI] | Paired delta [95% CI] | v1 -> v2 p95 latency, cost |
|---|---|---|---|---|---|
| support-bot-qa | 22 | 100% / 0.981 [0.965-0.994] | 50.0% / 0.703 [0.600-0.796] | -0.278 [-0.379..-0.186] | 370 -> 730 ms, $0.037 -> $0.062 |
| invoice-json-extraction | 16 | 100% / 1.000 | 43.8% / 0.797 [0.706-0.894] | -0.203 [-0.294..-0.106] | 402 -> 354 ms, $0.0071 -> $0.0064 |

**Regression detector vs injected-fault ground truth** ([`data/injected_faults.yaml`](data/injected_faults.yaml) lists the cases where v2 has a *material* fault: wrong fact, unsafe behaviour, or a broken JSON contract)

| Suite | Precision | Recall | F1 | Flagged / faulty |
|---|---|---|---|---|
| support-bot-qa | 0.636 | 1.000 | 0.778 | 11 / 7 |
| invoice-json-extraction | 1.000 | 1.000 | 1.000 | 9 / 9 |
| **overall** | **0.800** | **1.000** | **0.889** | 20 / 16 |

All 16 material faults are caught. The 4 "false positives" on the support suite are cases where v2's verbose boilerplate preamble breaks a strict assertion (an `exact_match` canned response, a `token_f1` floor, two similarity floors). The ground truth deliberately doesn't count verbosity as a fault, so these cost precision. Whether they should block a release is a policy choice, and the suite controls it through thresholds. The 11 smaller drops that keep passing are reported as `degraded` and don't gate.

**Judge calibration**: the offline heuristic judge agrees with 24 human pass/fail labels in [`data/judge_calibration.yaml`](data/judge_calibration.yaml) (accuracy **1.000**, Cohen's kappa **1.000**, 0 false passes). Treat this as a sanity check, not a benchmark. The calibration set is small, hand-written and in-domain, and the heuristic is tuned for the failure modes it contains (contradicted numbers, missing key terms, hedging). Run the same script with `ANTHROPIC_API_KEY` set to calibrate Claude as the judge.

**Runner**: support suite, 22 cases. Sequential 0.70 s vs concurrency=8 0.11 s (**6.2x**). A warm-cache re-run takes 0.07 s with 22/22 hits.

## Design decisions & trade-offs

- **Assertions over a single score.** Every case is a weighted list of independent checks with their own thresholds. A case passes only if all of them pass, and the weighted mean feeds the trend line. Reports can then say *why* a case failed ("contains: missing ['30 days']"), not just that a number moved.
- **Regressed vs degraded.** Continuous similarity metrics move whenever wording changes. Gating on any drop above 0.05 flagged all 22 support cases. So a regression is a pass-to-fail flip or a drop of at least `--threshold` (0.2), smaller drops are reported as `degraded`, and a separate rule bounds the drop in mean score.
- **Paired bootstrap, not two independent CIs.** Baseline and candidate run on the same cases, so resampling the per-case *differences* removes between-case difficulty variance. That gives much tighter intervals on 15-25-case suites, which is the size teams actually maintain.
- **Cache responses, not scores.** The cache key is `sha256(target_id, input)`. Editing assertions, thresholds or rubrics re-scores for free, while a new target version or a changed input always triggers a fresh call. Writes are atomic (temp file + rename), so concurrent runs can share a cache directory.
- **Strict vs lenient JSON.** `json_valid` and `json_schema` are strict by default because downstream `json.loads` is strict: markdown fences are a real production bug. `json_match` parses leniently so field accuracy still shows partial credit.
- **No heavyweight deps.** TF-IDF char n-grams instead of a sentence-embedding model, and a ~100-line JSON Schema subset validator instead of `jsonschema`. The whole tool installs in seconds in CI and runs offline. The trade-off is that `semantic_similarity` is lexical-semantic. Use `llm_judge` for meaning-level equivalence.
- **The judge is optional by construction.** The heuristic fallback returns the same `JudgeVerdict` type, so gates, reports and tests behave identically with or without a key, and the reasoning string names what is missing.
- **Errors are results.** Timeouts, HTTP errors and exceptions inside the target become failed cases with the error recorded. One flaky case can't hide the other 99.

## Project structure

```text
evalforge/
├── action.yml                  # reusable composite GitHub Action
├── src/evalforge/
│   ├── suite.py                # YAML suite schema + validation
│   ├── targets.py              # callable / HTTP / demo targets
│   ├── demo.py                 # support-v1/v2 and extract-v1/v2 demo apps
│   ├── metrics.py              # assertion registry (13 metrics)
│   ├── textmetrics.py          # ROUGE-L, token F1, TF-IDF cosine, JSON parsing
│   ├── schema_check.py         # dependency-free JSON Schema subset
│   ├── judge.py                # LLM-as-judge + heuristic fallback
│   ├── llm.py                  # Claude client with offline fallback
│   ├── runner.py               # asyncio runner, response cache, gate
│   ├── results.py              # RunResult models + summaries
│   ├── stats.py                # bootstrap CIs
│   ├── compare.py              # baseline comparison + regression gate
│   ├── report.py               # terminal / Markdown / HTML renderers
│   ├── cli.py                  # `evalforge` entry point
│   ├── api.py                  # FastAPI service
│   └── evaluate.py             # measures EvalForge itself
├── data/
│   ├── suites/                 # support_bot.yaml, json_extraction.yaml
│   ├── baselines/              # v1 baseline runs used by CI
│   ├── injected_faults.yaml    # ground truth for detector precision/recall
│   └── judge_calibration.yaml  # human-labelled judge calibration set
├── examples/                   # workflow, custom target, sample reports
├── tests/                      # 18 offline tests (metrics, runner, compare, API, CLI)
├── Dockerfile, docker-compose.yml, Makefile
└── .github/workflows/ci.yml    # ruff + pytest on 3.11/3.12 + dogfood gate
```

## Roadmap

- Multi-turn conversation cases and tool-call assertions (expected tool + argument schema)
- Judge ensembles and position-swap debiasing for pairwise (A/B) grading
- Optional embedding backend (`sentence-transformers`) for `semantic_similarity`
- Postgres-backed run history with trend charts per tag and metric
- PR comment bot that posts the Markdown diff and links the HTML artifact
- Cost-aware sampling: run the expensive judge only on cases whose cheap checks changed

## License

MIT, see [LICENSE](LICENSE).
