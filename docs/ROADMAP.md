# Roadmap: from cited Q&A to a research assistant

The steps that take the system from v2 (cited answers over one filing) to the product in [`PRODUCT.md`](PRODUCT.md). Each step ends in one pull request, and is done only when its checks pass and its results and decisions are written up. The reasons for this direction are in D-031.

**Order.** Steps 1–6 need model calls; step 7 needs none, because every evaluated answer replays from the response cache. The steps that need model calls come first.

**Rules that carry over from v2:**
- a keep rule is written in DECISIONS before each ablation runs;
- comparisons are paired, with 95% intervals;
- a test split runs once, after every dev decision;
- gold answers are checked by machine and never hand-labelled;
- model calls are throttled (`max_concurrency` 2, or 1 for a model that returns 429), and every answer records its cost.

## Step 1: close v2
- Commit the dev arms, thinking-budget and long-context results, with the decisions: abbreviation expansion kept, the fiscal-year note rejected, the default thinking budget kept (D-026, D-030).
- Freeze `fb_test_answers.toml` (abbreviation expansion on the retrieval runs) and commit it before the run.
- Run `fb_test_answers` once: closed-book, oracle, retrieval at 2,000 and 4,000 words, and the whole filing.
- Judge the one unjudged dev answer, then compute adjusted accuracy for dev and test.
- Write up the test results: README, DATA_AND_EVAL, ERROR_ANALYSIS, D-016, D-030.
- Tag `v2.0`. This is the frozen `search_filing` result that later steps must not lose.

## Step 2: the analyst set
**Done (2026-12-02):** 296 questions, 100 dev and 196 test, frozen in `analyst_split.json`. Change detection was cut, with the reasons in D-032. The plan as first written follows.

This set is built and split before any agent code runs on it, so no choice can be tuned to its answers.

**Companies.**
- About 30 companies in peer groups of three, across about ten sectors.
- Chosen to include non-calendar fiscal years (for example Walmart, NVIDIA, Apple, Microsoft, Oracle, Costco).
- Chosen to include different XBRL revenue concepts.

**Periods.** FY2023–FY2026, and the most recent quarters.

**Question types, with where the gold comes from:**

| Type | Example | Gold |
|---|---|---|
| Single figure | "Oracle's FY2025 operating income" | XBRL fact |
| Trend | "Costco's revenue growth, FY2023–FY2025" | XBRL facts plus arithmetic |
| Ratio | "Target's FY2024 capex as a share of operating cash flow" | XBRL facts plus arithmetic |
| Peer comparison | "Which of A, B, C had the highest FY2025 gross margin?" | XBRL facts |
| Screening | "Which of these 12 companies had falling operating margin in FY2025?" | XBRL facts, as an exact set |
| Narrative | "Why did NVIDIA's gross margin change in FY2026?" | Quotes from MD&A, put through the D-024 checks |
| Earnings release | "Walmart's Q3 FY2026 revenue, from the earnings release" | The same quarter's XBRL in the later 10-Q; dropped if they don't match |
| Change detection | "Which risk-factor headings did X add since last year?" | The difference between the two years' Item 1A headings, computed mechanically |
| Unanswerable, false premise | A metric the company doesn't report; a wrong premise | Mechanical absence checks, as in `edgar_narrative` |

**Checks.**
- Every XBRL gold value must appear in its filing's text. That's the same check `check_edgar_questions` runs, and it catches concept and sign mistakes.
- Narrative questions go through the same mechanical checks and third-model review as the current EDGAR narrative set.

**Size and split.**
- About 300 candidates, about 240 after the checks.
- About 80 dev and 160 test, stratified by type.
- The split is committed with a fixed seed.

## Step 3: data layer and tools
**Done (2026-12-02):** the EDGAR client, `xbrl_facts`, the filing resolver, `read_section` and `calculator` (D-033), then `search_filing`, its regression check (identical to v2 on all 51 dev questions) and the v2 baseline on analyst dev: 0.94 raw, 0.96 without two gold errors, oracle 0.98 (D-034). The baseline leaves room only on questions that span filings (5 of the 6 misses); step 4's keep rules report that subset separately.
Tools are plain functions with typed inputs and outputs, tested without a model.

**What gets built:**
- **EDGAR access:**
  - lists of filings from the submissions API;
  - fetching a filing;
  - full-text search;
  - the declared user agent, a 10-per-second limit, and a disk cache.
- **On-demand filing index.** Fetch, parse (`ingest/html.py`), chunk and embed a filing the first time it is asked about. The index is cached under a key that includes the parser and chunker versions, which fixes the stale-index limit in D-030, and written atomically.
- **`xbrl_facts`.** Company facts for the set's companies are loaded into DuckDB. There's a read-only SQL interface, and a small concept map for metrics with several concepts (revenue, operating income, capex).
- **`read_section`.** Splits a 10-K into its Items, and notes where they can be found.
- **`calculator`.** Named inputs, recorded steps.

**Regression check.** `search_filing` must reproduce the v2 FinanceBench dev retrieval numbers when given the right filing.

**Baseline.** The v2 pipeline, single-shot with the router, plus closed-book, on the analyst dev split. This is the number the agent has to beat.

## Step 4: one agent with tools
**Tool arms done (2026-12-03, D-035):** the agent beats the pipeline on peer and screen questions (12 of 12 against 8) at about 6 times the cost. Working default: `xbrl_facts`, `search_filing`, `calculator`. Step limit: 6. FinanceBench dev regression met (47/51 against 48/51). Done.

**The loop.**
- Gemini function calling over the five tools.
- A step limit, a token budget and a time limit per question.
- A trace of every call: arguments, result size, latency and cost.

**Caching.** The response cache key includes the full message history, tool results included, so an agent run replays exactly.

**Ablations on analyst dev,** each with a keep rule written first:
1. tools: XBRL only, text search only, both, and `read_section` in place of search. This answers whether retrieval still earns its place (PRODUCT.md);
2. the step limit.

**Regression check.** The agent on FinanceBench dev must not score lower than v2's single-shot pipeline, compared on paired intervals.

## Step 5: agent techniques, each tried against a keep rule (D-036)
**Why a harder set first.** The single agent scores 0.99 on analyst dev (D-035), so accuracy there cannot show a gain. Step 5 begins with a harder dev set from the same automatic builders (more companies per question, more years), frozen before any technique runs. Techniques are also judged on measures that aren't saturated: faithfulness of cited figures, cost and latency.

**Stress set, done:** 60 questions. Before any technique the agent scores 0.77 at 6 steps and 0.85 at 12, the pipeline 0.07; `xbrl_facts` is kept by the rule (D-036).

**Candidates, tried one at a time against the single agent, kept only if the rule in D-036 is met:**
1. **Verifier: kept** (D-036). Confirmed figures 84.5% → 93.5% on stress, no change in judged accuracy, about 20% more cost. Every figure in an answer is checked against the fact or page it cites. A figure that fails is corrected or removed. Measured on accuracy, the share of figures confirmed, and cost.
2. **Orchestrator with parallel workers: kept** (D-036). Stress 46 → 55 of 60 (51 for a 12-step single agent), at about five times the cost and three times the latency of the 6-step agent. For peer comparison and screening: one worker per company, the orchestrator combines them. Measured on accuracy, latency and cost.
3. **Plan-then-execute: not kept** (D-036). 55 of 60 on stress against 56 without it, at about 9% more cost. Code and findings in [`experiments/`](../experiments/README.md).
4. **Critic pass:** a second call reviews the answer against the trace and may revise it. Measured on accuracy and faithfulness.
5. **Self-consistency** (several samples and a vote), tried only if 1 to 4 leave failures it could fix, because it multiplies cost.

Techniques that don't meet their rule are removed, and the write-up says what they cost.

## Step 6: freeze and test
- Freeze the agent configuration and commit it.
- Run the analyst test split once: the v2 single-shot baseline and the final agent, plus whatever the keep rules leave open.
- **Finance Agent Benchmark, public questions (27):**
  - Run our agent.
  - Run the published reference harness with the same model, if a 3-question trial shows its cost per question is reasonable.
  - Report the result as a reference, not a leaderboard score: the leaderboard uses a private test set.
- Write up: README, DATA_AND_EVAL, ERROR_ANALYSIS for the agent's misses, and the decisions.

## Step 7: product surface (no model calls)
- **API:**
  - `/ask` (agent);
  - `/compare`, `/screen`, `/diff`, `/brief`;
  - every answer with citations, calculation steps, verifier result and cost.
- **UI:** a page per feature, with clickable citations and the trace of each answer.
- **Replay demo.** Every evaluated question answers from the cache, with no cloud credentials. Plus a recorded walkthrough.
- **Load test** of the replay service (p50/p95 under concurrency), and `SCALING.md`: what changes for many users and all of EDGAR.
- **README** rewritten around the product, with the evaluation tiers.

## Priorities

If the scope has to shrink, these go first, in this order:
1. the reference harness run on the public Finance Agent questions;
2. change detection;
3. research briefs;
4. the orchestrator with parallel workers, then the plan-then-execute and critic candidates (keep the single agent).

Not cut: the analyst set, the tools, the single agent with its tool ablation, and the one test run.

## Size

New code goes in a few modules:
- `agent/` (loop, tools, verifier);
- `facts/` (the DuckDB store);
- `ingest/` (sections);
- an EDGAR client.

Each one is reviewed for what it can lose. A component that fails its keep rule is removed, and its result stays in DECISIONS.
