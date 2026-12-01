# Product: a research assistant for SEC filings

This document says who the system is for, what it has to do, and why each component exists. The build order is in [`ROADMAP.md`](ROADMAP.md); the decision behind this direction is D-031 in [`DECISIONS.md`](DECISIONS.md).

v2 built and measured one capability: answering a question about one filing, with page citations. On FinanceBench that is close to its ceiling (0.94 on dev against an oracle of 0.94). Analysts ask harder things: several companies, several years, figures that need arithmetic, what changed between two filings. This document extends the system to those questions. Each new component is tied to a question it is needed for, and is kept only if an ablation shows it helps.

There are no users. Everything here is designed from the work analysts do with public filings, not from user research, and it is described that way.

## Who it is for

| Role | What they do with filings |
|---|---|
| Equity research analyst | Builds and updates models from 10-K/10-Q figures, compares a company with its peers, reads MD&A and risk factors for what changed |
| Credit analyst | Tracks leverage, debt maturities, covenants and cash flow over several years |
| Corporate development / FP&A | Benchmarks against competitors: margins, capex, segment growth |
| Investor relations, strategy | Watches competitors' earnings releases and new filings |

What they do today: find the filing on EDGAR, search it with Ctrl-F, copy figures into a spreadsheet, check the footnotes, and repeat for every company and year. The slow and error-prone parts are finding the right filing and period, fiscal years that don't match calendar years, figures reported under different names, and arithmetic done by hand.

## What it has to get right

These requirements separate it from a general chat assistant. Each one is checked by the evaluation, not just stated.

1. **Every figure is traceable.** A number in an answer points to a filing page or an XBRL fact (concept, period, accession number). The verifier checks it.
2. **It declines rather than guesses.** When the filings don't support an answer, it says so and says what is missing.
3. **Arithmetic is shown.** Ratios and growth rates are computed by a tool, and the inputs and steps are part of the answer.
4. **Periods are explicit.** Every figure carries its fiscal period and period end date, so "FY2024" is never ambiguous (the Ulta case in ERROR_ANALYSIS).
5. **Cost and time per question are bounded.** Each question runs under a step limit and a token budget, and the cost of every answer is recorded.
6. **Answers are reproducible.** The same question against the same filings gives the same answer, from the response cache.
7. **New filings are available soon after they are filed.**

It does not give investment advice, price targets or forecasts. It reports what the filings say.

## Scope

- **Companies:** US SEC filers.
- **Documents:** 10-K, 10-Q, and the earnings releases filed as 8-K Exhibit 99.1.
- **Years:** text for every filing EDGAR has in HTML; XBRL figures from about 2009–2011, when tagging was phased in.
- **Out of scope:**
  - earnings call transcripts (licensed, not public);
  - market prices and market data;
  - non-US filings (20-F, 40-F);
  - normalised or adjusted fundamentals of the kind data vendors sell.

## Jobs, features, and what each one needs

| Analyst job | Feature | Problem it creates | Component it needs |
|---|---|---|---|
| "What was X's segment margin in FY2024?" | Cited Q&A over one filing | Finding the right page in a 100-page filing | `search_filing`: the v2 retrieval core |
| "Compare A, B and C on capex intensity over 3 years" | Peer comparison | One search can't cover 9 company-years | A plan that splits the question; one worker per company, run in parallel |
| "Which of these 50 companies had falling gross margin?" | Screening | Text search can't scan 50 filings | `xbrl_facts`: SQL over XBRL facts |
| "What's the net-debt/EBITDA trend?" | Calculations | Model arithmetic is unreliable, and analysts need to check it | `calculator`, with every step logged |
| "What changed in risk factors since last year?" | Change detection | The answer is a difference between two long sections | `read_section` plus a section diff |
| "Give me a one-page brief on X" | Research brief | Long output means more chances of an unsupported claim | A verifier that checks every figure against its source |
| "Show me Q3 as soon as it lands" | New filings | Freshness | Incremental ingestion from EDGAR's filing feed |
| Earnings season | Earnings releases | The release comes weeks before the 10-Q, and has no XBRL statements | `search_filing` over 8-K Exhibit 99.1 |

## Architecture

```mermaid
flowchart LR
    Q[Question] --> A[Agent: plans, calls tools, writes the answer]
    A --> T1[xbrl_facts: SQL over XBRL facts]
    A --> T2[search_filing: retrieval in one filing]
    A --> T3[edgar_fulltext: find filings that mention a term]
    A --> T4[read_section: one whole section]
    A --> T5[calculator]
    A -->|peer comparison| W[Workers, one per company, in parallel]
    W --> T1 & T2 & T5
    A --> V[Verifier: every figure against its page or fact]
    V --> R[Answer with citations, steps, cost]
    T2 --> I[(On-demand filing index cache)]
    T1 --> D[(DuckDB of XBRL company facts)]
    I & D --> E[EDGAR: filings, companyfacts, full-text search]
```

### Tools
1. **`xbrl_facts`**: SQL over SEC `companyfacts` loaded into DuckDB. Gives tagged figures exactly and cheaply, with concept, period and accession number. It is tried first for figures. Builds on `facts/companyfacts.py`, which already handles the fiscal-year and restatement traps (D-020).
2. **`search_filing(company, form, period, query)`**: the v2 retrieval pipeline (256-word chunks, dense search, a word budget), inside one filing. The filing is fetched, parsed and indexed the first time it is asked about, and the index is cached. The agent picks the company and period as tool arguments. That replaces the regex router and its known year-parsing limits (D-030).
3. **`edgar_fulltext(query, forms, dates)`**: EDGAR's own full-text search, to find which filings mention something. It finds filings; `search_filing` reads them.
4. **`read_section(filing, section)`**: one whole section (Item 1A, Item 7, a note), for diffs and for reasoning that needs all of a section.
5. **`calculator`**: arithmetic on named inputs, each step recorded.

### Agent
- **One agent with tools is the default.** Workers run in parallel only for peer comparisons, where the per-company work is independent. That split is measured against the single agent on the same questions; if it doesn't help, it goes.
- **Every run has a step limit, a token budget and a time limit.** Every tool call is traced: arguments, result size, latency and cost.
- **The verifier runs before an answer is returned.** It checks every figure against the fact or page it cites. A figure that fails is corrected or removed, and the answer says so.

## Why retrieval stays

Agents don't replace retrieval. Retrieval becomes one of the agent's tools, and the question becomes which tool to use and at what cost.

- **XBRL doesn't cover most of what analysts ask.** It has no MD&A explanations, guidance, risk factors, litigation or accounting-policy changes. Operating KPIs and non-GAAP figures are untagged, or tagged with company-specific concepts.
- **Earnings releases have no XBRL statements.** During earnings season, text is the only source of the new figures.
- **XBRL is inconsistent across companies.** Revenue alone has several concepts in use; there are sign conventions, restatements and dimensional segment facts. The verifier needs the filing page to confirm a figure, and so does an analyst who wants to click through to it.
- **Reading whole filings costs too much.** On FinanceBench dev, the whole filing as context scored 0.96 against 0.94 for retrieval: the same answers except one noisy question, at about 10x the generation cost ($10.67 vs $1.10 for 51 questions) and about twice the median latency (10.5 s vs 5.8 s). In an agent, a 3-company, 3-year comparison would read about nine filings, close to a million tokens per question.

Whether this holds is measured, not assumed. On the analyst set, the agent runs with XBRL only, text search only, both, and whole-section reading in place of search (ROADMAP step 4).

## What it won't build, and why

| Not built | Why |
|---|---|
| A vector database service | A filing is a few hundred chunks. An in-memory search over a cached per-filing index is enough, and indexes are built on demand rather than for all of EDGAR in advance. |
| BM25/hybrid search, cross-encoder reranking | Tested on FinanceBench and rejected: both lowered ranking quality on financial tables (D-012, D-015). |
| A graph of entities (GraphRAG) | Analyst questions here are about companies, periods and figures, which XBRL already structures. No question type needs relations between entities. |
| Fine-tuned embeddings or models | One retrieval miss on 51 dev questions; there isn't enough labelled data to fine-tune without overfitting. |
| More agent roles | Each role is another prompt to maintain and another source of coordination errors. Parallel workers are used only where the work is independent. |
| Trading, recommendations, forecasts | Out of scope: the system reports what filings say. |

## Build or buy

- **Managed retrieval services** (for example Vertex AI RAG Engine or Vertex AI Search) would index documents faster than building it ourselves.
  - They don't give control over the things the evaluation depends on: page-level citations, the chunking of financial tables, fiscal-year logic, and an exact response cache for reproducible runs.
  - Their cost per query is harder to attribute.
  - For plain document Q&A they would be the right choice. Here, the filing-specific parsing and the evaluation are the product.
- **Financial data vendors** sell normalised fundamentals, transcripts and estimates. This system uses only free SEC data. The trade-off is normalisation: it has to deal with XBRL's inconsistencies itself, which is why the verifier and the analyst set test them.

## How it is evaluated

| Level | Set | What it measures |
|---|---|---|
| Tool | FinanceBench (51 dev, 99 test) | `search_filing`: retrieval hit@k, answer accuracy at a word budget, against closed-book, oracle and whole-filing baselines. Done in v2. |
| System | Analyst set (built for this, ROADMAP step 2) | The agent on multi-company, multi-year, ratio, screening, narrative, earnings-release, change-detection and unanswerable questions. Every ablation runs here. |
| External | Finance Agent Benchmark (Vals AI) | Analyst research tasks over SEC filings, graded by a rubric. Only 27 questions are public; the leaderboard is scored on a private test set (top about 69.5%, Gemini 3.8 Flash 65.8% as of 2026-11-19). Used as a reference, not for tuning. |

**Reported for every run:**
- accuracy with 95% intervals, by question type;
- cost per question;
- latency p50/p95;
- steps and tool calls per question;
- the share of figures the verifier confirms;
- decline precision (declines on unanswerable questions vs declines on answerable ones).

The rules from v2 carry over:
- Keep rules are written before a run.
- Comparisons are paired.
- The analyst set's test split is run once, after every dev decision.
- Gold is checked by machine, never hand-labelled (D-024).

## Risks

- **XBRL concepts differ across companies.** A screening question can silently compare different things. The analyst set includes companies that use different revenue concepts, on purpose.
- **Agent cost grows with the number of steps.** Budgets are enforced, and cost per question is reported next to accuracy.
- **EDGAR limits automated access** to 10 requests per second with a declared user agent. Fetches are throttled and cached.
- **Contamination.** FinanceBench has been public since 2023. The analyst set uses filings from 2025–26, which makes it less likely that its questions or answers were in a model's training data.
- **Model cost of evaluation.** Every evaluated answer is cached, so results replay with no model calls, and the demo runs without cloud credentials.
