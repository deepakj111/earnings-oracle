# filing-analyst

Question answering over SEC 10-K and 10-Q filings, with retrieval that cites its sources and an evaluation you can reproduce.

> **Status: rebuild in progress.** The first version is preserved under the
> [`v1-prototype`](https://github.com/deepakj111/filing-analyst/tree/v1-prototype) tag.
> [`docs/V1_POSTMORTEM.md`](docs/V1_POSTMORTEM.md) explains why it was rebuilt: its
> benchmark turned out to be invalid, and it had grown larger than it could justify.
>
> **Next:** extending it from questions about one filing to analyst research across
> companies and years, with retrieval as one tool of an agent. What it is for and why each
> component exists: [`docs/PRODUCT.md`](docs/PRODUCT.md); the steps:
> [`docs/ROADMAP.md`](docs/ROADMAP.md) (D-031).

## What v2 is

- **Corpora**
  - The [FinanceBench](https://github.com/patronus-ai/financebench) open sample: 150 questions over public-company filings. This is the external benchmark.
  - A small set over recent EDGAR 10-Ks for NVDA, WMT, NFLX and UNH. Numeric questions take their gold answers from SEC XBRL. Narrative and unanswerable candidates are grounded in verbatim quotes and pass mechanical checks against the filing. A third-model review passed 16 of 18, and only those enter the eval. None are hand-verified (D-024).
- **Pipeline**
  - Parse filings (PDF and EDGAR HTML), keeping page numbers so answers can cite pages.
  - Dense retrieval, routed to the filings of the company and fiscal year a question names. Hybrid BM25 search and open cross-encoder reranking were tested and rejected.
  - Generate answers with page-level citations, and decline when the filings don't support an answer.
  - SEC's XBRL `companyfacts` API supplies exact gold values for the EDGAR numeric questions. It isn't yet a tool the pipeline answers with: retrieval already gets all 32 right.
- **Evaluation**
  - Retrieval scored against gold evidence pages.
  - Answers scored by an LLM judge, checked by cross-model agreement (κ 0.94 on 52 dev answers, labelled by a second Gemini model, so errors the two share would go unseen). On the EDGAR numeric set, it also agrees with exact XBRL scores on all 96 answers (D-024). No answer there had a wrong number, so this doesn't yet show it catches one.
  - On the 16 machine-verified narrative, unanswerable and false-premise questions, retrieval answers all 16 (one run; a one-sided 95% lower bound of about 0.83) and closed-book none of the 11 narrative ones. The oracle scores 15/16 because two unanswerable questions have no evidence page to give it ([`docs/DATA_AND_EVAL.md`](docs/DATA_AND_EVAL.md)).
  - All 150 FinanceBench gold answers checked by a third model, missed or not, flags only: 34 flagged, mostly completeness and definitions; 3 contradicted by the filing, one of them new (D-029).
  - Baselines: closed-book, oracle evidence, and long context (the whole filing). On test, retrieval matches the oracle (0.91), and long context's +0.03 isn't significant at about 8x the generation cost (D-030).
  - Every component is kept only if an ablation shows it helps.

## Retrieval results

FinanceBench open sample: 150 expert-written questions about 32 companies, searched over all 358 parseable filings from 40 companies, split into 51 dev and 99 test questions. Every choice was made on dev. The **test split was evaluated once for retrieval** (D-016), and once for answers, with the setup frozen and committed before the run (D-030).

The final setup is dense retrieval with `gemini-embedding-001` over 256-word page-bounded chunks, with questions routed to the filings of the company and fiscal year they name.

| Test split (n=99) | Evidence hit@5 | Evidence MRR@20 | Strict hit@5 |
|---|---|---|---|
| Filing known (the analyst picked it) | 0.97 | 0.69 | 0.96 |
| **All 358 filings, routed by company + year** | **0.92** [0.86, 0.97] | **0.63** [0.56, 0.70] | **0.88** |
| All 358 filings, no routing | 0.90 | 0.61 | 0.84 |

*Strict* counts only FinanceBench's gold page. *Evidence* also counts a page in another filing that contains the same evidence: annual reports wrap 10-Ks, and earnings releases repeat financial statements (D-014).

What was tried and why each choice was made, with paired confidence intervals, is in [`docs/DECISIONS.md`](docs/DECISIONS.md):
- 256-word chunks beat whole pages and 512-word chunks at a fixed context budget (D-011).
- BM25 and hybrid search lowered ranking quality even with a finance-aware analyzer, so they were rejected (D-012).
- Routing by company and year gives a small ranking gain that replicated on test (evidence MRR +0.023 [+0.005, +0.050] on dev, +0.025 [+0.007, +0.049] on test; D-013, D-016). A gap to the known-filing ceiling remains.
- Open cross-encoder rerankers (MS MARCO MiniLM and TinyBERT) lowered evidence MRR from 0.70 to 0.33–0.42 by demoting financial-statement tables, so they were rejected (D-015).

Every wrong or declined answer in the settings with documents, on dev and on test, is tagged with a cause in [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md). In the main setting, the misses are disputed gold answers, one abbreviation retrieval miss and one fiscal-year naming mismatch, with no arithmetic or reasoning errors. Closed-book is wrong on 11 of the 41 questions it answers (27%), retrieval on 2 of 49 (4%), both of them disputed gold. The two causes it found became candidate arms, each with a keep rule written down before it ran. Abbreviation expansion fixed the PPNE miss and lost nothing, so it was kept. The fiscal-year note passed the rule on a single noise flip, didn't fix its Ulta target, and was rejected (D-026).

## Answer results

**Test split (99 questions), run once** with the setup frozen and committed beforehand: retrieval at 4,000 words with abbreviation expansion and the default thinking budget (D-030). Judged correct / incorrect / declined, with 95% bootstrap intervals.

| Test split (n=99) | Correct | Declined | Generation cost | Latency p50 / p95 |
|---|---|---|---|---|
| Closed-book (no documents) | 0.53 [0.42, 0.63] | 0.23 | $0.73 | 9.7 s / 44.4 s |
| Oracle (the gold evidence pages) | 0.91 [0.85, 0.96] | 0.05 | $0.82 | 6.2 s / 18.3 s |
| Retrieval, 2,000 words | 0.84 [0.76, 0.91] | 0.10 | $1.59 | 7.6 s / 16.0 s |
| **Retrieval, 4,000 words** (final) | **0.91** [0.85, 0.96] | 0.04 | $2.33 | 7.9 s / 26.6 s |
| Long context (the whole filing, about 72k words) | 0.94 [0.89, 0.98] | 0.02 | $19.69 | 12.3 s / 40.2 s |

Paired against the final setup on the same questions ([`test_settings.json`](evals/results/compare/test_settings.json)):
- **Retrieval vs closed-book:** +0.38 [+0.28, +0.48]. Closed-book is wrong on 32% of the questions it answers, retrieval on 5%.
- **Retrieval vs the oracle:** the same score, with 3 questions each way.
- **4,000 vs 2,000 words:** +0.07 [+0.02, +0.12], 7 questions to none. The dev choice (D-018) holds on test.
- **Long context:** +0.03 [−0.02, +0.08], McNemar p = 0.45, at about 8x the generation cost and 1.6x the median latency. It wins 5 questions and loses 2. Two of the wins are questions that don't name the company or year, where it is handed the right filing.

Of the 9 misses:
- 3 are questions where every setting gives the same answer and the gold check flags the gold (D-029).
- 1 (02119, a JPMorgan "liquidation" question the gold check also flags) is answered only closed-book and with long context.
- 2 name no company or no year.
- 1 is a retrieval miss.
- 2 are Ulta's fiscal-year naming, the one system failure seen on both splits.

There are no arithmetic errors. 3 replies stopped at the output-token limit; counting all 3 as wrong gives 0.89 ([`ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md)).

**Dev split (51 questions)**, which guided every decision, so these numbers are optimistic:

| Dev split (n=51) | Correct | Declined |
|---|---|---|
| Closed-book | 0.59 [0.45, 0.73] | 0.20 |
| Oracle | 0.94 [0.86, 1.00] | 0.02 |
| Retrieval, 2,000 words | 0.88 [0.78, 0.96] | 0.06 |
| Retrieval, 4,000 words | 0.92 [0.84, 0.98] | 0.04 |
| **Retrieval, 4,000 words + abbreviation expansion** (final) | **0.94** [0.86, 1.00] | 0.02 |
| Long context | 0.96 [0.90, 1.00] | 0.02 |

On dev, turning thinking off or raising its budget didn't pass its rule (D-030). Judged against corrected gold for the three disputed dev questions, retrieval at 4,000 words goes from 0.92 to 0.96 and the oracle from 0.94 to 0.98. Raw accuracy is the headline, because only the misses were reviewed for gold errors (DATA_AND_EVAL).

On the EDGAR numeric set (32 questions on fiscal 2023–26 10-Ks), retrieval gets 32/32 and closed-book 5/32, all of those 5 on the older filings.

What the system searches, which questions it's tested on and how each answer is scored, with every count and result linked to a committed file, is on one page: [`docs/DATA_AND_EVAL.md`](docs/DATA_AND_EVAL.md).

Raw per-question results are under [`evals/results/`](evals/results/).

## Run it

```bash
docker compose up --build    # then open http://localhost:8501
```

The page asks the API, which runs the evaluated pipeline (D-027): routing, retrieval with finance abbreviations spelled out, then an answer with page citations, or a decline when the filings don't support one. By default it runs in **replay mode**, answering from the response cache with no cloud credentials, so the example questions work offline. Live answers from Vertex AI use `compose.live.yaml`, which mounts gcloud application-default credentials.

To check that the running stack answers exactly as the evaluation did (51 of 51 dev questions, D-027):

```bash
uv run python -m filing_analyst.evals.api_replay fb_dev_arms rag_w4000_abbrev --url http://localhost:8000
```

Both need the FinanceBench files and the shared index under `data/`:
- `uv run python -m filing_analyst.datasets.financebench download` fetches the files, pinned and hash-checked.
- The first retrieval eval run builds the index; this embeds the corpus and needs Vertex AI.

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "How much has the effective tax rate of American Express changed between FY2021 and FY2022?"}'
```

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # create .venv from uv.lock
uv run pre-commit install    # fast checks on each commit
uv run pytest                # unit tests (no API calls)
uv run pytest -m live        # one real Vertex AI call per model; needs gcloud ADC
```

CI also runs `ruff`, `mypy` and a `pip-audit` of the pinned dependencies in `uv.lock`.
