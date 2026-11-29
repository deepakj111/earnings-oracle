# earnings-oracle

Question answering over SEC 10-K and 10-Q filings, with retrieval that cites its sources and an evaluation you can reproduce.

> **Status: rebuild in progress.** The first version is preserved under the
> [`v1-prototype`](https://github.com/deepakj111/earnings-oracle/tree/v1-prototype) tag.
> [`docs/V1_POSTMORTEM.md`](docs/V1_POSTMORTEM.md) explains why it was rebuilt: its
> benchmark turned out to be invalid, and it had grown larger than it could justify.

## What v2 is

- **Corpora**
  - The [FinanceBench](https://github.com/patronus-ai/financebench) open sample: 150 questions over public-company filings. This is the external benchmark.
  - A small set of questions I wrote and verified by hand over recent EDGAR filings for NVDA, WMT, NFLX and UNH.
- **Pipeline**
  - Parse filings (PDF and EDGAR HTML), keeping page numbers so answers can cite pages.
  - Dense retrieval, routed to the filings of the company and fiscal year a question names. Hybrid BM25 search and open cross-encoder reranking were tested and rejected.
  - Generate answers with page-level citations, and decline when the filings don't support an answer.
  - Answer numeric questions from SEC's XBRL `companyfacts` API.
- **Evaluation**
  - Retrieval scored against gold evidence pages.
  - Answers scored by an LLM judge that is checked against human labels.
  - Baselines: closed-book, oracle-evidence and long-context.
  - Every component is kept only if an ablation shows it helps.

## Retrieval results so far

FinanceBench dev split (51 of 150 questions; test numbers are held back until the setup is final). Dense retrieval over `gemini-embedding-001`, 256-word chunks bounded by pages.

| Setting | Evidence hit@5 | Evidence MRR@20 | Strict hit@5 |
|---|---|---|---|
| Filing known (the analyst picked it) | 0.92 | 0.76 | 0.92 |
| All 358 filings, routed by company + fiscal year | 0.88 | 0.70 | 0.82 |
| All 358 filings, no routing | 0.86 | 0.68 | 0.80 |

*Strict* counts only FinanceBench's gold page. *Evidence* also counts a page in another filing that contains the same evidence: annual reports wrap 10-Ks, and earnings releases repeat financial statements.

What was tried and why each choice was made, with paired confidence intervals, is in [`docs/DECISIONS.md`](docs/DECISIONS.md):
- 256-word chunks beat whole pages and 512-word chunks at a fixed context budget (D-011).
- BM25 and hybrid search lowered ranking quality even with a finance-aware analyzer, so they were rejected (D-012).
- Routing by company and year closes most of the gap to the known-filing ceiling (D-013).
- Open cross-encoder rerankers (MS MARCO MiniLM and TinyBERT) lowered evidence MRR from 0.70 to 0.33–0.42 by demoting financial-statement tables, so they were rejected (D-015).

Raw per-question results are under [`evals/results/`](evals/results/).

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # create .venv from uv.lock
uv run pre-commit install    # fast checks on each commit
uv run pytest                # unit tests (no API calls)
uv run pytest -m live        # one real Vertex AI call per model; needs gcloud ADC
```

CI also runs `ruff`, `mypy` and a `pip-audit` of the pinned dependencies in `uv.lock`.
