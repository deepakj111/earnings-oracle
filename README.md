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
  - Parse filings, keeping page numbers and tables.
  - Hybrid retrieval: dense + BM25, fused, then reranked.
  - Generate answers with page-level citations, and decline when the filings don't support an answer.
  - Answer numeric questions from SEC's XBRL `companyfacts` API.
- **Evaluation**
  - Retrieval scored against gold evidence pages.
  - Answers scored by an LLM judge that is checked against human labels.
  - Baselines: closed-book, oracle-evidence and long-context.
  - Every component is kept only if an ablation shows it helps.

Results, design notes and reproduction steps will be added here as each piece lands.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # create .venv from uv.lock
uv run pre-commit install    # fast checks on each commit
uv run pytest                # unit tests (no API calls)
uv run pytest -m live        # one real Vertex AI call per model; needs gcloud ADC
```

CI also runs `ruff`, `mypy` and a `pip-audit` of the pinned dependencies in `uv.lock`.
