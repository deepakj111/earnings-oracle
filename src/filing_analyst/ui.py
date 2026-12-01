"""A single Streamlit page over the API: ask a question, read the cited pages.

    uv run --extra ui streamlit run src/filing_analyst/ui.py

It talks to the API over HTTP (FILING_ANALYST_API_URL, default http://localhost:8000)
and holds no state of its own.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("FILING_ANALYST_API_URL", "http://localhost:8000")
TIMEOUT = 120.0  # seconds; a long answer with thinking can take a while

# FinanceBench dev questions the evaluated pipeline answers correctly. In the last,
# the model answers for FY2023 and says what the retrieved pages don't cover.
# In replay mode these are answerable from the response cache.
EXAMPLES = [
    "What is the FY2018 capital expenditure amount (in USD millions) for 3M? Give a response "
    "to the question by relying on the details shown in the cash flow statement.",
    "How much has the effective tax rate of American Express changed between FY2021 and FY2022?",
    "In 2022 Q2, which of JPM's business segments had the highest net income?",
    "Is Boeing's business subject to cyclicality?",
    "What are major acquisitions that AMCOR has done in FY2023, FY2022 and FY2021?",
]


def get(path: str) -> dict[str, Any] | None:
    try:
        r = httpx.get(f"{API_URL}{path}", timeout=10.0)
        r.raise_for_status()
        result: dict[str, Any] = r.json()
        return result
    except httpx.HTTPError:
        return None


def ask(question: str) -> tuple[int, dict[str, Any]]:
    r = httpx.post(f"{API_URL}/ask", json={"question": question}, timeout=TIMEOUT)
    return r.status_code, r.json()


def show_answer(body: dict[str, Any]) -> None:
    if body["answerable"]:
        st.markdown(body["answer"])
    else:
        st.warning("The retrieved pages don't fully answer this; see what's missing.", icon="⚠️")
        st.markdown(body["answer"])
    timings = body["timings_ms"]
    searched = body["filings_searched"]
    st.caption(
        f"{body['excerpts']} excerpts, {body['context_words']:,} words from "
        f"{'all filings' if searched is None else ', '.join(searched)} · "
        f"retrieval {timings['retrieve']:.0f} ms · generation {timings['generate']:.0f} ms · "
        f"{body['model']}"
    )
    if body["citations"]:
        st.subheader("Cited pages")
    for c in body["citations"]:
        filing = c["doc_name"].replace("_", " ")
        title = f"[{c['excerpt']}] {c['company']} · {filing} · page {c['page']}"
        with st.expander(title):
            st.text(c["text"])


def main() -> None:
    st.set_page_config(page_title="filing-analyst", page_icon="📄", layout="centered")
    st.title("filing-analyst")
    st.caption("Answers from SEC filings, citing the pages they come from.")

    health = get("/health")
    with st.sidebar:
        if health is None:
            st.error(f"API not reachable at {API_URL}")
        else:
            st.success(f"{health['filings']} filings · {health['chunks']:,} chunks")
            if health["replay"]:
                st.info("Replay mode: only questions already asked can be answered.")
        st.markdown(
            "Retrieval is routed to the company and fiscal year the question names. "
            "The model answers only from the retrieved pages and declines when they "
            "don't contain the answer."
        )

    example = st.selectbox("Example questions", ["", *EXAMPLES])
    question = st.text_area("Question", value=example, height=100, max_chars=1000)
    if st.button("Ask", type="primary", disabled=health is None or len(question.strip()) < 3):
        with st.spinner("Searching the filings…"):
            try:
                status, body = ask(question.strip())
            except httpx.HTTPError as exc:
                st.error(f"Request failed: {exc}")
                return
        if status == 200:
            show_answer(body)
        else:
            st.error(body.get("detail", f"HTTP {status}"))


main()
