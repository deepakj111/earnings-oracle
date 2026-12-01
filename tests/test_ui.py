"""The Streamlit page, run headless against a stubbed API."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("streamlit")  # the optional `ui` extra
import httpx
from streamlit.testing.v1 import AppTest

HEALTH = {"status": "ok", "scope": "all_docs", "filings": 358, "chunks": 135542, "replay": True}
ANSWER = {
    "answer": "Capex was $1,577 million [1].",
    "answerable": True,
    "citations": [{"excerpt": 1, "doc_name": "3M_2018_10K", "company": "3M", "page": 60,
                   "text": "Purchases of property, plant and equipment (1,577)"}],
    "filings_searched": ["3M_2018_10K"],
    "excerpts": 3,
    "context_words": 700,
    "model": "gen",
    "timings_ms": {"retrieve": 50.0, "generate": 900.0},
}  # fmt: skip


def stub(monkeypatch: pytest.MonkeyPatch, status: int, body: dict[str, Any]) -> list[str]:
    asked: list[str] = []

    def get(url: str, **kw: Any) -> httpx.Response:
        return httpx.Response(200, json=HEALTH, request=httpx.Request("GET", url))

    def post(url: str, json: dict[str, Any], **kw: Any) -> httpx.Response:
        asked.append(json["question"])
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "get", get)
    monkeypatch.setattr(httpx, "post", post)
    return asked


def test_page_shows_the_answer_and_cited_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = stub(monkeypatch, 200, ANSWER)
    at = AppTest.from_file("../src/filing_analyst/ui.py").run()
    assert "358 filings" in at.sidebar.success[0].value
    assert at.sidebar.info  # replay mode is shown
    at.text_area[0].input("What was 3M's FY2018 capex?").run()
    at.button[0].click().run()
    assert asked == ["What was 3M's FY2018 capex?"]
    assert any(m.value == ANSWER["answer"] for m in at.markdown)
    assert [e.label for e in at.expander] == ["[1] 3M · 3M 2018 10K · page 60"]
    assert not at.warning and not at.error


def test_page_flags_partial_answers_and_shows_api_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    stub(monkeypatch, 200, {**ANSWER, "answerable": False, "citations": []})
    at = AppTest.from_file("../src/filing_analyst/ui.py").run()
    at.text_area[0].input("What was 3M's FY2031 capex?").run()
    at.button[0].click().run()
    assert at.warning and not at.expander

    stub(monkeypatch, 503, {"detail": "replay mode: not cached"})
    at.button[0].click().run()
    assert [e.value for e in at.error] == ["replay mode: not cached"]
