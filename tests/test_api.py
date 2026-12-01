"""The HTTP API: request validation, the response shape and error mapping.

The pipeline is the real one with a stub retriever and a fake model client,
so answer parsing and citation mapping run as in production.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from filing_analyst import api
from filing_analyst.generate.answer import Excerpt
from filing_analyst.llm import LLM, CacheMissError
from filing_analyst.pipeline import Pipeline, Retrieval

EXCERPTS = [
    Excerpt("3M_2018_10K", "3M", 59, "Purchases of property, plant and equipment (1,577)"),
    Excerpt("3M_2018_10K", "3M", 60, "Dividends paid (3,193)"),
]


class StubRetriever:
    scope = "all_docs"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.questions: list[tuple[str, str | None]] = []

    def load(self) -> tuple[Any, Any]:
        return SimpleNamespace(doc_names=["3M_2018_10K"], chunks=[1, 2, 3]), None

    def retrieve(self, question: str, word_budget: int, query: str | None = None) -> Retrieval:
        if self.error:
            raise self.error
        self.questions.append((question, query))
        return Retrieval(EXCERPTS, {"3M_2018_10K", "3M_2017_10K"})


class FakeModels:
    def __init__(self, reply: dict[str, Any] | Exception) -> None:
        self.reply = reply

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        if isinstance(self.reply, Exception):
            raise self.reply
        usage = SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5, thoughts_token_count=0
        )
        return SimpleNamespace(text=json.dumps(self.reply), usage_metadata=usage)


def client(
    reply: dict[str, Any] | Exception, retriever: StubRetriever | None = None, **kw: Any
) -> TestClient:
    llm = LLM(client=SimpleNamespace(models=FakeModels(reply)), max_retries=0)
    pipeline = Pipeline(retriever or StubRetriever(), llm, model="gen", **kw)  # type: ignore[arg-type]
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipeline
    return TestClient(api.app)  # not entered as a context: no startup index load


@pytest.fixture(autouse=True)
def _reset() -> Any:
    yield
    api.app.dependency_overrides.clear()


def test_ask_returns_the_answer_with_cited_pages() -> None:
    c = client({"answer": "Capex was $1,577 million [1].", "citations": [1, 9], "answerable": True})
    r = c.post("/ask", json={"question": "What was 3M's FY2018 capex?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Capex was $1,577 million [1]."
    assert body["citations"] == [  # excerpt 9 doesn't exist and is dropped
        {"excerpt": 1, "doc_name": "3M_2018_10K", "company": "3M", "page": 60,
         "text": "Purchases of property, plant and equipment (1,577)"}
    ]  # fmt: skip
    assert body["filings_searched"] == ["3M_2017_10K", "3M_2018_10K"]
    assert (body["excerpts"], body["context_words"], body["model"]) == (2, 10, "gen")
    assert set(body["timings_ms"]) == {"retrieve", "generate"}


def test_a_decline_is_a_normal_answer() -> None:
    c = client({"answer": "The excerpts don't say.", "citations": [], "answerable": False})
    body = c.post("/ask", json={"question": "What was 3M's FY2031 capex?"}).json()
    assert body["answerable"] is False and body["citations"] == []


def test_the_api_applies_the_pipeline_options() -> None:
    retriever = StubRetriever()
    c = client({"answer": "x", "citations": [], "answerable": True}, retriever,
               expand_abbreviations=True)  # fmt: skip
    c.post("/ask", json={"question": "What was COGS?"})
    assert retriever.questions == [("What was COGS?", "What was COGS (cost of goods sold)?")]


@pytest.mark.parametrize("question", ["", "ab", "   ", "  a  ", "x" * 1001])
def test_questions_are_validated(question: str) -> None:
    c = client({"answer": "x", "citations": [], "answerable": True})
    assert c.post("/ask", json={"question": question}).status_code == 422
    assert c.post("/ask", json={}).status_code == 422


def test_a_cache_miss_in_replay_mode_is_a_503() -> None:
    c = client({"answer": "x", "citations": [], "answerable": True},
               StubRetriever(CacheMissError("not cached")))  # fmt: skip
    r = c.post("/ask", json={"question": "Never asked before?"})
    assert r.status_code == 503 and "replay mode" in r.json()["detail"]


def test_a_provider_error_is_a_502() -> None:
    c = client(errors.APIError(400, {"error": {"message": "bad"}}))
    r = c.post("/ask", json={"question": "What was 3M's FY2018 capex?"})
    assert r.status_code == 502


def test_a_provider_timeout_is_a_504_and_frees_its_slot() -> None:
    c = client(httpx.ReadTimeout("slow"))
    for _ in range(api.get_settings().max_concurrency + 1):  # a leaked slot would block
        assert c.post("/ask", json={"question": "What was 3M's capex?"}).status_code == 504


def test_an_unparsed_reply_is_flagged() -> None:
    llm = LLM(client=SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kw: SimpleNamespace(
            text="not json [1]", usage_metadata=None)
    )), max_retries=0)  # fmt: skip
    pipeline = Pipeline(StubRetriever(), llm, model="gen")  # type: ignore[arg-type]
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipeline
    body = TestClient(api.app).post("/ask", json={"question": "What was 3M's capex?"}).json()
    assert body["parse_failed"] is True and body["answer"] == "not json [1]"
    assert [c["excerpt"] for c in body["citations"]] == [1]


def test_health_reports_the_loaded_corpus() -> None:
    c = client({"answer": "x", "citations": [], "answerable": True})
    assert c.get("/health").json() == {
        "status": "ok", "scope": "all_docs", "filings": 1, "chunks": 3, "replay": False,
    }  # fmt: skip


def test_replay_check_compares_answer_pages_and_context() -> None:
    from filing_analyst.evals.api_replay import compare

    row = {"answer": "A", "cited_pages": [["3M_2018_10K", 59]], "context_words": 10}
    body = {"answer": "A", "citations": [{"doc_name": "3M_2018_10K", "page": 60}],
            "context_words": 10}  # fmt: skip
    assert compare(row, body) == []
    assert compare(row, {**body, "answer": "B", "context_words": 11}) == [
        "answer", "context_words",
    ]  # fmt: skip
    off_by_one = {**body, "citations": [{"doc_name": "3M_2018_10K", "page": 59}]}
    assert compare(row, off_by_one) == ["cited_pages"]


def test_requests_are_logged_without_the_question(capsys: pytest.CaptureFixture[str]) -> None:
    api.configure_logging()
    c = client({"answer": "x", "citations": [1], "answerable": True})
    c.post("/ask", json={"question": "What was 3M's FY2018 capex?"})
    err = capsys.readouterr().err
    assert "ask chars=27 excerpts=2 cited=1 answerable=True" in err
    assert "capex" not in err
