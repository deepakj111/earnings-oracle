"""HTTP API over the evaluated pipeline.

    uv run uvicorn filing_analyst.api:app --port 8000

- POST /ask    {"question": "..."} -> the answer, whether the filings support
               one, and each cited excerpt with its filing and page
- GET  /health the corpus loaded, and whether the service is in replay mode

The service is stateless: no sessions, nothing stored about callers, and a
read-only index loaded once at startup. Any number of instances can run
behind a load balancer. It has no authentication; it is meant to run
locally or behind a gateway that adds it.

Settings come from the environment (config.py):
- FILING_ANALYST_API_SCOPE: the corpus, "all_docs" (FinanceBench) or "edgar"
- FILING_ANALYST_API_OFFLINE: replay mode. Answers come only from the response
  cache, so the demo runs with no cloud credentials, and a question never
  asked before gets a 503.
- FILING_ANALYST_API_NAMESPACE: the cache namespace for answers. Pointing it at an
  eval run's namespace (e.g. answers:fb_dev_arms:rag_w4000_abbrev:r0) replays
  that run's answers, since the API builds the same prompts. Only the main
  setting replays: the API doesn't take an arm run's options.

Live requests reach Vertex AI at most `max_concurrency` at a time per
process, the same cap the eval runs use (D-028); a request that can't start
within a minute gets a 503. Replay requests never call out, so they aren't capped.
In live mode every answer is also written to the response cache.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, HTTPException
from google.genai import errors
from pydantic import BaseModel, Field, StringConstraints

from filing_analyst.cache import ResponseCache
from filing_analyst.config import get_settings
from filing_analyst.llm import LLM, CacheMissError
from filing_analyst.pipeline import Pipeline, Retriever

logger = logging.getLogger("filing_analyst.api")


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3,
                                               max_length=1000)]  # fmt: skip


class Citation(BaseModel):
    excerpt: int = Field(description="the excerpt number the answer cites")
    doc_name: str
    company: str
    page: int = Field(description="1-based page in the filing")
    text: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool = Field(description="false when the filings don't support an answer")
    parse_failed: bool = Field(
        description="the model's reply wasn't the expected JSON; `answer` is its raw text"
    )
    citations: list[Citation]
    filings_searched: list[str] | None = Field(description="null when routing kept every filing")
    excerpts: int
    context_words: int
    model: str
    timings_ms: dict[str, float]


class Health(BaseModel):
    status: str
    scope: str
    filings: int
    chunks: int
    replay: bool


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    s = get_settings()
    cache = ResponseCache(s.cache_path)
    embed_llm = LLM(cache=cache, namespace="embeddings", offline=s.api_offline)
    gen_llm = LLM(cache=cache, namespace=s.api_namespace, offline=s.api_offline)
    # build=False: a missing index is an error, never a full-corpus embedding job.
    return Pipeline(Retriever(embed_llm, s.api_scope, build=False), gen_llm)


PipelineDep = Annotated[Pipeline, Depends(get_pipeline)]
LIVE_SLOT_WAIT_S = 60.0


@lru_cache(maxsize=1)
def live_slots() -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(get_settings().max_concurrency)


def configure_logging() -> None:
    """uvicorn sets up only its own loggers; without a handler, request lines are dropped."""
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    get_pipeline().retriever.load()  # fail at startup, not on the first request
    yield


app = FastAPI(title="filing-analyst", version="0.2.0", lifespan=lifespan)


@app.get("/health")
def health(pipeline: PipelineDep) -> Health:
    index, _ = pipeline.retriever.load()
    return Health(
        status="ok",
        scope=pipeline.retriever.scope,
        filings=len(index.doc_names),
        chunks=len(index.chunks),
        replay=pipeline.gen_llm.offline,
    )


@app.post("/ask")
def ask(request: AskRequest, pipeline: PipelineDep) -> AskResponse:
    live = not pipeline.gen_llm.offline
    if live and not live_slots().acquire(timeout=LIVE_SLOT_WAIT_S):
        raise HTTPException(503, "busy: too many requests in progress; try again")
    try:
        result = pipeline.ask(request.question)
    except CacheMissError as exc:
        raise HTTPException(
            503, "replay mode: only questions already in the response cache can be answered"
        ) from exc
    except errors.APIError as exc:
        logger.warning("model provider error: %s", exc)
        raise HTTPException(502, "the model provider returned an error; try again") from exc
    except httpx.TimeoutException as exc:
        logger.warning("model provider timed out: %s", type(exc).__name__)
        raise HTTPException(504, "the model provider timed out; try again") from exc
    except httpx.TransportError as exc:
        logger.warning("model provider connection failed: %s", type(exc).__name__)
        raise HTTPException(502, "could not reach the model provider; try again") from exc
    finally:
        if live:
            live_slots().release()
    answer = result.answer
    excerpts = result.excerpts
    citations = [
        Citation(
            excerpt=n,
            doc_name=excerpts[n - 1].doc_name,
            company=excerpts[n - 1].company,
            page=excerpts[n - 1].page + 1,
            text=excerpts[n - 1].text,
        )
        for n in answer.citations
    ]
    # Lengths and timings only: question text is not logged.
    logger.info(
        "ask chars=%d excerpts=%d cited=%d answerable=%s retrieve_ms=%.0f generate_ms=%.0f",
        len(request.question), len(excerpts), len(citations), answer.answerable,
        result.timings_ms["retrieve"], result.timings_ms["generate"],
    )  # fmt: skip
    return AskResponse(
        answer=answer.text,
        answerable=answer.answerable,
        parse_failed=answer.parse_failed,
        citations=citations,
        filings_searched=sorted(result.filings) if result.filings is not None else None,
        excerpts=len(excerpts),
        context_words=sum(len(e.text.split()) for e in excerpts),
        model=pipeline.model,
        timings_ms=result.timings_ms,
    )
