"""Runtime settings, read from environment variables and an optional .env file.

Model IDs are pinned here and recorded with every evaluation run, so a result
can always be traced back to the exact models that produced it.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="FILING_ANALYST_", extra="ignore")

    # Uses the standard variable name that gcloud and the google-genai SDK
    # already understand, so no FILING_ANALYST_ prefix.
    gcp_project: str = Field(default="", validation_alias="GOOGLE_CLOUD_PROJECT")
    # Newer Gemini models are served only from the global endpoint, while the
    # embedding model is regional, so each gets its own location.
    generation_location: str = "global"
    embedding_location: str = "us-central1"

    generation_model: str = "gemini-3.8-flash"
    judge_model: str = "gemini-4-argon"
    # Reviews model-drafted question candidates (D-024). Deliberately neither the
    # generator nor the judge, so no model grades questions it wrote or answers.
    # gemini-4-neon was the first choice, but it returns 403 "requires an eligible paid
    # billing account" on this credits account (D-024 update, 2026-12-01).
    review_model: str = "gemini-4-hydrogen"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    data_dir: Path = Path("data")
    cache_path: Path = Path("data/cache/llm_responses.sqlite")

    # Parallel requests to Vertex AI: embedding batches in flight, and questions
    # answered at once by the eval runner. Kept low after the project's suspension
    # (likely triggered by a burst of parallel embedding calls); raise with care.
    max_concurrency: int = 2

    # Seconds before one Vertex AI request is abandoned and retried. Without it a
    # connection that drops mid-request waits forever: a run hung for an hour with
    # its sockets open and silent. Generous, since long-context calls are slow.
    request_timeout_s: int = 300

    # The API (api.py). `api_scope` picks the corpus: "all_docs" (FinanceBench's 358
    # filings) or "edgar". With `api_offline`, answers come only from the response
    # cache, so a demo runs without cloud credentials; `api_namespace` names the cache
    # namespace answers are read from and written to.
    api_scope: str = "all_docs"
    api_offline: bool = False
    api_namespace: str = "api"

    # SEC asks automated clients to identify themselves with a contact address.
    sec_user_agent: str = Field(default="", validation_alias="SEC_USER_AGENT")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
