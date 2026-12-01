"""Tests for the LLM wrapper.

The Gemini SDK client is replaced by a small fake (it's an external service).
The project's own cache and retry logic run for real.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors

from filing_analyst.cache import ResponseCache
from filing_analyst.config import get_settings
from filing_analyst.llm import LLM, CacheMissError


class FakeModels:
    def __init__(self, failures: list[int | Exception] | None = None) -> None:
        self.generate_calls: list[dict[str, Any]] = []
        self.embed_calls: list[list[str]] = []
        self._failures = list(failures or [])

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.generate_calls.append({"model": model, "contents": contents, "config": config})
        if self._failures:
            failure = self._failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            raise errors.APIError(failure, {"error": {"message": "fake"}})
        usage = SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5, thoughts_token_count=7
        )
        return SimpleNamespace(text=f"answer to: {contents}", usage_metadata=usage)

    def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
        self.embed_calls.append(list(contents))
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[float(len(t)), 1.0]) for t in contents]
        )


def make_llm(tmp_path: Path, namespace: str = "run1", **kwargs: Any) -> tuple[LLM, FakeModels]:
    models = FakeModels(kwargs.pop("failures", None))
    client = SimpleNamespace(models=models)
    cache = ResponseCache(tmp_path / "cache.sqlite")
    return LLM(client=client, cache=cache, namespace=namespace, base_delay=0, **kwargs), models


def test_generate_counts_thinking_tokens_as_output(tmp_path: Path) -> None:
    llm, _ = make_llm(tmp_path)
    out = llm.generate("q", model="m")
    assert (out.input_tokens, out.output_tokens, out.cached) == (10, 12, False)


def test_identical_request_is_served_from_cache(tmp_path: Path) -> None:
    llm, models = make_llm(tmp_path)
    first = llm.generate("q", model="m")
    second = llm.generate("q", model="m")
    assert len(models.generate_calls) == 1
    assert second.cached and second.text == first.text


def test_different_prompt_or_namespace_is_not_served_from_cache(tmp_path: Path) -> None:
    llm, models = make_llm(tmp_path)
    llm.generate("q1", model="m")
    llm.generate("q2", model="m")
    llm.namespace = "run2"
    llm.generate("q1", model="m")
    assert len(models.generate_calls) == 3


def test_retries_transient_errors_then_succeeds(tmp_path: Path) -> None:
    llm, models = make_llm(tmp_path, failures=[503, 429])
    assert llm.generate("q", model="m").text == "answer to: q"
    assert len(models.generate_calls) == 3


def test_does_not_retry_client_errors(tmp_path: Path) -> None:
    llm, models = make_llm(tmp_path, failures=[400])
    with pytest.raises(errors.APIError):
        llm.generate("q", model="m")
    assert len(models.generate_calls) == 1


def test_embed_caches_per_text_and_preserves_order(tmp_path: Path) -> None:
    llm, models = make_llm(tmp_path)
    llm.embed(["a", "bb"], model="e", task_type="RETRIEVAL_DOCUMENT")
    vectors = llm.embed(["bb", "ccc", "a"], model="e", task_type="RETRIEVAL_DOCUMENT")
    assert models.embed_calls == [["a", "bb"], ["ccc"]]
    assert [v[0] for v in vectors] == [2.0, 3.0, 1.0]


def test_embed_splits_batches_by_estimated_tokens(tmp_path: Path) -> None:
    llm, models = make_llm(tmp_path)
    texts = ["x" * 300, "y" * 300, "z" * 300]  # ~100 estimated tokens each
    llm.embed(texts, model="e", task_type="RETRIEVAL_DOCUMENT", max_batch_tokens=250, workers=1)
    assert [len(call) for call in models.embed_calls] == [2, 1]


def test_cached_vectors_survive_the_round_trip(tmp_path: Path) -> None:
    llm, models = make_llm(tmp_path)
    first = llm.embed(["abcd"], model="e", task_type="RETRIEVAL_QUERY")
    second = llm.embed(["abcd"], model="e", task_type="RETRIEVAL_QUERY")
    assert first == second == [[4.0, 1.0]]
    assert len(models.embed_calls) == 1


@pytest.mark.live
def test_live_vertex_smoke() -> None:
    """One tiny real call per model type. Run manually: pytest -m live"""
    s = get_settings()
    llm = LLM()
    out = llm.generate("Reply with the single word: ok", model=s.generation_model)
    assert out.text.strip() and out.input_tokens > 0
    [vec] = llm.embed(
        ["revenue"], model=s.embedding_model, task_type="RETRIEVAL_QUERY", dim=s.embedding_dim
    )
    assert len(vec) == s.embedding_dim


def test_retries_are_counted_by_status(tmp_path: Path) -> None:
    llm, _ = make_llm(tmp_path, failures=[429, 429, 503])
    llm.generate("q", model="m")
    assert llm.retries == {429: 2, 503: 1}


def test_offline_serves_cache_and_refuses_misses(tmp_path: Path) -> None:
    from filing_analyst.llm import CacheMissError

    llm, models = make_llm(tmp_path)
    llm.generate("q", model="m")
    llm.embed(["a"], model="e", task_type="RETRIEVAL_QUERY")
    llm.offline = True
    assert llm.generate("q", model="m").cached
    assert llm.embed(["a"], model="e", task_type="RETRIEVAL_QUERY") == [[1.0, 1.0]]
    with pytest.raises(CacheMissError):
        llm.generate("new question", model="m")
    with pytest.raises(CacheMissError):
        llm.embed(["b"], model="e", task_type="RETRIEVAL_QUERY")
    assert len(models.generate_calls) == 1 and len(models.embed_calls) == 1


def test_cached_calls_never_create_a_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replay mode runs with no credentials: creating a client there is slow or fails."""
    llm, _ = make_llm(tmp_path)
    llm.generate("q", model="m")
    llm.embed(["a"], model="e", task_type="RETRIEVAL_QUERY")
    fresh = LLM(cache=ResponseCache(tmp_path / "cache.sqlite"), namespace="run1", offline=True)

    def no_client(location: str) -> Any:
        raise AssertionError("a client was created for a cached call")

    monkeypatch.setattr(fresh, "_client_for", no_client)
    assert fresh.generate("q", model="m").cached
    assert fresh.embed(["a"], model="e", task_type="RETRIEVAL_QUERY") == [[1.0, 1.0]]


def test_embedding_concurrency_defaults_to_the_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import filing_analyst.llm as llm_module

    seen: list[int] = []
    real = llm_module.ThreadPoolExecutor

    def recording(max_workers: int) -> Any:
        seen.append(max_workers)
        return real(max_workers=max_workers)

    monkeypatch.setattr(llm_module, "ThreadPoolExecutor", recording)
    llm, _ = make_llm(tmp_path)
    llm.embed(["a"], model="e", task_type="RETRIEVAL_QUERY")
    llm.embed(["b"], model="e", task_type="RETRIEVAL_QUERY", workers=1)
    assert seen == [get_settings().max_concurrency, 1] and seen[0] == 2


def test_empty_replies_are_not_cached(tmp_path: Path) -> None:
    llm, models = make_llm(tmp_path)
    models.generate_content = lambda **kw: SimpleNamespace(  # type: ignore[method-assign]
        text="", usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=0, thoughts_token_count=1024
        ),
    )  # fmt: skip
    assert llm.generate("q", model="m").text == ""
    llm.offline = True
    with pytest.raises(CacheMissError):
        llm.generate("q", model="m")


def test_cut_off_replies_are_not_cached(tmp_path: Path) -> None:
    """A reply truncated at MAX_TOKENS would otherwise replay its broken JSON forever."""
    llm, models = make_llm(tmp_path)
    usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=8, thoughts_token_count=0)

    def reply(reason: str) -> Any:
        finish = SimpleNamespace(name=reason)
        return lambda **kw: SimpleNamespace(
            text='{"answer": "cut of', usage_metadata=usage,
            candidates=[SimpleNamespace(finish_reason=finish)],
        )  # fmt: skip

    models.generate_content = reply("MAX_TOKENS")  # type: ignore[method-assign]
    first = llm.generate("q", model="m")
    assert first.finish_reason == "MAX_TOKENS" and first.latency_s is not None
    llm.offline = True
    with pytest.raises(CacheMissError):
        llm.generate("q", model="m")
    llm.offline = False
    models.generate_content = reply("STOP")  # type: ignore[method-assign]
    llm.generate("q", model="m")
    llm.offline = True
    replayed = llm.generate("q", model="m")
    assert replayed.cached and replayed.finish_reason == "STOP"


def test_entries_cached_before_new_fields_still_load(tmp_path: Path) -> None:
    llm, _ = make_llm(tmp_path)
    llm.generate("q", model="m")
    assert llm._cache is not None
    with llm._cache._lock, llm._cache._conn as conn:  # strip the fields added later
        rows = conn.execute("SELECT key, value FROM responses").fetchall()
        for key, value in rows:
            old = {k: v for k, v in json.loads(value).items()
                   if k not in ("finish_reason", "latency_s")}  # fmt: skip
            conn.execute("UPDATE responses SET value = ? WHERE key = ?", (json.dumps(old), key))
    llm.offline = True
    hit = llm.generate("q", model="m")
    assert hit.cached and hit.finish_reason == "" and hit.latency_s is None


def test_a_failed_embedding_batch_keeps_the_others(tmp_path: Path) -> None:
    llm, models = make_llm(tmp_path)
    real = models.embed_content

    def flaky(**kw: Any) -> Any:
        if "bad" in kw["contents"]:
            raise errors.ClientError(400, {"error": {"message": "bad input"}})
        return real(**kw)

    models.embed_content = flaky  # type: ignore[method-assign]
    with pytest.raises(errors.ClientError):
        llm.embed(["bad", "good"], model="e", task_type="RETRIEVAL_QUERY", max_batch_texts=1)
    llm.offline = True
    assert llm.embed(["good"], model="e", task_type="RETRIEVAL_QUERY") == [[4.0, 1.0]]


def test_timeouts_and_dropped_connections_are_retried(tmp_path: Path) -> None:
    import httpx

    llm, models = make_llm(
        tmp_path, failures=[httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("dropped")]
    )
    assert llm.generate("q", model="m").text == "answer to: q"
    assert len(models.generate_calls) == 3
    assert llm.retries == {0: 2}


def test_real_client_is_created_with_a_request_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    from filing_analyst import llm as llm_module

    created: list[dict[str, Any]] = []
    monkeypatch.setattr(llm_module.genai, "Client", lambda **kw: created.append(kw) or object())
    LLM()._client_for("us-central1")
    assert created[0]["http_options"].timeout == get_settings().request_timeout_s * 1000
