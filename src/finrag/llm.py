"""Gemini client (Vertex AI) with retries and an exact-match response cache.

Everything that calls a model goes through this module. That gives one place
to count tokens for cost tracking, retry transient failures and cache
responses, so evaluation runs are cheap to repeat and identical inputs give
identical outputs.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors, types

from finrag.cache import ResponseCache, request_key
from finrag.config import get_settings

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int  # includes thinking tokens, which are billed as output
    cached: bool


class LLM:
    def __init__(
        self,
        client: Any | None = None,
        cache: ResponseCache | None = None,
        namespace: str = "default",
        max_retries: int = 5,
        base_delay: float = 2.0,
    ) -> None:
        self._injected_client = client
        self._clients: dict[str, Any] = {}
        self._cache = cache
        self.namespace = namespace
        self._max_retries = max_retries
        self._base_delay = base_delay

    def _client_for(self, location: str) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        if location not in self._clients:
            project = get_settings().gcp_project or None
            self._clients[location] = genai.Client(
                vertexai=True, project=project, location=location
            )
        return self._clients[location]

    def generate(
        self,
        prompt: str,
        *,
        model: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        json_schema: dict[str, Any] | None = None,
        thinking_budget: int | None = None,
    ) -> Completion:
        payload = {
            "op": "generate",
            "model": model,
            "system": system,
            "prompt": prompt,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "json_schema": json_schema,
            "thinking_budget": thinking_budget,
        }
        key = request_key(self.namespace, payload)
        if self._cache is not None and (hit := self._cache.get(key)) is not None:
            return Completion(**{**hit, "cached": True})

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        if json_schema is not None:
            config.response_mime_type = "application/json"
            config.response_json_schema = json_schema
        if thinking_budget is not None:
            config.thinking_config = types.ThinkingConfig(thinking_budget=thinking_budget)

        response = self._with_retries(
            lambda: self._client_for(get_settings().generation_location).models.generate_content(
                model=model, contents=prompt, config=config
            )
        )
        usage = response.usage_metadata
        result = Completion(
            text=response.text or "",
            model=model,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(
                (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
                if usage
                else 0
            ),
            cached=False,
        )
        if self._cache is not None:
            stored = {k: v for k, v in result.__dict__.items() if k != "cached"}
            self._cache.put(key, self.namespace, stored)
        return result

    def embed(
        self,
        texts: list[str],
        *,
        model: str,
        task_type: str,
        dim: int | None = None,
        batch_size: int = 100,
    ) -> list[list[float]]:
        """Embed texts, caching each one individually.

        Per-text caching means re-indexing after a chunking change only pays
        for chunks whose text actually changed.
        """
        vectors: list[list[float] | None] = [None] * len(texts)
        keys = [
            request_key(
                self.namespace,
                {"op": "embed", "model": model, "task": task_type, "dim": dim, "text": t},
            )
            for t in texts
        ]
        todo: list[int] = []
        for i, key in enumerate(keys):
            hit = self._cache.get(key) if self._cache is not None else None
            if hit is not None:
                vectors[i] = hit["vector"]
            else:
                todo.append(i)

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=dim)
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            response = self._with_retries(
                lambda batch=batch: self._client_for(
                    get_settings().embedding_location
                ).models.embed_content(
                    model=model, contents=[texts[i] for i in batch], config=config
                )
            )
            for i, emb in zip(batch, response.embeddings, strict=True):
                vectors[i] = list(emb.values)
                if self._cache is not None:
                    self._cache.put(keys[i], self.namespace, {"vector": vectors[i]})

        result = [v for v in vectors if v is not None]
        if len(result) != len(texts):
            raise RuntimeError(f"embedding returned {len(result)} vectors for {len(texts)} texts")
        return result

    def _with_retries(self, call: Any) -> Any:
        for attempt in range(self._max_retries + 1):
            try:
                return call()
            except errors.APIError as exc:
                if exc.code not in _RETRYABLE_STATUS or attempt == self._max_retries:
                    raise
                delay = self._base_delay * 2**attempt * (0.5 + random.random())  # noqa: S311 (retry jitter)
                time.sleep(delay)
        raise AssertionError("unreachable")
