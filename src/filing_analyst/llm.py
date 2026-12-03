"""Gemini client (Vertex AI) with retries and an exact-match response cache.

Everything that calls a model goes through this module. That gives one place
to count tokens for cost tracking, retry transient failures and cache
responses, so evaluation runs are cheap to repeat and identical inputs give
identical outputs.
"""

from __future__ import annotations

import base64
import importlib
import logging
import random
import threading
import time
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors, types

from filing_analyst.cache import ResponseCache, request_key
from filing_analyst.config import get_settings

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _transport_errors() -> tuple[type[BaseException], ...]:
    """Timeouts and dropped connections, from whichever HTTP library the SDK uses."""
    found: list[type[BaseException]] = []
    for module, names in (("httpx", ("TransportError",)), ("httpx2", ("TransportError",)),
                          ("requests", ("ConnectionError", "Timeout"))):  # fmt: skip
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        found += [getattr(mod, n) if module != "requests" else getattr(mod.exceptions, n)
                  for n in names]  # fmt: skip
    return tuple(found)


_RETRYABLE_ERRORS: tuple[type[BaseException], ...] = (errors.APIError, *_transport_errors())
NO_RESPONSE = 0  # key in LLM.retries for a timeout or dropped connection
logger = logging.getLogger(__name__)


def _estimate_tokens(text: str) -> int:
    # Filings are number-heavy, which tokenizes to more tokens per character
    # than prose; 3 characters per token is a deliberately high estimate.
    return len(text) // 3 + 1


def _pack(vector: list[float]) -> str:
    return base64.b64encode(array("f", vector).tobytes()).decode("ascii")


def _unpack(packed: str) -> list[float]:
    return array("f", base64.b64decode(packed)).tolist()


class CacheMissError(RuntimeError):
    """Raised in offline mode when a request isn't in the cache."""


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int  # includes thinking tokens, which are billed as output
    cached: bool
    # Fields added later have defaults, so entries cached before them still load.
    finish_reason: str = ""  # e.g. "STOP", "MAX_TOKENS"; "" when the SDK gave none
    latency_s: float | None = None  # wall time of the API call that produced it


@dataclass(frozen=True)
class Step:
    """One model turn in a tool-calling conversation (`LLM.chat`)."""

    text: str
    # {"name", "args"} per call, plus "signature" (base64) when the model attached a
    # thought signature, which it must be given back with the call on the next turn.
    calls: list[dict[str, Any]]
    model: str
    input_tokens: int
    output_tokens: int
    cached: bool
    finish_reason: str = ""
    latency_s: float | None = None


def _contents(messages: list[dict[str, Any]]) -> list[Any]:
    """Messages as plain dicts -> SDK contents. Roles: "user" (text), "model" (text and
    calls) and "tool" (results, one per call of the model turn before it)."""
    out = []
    for m in messages:
        if m["role"] == "user":
            out.append(types.Content(role="user", parts=[types.Part(text=m["text"])]))
        elif m["role"] == "model":
            parts = [types.Part(text=m["text"])] if m.get("text") else []
            for c in m.get("calls", []):
                sig = base64.b64decode(c["signature"]) if c.get("signature") else None
                parts.append(types.Part(
                    function_call=types.FunctionCall(name=c["name"], args=c["args"]),
                    thought_signature=sig,
                ))  # fmt: skip
            out.append(types.Content(role="model", parts=parts))
        else:
            parts = [types.Part.from_function_response(name=r["name"], response=r["response"])
                     for r in m["results"]]  # fmt: skip
            out.append(types.Content(role="user", parts=parts))
    return out


def _parse_step(response: Any) -> tuple[str, list[dict[str, Any]]]:
    candidates = getattr(response, "candidates", None) or []
    content = getattr(candidates[0], "content", None) if candidates else None
    text, calls = [], []
    for part in getattr(content, "parts", None) or []:
        if getattr(part, "function_call", None) is not None:
            fc = part.function_call
            call: dict[str, Any] = {"name": fc.name, "args": dict(fc.args or {})}
            if getattr(part, "thought_signature", None):
                call["signature"] = base64.b64encode(part.thought_signature).decode()
            calls.append(call)
        elif getattr(part, "text", None) and not getattr(part, "thought", False):
            text.append(part.text)
    return "".join(text), calls


def _finish_reason(response: Any) -> str:
    candidates = getattr(response, "candidates", None) or []
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    if reason is None:
        return ""
    return str(getattr(reason, "name", reason))


class LLM:
    def __init__(
        self,
        client: Any | None = None,
        cache: ResponseCache | None = None,
        namespace: str = "default",
        max_retries: int = 5,
        base_delay: float = 2.0,
        offline: bool = False,
    ) -> None:
        self._injected_client = client
        self._clients: dict[str, Any] = {}
        self._clients_lock = threading.Lock()
        self._cache = cache
        self.namespace = namespace
        self.offline = offline  # serve only from the cache; never call the API
        self._max_retries = max_retries
        self._base_delay = base_delay
        self.embedded_chars = 0  # characters actually sent for embedding (cache misses)
        self.retries: dict[int, int] = {}  # HTTP status -> retries, e.g. 429 rate limits
        self._counts_lock = threading.Lock()  # retries and embedded_chars change across threads

    def _client_for(self, location: str) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        # Locked so concurrent threads can't each create a client: the one
        # that loses the race would be garbage-collected (and closed) while
        # its thread is still using it.
        with self._clients_lock:
            if location not in self._clients:
                project = get_settings().gcp_project or None
                timeout_ms = get_settings().request_timeout_s * 1000
                self._clients[location] = genai.Client(
                    vertexai=True, project=project, location=location,
                    http_options=types.HttpOptions(timeout=timeout_ms),
                )  # fmt: skip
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
        if self.offline:
            raise CacheMissError(f"offline: no cached response for {model} ({self.namespace})")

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

        started = time.perf_counter()
        response = self._with_retries(
            lambda: self._client_for(get_settings().generation_location).models.generate_content(
                model=model, contents=prompt, config=config
            )
        )
        latency_s = round(time.perf_counter() - started, 3)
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
            finish_reason=_finish_reason(response),
            latency_s=latency_s,
        )
        # An empty or cut-off reply (thinking used the output budget, a safety block, a
        # reply truncated mid-JSON at MAX_TOKENS) is never cached: a cached failure would
        # come back on every re-run, even with the cause fixed.
        if self._cache is not None and result.text and result.finish_reason in ("", "STOP"):
            stored = {k: v for k, v in result.__dict__.items() if k != "cached"}
            self._cache.put(key, self.namespace, stored)
        return result

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        system: str,
        tools: list[dict[str, Any]],
        only_tool: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        thinking_budget: int | None = None,
    ) -> Step:
        """One turn of a conversation in which the model may call `tools` (name,
        description and JSON-schema parameters each). With `only_tool`, it must call that
        one. The cache key is the whole history plus the declarations, so a run whose
        tool results are the same replays exactly."""
        payload = {
            "op": "chat", "model": model, "system": system, "messages": messages,
            "tools": tools, "only_tool": only_tool, "temperature": temperature,
            "max_output_tokens": max_output_tokens, "thinking_budget": thinking_budget,
        }  # fmt: skip
        key = request_key(self.namespace, payload)
        if self._cache is not None and (hit := self._cache.get(key)) is not None:
            return Step(**{**hit, "cached": True})
        if self.offline:
            raise CacheMissError(f"offline: no cached response for {model} ({self.namespace})")

        declared = [t for t in tools if only_tool is None or t["name"] == only_tool]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            tools=[types.Tool(function_declarations=[
                types.FunctionDeclaration(
                    name=t["name"], description=t["description"],
                    parameters_json_schema=t["parameters"],
                ) for t in declared
            ])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )  # fmt: skip
        if only_tool is not None:
            config.tool_config = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.ANY, allowed_function_names=[only_tool]
                )
            )
        if thinking_budget is not None:
            config.thinking_config = types.ThinkingConfig(thinking_budget=thinking_budget)

        started = time.perf_counter()
        response = self._with_retries(
            lambda: self._client_for(get_settings().generation_location).models.generate_content(
                model=model, contents=_contents(messages), config=config
            )
        )
        latency_s = round(time.perf_counter() - started, 3)
        usage = response.usage_metadata
        text, calls = _parse_step(response)
        result = Step(
            text=text,
            calls=calls,
            model=model,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(
                (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
                if usage
                else 0
            ),
            cached=False,
            finish_reason=_finish_reason(response),
            latency_s=latency_s,
        )
        if self._cache is not None and (text or calls) and result.finish_reason in ("", "STOP"):
            self._cache.put(
                key, self.namespace, {k: v for k, v in result.__dict__.items() if k != "cached"}
            )
        return result

    def embed(
        self,
        texts: list[str],
        *,
        model: str,
        task_type: str,
        dim: int | None = None,
        max_batch_texts: int = 250,
        max_batch_tokens: int = 18_000,
        workers: int | None = None,
    ) -> list[list[float]]:
        """Embed texts, caching each one individually.

        Requests are packed up to Vertex's per-request limits (250 texts,
        20k tokens; tokens estimated conservatively from characters) and sent
        `workers` at a time (default: settings.max_concurrency). Per-text caching
        means re-indexing after a chunking change only pays for chunks whose text
        actually changed.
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
                vectors[i] = _unpack(hit["vector"])
            else:
                todo.append(i)

        if todo and self.offline:
            raise CacheMissError(f"offline: {len(todo)} texts not in the embedding cache")
        if not todo:
            # Everything was cached: don't create a client, which looks up credentials
            # and a project (slow, and failing outright where there are none).
            return [v for v in vectors if v is not None]
        batches: list[list[int]] = []
        current: list[int] = []
        current_tokens = 0
        for i in todo:
            tokens = _estimate_tokens(texts[i])
            if current and (
                len(current) >= max_batch_texts or current_tokens + tokens > max_batch_tokens
            ):
                batches.append(current)
                current, current_tokens = [], 0
            current.append(i)
            current_tokens += tokens
        if current:
            batches.append(current)
        with self._counts_lock:
            self.embedded_chars += sum(len(texts[i]) for i in todo)

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=dim)
        client = self._client_for(get_settings().embedding_location)

        def run(batch: list[int]) -> tuple[list[int], list[list[float]]]:
            response = self._with_retries(
                lambda: client.models.embed_content(
                    model=model, contents=[texts[i] for i in batch], config=config
                )
            )
            return batch, [list(e.values) for e in response.embeddings]

        # Each batch is cached as soon as it finishes, so one failed batch doesn't
        # throw away the batches that completed after it (they were paid for).
        failure: BaseException | None = None
        with ThreadPoolExecutor(max_workers=workers or get_settings().max_concurrency) as pool:
            for future in as_completed([pool.submit(run, b) for b in batches]):
                try:
                    batch, batch_vectors = future.result()
                except Exception as exc:
                    failure = failure or exc
                    continue
                for i, vector in zip(batch, batch_vectors, strict=True):
                    vectors[i] = vector
                    if self._cache is not None:
                        self._cache.put(keys[i], self.namespace, {"vector": _pack(vector)})
        if failure is not None:
            raise failure

        result = [v for v in vectors if v is not None]
        if len(result) != len(texts):
            raise RuntimeError(f"embedding returned {len(result)} vectors for {len(texts)} texts")
        return result

    def _with_retries(self, call: Any) -> Any:
        for attempt in range(self._max_retries + 1):
            try:
                return call()
            except _RETRYABLE_ERRORS as exc:
                code = exc.code if isinstance(exc, errors.APIError) else NO_RESPONSE
                if code not in _RETRYABLE_STATUS | {NO_RESPONSE} or attempt == self._max_retries:
                    raise
                with self._counts_lock:
                    self.retries[code] = self.retries.get(code, 0) + 1
                reason = f"HTTP {code}" if code else type(exc).__name__
                logger.warning("retrying after %s (attempt %d)", reason, attempt + 1)
                delay = self._base_delay * 2**attempt * (0.5 + random.random())  # noqa: S311 (retry jitter)
                time.sleep(delay)
        raise AssertionError("unreachable")
