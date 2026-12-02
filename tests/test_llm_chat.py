"""`LLM.chat`: a tool-calling turn is cached by its whole history (D-035). The SDK client
is a fake; the cache, the key and the message conversion run for real."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from filing_analyst.cache import ResponseCache
from filing_analyst.llm import LLM, CacheMissError

TOOLS = [
    {"name": "add", "description": "adds", "parameters": {"type": "object", "properties": {}}},
    {"name": "final_answer", "description": "ends", "parameters": {"type": "object"}},
]


class FakeModels:
    def __init__(self, parts: list[Any], finish: str = "STOP") -> None:
        self.calls: list[dict[str, Any]] = []
        self.parts, self.finish = parts, finish

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"contents": contents, "config": config})
        usage = SimpleNamespace(
            prompt_token_count=20, candidates_token_count=4, thoughts_token_count=1
        )
        cand = SimpleNamespace(content=SimpleNamespace(parts=self.parts),
                               finish_reason=SimpleNamespace(name=self.finish))  # fmt: skip
        return SimpleNamespace(candidates=[cand], usage_metadata=usage)


def call_part(name: str, args: dict[str, Any], sig: bytes | None = None) -> Any:
    return SimpleNamespace(function_call=SimpleNamespace(name=name, args=args),
                           thought_signature=sig, text=None, thought=False)  # fmt: skip


def make(
    tmp_path: Path, parts: list[Any], finish: str = "STOP", **kw: Any
) -> tuple[LLM, FakeModels]:
    models = FakeModels(parts, finish)
    llm = LLM(client=SimpleNamespace(models=models), cache=ResponseCache(tmp_path / "c.sqlite"),
              namespace="n", base_delay=0, **kw)  # fmt: skip
    return llm, models


MSGS: list[dict[str, Any]] = [{"role": "user", "text": "q"}]


def test_calls_and_signatures_are_returned_and_cached(tmp_path: Path) -> None:
    llm, models = make(tmp_path, [call_part("add", {"a": 1}, b"sig")])
    first = llm.chat(MSGS, model="m", system="s", tools=TOOLS)
    assert first.calls == [{"name": "add", "args": {"a": 1},
                            "signature": base64.b64encode(b"sig").decode()}]  # fmt: skip
    assert (first.input_tokens, first.output_tokens, first.cached) == (20, 5, False)
    again = llm.chat(MSGS, model="m", system="s", tools=TOOLS)
    assert again.cached and again.calls == first.calls and len(models.calls) == 1


def test_the_whole_history_and_the_tools_are_part_of_the_key(tmp_path: Path) -> None:
    llm, models = make(tmp_path, [call_part("add", {})])
    llm.chat(MSGS, model="m", system="s", tools=TOOLS)
    longer = [*MSGS, {"role": "model", "text": "", "calls": [{"name": "add", "args": {}}]},
              {"role": "tool", "results": [{"name": "add", "response": {"sum": 1}}]}]  # fmt: skip
    llm.chat(longer, model="m", system="s", tools=TOOLS)
    llm.chat(MSGS, model="m", system="s", tools=TOOLS[:1])
    llm.chat(MSGS, model="m", system="s", tools=TOOLS, only_tool="final_answer")
    assert len(models.calls) == 4  # four different requests, none served from another's entry


def test_history_is_sent_with_calls_and_results_in_order(tmp_path: Path) -> None:
    llm, models = make(tmp_path, [call_part("final_answer", {"answer": "x"})])
    history = [*MSGS, {"role": "model", "text": "", "calls": [
        {"name": "add", "args": {"a": 1}, "signature": base64.b64encode(b"s").decode()}]},
        {"role": "tool", "results": [{"name": "add", "response": {"sum": 1}}]}]  # fmt: skip
    llm.chat(history, model="m", system="s", tools=TOOLS, only_tool="final_answer")
    sent = models.calls[0]["contents"]
    assert [c.role for c in sent] == ["user", "model", "user"]
    assert (
        sent[1].parts[0].function_call.name == "add" and sent[1].parts[0].thought_signature == b"s"
    )
    assert sent[2].parts[0].function_response.response == {"sum": 1}
    config = models.calls[0]["config"]
    assert [d.name for d in config.tools[0].function_declarations] == ["final_answer"]


def test_a_cut_off_turn_is_not_cached(tmp_path: Path) -> None:
    llm, models = make(tmp_path, [call_part("add", {})], finish="MAX_TOKENS")
    llm.chat(MSGS, model="m", system="s", tools=TOOLS)
    llm.chat(MSGS, model="m", system="s", tools=TOOLS)
    assert len(models.calls) == 2


def test_offline_serves_only_the_cache(tmp_path: Path) -> None:
    llm, _ = make(tmp_path, [call_part("add", {})])
    llm.chat(MSGS, model="m", system="s", tools=TOOLS)
    offline = LLM(cache=llm._cache, namespace="n", offline=True)
    assert offline.chat(MSGS, model="m", system="s", tools=TOOLS).cached
    with pytest.raises(CacheMissError):
        offline.chat([{"role": "user", "text": "other"}], model="m", system="s", tools=TOOLS)
