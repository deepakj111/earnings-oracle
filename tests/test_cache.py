from pathlib import Path

from filing_analyst.cache import ResponseCache, request_key


def test_key_is_deterministic_and_order_independent() -> None:
    a = request_key("run1", {"model": "m", "prompt": "p", "temperature": 0.0})
    b = request_key("run1", {"temperature": 0.0, "prompt": "p", "model": "m"})
    assert a == b


def test_any_change_in_request_changes_the_key() -> None:
    base = {"model": "m", "prompt": "What was NVDA revenue in FY2024?", "temperature": 0.0}
    k = request_key("run1", base)
    assert request_key("run2", base) != k
    assert request_key("run1", {**base, "prompt": "What was NVDA revenue in FY2025?"}) != k
    assert request_key("run1", {**base, "model": "m2"}) != k
    assert request_key("run1", {**base, "temperature": 0.7}) != k


def test_roundtrip_and_hit_miss_counts(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c.sqlite")
    key = request_key("ns", {"prompt": "x"})
    assert cache.get(key) is None
    cache.put(key, "ns", {"text": "answer", "input_tokens": 3})
    assert cache.get(key) == {"text": "answer", "input_tokens": 3}
    assert (cache.hits, cache.misses) == (1, 1)


def test_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    key = request_key("ns", {"prompt": "x"})
    first = ResponseCache(path)
    first.put(key, "ns", {"text": "answer"})
    first.close()
    assert ResponseCache(path).get(key) == {"text": "answer"}


def test_an_open_reader_does_not_block_a_write(tmp_path: Path) -> None:
    import sqlite3
    import time

    path = tmp_path / "c.sqlite"
    cache = ResponseCache(path)
    cache.put("k1", "ns", {"v": 1})
    reader = sqlite3.connect(str(path))
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM responses").fetchone()  # holds a read snapshot
    start = time.monotonic()
    cache.put("k2", "ns", {"v": 2})
    assert time.monotonic() - start < 1
    reader.rollback()
    assert cache.get("k2") == {"v": 2}
