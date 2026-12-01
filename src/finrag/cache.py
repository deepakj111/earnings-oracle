"""Exact-match cache for model responses, stored in SQLite.

A cached response is returned only when the request is identical: same
operation, model, parameters, full input and namespace. There is no
similarity matching. A "close enough" question can need a different
answer (another company, another fiscal year), and reusing answers across
experiment configurations is what invalidated the v1 benchmark.

The namespace keeps evaluation runs apart. Repeats of the same configuration
use different namespaces, so run-to-run variance is measured rather than
hidden by cache hits.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any


def request_key(namespace: str, payload: dict[str, Any]) -> str:
    """Deterministic key for a request: SHA-256 of canonical JSON."""
    canonical = json.dumps(
        {"namespace": namespace, "payload": payload},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # WAL: a process reading the cache (a progress check, the API in replay
        # mode) never blocks a run writing to it. Under the default rollback
        # journal a reader's scan made a run's commit fail with "database is
        # locked" after Python's 5 s wait. The longer timeout covers writer vs writer.
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS responses ("
                " key TEXT PRIMARY KEY,"
                " namespace TEXT NOT NULL,"
                " value TEXT NOT NULL)"
            )
            self._conn.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM responses WHERE key = ?", (key,)).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
        value: dict[str, Any] = json.loads(row[0])
        return value

    def put(self, key: str, namespace: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses (key, namespace, value) VALUES (?, ?, ?)",
                (key, namespace, json.dumps(value, ensure_ascii=False)),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
