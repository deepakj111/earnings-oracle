"""Check that the API is the evaluated system: replay an eval run through it.

    python -m finrag.evals.api_replay fb_dev_answers rag_w4000

Starts the API in-process in replay mode, reading answers from the run's
cache namespace (answers:<config>:<run>:r0). It sends every question of that
run to POST /ask, and compares the answer text, the cited pages and the
context size with the run's answers.jsonl. A cached answer is served only
for a byte-identical prompt, so a match means the API built the same context
and prompt as the eval. Writes evals/results/api/replay_<config>_<run>.json
and fails if any question differs. Needs no API access; FinanceBench runs
only (the API's default corpus).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

RESULTS = Path("evals/results/answers")
OUT_DIR = Path("evals/results/api")


def compare(row: dict[str, Any], body: dict[str, Any]) -> list[str]:
    """Fields where the API's response differs from the eval's record."""
    diffs = []
    if body["answer"] != row["answer"]:
        diffs.append("answer")
    pages = [[c["doc_name"], c["page"] - 1] for c in body["citations"]]  # API pages are 1-based
    if pages != [list(p) for p in row["cited_pages"]]:
        diffs.append("cited_pages")
    if body["context_words"] != row["context_words"]:
        diffs.append("context_words")
    return diffs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("run")
    args = parser.parse_args()
    os.environ["FINRAG_API_OFFLINE"] = "true"
    os.environ["FINRAG_API_NAMESPACE"] = f"answers:{args.config}:{args.run}:r0"

    from fastapi.testclient import TestClient

    from finrag import api
    from finrag.config import get_settings

    get_settings.cache_clear()
    api.get_pipeline.cache_clear()
    lines = (RESULTS / args.config / args.run / "answers.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]

    started = time.time()
    results = []
    with TestClient(api.app) as client:  # runs startup, which loads the index
        startup_s = round(time.time() - started, 1)
        for row in rows:
            r = client.post("/ask", json={"question": row["question"]})
            if r.status_code != 200:
                results.append({"id": row["id"], "status": r.status_code, "differs": ["status"]})
                continue
            body = r.json()
            results.append({
                "id": row["id"], "status": 200, "differs": compare(row, body),
                "retrieve_ms": body["timings_ms"]["retrieve"],
            })  # fmt: skip
    ms = sorted(r["retrieve_ms"] for r in results if "retrieve_ms" in r)
    differs = [r for r in results if r["differs"]]
    report: dict[str, Any] = {
        "run": f"{args.config}/{args.run}",
        "namespace": os.environ["FINRAG_API_NAMESPACE"],
        "questions": len(rows),
        "identical": sum(not r["differs"] for r in results),
        "differs": differs,
        "startup_seconds": startup_s,
        "retrieve_ms_median": ms[len(ms) // 2] if ms else None,
        "note": "timings depend on the machine; the match counts don't",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"replay_{args.config}_{args.run}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "differs"}, indent=2))
    if differs:
        raise SystemExit(f"{len(differs)} questions differ; see {out}")


if __name__ == "__main__":
    main()
