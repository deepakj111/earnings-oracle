"""FinanceBench open sample: download and load.

FinanceBench (Islam et al., 2023) has 150 public questions over SEC filings
from 32 companies. Each question comes with the filing and the page that
contains the evidence. The data is pinned to one commit of the upstream
repository, and every file is checked against its git blob hash, so a fresh
download is byte-identical to the one the reported results used.

    python -m filing_analyst.datasets.financebench download
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO = "patronus-ai/financebench"
COMMIT = "cc39aeb4afdf33909ee1412188bf89035950c2eb"  # upstream main, 2024-12-03
QUESTIONS_FILE = "data/financebench_open_source.jsonl"
DOCUMENTS_FILE = "data/financebench_document_information.jsonl"


@dataclass(frozen=True)
class Evidence:
    doc_name: str
    page_num: int
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    company: str
    doc_name: str
    question: str
    answer: str
    question_type: str
    question_reasoning: str | None
    evidence: tuple[Evidence, ...]
    justification: str = ""  # how the gold answer was derived, when given


@dataclass(frozen=True)
class Document:
    doc_name: str
    company: str
    sector: str
    doc_type: str
    period: int


def default_dir() -> Path:
    from filing_analyst.config import get_settings

    return get_settings().data_dir / "financebench"


def load_questions(root: Path | None = None) -> list[Question]:
    path = (root or default_dir()) / QUESTIONS_FILE
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        questions.append(
            Question(
                id=row["financebench_id"],
                company=row["company"],
                doc_name=row["doc_name"],
                question=row["question"],
                answer=row["answer"],
                question_type=row["question_type"],
                question_reasoning=row["question_reasoning"],
                evidence=tuple(
                    Evidence(
                        doc_name=e["doc_name"],
                        page_num=int(e["evidence_page_num"]),
                        text=e["evidence_text"],
                    )
                    for e in row["evidence"]
                ),
                justification=row.get("justification") or "",
            )
        )
    return questions


def load_documents(root: Path | None = None) -> list[Document]:
    path = (root or default_dir()) / DOCUMENTS_FILE
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        docs.append(
            Document(
                doc_name=row["doc_name"],
                company=row["company"],
                sector=row["gics_sector"],
                doc_type=row["doc_type"],
                period=int(row["doc_period"]),
            )
        )
    return docs


def split(questions: list[Question], dev_fraction: float = 1 / 3) -> dict[str, str]:
    """Deterministic dev/test split, stratified by question type.

    Knobs (chunk size, k, weights) are tuned on dev; reported numbers come
    from test. Assignment depends only on each question's id hash, so the
    split never changes and needs no random seed.
    """
    by_type: dict[str, list[str]] = {}
    for q in questions:
        by_type.setdefault(q.question_type, []).append(q.id)
    assignment = {}
    for ids in by_type.values():
        ranked = sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        n_dev = round(len(ranked) * dev_fraction)
        for pos, qid in enumerate(ranked):
            assignment[qid] = "dev" if pos < n_dev else "test"
    return assignment


def pdf_path(doc_name: str, root: Path | None = None) -> Path:
    return (root or default_dir()) / "pdfs" / f"{doc_name}.pdf"


# ── Download ───────────────────────────────────────────────────────────────


def git_blob_sha(data: bytes) -> str:
    """The hash git uses for file contents, so files can be checked against the repo tree."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data, usedforsecurity=False).hexdigest()


def _fetch(url: str, timeout: float = 120.0, attempts: int = 3) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-https URL: {url}")
    headers = {"User-Agent": "filing-analyst-dataset-download"}
    request = urllib.request.Request(url, headers=headers)  # noqa: S310 (https checked above)
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                data: bytes = response.read()
                return data
        except OSError:
            if attempt == attempts - 1:
                raise
    raise AssertionError("unreachable")


def _tree() -> dict[str, str]:
    """Map of path -> git blob sha for the pinned commit."""
    url = f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"
    tree = json.loads(_fetch(url))
    if tree.get("truncated"):
        raise RuntimeError("GitHub returned a truncated tree; cannot verify all files")
    return {item["path"]: item["sha"] for item in tree["tree"] if item["type"] == "blob"}


def download(root: Path | None = None, workers: int = 8) -> None:
    root = root or default_dir()
    tree = _tree()
    pdfs = sorted(p for p in tree if p.startswith("pdfs/") and p.endswith(".pdf"))
    wanted = [QUESTIONS_FILE, DOCUMENTS_FILE, *pdfs]

    def get(path: str) -> str:
        target = root / path
        if target.exists() and git_blob_sha(target.read_bytes()) == tree[path]:
            return "kept"
        data = _fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}")
        if git_blob_sha(data) != tree[path]:
            raise RuntimeError(f"hash mismatch for {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return "downloaded"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(get, wanted))
    print(
        f"{len(wanted)} files verified in {root} "
        f"({results.count('downloaded')} downloaded, {results.count('kept')} already present)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["download"])
    parser.add_argument("--dir", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "download":
        download(args.dir)


if __name__ == "__main__":
    main()
