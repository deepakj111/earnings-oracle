import json
import shutil
import subprocess
from pathlib import Path

import pytest

from filing_analyst.datasets.financebench import (
    DOCUMENTS_FILE,
    QUESTIONS_FILE,
    git_blob_sha,
    load_documents,
    load_questions,
)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_blob_sha_matches_git(tmp_path: Path) -> None:
    f = tmp_path / "x.bin"
    f.write_bytes(b"page 1\x00\xffbinary")
    git = shutil.which("git") or "git"
    expected = subprocess.run(  # noqa: S603 (fixed arguments)
        [git, "hash-object", str(f)], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert git_blob_sha(f.read_bytes()) == expected


def test_loads_questions_and_documents(tmp_path: Path) -> None:
    question = {
        "financebench_id": "financebench_id_1",
        "company": "3M",
        "doc_name": "3M_2018_10K",
        "question_type": "metrics-generated",
        "question_reasoning": "Information extraction",
        "domain_question_num": None,
        "question": "What is the FY2018 capital expenditure for 3M?",
        "answer": "$1577.00",
        "justification": "",
        "dataset_subset_label": "OPEN_SOURCE",
        "evidence": [
            {
                "evidence_text": "Purchases of PP&E (1,577)",
                "doc_name": "3M_2018_10K",
                "evidence_page_num": 59,
                "evidence_text_full_page": "...",
            }
        ],
    }
    document = {
        "doc_name": "3M_2018_10K",
        "company": "3M",
        "gics_sector": "Industrials",
        "doc_type": "10k",
        "doc_period": 2018,
        "doc_link": "https://example.com/x.pdf",
    }
    (tmp_path / QUESTIONS_FILE).parent.mkdir(parents=True)
    (tmp_path / QUESTIONS_FILE).write_text(json.dumps(question) + "\n\n")
    (tmp_path / DOCUMENTS_FILE).write_text(json.dumps(document) + "\n")

    [q] = load_questions(tmp_path)
    assert q.answer == "$1577.00"
    assert q.evidence[0].page_num == 59 and q.evidence[0].doc_name == "3M_2018_10K"
    [d] = load_documents(tmp_path)
    assert (d.doc_type, d.period, d.sector) == ("10k", 2018, "Industrials")
