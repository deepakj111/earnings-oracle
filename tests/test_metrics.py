from filing_analyst.datasets.financebench import Question, split
from filing_analyst.evals.metrics import (
    doc_hit_at_k,
    hit_at_k,
    hit_within_words,
    reciprocal_rank,
)

GOLD = {("D", 5)}
RANKED = [("D", 1), ("E", 5), ("D", 5), ("D", 9)]


def test_hit_at_k() -> None:
    assert [hit_at_k(RANKED, GOLD, k) for k in (1, 2, 3, 10)] == [0.0, 0.0, 1.0, 1.0]


def test_reciprocal_rank_and_cutoff() -> None:
    assert reciprocal_rank(RANKED, GOLD, cutoff=10) == 1 / 3
    assert reciprocal_rank(RANKED, GOLD, cutoff=2) == 0.0


def test_hit_within_words_counts_context_cost() -> None:
    words = [400, 400, 400, 400]
    assert hit_within_words(RANKED, words, GOLD, budget=1200) == 1.0
    assert hit_within_words(RANKED, words, GOLD, budget=800) == 0.0


def test_first_chunk_always_fits_the_budget() -> None:
    assert hit_within_words([("D", 5)], [5000], GOLD, budget=1000) == 1.0


def test_doc_hit() -> None:
    assert doc_hit_at_k(["E", "D"], {"D"}, k=1) == 0.0
    assert doc_hit_at_k(["E", "D"], {"D"}, k=2) == 1.0


def _q(i: int, qtype: str) -> Question:
    return Question(f"id_{i}", "C", "DOC", "q", "a", qtype, None, ())


def test_split_is_stratified_and_stable() -> None:
    qs = [_q(i, t) for t in ("a", "b", "c") for i in range(100 * ord(t), 100 * ord(t) + 50)]
    s = split(qs)
    assert split(list(reversed(qs))) == s
    for t in ("a", "b", "c"):
        assert sum(1 for q in qs if q.question_type == t and s[q.id] == "dev") == 17


def test_porcelain_paths_survive_a_stripped_first_line() -> None:
    from filing_analyst.evals.retrieval import porcelain_paths

    status = " M docs/DECISIONS.md\n?? new.txt\nM  src/a.py"
    assert porcelain_paths(status) == ["docs/DECISIONS.md", "new.txt", "src/a.py"]
    assert porcelain_paths(status.strip()) == ["docs/DECISIONS.md", "new.txt", "src/a.py"]


def test_evidence_matcher_accepts_duplicate_pages(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import json

    from filing_analyst.datasets.financebench import Evidence
    from filing_analyst.evals.evidence import EvidenceMatcher

    parsed = tmp_path / "parsed"
    parsed.mkdir()
    (tmp_path / "pdfs").mkdir()
    statement = " ".join(f"word{i}" for i in range(40))
    for name, texts in {
        "A_10K": ["cover", statement],
        "A_ANNUALREPORT": [statement + " extra", "unrelated text"],
    }.items():
        (tmp_path / "pdfs" / f"{name}.pdf").write_bytes(b"")
        (parsed / f"{name}.jsonl").write_text(
            "\n".join(json.dumps({"index": i, "text": t}) for i, t in enumerate(texts))
        )
    m = EvidenceMatcher(tmp_path)
    ev = (Evidence("A_10K", 1, statement),)
    assert m.relevant(("A_10K", 1), ev)  # the gold page itself
    assert m.relevant(("A_ANNUALREPORT", 0), ev)  # same evidence in a duplicate filing
    assert not m.relevant(("A_ANNUALREPORT", 1), ev)
    short = (Evidence("A_10K", 1, "net sales 2022"),)  # too short: strict page only
    assert m.relevant(("A_10K", 1), short)
    assert not m.relevant(("A_ANNUALREPORT", 0), short)


def test_cohen_kappa() -> None:
    from filing_analyst.evals.judge_validation import cohen_kappa

    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    # Observed agreement 0.5 equals chance agreement 0.5 -> kappa 0.
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    # Textbook example: 70% observed, 50% expected -> 0.4.
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert abs(cohen_kappa(a, b) - 0.4) < 1e-9
