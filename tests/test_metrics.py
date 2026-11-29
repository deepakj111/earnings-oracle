from finrag.datasets.financebench import Question, split
from finrag.evals.metrics import (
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
    from finrag.evals.retrieval import porcelain_paths

    status = " M docs/DECISIONS.md\n?? new.txt\nM  src/a.py"
    assert porcelain_paths(status) == ["docs/DECISIONS.md", "new.txt", "src/a.py"]
    assert porcelain_paths(status.strip()) == ["docs/DECISIONS.md", "new.txt", "src/a.py"]
