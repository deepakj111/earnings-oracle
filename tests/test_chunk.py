import pytest

from filing_analyst.ingest.chunk import chunk_document, chunk_page
from filing_analyst.ingest.pdf import Page


def words(n: int, prefix: str = "w") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_whole_page_mode() -> None:
    [c] = chunk_page("DOC", Page(3, "a b\nc"), size=None)
    assert (c.chunk_id, c.page, c.text) == ("DOC:p3:c0", 3, "a b\nc")


def test_chunks_respect_size_and_keep_lines_whole() -> None:
    text = "\n".join(words(4, f"l{i}_") for i in range(10))  # 10 lines x 4 words
    chunks = chunk_page("DOC", Page(0, text), size=10)
    assert all(c.n_words <= 10 for c in chunks)
    assert all(len(line.split()) == 4 for c in chunks for line in c.text.splitlines())
    assert " ".join(c.text for c in chunks).split() == text.split()  # nothing lost


def test_overlap_repeats_trailing_lines() -> None:
    text = "\n".join(words(4, f"l{i}_") for i in range(6))
    chunks = chunk_page("DOC", Page(0, text), size=8, overlap=4)
    assert chunks[0].text.splitlines()[-1] == chunks[1].text.splitlines()[0]


def test_long_line_is_split() -> None:
    chunks = chunk_page("DOC", Page(0, words(25)), size=10)
    assert [c.n_words for c in chunks] == [10, 10, 5]


def test_chunks_never_cross_pages_and_skip_empty_pages() -> None:
    pages = [Page(0, words(5)), Page(1, "  "), Page(2, words(5))]
    chunks = chunk_document("DOC", pages, size=100)
    assert [c.page for c in chunks] == [0, 2]


def test_rejects_overlap_not_smaller_than_size() -> None:
    with pytest.raises(ValueError):
        chunk_page("DOC", Page(0, "a"), size=5, overlap=5)
