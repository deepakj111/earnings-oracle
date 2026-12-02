"""Split pages into chunks for retrieval.

Chunks never cross a page boundary, so every retrieved chunk maps to exactly
one page. That keeps page-level scoring exact and lets answers cite pages.
Sizes are counted in words (about 1.3-1.5 Gemini tokens per word in these
filings). Lines are kept intact where possible, because a table row split
in the middle loses its meaning.
"""

from __future__ import annotations

from dataclasses import dataclass

from filing_analyst.ingest.pdf import Page

CHUNKER_VERSION = 1  # bump when chunking changes where chunks split; it keys cached indexes (D-034)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_name: str
    page: int  # 0-based page index
    text: str

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def _split_long_line(line: str, size: int) -> list[str]:
    words = line.split()
    return [" ".join(words[i : i + size]) for i in range(0, len(words), size)]


def chunk_page(doc_name: str, page: Page, size: int | None, overlap: int = 0) -> list[Chunk]:
    """Chunk one page. `size=None` keeps the whole page as a single chunk."""
    if not page.text.strip():
        return []
    if size is None:
        return [Chunk(f"{doc_name}:p{page.index}:c0", doc_name, page.index, page.text)]
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    lines: list[str] = []
    for line in page.text.splitlines():
        if len(line.split()) > size:
            lines.extend(_split_long_line(line, size))
        elif line.strip():
            lines.append(line)

    chunks: list[list[str]] = []
    current: list[str] = []
    current_words = 0
    for line in lines:
        n = len(line.split())
        if current and current_words + n > size:
            chunks.append(current)
            # Carry trailing lines (up to `overlap` words) into the next chunk.
            carried: list[str] = []
            carried_words = 0
            for prev in reversed(current):
                w = len(prev.split())
                if carried_words + w > overlap:
                    break
                carried.insert(0, prev)
                carried_words += w
            current, current_words = carried, carried_words
        current.append(line)
        current_words += n
    if current:
        chunks.append(current)

    return [
        Chunk(f"{doc_name}:p{page.index}:c{i}", doc_name, page.index, "\n".join(c))
        for i, c in enumerate(chunks)
    ]


def chunk_document(
    doc_name: str, pages: list[Page], size: int | None, overlap: int = 0
) -> list[Chunk]:
    return [c for p in pages for c in chunk_page(doc_name, p, size, overlap)]
