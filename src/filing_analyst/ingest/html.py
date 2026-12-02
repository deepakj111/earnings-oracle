"""Text extraction from EDGAR inline-XBRL filings (10-K / 10-Q HTML), one record per page.

The filings mark their printed page boundaries with page-break rules
(`<hr style="page-break-after:always">`). Text is split there, so EDGAR
filings get the same page-level chunking, citations and metrics as the
FinanceBench PDFs.

- Block elements (div, p, tr, ...) end a line. In inline XBRL every
  paragraph is a <div>, so flattening the tree (as v1 did) runs them together.
- Tables become one line per row, cells joined by " | ". SEC tables put "$",
  ")" and "%" in cells of their own and pad rows with empty spacer cells;
  those are merged and dropped, so "$ | 130,497" reads "$130,497".
- Hidden content is dropped: the ix:header block (XBRL metadata) and
  anything styled display:none.

Uses the standard-library HTML parser, which tolerates malformed markup and
never resolves external entities.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from filing_analyst.ingest.pdf import Page, load_or_parse, normalize

PARSER_VERSION = 1  # bump when parsing changes what a page holds; it keys cached indexes (D-034)

BLOCK = {
    "address", "blockquote", "br", "dd", "div", "dl", "dt", "h1", "h2", "h3", "h4", "h5",
    "h6", "li", "ol", "p", "pre", "section", "table", "tr", "ul",
}  # fmt: skip
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
SKIP = {"head", "script", "style", "title", "ix:header"}
PREFIXES = {"$", "(", "$("}
SUFFIXES = {")", "%", ")%", "%)"}
_SPACES = re.compile("[ \t\N{NO-BREAK SPACE}\N{ZERO WIDTH SPACE}]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")


def _breaks(style: str, where: str) -> bool:
    style = style.replace(" ", "").lower()
    return f"page-break-{where}:always" in style or f"break-{where}:page" in style


def clean_row(cells: list[str]) -> list[str]:
    """Drop empty spacer cells; glue "$" / "(" to the next cell and ")" / "%" to the previous."""
    out: list[str] = []
    prefix = ""
    for cell in (" ".join(c.split()) for c in cells):
        if not cell:
            continue
        if cell in PREFIXES:
            prefix += cell
        elif cell in SUFFIXES and out and not prefix:
            out[-1] += cell
        else:
            out.append(prefix + cell)
            prefix = ""
    if prefix:
        out.append(prefix)
    return out


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.pages: list[str] = []
        self.text: list[str] = []
        self.stack: list[tuple[str, bool, bool]] = []  # (tag, hides, page break after)
        self.hidden = 0
        self.tables = 0  # nesting depth; only the outermost table is laid out as rows
        self.rows: list[list[str]] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None

    def new_page(self) -> None:
        self.pages.append("".join(self.text))
        self.text = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        style = dict(attrs).get("style") or ""
        if tag == "hr":
            if _breaks(style, "after") or _breaks(style, "before"):
                self.new_page()
            return
        if _breaks(style, "before") and not self.hidden:
            self.new_page()
        hides = tag in SKIP or "display:none" in style.replace(" ", "").lower()
        if tag not in VOID:
            self.stack.append((tag, hides, _breaks(style, "after")))
            self.hidden += hides
        if self.hidden:
            return
        if tag == "table":
            self.tables += 1
            if self.tables == 1:
                self.rows = []
        elif self.tables == 1 and tag == "tr":
            self.row = []
        elif self.tables == 1 and tag in ("td", "th"):
            self.cell = []
        elif tag in BLOCK and self.tables == 0:
            self.text.append("\n")
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if not any(t == tag for t, _, _ in self.stack):
            return  # stray end tag
        while self.stack:
            open_tag, hides, break_after = self.stack.pop()
            was_hidden = self.hidden > 0
            self.hidden -= hides
            if not was_hidden:
                self._close(open_tag)
            if break_after and not self.hidden:
                self.new_page()
            if open_tag == tag:
                break

    def _close(self, tag: str) -> None:
        if tag == "table":
            self.tables -= 1
            if self.tables == 0:
                lines = [" | ".join(r) for r in (clean_row(r) for r in self.rows) if r]
                self.text.append("\n" + "\n".join(lines) + "\n")
        elif self.tables == 1 and tag in ("td", "th") and self.cell is not None:
            if self.row is not None:
                self.row.append("".join(self.cell))
            self.cell = None
        elif self.tables == 1 and tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        elif tag in BLOCK and self.tables == 0:
            self.text.append("\n")

    def handle_data(self, data: str) -> None:
        if self.hidden:
            return
        if self.tables:
            if self.cell is not None:
                self.cell.append(data)
        else:
            self.text.append(data)


def parse_html(html: str) -> list[Page]:
    parser = _Extractor()
    parser.feed(html)
    parser.close()
    parser.new_page()
    # Adjacent blocks each end a line, so blank lines carry no meaning here: one block, one line.
    texts = [
        _BLANK_LINES.sub("\n", normalize("\n".join(_SPACES.sub(" ", ln) for ln in t.splitlines())))
        for t in parser.pages
    ]
    while texts and not texts[-1]:
        texts.pop()  # nothing after the final page break
    return [Page(index=i, text=t) for i, t in enumerate(texts)]


def extract_pages(path: Path) -> list[Page]:
    return parse_html(path.read_text(encoding="utf-8", errors="replace"))


def load_or_parse_html(path: Path, cache_dir: Path) -> list[Page]:
    return load_or_parse(path, cache_dir, extract=extract_pages)
