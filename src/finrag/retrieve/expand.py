"""Spell out finance abbreviations in a query before it is embedded (D-026).

Filings write "property, plant and equipment"; questions often write "PP&E"
or "PPNE". A dense embedding doesn't always connect the two, so the query
gets the spelled-out form added in parentheses after the abbreviation:

    "Did Pfizer grow its PPNE?" -> "Did Pfizer grow its PPNE (property, plant and equipment)?"

The list is general finance vocabulary, written before looking at which
questions it touches. It was not built from the question text, apart from
PPNE, which the dev error analysis surfaced (D-025). Abbreviations with
common other meanings (CFO, AR, COS) are left out. Matching is
case-sensitive and whole-token, so "EPS" matches but "steps" doesn't.
Only the retrieval query changes; the generator still sees the question as
asked.
"""

from __future__ import annotations

import re

ABBREVIATIONS: dict[str, str] = {
    "PP&E": "property, plant and equipment",
    "PPE": "property, plant and equipment",
    "PPNE": "property, plant and equipment",
    "D&A": "depreciation and amortization",
    "COGS": "cost of goods sold",
    "SG&A": "selling, general and administrative expenses",
    "G&A": "general and administrative expenses",
    "R&D": "research and development",
    "EBIT": "earnings before interest and taxes",
    "EBITDA": "earnings before interest, taxes, depreciation and amortization",
    "EPS": "earnings per share",
    "FCF": "free cash flow",
    "CAPEX": "capital expenditures",
    "CapEx": "capital expenditures",
    "Capex": "capital expenditures",
    "capex": "capital expenditures",
    "OpEx": "operating expenses",
    "OCF": "cash flows from operating activities",
    "SBC": "stock-based compensation",
    "NWC": "net working capital",
    "A/R": "accounts receivable",
    "A/P": "accounts payable",
    "DSO": "days sales outstanding",
    "DPO": "days payable outstanding",
    "DIO": "days inventory outstanding",
    "ROA": "return on assets",
    "ROE": "return on equity",
    "ROIC": "return on invested capital",
    "NII": "net interest income",
    "AOCI": "accumulated other comprehensive income",
}

# Longest first, so "EBITDA" wins over "EBIT"; the lookarounds keep "G&A" from
# matching inside "SG&A" and "EPS" inside "EPSx".
_PATTERN = re.compile(
    r"(?<![\w&/])("
    + "|".join(re.escape(a) for a in sorted(ABBREVIATIONS, key=len, reverse=True))
    + r")(?![\w&/])"
)


def expand(query: str) -> str:
    """The query with each known abbreviation followed by its spelled-out form.

    An expansion already present in the query (in any case) isn't added again.
    """
    lowered = query.lower()
    added: set[str] = set()

    def replace(m: re.Match[str]) -> str:
        full = ABBREVIATIONS[m.group(1)]
        if full in lowered or full in added:
            return m.group(1)
        added.add(full)
        return f"{m.group(1)} ({full})"

    return _PATTERN.sub(replace, query)
