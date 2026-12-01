"""Route a question to the filings it is likely about, before searching.

Searching one index of hundreds of filings loses accuracy mainly because
the right filing isn't known, not because the ranker is weak. Questions
usually name the company and the fiscal period, so a deterministic router
narrows the search to matching filings:

- company:       filings of the companies the question names
- company_year:  ...from the latest fiscal year mentioned, or one year later
                 (a later annual report also contains the prior year)
- company_year_quarter: ...and, when a quarter is named, that quarter's
                 10-Q or earnings release (annual filings stay eligible)

If a step finds nothing, the router keeps the previous, wider candidate set
instead of returning an empty search space. If no company is found, it
returns None (search everything).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Level = Literal["company", "company_year", "company_year_quarter"]

# Standard tickers and common short names. General market knowledge, not
# taken from the evaluation questions.
ALIASES: dict[str, list[str]] = {
    "3M": ["MMM"],
    "AES Corporation": ["AES"],
    "AMD": ["Advanced Micro Devices"],
    "Activision Blizzard": ["ATVI", "Activision"],
    "Adobe": ["ADBE"],
    "Amazon": ["AMZN"],
    "Amcor": ["AMCR"],
    "American Express": ["AXP", "Amex"],
    "American Water Works": ["AWK", "American Water"],
    "Apple": ["AAPL"],
    "Best Buy": ["BBY"],
    "Block": ["Square", "SQ"],
    "Boeing": ["BA"],
    "CVS Health": ["CVS"],
    "Coca-Cola": ["KO", "Coke", "Coca Cola"],
    "Corning": ["GLW"],
    "Costco": ["COST"],
    "FedEx": ["FDX"],
    "Foot Locker": ["FL", "Footlocker"],
    "General Mills": ["GIS"],
    "Intel": ["INTC"],
    "JPMorgan": ["JPM", "JP Morgan", "JPMorgan Chase"],
    "Johnson & Johnson": ["JNJ", "JnJ", "J&J"],
    "Kraft Heinz": ["KHC"],
    "Lockheed Martin": ["LMT", "Lockheed"],
    "MGM Resorts": ["MGM"],
    "McDonalds": ["MCD", "McDonald's"],
    "Microsoft": ["MSFT"],
    "Netflix": ["NFLX"],
    "Nike": ["NKE"],
    "NVIDIA": ["NVDA", "Nvidia"],
    "Oracle": ["ORCL"],
    "PG&E Corporation": ["PCG", "PG&E", "Pacific Gas and Electric"],
    "Paypal": ["PYPL", "PayPal"],
    "PepsiCo": ["PEP", "Pepsi"],
    "Pfizer": ["PFE"],
    "Salesforce": ["CRM"],
    "Ulta Beauty": ["ULTA", "Ulta"],
    "UnitedHealth Group": ["UNH", "UnitedHealth"],
    "Verizon": ["VZ"],
    "Walmart": ["WMT", "Wal-Mart"],
    "eBay": ["EBAY"],
}

# Names that are also everyday words; match them only when capitalized.
_CASE_SENSITIVE = {"Block", "Square", "Apple", "Amazon", "Oracle", "Intel", "Corning", "Coke"}

_YEAR = re.compile(r"\b(?:FY\s?|fiscal (?:year )?)?((?:19|20)\d{2})\b|\bFY\s?(\d{2})\b", re.I)
_QUARTER = re.compile(r"\bQ([1-4])\b|\b(first|second|third|fourth) (?:fiscal )?quarter\b", re.I)
_ORDINAL = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_FILING_NAME = re.compile(r"_(\d{4})(Q[1-4])?_")


@dataclass(frozen=True)
class Filing:
    doc_name: str
    company: str
    year: int
    quarter: int | None  # set for quarterly filings and quarterly earnings releases


def filing_from_name(doc_name: str, company: str, period: int) -> Filing:
    m = _FILING_NAME.search(doc_name + "_")
    quarter = int(m.group(2)[1]) if m and m.group(2) else None
    return Filing(doc_name, company, period, quarter)


def _token_pattern(alias: str, case_sensitive: bool) -> re.Pattern[str]:
    escaped = re.escape(alias)
    # Short all-caps tickers must appear as written, e.g. "KO" but not "ko".
    if case_sensitive or (alias.isupper() and len(alias) <= 5):
        return re.compile(rf"(?<![\w&]){escaped}(?![\w&])")
    return re.compile(rf"(?<![\w&]){escaped}(?![\w&])", re.I)


class Router:
    def __init__(self, filings: list[Filing]) -> None:
        self.filings = filings
        companies = sorted({f.company for f in filings})
        self._patterns: list[tuple[re.Pattern[str], str]] = []
        for company in companies:
            names = {company, *ALIASES.get(company, [])}
            # Filing-name form, e.g. "BESTBUY" for Best Buy.
            names.add(re.sub(r"[^A-Za-z0-9]", "", company).upper())
            for name in names:
                self._patterns.append((_token_pattern(name, name in _CASE_SENSITIVE), company))

    def companies(self, question: str) -> set[str]:
        return {company for pattern, company in self._patterns if pattern.search(question)}

    @staticmethod
    def years(question: str) -> list[int]:
        out = []
        for full, short in _YEAR.findall(question):
            out.append(int(full) if full else 2000 + int(short))
        return out

    @staticmethod
    def quarter(question: str) -> int | None:
        m = _QUARTER.search(question)
        if not m:
            return None
        return int(m.group(1)) if m.group(1) else _ORDINAL[m.group(2).lower()]

    def route(self, question: str, level: Level) -> set[str] | None:
        companies = self.companies(question)
        if not companies:
            return None
        candidates = [f for f in self.filings if f.company in companies]
        if level == "company":
            return {f.doc_name for f in candidates}

        years = self.years(question)
        if years:
            latest = max(years)
            narrowed = [f for f in candidates if latest <= f.year <= latest + 1]
            candidates = narrowed or candidates
        if level == "company_year_quarter":
            q = self.quarter(question)
            if q is not None:
                narrowed = [f for f in candidates if f.quarter in (q, None)]
                candidates = narrowed or candidates
        return {f.doc_name for f in candidates}
