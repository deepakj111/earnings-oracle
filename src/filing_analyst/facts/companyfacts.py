"""Reported financial figures from SEC's XBRL `companyfacts` API.

    python -m filing_analyst.facts.companyfacts fetch NVDA WMT NFLX UNH

SEC publishes every XBRL fact a company has filed at
https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json. These are
the numbers the company itself tagged, so they serve as gold answers for
numeric questions and as a checked source for the numeric-lookup tool.

Three traps this module avoids:
- A filing's `fy` field is the fiscal year of the *filing*, not of each fact:
  a FY2024 10-K also reports FY2023 and FY2022, all tagged fy=2024. Facts are
  assigned to a fiscal year by their own period end date. (v1 made the same
  mistake while parsing inline XBRL from the filings itself; see D-020.)
- Flow items (revenue, net income) come as annual, quarterly and
  year-to-date values. Annual lookups keep only periods of about a year.
- The same period appears in several filings (later ones may restate it).
  The most recently filed value wins.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from filing_analyst.config import get_settings

# Ticker -> (company name, 10-digit CIK).
COMPANIES = {
    "NVDA": ("NVIDIA", "0001045810"),
    "WMT": ("Walmart", "0000104169"),
    "NFLX": ("Netflix", "0001065280"),
    "UNH": ("UnitedHealth Group", "0000731766"),
}
ANNUAL_FORMS = {"10-K", "10-K/A"}
URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"


@dataclass(frozen=True)
class Fact:
    concept: str
    value: float
    unit: str
    start: date | None  # None for point-in-time (balance sheet) items
    end: date
    form: str
    filed: date
    accession: str
    fy: int | None = None  # fiscal year focus of the filing that reported it, as SEC lists it
    fp: str = ""  # its fiscal period focus: FY, Q1, Q2, Q3


def facts_dir() -> Path:
    return get_settings().data_dir / "sec" / "companyfacts"


def sec_get(url: str) -> bytes:
    """GET from sec.gov with the contact User-Agent SEC requires."""
    user_agent = get_settings().sec_user_agent
    if not user_agent:
        raise SystemExit("set SEC_USER_AGENT (SEC requires a contact in the User-Agent)")
    if not url.startswith(("https://data.sec.gov/", "https://www.sec.gov/")):
        raise ValueError(f"not an SEC URL: {url}")
    request = urllib.request.Request(  # noqa: S310 (https, sec.gov only)
        url, headers={"User-Agent": user_agent, "Accept-Encoding": "identity"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        data: bytes = response.read()
    return data


def fetch(ticker: str) -> Path:
    return fetch_cik(COMPANIES[ticker][1])


def fetch_cik(cik: str) -> Path:
    data = sec_get(URL.format(cik=cik))
    json.loads(data)  # fail before writing if the response isn't JSON
    path = facts_dir() / f"CIK{cik}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def load(ticker: str) -> dict[str, Any]:
    return load_cik(COMPANIES[ticker][1])


def load_cik(cik: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((facts_dir() / f"CIK{cik}.json").read_text())
    return loaded


def _facts(data: dict[str, Any], concept: str, unit: str) -> list[Fact]:
    entries = data.get("facts", {}).get("us-gaap", {}).get(concept, {}).get("units", {}).get(unit)
    out = []
    for e in entries or []:
        out.append(
            Fact(
                concept=concept,
                value=float(e["val"]),
                unit=unit,
                start=date.fromisoformat(e["start"]) if "start" in e else None,
                end=date.fromisoformat(e["end"]),
                form=e.get("form", ""),
                filed=date.fromisoformat(e["filed"]),
                accession=e.get("accn", ""),
                fy=e.get("fy"),
                fp=e.get("fp", ""),
            )
        )
    return out


def annual_values(data: dict[str, Any], concept: str, unit: str = "USD") -> list[Fact]:
    """Every value of `concept` reported in an annual filing, comparatives and
    restatements included; flow items only for periods of about a year."""
    out = []
    for f in _facts(data, concept, unit):
        if f.form not in ANNUAL_FORMS:
            continue
        if f.start is not None and not 330 <= (f.end - f.start).days <= 400:
            continue  # quarterly or year-to-date, not annual
        out.append(f)
    return out


def annual_value(
    data: dict[str, Any], concept: str, fiscal_year: int, unit: str = "USD"
) -> Fact | None:
    """The value for `fiscal_year`, as reported in annual filings.

    The fiscal year is the calendar year in which the period ends, which
    matches how all four companies label their years (NVIDIA's and
    Walmart's fiscal years end in late January).
    """
    candidates = [f for f in annual_values(data, concept, unit) if f.end.year == fiscal_year]
    if not candidates:
        return None
    # Annual filings report the year-end balance; among periods ending in this
    # fiscal year keep the latest end date, then the most recent filing.
    return max(candidates, key=lambda f: (f.end, f.filed))


def first_available(
    data: dict[str, Any], concepts: list[str], fiscal_year: int, unit: str = "USD"
) -> Fact | None:
    """Companies tag the same line item differently; try concepts in order."""
    for concept in concepts:
        fact = annual_value(data, concept, fiscal_year, unit)
        if fact is not None:
            return fact
    return None


REVENUE = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"]
NET_INCOME = ["NetIncomeLoss", "ProfitLoss"]


def main() -> None:
    parser = argparse.ArgumentParser(description="SEC XBRL companyfacts")
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("tickers", nargs="+", choices=sorted(COMPANIES))
    args = parser.parse_args()
    for i, ticker in enumerate(args.tickers):
        if i:
            time.sleep(0.5)  # well under SEC's 10 requests/second limit
        path = fetch(ticker)
        print(f"{ticker}: {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
