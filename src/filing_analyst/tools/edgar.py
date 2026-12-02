"""One client for SEC EDGAR: company lookup, filing lists, documents and full-text search (D-033).

Every request
- goes to an SEC host only (www.sec.gov, data.sec.gov, efts.sec.gov);
- carries the contact User-Agent SEC requires (SEC_USER_AGENT);
- waits so the process stays under SEC's limit of 10 requests a second;
- is retried on 429 and 5xx with a growing delay;
- is cached on disk. Archived documents never change, so they are kept for good;
  listings that grow (a company's filings, the ticker list, full-text results,
  company facts) are refetched after a day.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from filing_analyst.config import get_settings

HOSTS = ("https://www.sec.gov/", "https://data.sec.gov/", "https://efts.sec.gov/")
TICKERS = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS = "https://data.sec.gov/submissions/{name}"
COMPANYFACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{name}"
FULLTEXT = "https://efts.sec.gov/LATEST/search-index"
MIN_INTERVAL_S = 0.12  # just over 8 requests a second
DAY_S = 24 * 3600
RETRIES = 4
# A row of a filing's index page: the document's link, then (two cells on) its type.
INDEX_ROW = re.compile(
    r'<a href="[^"]*/(?P<doc>[^"/]+\.\w+)">[^<]*</a>.*?</td>\s*<td[^>]*>(?P<type>[^<]*)</td>',
    re.DOTALL,
)

_lock = threading.Lock()
_last = [0.0]


def cache_dir() -> Path:
    return get_settings().data_dir / "edgar_cache"


def _cache_path(url: str) -> Path:
    return cache_dir() / hashlib.sha256(url.encode()).hexdigest()[:32]


def _wait() -> None:
    with _lock:
        pause = _last[0] + MIN_INTERVAL_S - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        _last[0] = time.monotonic()


def fetch(url: str) -> bytes:
    """One request to SEC, throttled and retried; no cache."""
    if not url.startswith(HOSTS):
        raise ValueError(f"not an SEC URL: {url}")
    user_agent = get_settings().sec_user_agent
    if not user_agent:
        raise SystemExit("set SEC_USER_AGENT (SEC requires a contact in the User-Agent)")
    for attempt in range(RETRIES):
        _wait()
        request = urllib.request.Request(  # noqa: S310 (https, SEC hosts only)
            url, headers={"User-Agent": user_agent, "Accept-Encoding": "identity"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
                body: bytes = response.read()
                return body
        except urllib.error.HTTPError as e:
            if (e.code != 429 and e.code < 500) or attempt == RETRIES - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def get(url: str, max_age_s: float | None = None) -> bytes:
    """`fetch`, through the disk cache. `max_age_s=None` keeps an entry for good."""
    path = _cache_path(url)
    if path.exists() and (max_age_s is None or time.time() - path.stat().st_mtime < max_age_s):
        return path.read_bytes()
    body = fetch(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(body)
    tmp.replace(path)  # a crash mid-write never leaves a truncated entry
    return body


def get_json(url: str, max_age_s: float | None = None) -> Any:
    return json.loads(get(url, max_age_s))


# ── Companies ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CompanyId:
    ticker: str
    cik: str  # 10 digits
    name: str


def company(ticker: str) -> CompanyId:
    """A ticker's SEC identity, from SEC's own ticker list."""
    listing = get_json(TICKERS, DAY_S)
    for row in listing.values():
        if row["ticker"].upper() == ticker.upper():
            return CompanyId(row["ticker"], str(row["cik_str"]).zfill(10), row["title"])
    raise KeyError(f"unknown ticker {ticker!r}")


# ── Filings ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Filing:
    cik: str
    form: str
    filed: date
    report_date: date | None
    accession: str
    primary_document: str
    items: tuple[str, ...]  # 8-K items, such as 2.02 for results of operations


def filings(cik: str, forms: set[str] | None = None) -> list[Filing]:
    """Every filing of a company, oldest first, optionally of some forms only.

    SEC's submissions file lists the recent filings and names further files for
    older ones; companies that file often (banks) need several.
    """
    first = get_json(SUBMISSIONS.format(name=f"CIK{cik}.json"), DAY_S)
    tables = [first["filings"]["recent"]]
    for extra in first["filings"].get("files", []):
        tables.append(get_json(SUBMISSIONS.format(name=extra["name"]), DAY_S))
    out = []
    for t in tables:
        for i, form in enumerate(t["form"]):
            if forms and form not in forms:
                continue
            report = t["reportDate"][i]
            out.append(Filing(
                cik=cik, form=form, filed=date.fromisoformat(t["filingDate"][i]),
                report_date=date.fromisoformat(report) if report else None,
                accession=t["accessionNumber"][i], primary_document=t["primaryDocument"][i],
                items=tuple(x for x in t.get("items", [""] * len(t["form"]))[i].split(",") if x),
            ))  # fmt: skip
    return sorted(out, key=lambda f: (f.filed, f.accession))


def archive_url(cik: str, accession: str, name: str) -> str:
    return ARCHIVE.format(cik=int(cik), folder=accession.replace("-", ""), name=name)


def document(cik: str, accession: str, name: str) -> bytes:
    """One document of a filing. Archived filings don't change, so it is cached for good."""
    return get(archive_url(cik, accession, name))


def filing_documents(cik: str, accession: str) -> list[tuple[str, str]]:
    """(document, type) for each document of a filing, from its index page. The type
    (EX-99.1, EX-13, 10-K) is the reliable signal; file names vary by company."""
    page = get(archive_url(cik, accession, f"{accession}-index.html")).decode(errors="replace")
    return [(m["doc"], m["type"].strip()) for m in INDEX_ROW.finditer(page)]


def companyfacts(cik: str) -> dict[str, Any]:
    data: dict[str, Any] = get_json(COMPANYFACTS.format(cik=cik), DAY_S)
    return data


# ── Full-text search ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class Hit:
    company: str
    ciks: tuple[str, ...]
    form: str
    filed: date
    period_ending: date | None
    accession: str
    document: str


def fulltext(
    phrase: str,
    forms: list[str] | None = None,
    start: date | None = None,
    end: date | None = None,
    ciks: list[str] | None = None,
    limit: int = 100,
) -> tuple[int, list[Hit]]:
    """Filings whose text contains `phrase` (EDGAR full-text search, 2001 onward):
    the total number of matches and up to `limit` of them."""
    params: dict[str, str] = {"q": f'"{phrase}"'}
    if forms:
        params["forms"] = ",".join(forms)
    if start or end:
        params |= {"dateRange": "custom", "startdt": str(start or date(2001, 1, 1)),
                   "enddt": str(end or date.today())}  # fmt: skip
    if ciks:
        params["ciks"] = ",".join(ciks)
    data = get_json(f"{FULLTEXT}?{urllib.parse.urlencode(params)}", DAY_S)
    return parse_fulltext(data, limit)


def parse_fulltext(data: dict[str, Any], limit: int) -> tuple[int, list[Hit]]:
    hits = []
    for h in data["hits"]["hits"][:limit]:
        s = h["_source"]
        period = s.get("period_ending")
        hits.append(Hit(
            company=(s.get("display_names") or [""])[0], ciks=tuple(s.get("ciks", [])),
            form=s.get("form", ""), filed=date.fromisoformat(s["file_date"]),
            period_ending=date.fromisoformat(period) if period else None,
            accession=s["adsh"], document=h["_id"].split(":", 1)[1],
        ))  # fmt: skip
    return int(data["hits"]["total"]["value"]), hits
