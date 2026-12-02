"""The EDGAR client: SEC hosts only, caching, retries and parsing (D-033). No network."""

from __future__ import annotations

import io
import json
import os
import urllib.error
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from filing_analyst.tools import edgar


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Serve URLs from a dict instead of SEC, with the cache in a temporary directory."""
    pages: dict[str, Any] = {}
    calls: list[str] = []

    def fake_fetch(url: str) -> bytes:
        calls.append(url)
        body = pages[url]
        return body if isinstance(body, bytes) else json.dumps(body).encode()

    monkeypatch.setattr(edgar, "fetch", fake_fetch)
    monkeypatch.setattr(edgar, "cache_dir", lambda: tmp_path)
    pages["calls"] = calls
    return pages


def test_only_sec_hosts_are_contacted() -> None:
    with pytest.raises(ValueError, match="not an SEC URL"):
        edgar.fetch("https://example.com/data.json")


def test_archived_documents_are_cached_for_good_and_listings_for_a_day(
    served: dict[str, Any], tmp_path: Path
) -> None:
    url = "https://www.sec.gov/Archives/edgar/data/1/2/a.htm"
    served[url] = b"<html>10-K</html>"
    assert edgar.get(url) == edgar.get(url) == b"<html>10-K</html>"
    assert served["calls"] == [url]
    listing = "https://data.sec.gov/submissions/CIK0000000001.json"
    served[listing] = {"v": 1}
    edgar.get(listing, edgar.DAY_S)
    old = edgar._cache_path(listing)
    os.utime(old, (0, 0))  # pretend it was cached long ago
    edgar.get(listing, edgar.DAY_S)
    assert served["calls"].count(listing) == 2


def test_server_errors_are_retried_and_client_errors_are_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(edgar.time, "sleep", lambda s: None)
    monkeypatch.setattr(edgar, "get_settings", lambda: type("S", (), {"sec_user_agent": "x"})())
    answers: list[Any] = [503, 429, b"ok"]

    def urlopen(request: Any, timeout: float) -> Any:
        a = answers.pop(0)
        if isinstance(a, int):
            raise urllib.error.HTTPError(request.full_url, a, "err", {}, None)  # type: ignore[arg-type]
        return io.BytesIO(a)

    monkeypatch.setattr(edgar.urllib.request, "urlopen", urlopen)
    assert edgar.fetch("https://www.sec.gov/x") == b"ok"
    answers[:] = [404]
    with pytest.raises(urllib.error.HTTPError):
        edgar.fetch("https://www.sec.gov/x")


def test_tickers_resolve_to_ten_digit_ciks(served: dict[str, Any]) -> None:
    served[edgar.TICKERS] = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
    assert edgar.company("aapl") == edgar.CompanyId("AAPL", "0000320193", "Apple Inc.")
    with pytest.raises(KeyError):
        edgar.company("ZZZZ")


def table(*rows: tuple[str, str, str, str, str]) -> dict[str, list[str]]:
    keys = ["form", "filingDate", "reportDate", "accessionNumber", "items"]
    out: dict[str, list[str]] = {k: [r[i] for r in rows] for i, k in enumerate(keys)}
    out["primaryDocument"] = [f"{r[3]}.htm" for r in rows]
    return out


def test_filings_include_older_pages_and_8k_items(served: dict[str, Any]) -> None:
    cik = "0000019617"
    served[edgar.SUBMISSIONS.format(name=f"CIK{cik}.json")] = {"filings": {
        "recent": table(("8-K", "2026-10-14", "2026-10-14", "a-3", "2.02,9.01"),
                        ("424B2", "2026-10-01", "", "a-2", "")),
        "files": [{"name": "CIK0000019617-submissions-001.json"}],
    }}  # fmt: skip
    served[edgar.SUBMISSIONS.format(name="CIK0000019617-submissions-001.json")] = table(
        ("10-K", "2024-02-16", "2023-12-31", "a-1", "")
    )
    all_ = edgar.filings(cik)
    assert [f.accession for f in all_] == ["a-1", "a-2", "a-3"]
    eight_k = edgar.filings(cik, {"8-K"})[0]
    assert eight_k.items == ("2.02", "9.01") and eight_k.report_date == date(2026, 10, 14)


def test_filing_documents_come_with_their_declared_type(served: dict[str, Any]) -> None:
    cik, acc = "0000104169", "0000104169-26-000168"
    rows = "".join(
        f'<tr><td>{i}</td><td>{t}</td><td><a href="/Archives/x/{d}">{d}</a></td>'
        f'<td scope="row">{t}</td><td>1</td></tr>'
        for i, (d, t) in enumerate([("wmt-8k.htm", "8-K"), ("earningsrelease.htm", "EX-99.1")])
    )
    served[edgar.archive_url(cik, acc, f"{acc}-index.html")] = rows.encode()
    assert edgar.filing_documents(cik, acc) == [
        ("wmt-8k.htm", "8-K"), ("earningsrelease.htm", "EX-99.1")
    ]  # fmt: skip


def test_fulltext_hits_carry_company_form_date_and_document() -> None:
    data = {"hits": {"total": {"value": 38}, "hits": [{
        "_id": "0001437749-26-021496:crws20260329_10k.htm",
        "_source": {"ciks": ["0000025895"], "display_names": ["CROWN CRAFTS INC  (CRWS)"],
                    "form": "10-K", "file_date": "2026-06-24", "period_ending": "2026-03-29",
                    "adsh": "0001437749-26-021496"},
    }]}}  # fmt: skip
    total, hits = edgar.parse_fulltext(data, limit=10)
    assert total == 38
    assert hits[0].document == "crws20260329_10k.htm" and hits[0].filed == date(2026, 6, 24)
