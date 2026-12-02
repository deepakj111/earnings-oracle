"""Earnings-release questions for the analyst set, with gold matched to XBRL (D-032).

    python -m filing_analyst.datasets.analyst_releases fetch   # download the releases
    python -m filing_analyst.datasets.analyst_releases         # builds the questions

Writes evals/datasets/analyst_releases.jsonl.

A company reports a quarter twice: first in an earnings release, an 8-K with Item
2.02 and the release as Exhibit 99.1, then weeks later in the 10-Q. The release
has no XBRL statements, so during that gap it is the only source of the new
figures. For each company's latest 10-Q:
- the release is the last 8-K with Item 2.02 filed between the quarter's end and
  the 10-Q;
- the gold is the 10-Q's XBRL value for the three-month quarter, and a question is
  kept only if that value is printed in the release, so the two agree;
- the quarter is named by the company's fiscal year (`analyst_filings`) and its
  position in it, counted from the last fiscal year end.
No model writes or answers anything here.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from filing_analyst.config import get_settings
from filing_analyst.datasets.analyst_filings import (
    ARCHIVE,
    SUBMISSIONS,
    Company,
    annual_reports,
    companies,
    facts,
    filings_dir,
)
from filing_analyst.datasets.analyst_questions import (
    METRICS,
    AnalystQuestion,
    Input,
    money,
    pages_with,
)
from filing_analyst.facts.companyfacts import Fact, _facts, sec_get
from filing_analyst.ingest.html import load_or_parse_html
from filing_analyst.ingest.pdf import Page

OUT = Path("evals/datasets/analyst_releases.jsonl")
REPORT_OUT = Path("evals/results/analyst/releases_build.json")
ORDINAL = {1: "first", 2: "second", 3: "third"}


@dataclass(frozen=True)
class Release:
    ticker: str
    quarter_end: date
    tenq_accession: str
    tenq_filed: date
    release_accession: str
    release_filed: date
    document: str

    @property
    def doc_name(self) -> str:
        return f"{self.ticker}_{self.quarter_end:%Y%m%d}_8K_EX99"


def path_for(r: Release) -> Path:
    return filings_dir() / f"{r.doc_name}_{r.release_accession}.htm"


def find(company: Company) -> Release | None:
    """The latest 10-Q and the earnings release that preceded it."""
    recent = json.loads(sec_get(SUBMISSIONS.format(name=f"CIK{company.cik}.json")))
    rows = recent["filings"]["recent"]
    filings = [
        {k: rows[k][i] for k in ("form", "filingDate", "reportDate", "items", "accessionNumber")}
        for i in range(len(rows["form"]))
    ]
    tenqs = sorted((f for f in filings if f["form"] == "10-Q"), key=lambda f: f["filingDate"])
    if not tenqs:
        return None
    q = tenqs[-1]
    end, filed = date.fromisoformat(q["reportDate"]), date.fromisoformat(q["filingDate"])
    releases = [
        f for f in filings
        if f["form"] == "8-K" and "2.02" in f["items"].split(",")
        and end < date.fromisoformat(f["filingDate"]) <= filed
    ]  # fmt: skip
    if not releases:
        return None
    rel = max(releases, key=lambda f: f["filingDate"])
    folder = rel["accessionNumber"].replace("-", "")
    time.sleep(0.3)
    index_page = f"{rel['accessionNumber']}-index.html"
    html = sec_get(ARCHIVE.format(cik=int(company.cik), folder=folder, document=index_page))
    exhibits = exhibit_documents(html.decode("utf-8", errors="replace"), "EX-99.1")
    if not exhibits:
        return None
    return Release(company.ticker, end, q["accessionNumber"], filed, rel["accessionNumber"],
                   date.fromisoformat(rel["filingDate"]), exhibits[0])  # fmt: skip


ROW = re.compile(
    r'<a href="[^"]*/(?P<doc>[^"/]+\.htm)">[^<]*</a>.*?</td>\s*<td[^>]*>(?P<type>[^<]*)</td>',
    re.DOTALL,
)


def exhibit_documents(index_html: str, exhibit_type: str) -> list[str]:
    """Documents of a given type (EX-99.1) on a filing's index page. File names vary
    by company (Walmart's release is earningsreleasefy27q3.htm), so the type column
    is the reliable signal."""
    # Some filers write EX-99 or EX-99.01 for the same exhibit.
    accepted = {exhibit_type, exhibit_type.replace(".1", ".01"), exhibit_type.split(".")[0]}
    return [m["doc"] for m in ROW.finditer(index_html) if m["type"].strip() in accepted]


def fetch(company: Company, r: Release) -> None:
    if path_for(r).exists():
        return
    folder = r.release_accession.replace("-", "")
    time.sleep(0.3)
    data = sec_get(ARCHIVE.format(cik=int(company.cik), folder=folder, document=r.document))
    path_for(r).parent.mkdir(parents=True, exist_ok=True)
    path_for(r).write_bytes(data)


def pages(r: Release) -> list[Page]:
    return load_or_parse_html(path_for(r), get_settings().data_dir / "analyst" / "parsed")


def quarterly(
    data: dict[str, Any], concepts: tuple[str, ...], unit: str, r: Release
) -> Fact | None:
    """The three-month value for the release's quarter, as the 10-Q reports it."""
    for concept in concepts:
        for f in _facts(data, concept, unit):
            if (f.accession == r.tenq_accession and f.end == r.quarter_end
                    and f.start is not None and 80 <= (f.end - f.start).days <= 100):  # fmt: skip
                return f
    return None


def fiscal_quarter(company: Company, quarter_end: date) -> tuple[int, int] | None:
    """(fiscal-year label, quarter number) for a quarter, by the company's own naming."""
    before = [a for a in annual_reports(company) if a.period_end < quarter_end]
    if not before:
        return None
    return quarter_after(before[-1].period_end, before[-1].label, quarter_end)


def quarter_after(year_end: date, year_label: int, quarter_end: date) -> tuple[int, int]:
    """The quarter ending `quarter_end` in the fiscal year after the one labelled
    `year_label`, counted in quarters of about 13 weeks from that year's end."""
    return year_label + 1, round((quarter_end - year_end).days / 91.3)


def build(company: Company, r: Release, metric: str) -> AnalystQuestion | None:
    m = METRICS[metric]
    f = quarterly(facts(company.cik), m.concepts, m.unit, r)
    if f is None:
        return None
    found = pages_with(f, pages(r))
    if not found:
        return None  # the release doesn't print the 10-Q's value: they don't agree
    named = fiscal_quarter(company, r.quarter_end)
    if named is None or named[1] not in ORDINAL:
        return None
    label, quarter = named
    period = f"the {ORDINAL[quarter]} quarter of fiscal {label}"
    possessive = company.name if company.name.endswith("'s") else f"{company.name}'s"
    q = (f"According to {possessive} earnings release for {period}, what was its "
         f"{m.label} for the quarter?")  # fmt: skip
    if m.unit == "USD/shares":
        answer, value, unit, tol = f"${f.value:.2f}", f.value, "USD/shares", {"absolute": 0.01}
    else:
        answer, value, unit, tol = money(f.value), f.value / 1e6, "USD millions", {"relative": 0.01}
    i = Input(company.ticker, metric, f.concept, label, str(f.end), f.value, r.doc_name,
              r.release_accession, found)  # fmt: skip
    detail = (
        f"{f.concept} for the quarter ended {f.end} = {f.value:,.2f} in the 10-Q "
        f"{r.tenq_accession}; printed in the release {r.release_accession}, filed {r.release_filed}"
    )
    return AnalystQuestion("", "release", q, answer, value, unit, tol, [company.ticker], [label],
                           [i], detail)  # fmt: skip


def releases_path() -> Path:
    """Which release and 10-Q each question uses, so the build is reproducible."""
    return Path("evals/results/analyst/releases_found.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", choices=["fetch"])
    args = parser.parse_args()
    if args.command == "fetch":
        found = {}
        for c in companies():
            r = find(c)
            if r is None:
                print(f"{c.ticker}: no release found")
                continue
            fetch(c, r)
            found[c.ticker] = {k: str(v) for k, v in asdict(r).items()}
            print(f"{c.ticker}: {r.doc_name} {r.document}")
        releases_path().write_text(json.dumps(found, indent=2) + "\n")
        return
    saved = json.loads(releases_path().read_text())
    out, dropped = [], []
    for n, c in enumerate(companies()):
        if c.ticker not in saved:
            dropped.append(f"{c.ticker}: no release")
            continue
        s = saved[c.ticker]
        r = Release(c.ticker, date.fromisoformat(s["quarter_end"]), s["tenq_accession"],
                    date.fromisoformat(s["tenq_filed"]), s["release_accession"],
                    date.fromisoformat(s["release_filed"]), s["document"])  # fmt: skip
        metrics = ["revenue", "net_income", "eps_diluted"]
        metrics = metrics[n % 3 :] + metrics[: n % 3]  # rotate, so the set isn't all revenue
        for metric in metrics:  # the first whose 10-Q value the release prints
            if (q := build(c, r, metric)) is not None:
                out.append(q)
                break
        else:
            dropped.append(f"{c.ticker}: no figure printed in the release matches the 10-Q")
    for n, q in enumerate(out, 1):
        q.id = f"analyst_release_{n:03d}"
    OUT.write_text("".join(json.dumps(asdict(q)) + "\n" for q in out))
    REPORT_OUT.write_text(json.dumps({"questions": len(out), "dropped": dropped}, indent=2) + "\n")
    for q in out:
        print(f"{q.id} {q.answer:>18}  {q.question}")
    print(len(out), "questions; dropped:", dropped)


if __name__ == "__main__":
    main()
