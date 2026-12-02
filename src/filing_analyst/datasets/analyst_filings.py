"""10-K filings for the analyst set's companies: which ones, what each company calls
its fiscal year, and the documents themselves (D-032).

    python -m filing_analyst.datasets.analyst_filings fetch   # download the 10-Ks
    python -m filing_analyst.datasets.analyst_filings exhibits  # statements filed apart
    python -m filing_analyst.datasets.analyst_filings check   # labels and parse check

Companies are listed in evals/datasets/analyst_companies.csv. Each 10-K is found
in SEC's companyfacts data (the facts it reported carry its accession number and
filing date) and downloaded from EDGAR as its primary HTML document.

Fiscal-year labels follow the company's own naming, which is how analysts ask:
- Target calls the year ended February 1, 2025 its fiscal 2024;
- Johnson & Johnson's fiscal 2022 ended on January 1, 2023;
- Walmart and NVIDIA name a year by the calendar year it ends in.
SEC's `fy` field is the label the filing declared, but it isn't always right:
Salesforce's year ended January 31, 2026 is listed as 2025, while the company
calls it fiscal 2026. So a label is computed as the year of the period end moved
back a week (52/53-week years end a few days into the next month), plus the
offset the company uses in most of its filings. Every disagreement with SEC's
`fy` is reported by `check`.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

from filing_analyst.config import get_settings
from filing_analyst.facts.companyfacts import annual_values, load_cik, sec_get
from filing_analyst.ingest.html import load_or_parse_html
from filing_analyst.ingest.pdf import Page

COMPANIES_CSV = Path("evals/datasets/analyst_companies.csv")
SUBMISSIONS = "https://data.sec.gov/submissions/{name}"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{document}"
CHECK_OUT = Path("evals/results/analyst/filings_check.json")
YEARS = range(2023, 2027)  # fiscal-year labels the set draws on


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    cik: str
    sector: str
    peer_group: str


@dataclass(frozen=True)
class AnnualReport:
    ticker: str
    accession: str
    filed: date
    period_end: date
    label: int  # the company's own fiscal-year label
    sec_fy: int | None  # the label SEC lists for the filing

    @property
    def doc_name(self) -> str:
        return f"{self.ticker}_FY{self.label}_10K"


def companies(path: Path = COMPANIES_CSV) -> list[Company]:
    with path.open(newline="", encoding="utf-8") as f:
        return [
            Company(r["ticker"], r["name"], r["cik"], r["sector"], r["peer_group"])
            for r in csv.DictReader(f)
        ]


@lru_cache(maxsize=64)
def facts(cik: str) -> dict[str, Any]:
    return load_cik(cik)


def nominal_year(end: date) -> int:
    """The year a fiscal period belongs to before the company's offset: a 52/53-week
    year that ends on January 1 belongs with the December before it."""
    return (end - timedelta(days=7)).year


def annual_reports(company: Company) -> list[AnnualReport]:
    """Every original 10-K in companyfacts, with the company's own fiscal-year label."""
    data = facts(company.cik)
    found: dict[str, dict[str, Any]] = {}
    for concept in (
        "Assets",
        "NetIncomeLoss",
        "ProfitLoss",
        "NetCashProvidedByUsedInOperatingActivities",
    ):
        for f in annual_values(data, concept):
            if f.form != "10-K":
                continue
            entry = found.setdefault(f.accession, {"end": f.end, "filed": f.filed, "fy": Counter()})
            entry["end"] = max(
                entry["end"], f.end
            )  # the filing's own year; the rest are comparatives
            entry["fy"][f.fy] += 1
    offsets = Counter(
        e["fy"].most_common(1)[0][0] - nominal_year(e["end"])
        for e in found.values()
        if e["fy"].most_common(1)[0][0] is not None
    )
    offset = offsets.most_common(1)[0][0] if offsets else 0
    reports = [
        AnnualReport(
            ticker=company.ticker,
            accession=accession,
            filed=e["filed"],
            period_end=e["end"],
            label=nominal_year(e["end"]) + offset,
            sec_fy=e["fy"].most_common(1)[0][0],
        )
        for accession, e in found.items()
    ]
    return sorted(reports, key=lambda r: r.period_end)


def report_for(company: Company, label: int) -> AnnualReport | None:
    matches = [r for r in annual_reports(company) if r.label == label]
    return matches[-1] if matches else None


def filings_dir() -> Path:
    return get_settings().data_dir / "analyst" / "filings"


def path_for(report: AnnualReport) -> Path:
    return filings_dir() / f"{report.doc_name}_{report.accession}.htm"


def exhibit_path(report: AnnualReport) -> Path:
    return filings_dir() / f"{report.doc_name}_{report.accession}_statements.htm"


def pages(report: AnnualReport) -> list[Page]:
    """The 10-K's pages, followed by the document holding its statements if that is
    filed apart (`fetch_exhibits`), numbered on after the 10-K's own pages."""
    parsed = get_settings().data_dir / "analyst" / "parsed"
    doc = load_or_parse_html(path_for(report), parsed)
    if exhibit_path(report).exists():
        extra = load_or_parse_html(exhibit_path(report), parsed)
        doc = doc + [Page(len(doc) + p.index, p.text) for p in extra]
    return doc


def submissions_index(cik: str) -> dict[str, dict[str, str]]:
    """Accession -> form and primary document, over all of a company's filings.

    SEC's submissions file lists only the most recent filings; companies that file
    often (banks file thousands of prospectus supplements) have older ones in
    further files named in `filings.files`.
    """
    first = json.loads(sec_get(SUBMISSIONS.format(name=f"CIK{cik}.json")))
    pages_ = [first["filings"]["recent"]]
    for extra in first["filings"].get("files", []):
        time.sleep(0.2)
        pages_.append(json.loads(sec_get(SUBMISSIONS.format(name=extra["name"]))))
    index: dict[str, dict[str, str]] = {}
    for p in pages_:
        for acc, form, doc in zip(
            p["accessionNumber"], p["form"], p["primaryDocument"], strict=True
        ):
            index[acc] = {"form": form, "document": doc}
    return index


def fetch(company: Company, reports: list[AnnualReport]) -> list[Path]:
    missing = [r for r in reports if not path_for(r).exists()]
    if not missing:
        return []
    index = submissions_index(company.cik)
    written = []
    for r in missing:
        entry = index.get(r.accession)
        if entry is None or entry["form"] != "10-K":
            raise ValueError(f"{r.doc_name}: {r.accession} is not a 10-K in SEC's index ({entry})")
        time.sleep(0.3)  # well under SEC's 10 requests/second limit
        url = ARCHIVE.format(
            cik=int(company.cik), folder=r.accession.replace("-", ""), document=entry["document"]
        )
        path = path_for(r)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(sec_get(url))
        written.append(path)
    return written


def fetch_exhibits(company: Company, reports: list[AnnualReport]) -> list[Path]:
    """Download the document holding the financial statements, where it isn't the 10-K itself.

    Wells Fargo files a short 10-K that incorporates its annual report by reference;
    the statements are in a second document named after the filing's XBRL schema
    (wfc-20241231_d2.htm next to wfc-20241231.htm). When such a document is larger
    than the primary one, it is saved alongside and its pages follow the 10-K's.
    """
    written: list[Path] = []
    index: dict[str, dict[str, str]] | None = None
    for r in reports:
        if exhibit_path(r).exists():
            continue
        folder = r.accession.replace("-", "")
        time.sleep(0.3)
        listing = json.loads(
            sec_get(ARCHIVE.format(cik=int(company.cik), folder=folder, document="index.json"))
        )
        sizes = {i["name"]: int(i["size"] or 0) for i in listing["directory"]["item"]}
        schemas = [n[: -len(".xsd")] for n in sizes if n.endswith(".xsd")]
        if index is None:
            index = submissions_index(company.cik)
        primary = index[r.accession]["document"]
        # The filing's own documents are named after its schema (wfc-20241231.htm,
        # wfc-20241231_d2.htm); exhibits are named apart (wfc-1231x2024xex21.htm).
        own = [n for n in sizes if n.endswith(".htm") and n != primary
               and any(n.startswith(stem) for stem in schemas)]  # fmt: skip
        if not own:
            continue  # one document, as for most companies
        instance = max(own, key=lambda n: sizes[n])
        if sizes[instance] <= sizes.get(primary, 0):
            continue
        time.sleep(0.3)
        url = ARCHIVE.format(cik=int(company.cik), folder=folder, document=instance)
        exhibit_path(r).write_bytes(sec_get(url))
        written.append(exhibit_path(r))
    return written


def in_scope(company: Company) -> list[AnnualReport]:
    return [r for r in annual_reports(company) if r.label in YEARS]


def check() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for c in companies():
        for r in in_scope(c):
            doc = pages(r) if path_for(r).exists() else []
            rows.append({
                "doc_name": r.doc_name, "accession": r.accession, "period_end": str(r.period_end),
                "filed": str(r.filed), "label": r.label, "sec_fy": r.sec_fy,
                "label_differs_from_sec": r.sec_fy != r.label, "pages": len(doc),
            })  # fmt: skip
    summary = {
        "companies": len(companies()),
        "reports": len(rows),
        "downloaded": sum(r["pages"] > 0 for r in rows),
        "labels_differing_from_sec": [r["doc_name"] for r in rows if r["label_differs_from_sec"]],
        "pages": sum(r["pages"] for r in rows),
    }
    report = {"summary": summary, "reports": rows}
    CHECK_OUT.parent.mkdir(parents=True, exist_ok=True)
    CHECK_OUT.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["fetch", "exhibits", "check"])
    args = parser.parse_args()
    if args.command == "fetch":
        for c in companies():
            written = fetch(c, in_scope(c))
            print(f"{c.ticker}: {len(written)} downloaded")
    elif args.command == "exhibits":
        for c in companies():
            written = fetch_exhibits(c, in_scope(c))
            if written:
                print(f"{c.ticker}: {[p.name for p in written]}")
    else:
        print(json.dumps(check()["summary"], indent=2))


if __name__ == "__main__":
    main()
