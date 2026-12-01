"""Check the SEC companyfacts figures (D-020) and explain v1's wrong ones.

    python -m filing_analyst.evals.check_companyfacts

Needs the four companyfacts files (`python -m filing_analyst.facts.companyfacts fetch
NVDA WMT NFLX UNH`), the parsed FinanceBench PDFs, and the `v1-prototype`
git tag. Makes no network calls. Writes evals/results/companyfacts/check.json.

1. Latest revenue: the three most recent fiscal years per company, with the
   10-K accession number each figure comes from, so anyone can look it up.
2. Independent check: Netflix and Walmart 10-Ks are among the FinanceBench
   PDFs. Each one's income statement prints revenue for its fiscal year and
   the two before; every such figure from companyfacts should appear in the
   PDF text (Walmart reports in millions, Netflix in thousands).
3. v1's facts: for each v1 revenue / net income fact, which fiscal year's
   consolidated annual total (if any) its value actually is.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from filing_analyst.datasets.financebench import default_dir, load_documents, pdf_path
from filing_analyst.facts.companyfacts import (
    COMPANIES,
    NET_INCOME,
    REVENUE,
    Fact,
    annual_values,
    first_available,
    load,
)
from filing_analyst.ingest.pdf import load_or_parse

OUT = Path("evals/results/companyfacts/check.json")
FINANCEBENCH_COMPANY = {"NFLX": "Netflix", "WMT": "Walmart"}
SCALES = {"units": 1, "thousands": 1e3, "millions": 1e6}


def describe(fact: Fact) -> dict[str, Any]:
    return {
        "concept": fact.concept,
        "value_usd_m": round(fact.value / 1e6, 1),
        "period": f"{fact.start} to {fact.end}",
        "form": fact.form,
        "filed": str(fact.filed),
        "accession": fact.accession,
    }


def latest_revenue(data: dict[str, Any]) -> dict[str, Any]:
    years = sorted({f.end.year for c in REVENUE for f in annual_values(data, c)})
    out = {}
    for year in years[-3:]:
        fact = first_available(data, REVENUE, year)
        if fact is not None:
            out[str(year)] = describe(fact)
    return out


def printed(value: float, text: str) -> str | None:
    """The scale at which `value` (in USD) appears in `text` as a full number."""
    for scale, divisor in (("millions", 1e6), ("thousands", 1e3)):
        if value % divisor == 0:
            number = f"{value / divisor:,.0f}"
            if re.search(rf"(?<![\d,.]){re.escape(number)}(?![\d,]|\.\d)", text):
                return scale
    return None


def against_pdfs(ticker: str, data: dict[str, Any]) -> dict[str, Any]:
    """Revenue in companyfacts vs revenue printed in the company's FinanceBench 10-Ks."""
    company = FINANCEBENCH_COMPANY[ticker]
    root = default_dir()
    checks = []
    for doc in load_documents(root):
        m = re.fullmatch(r"[A-Z]+_(\d{4})_10K", doc.doc_name)
        if doc.company != company or not m:
            continue
        pages = load_or_parse(pdf_path(doc.doc_name, root), root / "parsed")
        text = "\n".join(p.text for p in pages)
        filing_year = int(m.group(1))
        for year in (filing_year, filing_year - 1, filing_year - 2):
            # Every annual-filing value for the year: the original and any restatement.
            values = [f for c in REVENUE for f in annual_values(data, c) if f.end.year == year]
            if not values:
                continue
            latest = first_available(data, REVENUE, year)
            found = [(f, printed(f.value, text)) for f in values]
            found = [(f, s) for f, s in found if s]
            checks.append(
                {
                    "pdf": doc.doc_name,
                    "fiscal_year": year,
                    "companyfacts_usd_m": round(latest.value / 1e6, 1) if latest else None,
                    "printed_in_pdf": bool(found),
                    "matches_latest": any(
                        latest is not None and f.value == latest.value for f, _ in found
                    ),
                    "scale_in_pdf": found[0][1] if found else None,
                }
            )
    return {
        # Each filing prints three years, so most years are checked more than once.
        "filings": len({c["pdf"] for c in checks}),
        "distinct_fiscal_years": len({c["fiscal_year"] for c in checks}),
        "checked": len(checks),  # (filing, fiscal year) pairs
        "printed_in_pdf": sum(c["printed_in_pdf"] for c in checks),
        "matches_latest_value": sum(c["matches_latest"] for c in checks),
        "details": checks,
    }


def v1_facts() -> list[dict[str, Any]]:
    raw = subprocess.run(
        ["git", "show", "v1-prototype:data/financial_facts.json"],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    facts: list[dict[str, Any]] = json.loads(raw)
    return facts


def explain_v1(facts: list[dict[str, Any]], data_by_ticker: dict[str, dict[str, Any]]) -> dict:
    rows = []
    for f in facts:
        if f["quarter"] != "FY" or f["concept"] not in REVENUE + NET_INCOME:
            continue
        usd = f["value"] * SCALES[f["scale"]]
        concepts = REVENUE if f["concept"] in REVENUE else NET_INCOME
        actual = sorted(
            {
                c.end.year
                for concept in concepts
                for c in annual_values(data_by_ticker[f["ticker"]], concept)
                if abs(c.value - usd) < 0.5 * SCALES[f["scale"]]
            }
        )
        rows.append(
            {
                "ticker": f["ticker"],
                "concept": f["concept"],
                "v1_fiscal_year": f["fiscal_year"],
                "v1_value_usd_m": round(usd / 1e6, 1),
                "is_annual_total_for": actual,
                "years_shifted": [f["fiscal_year"] - y for y in actual],
                "v1_source": Path(f["source_file"]).name,
            }
        )
    outcome = Counter(
        "not a consolidated annual total"
        if not r["is_annual_total_for"]
        else f"total for {r['years_shifted'][0]} year(s) earlier"
        if r["years_shifted"][0]
        else "correct year"
        for r in rows
    )
    return {"facts": len(rows), "outcome": dict(outcome), "details": rows}


def main() -> None:
    data = {ticker: load(ticker) for ticker in COMPANIES}
    report = {
        "latest_revenue": {t: latest_revenue(d) for t, d in data.items()},
        "revenue_vs_financebench_pdfs": {t: against_pdfs(t, data[t]) for t in FINANCEBENCH_COMPANY},
        "v1_facts": explain_v1(v1_facts(), data),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    for ticker, years in report["latest_revenue"].items():
        print(ticker, {y: v["value_usd_m"] for y, v in years.items()})
    for ticker, r in report["revenue_vs_financebench_pdfs"].items():
        print(
            f"{ticker}: {r['printed_in_pdf']}/{r['checked']} (filing, year) checks printed in "
            f"{r['filings']} 10-K PDFs, covering {r['distinct_fiscal_years']} fiscal years; "
            f"{r['matches_latest_value']} match the latest value"
        )
    print("v1:", report["v1_facts"]["outcome"])


if __name__ == "__main__":
    main()
