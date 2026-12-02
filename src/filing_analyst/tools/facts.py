"""`xbrl_facts`: read-only SQL over every fact companies reported in XBRL (D-033).

    python -m filing_analyst.tools.facts load AAPL MSFT ...   # or --analyst-set
    python -m filing_analyst.tools.facts sql "SELECT ..."

The store is one DuckDB file with one table, `facts`: a row per value a company
reported, as SEC's companyfacts data lists it. A value reported again in a later
filing (a comparative year, a restatement) appears once per filing, so every row
can be cited by its accession number. `fiscal_year` is the company's own label for
the fiscal year the period falls in, computed as in the analyst set (D-032): Target's
fiscal 2024 ended February 1, 2025. The model never has to work that out.

A query must be a single SELECT (or WITH ... SELECT). It runs on a read-only
connection with external access turned off, so it can't read files or the network;
it returns at most 200 rows and is stopped after 10 seconds.

Company facts are read from the saved snapshot under data/sec/companyfacts when
there is one, so an evaluation sees the same data its gold was built from;
otherwise they are fetched through the EDGAR client.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import tempfile
import threading
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb

from filing_analyst.config import get_settings
from filing_analyst.tools import edgar

MAX_ROWS = 200
TIMEOUT_S = 10.0
FORBIDDEN = re.compile(
    r"\b(?:attach|copy|create|delete|detach|drop|export|import|insert|install|load|pragma|"
    r"replace|set|update|alter|call|checkpoint|vacuum|read_\w+|glob)\b",
    re.IGNORECASE,
)

SCHEMA = """Table facts: one row per value a company reported in XBRL.
  ticker, company, cik      the company
  concept                   us-gaap concept, e.g. Revenues, NetIncomeLoss, OperatingIncomeLoss
  unit                      USD, USD/shares, shares, pure
  value                     the reported number, in units (USD, not millions)
  period_start, period_end  dates; period_start is NULL for balance-sheet (point in time) values
  days                      period length in days (about 365 annual, about 91 one quarter)
  fiscal_year               the company's own label for the fiscal year the period ends in
  form, filed, accession    the filing that reported this value (10-K, 10-Q, ...)
A value is repeated by every filing that reports it (later years show comparatives,
sometimes restated); pick the filing you mean by form, filed or accession.
Table metrics(metric, concept, priority): concepts to try in order for common
metrics, since companies tag the same line differently."""

# Concepts to try in order, for metrics companies tag differently (D-032).
METRICS: dict[str, list[str]] = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "SalesRevenueNet", "RevenuesNetOfInterestExpense"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsToAcquireOilAndGasPropertyAndEquipment"],
    "rnd": ["ResearchAndDevelopmentExpense"],
    "sga": ["SellingGeneralAndAdministrativeExpense"],
    "buybacks": ["PaymentsForRepurchaseOfCommonStock"],
    "dividends": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "inventory": ["InventoryNet"],
    "net_interest_income": ["InterestIncomeExpenseNet"],
}  # fmt: skip


def store_path() -> Path:
    return get_settings().data_dir / "facts.duckdb"


def snapshot(cik: str) -> dict[str, Any]:
    path = get_settings().data_dir / "sec" / "companyfacts" / f"CIK{cik}.json"
    if path.exists():
        loaded: dict[str, Any] = json.loads(path.read_text())
        return loaded
    return edgar.companyfacts(cik)


def nominal_year(end: date) -> int:
    return (end - timedelta(days=7)).year


def fiscal_labels(rows: list[dict[str, Any]]) -> list[tuple[date, int]]:
    """(fiscal year end, label) for each annual period a company reported in a 10-K."""
    ends: dict[str, date] = {}
    fy: dict[str, Counter[int]] = {}
    for r in rows:
        if r["form"] == "10-K" and r["days"] is not None and 330 <= r["days"] <= 400:
            ends[r["accession"]] = max(ends.get(r["accession"], r["period_end"]), r["period_end"])
            if r["fy"] is not None:
                fy.setdefault(r["accession"], Counter())[r["fy"]] += 1
    offsets = Counter(
        fy[a].most_common(1)[0][0] - nominal_year(end) for a, end in ends.items() if a in fy
    )
    offset = offsets.most_common(1)[0][0] if offsets else 0
    return sorted({(end, nominal_year(end) + offset) for end in ends.values()})


def shift_years(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # February 29
        return d.replace(year=d.year + years, day=28)


def label_for(end: date, years: list[tuple[date, int]]) -> int | None:
    """The fiscal year a period ending on `end` belongs to, by the company's own labels.

    It is anchored on the nearest fiscal year end a 10-K reported, on or after `end`
    (within a week), and counted back a whole year at a time from there: so a first
    10-K's comparative years, and years between 10-Ks, get their own labels. A period
    after the last reported year counts forward from that year.
    """
    if not years:
        return None
    week = timedelta(days=7)
    later = [(year_end, label) for year_end, label in years if end <= year_end + week]
    if later:
        anchor_end, label = later[0]
        back = 0
        while end <= shift_years(anchor_end, -(back + 1)) + week:
            back += 1
        return label - back
    last_end, label = years[-1]
    ahead = 1
    while end > shift_years(last_end, ahead) + week:
        ahead += 1
    return label + ahead


def rows_for(
    ticker: str, company_name: str, cik: str, data: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for concept, body in data.get("facts", {}).get("us-gaap", {}).items():
        for unit, entries in body.get("units", {}).items():
            for e in entries:
                start = date.fromisoformat(e["start"]) if "start" in e else None
                end = date.fromisoformat(e["end"])
                rows.append({
                    "ticker": ticker, "company": company_name, "cik": cik, "concept": concept,
                    "unit": unit, "value": float(e["val"]), "period_start": start,
                    "period_end": end, "days": (end - start).days if start else None,
                    "form": e.get("form", ""), "filed": date.fromisoformat(e["filed"]),
                    "accession": e.get("accn", ""), "fy": e.get("fy"),
                })  # fmt: skip
    years = fiscal_labels(rows)
    for r in rows:
        # SEC's own `fy` stays out of the table: it is per filing and sometimes wrong (D-032).
        r["fiscal_year"] = label_for(r["period_end"], years)
    return rows


COLUMNS = ["ticker", "company", "cik", "concept", "unit", "value", "period_start", "period_end",
           "days", "fiscal_year", "form", "filed", "accession"]  # fmt: skip


def load(tickers: list[str], path: Path | None = None) -> int:
    """Add (or replace) these companies in the store; returns the rows written."""
    path = path or store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS facts (ticker VARCHAR, company VARCHAR, cik VARCHAR, "
            "concept VARCHAR, unit VARCHAR, value DOUBLE, period_start DATE, period_end DATE, "
            "days INTEGER, fiscal_year INTEGER, form VARCHAR, filed DATE, accession VARCHAR)"
        )
        con.execute(
            "CREATE OR REPLACE TABLE metrics (metric VARCHAR, concept VARCHAR, priority INTEGER)"
        )
        con.executemany(
            "INSERT INTO metrics VALUES (?, ?, ?)",
            [(m, c, i) for m, cs in METRICS.items() for i, c in enumerate(cs, 1)],
        )
        written = 0
        for ticker in tickers:
            ident = edgar.company(ticker)
            rows = rows_for(ident.ticker, ident.name, ident.cik, snapshot(ident.cik))
            con.execute("DELETE FROM facts WHERE ticker = ?", [ident.ticker])
            with tempfile.TemporaryDirectory() as tmp:
                # One bulk load: a company has a few hundred thousand facts, too many to
                # insert row by row.
                staged = Path(tmp) / "facts.csv"
                with staged.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(COLUMNS)
                    writer.writerows([r[c] for c in COLUMNS] for r in rows)
                con.execute(
                    "INSERT INTO facts SELECT * FROM read_csv(?, header = true, columns = {"
                    "'ticker': 'VARCHAR', 'company': 'VARCHAR', 'cik': 'VARCHAR', "
                    "'concept': 'VARCHAR', 'unit': 'VARCHAR', 'value': 'DOUBLE', "
                    "'period_start': 'DATE', 'period_end': 'DATE', 'days': 'INTEGER', "
                    "'fiscal_year': 'INTEGER', 'form': 'VARCHAR', 'filed': 'DATE', "
                    "'accession': 'VARCHAR'})",
                    [str(staged)],
                )
            written += len(rows)
        return written
    finally:
        con.close()


def check_sql(sql: str) -> str:
    """The query, if it is one read-only statement; raises ValueError otherwise."""
    text = sql.strip().rstrip(";").strip()
    if ";" in text:
        raise ValueError("one statement only")
    if not re.match(r"^(select|with)\b", text, re.IGNORECASE):
        raise ValueError("only SELECT queries")
    if FORBIDDEN.search(re.sub(r"'[^']*'", "''", text)):  # string literals may say anything
        raise ValueError("the query uses a statement or function that isn't allowed")
    return text


def sql(query: str, path: Path | None = None) -> dict[str, Any]:
    """Run one read-only query: column names, up to MAX_ROWS rows, and whether it was cut."""
    text = check_sql(query)
    # The engine enforces what the regex only screens: with external access off, no
    # query can read a file (SELECT * FROM '.env', parquet_scan(...)) or the network.
    # One thread: a query without ORDER BY then returns its rows in the same order every
    # time. With several, DISTINCT and GROUP BY results came back in a different order from
    # run to run, which changed the text an agent saw and broke exact replay (D-035).
    con = duckdb.connect(
        str(path or store_path()),
        read_only=True,
        config={"enable_external_access": False, "threads": 1},
    )
    timer = threading.Timer(TIMEOUT_S, con.interrupt)
    timer.start()
    try:
        cursor = con.execute(text)
        columns = [d[0] for d in cursor.description or []]
        rows = cursor.fetchmany(MAX_ROWS + 1)
    except duckdb.InterruptException as e:
        raise TimeoutError(f"query stopped after {TIMEOUT_S:.0f} s") from e
    except duckdb.Error as e:
        raise ValueError(f"query failed: {e}") from e
    finally:
        timer.cancel()
        con.close()
    return {
        "columns": columns,
        "rows": [[v.isoformat() if isinstance(v, date) else v for v in r] for r in rows[:MAX_ROWS]],
        "truncated": len(rows) > MAX_ROWS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ld = sub.add_parser("load")
    ld.add_argument("tickers", nargs="*")
    ld.add_argument("--analyst-set", action="store_true", help="the analyst set's 33 companies")
    q = sub.add_parser("sql")
    q.add_argument("query")
    args = parser.parse_args()
    if args.command == "load":
        tickers = list(args.tickers)
        if args.analyst_set:
            from filing_analyst.datasets.analyst_filings import companies

            tickers += [c.ticker for c in companies()]
        print(f"{load(tickers)} rows for {len(tickers)} companies -> {store_path()}")
    else:
        print(json.dumps(sql(args.query), indent=2, default=str))


if __name__ == "__main__":
    main()
