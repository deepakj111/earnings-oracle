"""The traps v1 fell into, as tests: filing-year vs fact-year, period length, restatements."""

from datetime import date
from typing import Any

from finrag.facts.companyfacts import annual_value, first_available


def entry(val: float, start: str | None, end: str, form: str, filed: str, fy: int) -> dict:
    e: dict[str, Any] = {
        "val": val,
        "end": end,
        "form": form,
        "filed": filed,
        "fy": fy,
        "accn": "x",
    }
    if start:
        e["start"] = start
    return e


DATA = {
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        # FY2024 10-K (fy=2024) reports both FY2024 and the FY2023 comparative.
                        entry(130.0, "2024-01-29", "2025-01-26", "10-K", "2025-02-26", 2025),
                        entry(60.9, "2023-01-30", "2024-01-28", "10-K", "2025-02-26", 2025),
                        # Original FY2023 figure from the FY2023 10-K, later restated above.
                        entry(60.0, "2023-01-30", "2024-01-28", "10-K", "2024-02-21", 2024),
                        # A quarter and a year-to-date period inside FY2025, from 10-Qs.
                        entry(35.1, "2024-07-29", "2024-10-27", "10-Q", "2024-11-20", 2025),
                        entry(91.0, "2024-01-29", "2024-10-27", "10-Q", "2024-11-20", 2025),
                    ]
                }
            },
            "Assets": {
                "units": {
                    "USD": [
                        entry(111.6, None, "2025-01-26", "10-K", "2025-02-26", 2025),
                        entry(65.7, None, "2024-01-28", "10-K", "2025-02-26", 2025),
                    ]
                }
            },
        }
    }
}


def test_fact_year_comes_from_period_end_not_filing_fy() -> None:
    fy2024 = annual_value(DATA, "Revenues", 2024)
    assert fy2024 is not None and fy2024.end == date(2024, 1, 28)


def test_latest_filing_wins_for_restated_periods() -> None:
    fy2024 = annual_value(DATA, "Revenues", 2024)
    assert fy2024 is not None and fy2024.value == 60.9


def test_quarters_and_year_to_date_are_excluded() -> None:
    fy2025 = annual_value(DATA, "Revenues", 2025)
    assert fy2025 is not None and fy2025.value == 130.0


def test_point_in_time_items() -> None:
    assets = annual_value(DATA, "Assets", 2024)
    assert assets is not None and assets.value == 65.7 and assets.start is None


def test_missing_year_and_concept_fallback() -> None:
    assert annual_value(DATA, "Revenues", 2019) is None
    fact = first_available(DATA, ["SalesRevenueNet", "Revenues"], 2025)
    assert fact is not None and fact.concept == "Revenues"
