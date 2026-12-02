"""xbrl_facts: fiscal labels, the read-only guard and the row limit (D-033). No network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from filing_analyst.tools import edgar, facts


def companyfacts(
    entries: list[tuple[str, str | None, str, float, str, int | None]],
) -> dict[str, Any]:
    """(concept, start, end, value, form, sec_fy) per reported value."""
    out: dict[str, Any] = {"facts": {"us-gaap": {}}}
    for concept, start, end, value, form, fy in entries:
        # One filing per fiscal year: a 10-K's comparative years share its accession.
        e = {
            "end": end,
            "val": value,
            "form": form,
            "filed": end,
            "accn": f"{form}-fy{fy}",
            "fy": fy,
        }
        if start:
            e["start"] = start
        units = out["facts"]["us-gaap"].setdefault(concept, {"units": {"USD": []}})["units"]
        units["USD"].append(e)
    return out


TARGET_LIKE = companyfacts([
    ("Revenues", "2023-01-29", "2024-02-03", 107.4e9, "10-K", 2023),
    ("Revenues", "2024-02-04", "2025-02-01", 106.6e9, "10-K", 2024),
    ("Revenues", "2025-02-02", "2026-01-31", 104.8e9, "10-K", 2025),
    ("Revenues", "2026-08-03", "2026-11-01", 25.0e9, "10-Q", 2026),  # a quarter after the last 10-K
    ("Assets", None, "2026-01-31", 57.0e9, "10-K", 2025),
])  # fmt: skip


def test_fiscal_labels_are_the_companys_own() -> None:
    rows = facts.rows_for("TGT", "Target", "0000027419", TARGET_LIKE)
    by_end = {(r["concept"], str(r["period_end"])): r["fiscal_year"] for r in rows}
    assert by_end[("Revenues", "2025-02-01")] == 2024  # named by the year it starts in
    assert by_end[("Assets", "2026-01-31")] == 2025  # a balance at the year end
    assert by_end[("Revenues", "2026-11-01")] == 2026  # a quarter of the year not yet reported


def test_a_year_ending_january_first_is_labelled_with_the_december_before() -> None:
    jnj = companyfacts([("Revenues", "2022-01-03", "2023-01-01", 95e9, "10-K", 2022),
                        ("Revenues", "2023-01-02", "2023-12-31", 85e9, "10-K", 2023)])  # fmt: skip
    rows = facts.rows_for("JNJ", "Johnson & Johnson", "0000200406", jnj)
    assert sorted(r["fiscal_year"] for r in rows) == [2022, 2023]


@pytest.mark.parametrize("query", [
    "DROP TABLE facts", "SELECT 1; DROP TABLE facts", "COPY facts TO 'x.csv'",
    "SELECT * FROM read_csv('secrets.csv')", "ATTACH 'other.db'", "INSTALL httpfs",
])  # fmt: skip
def test_only_one_read_only_select_is_accepted(query: str) -> None:
    with pytest.raises(ValueError):
        facts.check_sql(query)


def test_words_inside_string_literals_are_not_mistaken_for_statements() -> None:
    sql = "SELECT * FROM facts WHERE concept = 'PaymentsForRepurchaseOfCommonStock' -- update"
    assert facts.check_sql("SELECT company FROM facts WHERE company = 'Insert Corp'")
    assert facts.check_sql(sql.split(" --")[0])


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(edgar, "company", lambda t: edgar.CompanyId(t, "0000027419", "Target"))
    monkeypatch.setattr(facts, "snapshot", lambda cik: TARGET_LIKE)
    path = tmp_path / "facts.duckdb"
    facts.load(["TGT"], path)
    return path


def test_queries_return_rows_with_dates_and_citations(store: Path) -> None:
    out = facts.sql(
        "SELECT fiscal_year, value, accession FROM facts WHERE form = '10-K' "
        "AND concept = 'Revenues' ORDER BY fiscal_year", store,
    )  # fmt: skip
    assert out["columns"] == ["fiscal_year", "value", "accession"]
    assert out["rows"][1] == [2024, 106.6e9, "10-K-fy2024"] and not out["truncated"]
    concepts = facts.sql(
        "SELECT concept FROM metrics WHERE metric = 'revenue' ORDER BY priority", store
    )
    assert concepts["rows"][0] == ["Revenues"]


def test_results_stop_at_the_row_limit(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(facts, "MAX_ROWS", 2)
    out = facts.sql("SELECT * FROM facts", store)
    assert len(out["rows"]) == 2 and out["truncated"]


def test_loading_a_company_again_replaces_its_rows(store: Path) -> None:
    facts.load(["TGT"], store)
    assert facts.sql("SELECT count(*) FROM facts", store)["rows"] == [[5]]


@pytest.mark.parametrize("query", [
    "SELECT * FROM 'x.csv'", "SELECT * FROM 'data/private/notes.csv'",
    "SELECT * FROM parquet_scan('x.parquet')", "SELECT * FROM sniff_csv('x.csv')",
])  # fmt: skip
def test_the_engine_refuses_file_reads_the_regex_lets_through(
    store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, query: str
) -> None:
    import duckdb

    # Real files in the working directory, so a refusal can only come from the setting.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x.csv").write_text("secret\n1\n")
    (tmp_path / "data" / "private").mkdir(parents=True)
    (tmp_path / "data" / "private" / "notes.csv").write_text("note\n1\n")
    duckdb.connect().execute("COPY (SELECT 1 AS a) TO 'x.parquet' (FORMAT parquet)")
    facts.check_sql(query)  # the regex lets it through ...
    control = duckdb.connect(str(store), read_only=True)  # ... a plain connection reads the file
    assert control.execute(query).fetchall()
    control.close()
    with pytest.raises(ValueError, match="file system operations are disabled"):
        facts.sql(query, store)


def test_a_first_10ks_comparative_years_get_their_own_labels() -> None:
    first = companyfacts([
        ("Revenues", "2022-01-01", "2022-12-31", 3.0e9, "10-K", 2023),  # comparatives in the
        ("Revenues", "2021-01-01", "2021-12-31", 2.0e9, "10-K", 2023),  # first 10-K, FY2023
        ("Revenues", "2023-01-01", "2023-12-31", 4.0e9, "10-K", 2023),
        ("Assets", None, "2022-12-31", 9.0e9, "10-K", 2023),
        ("Revenues", "2025-01-01", "2025-12-31", 6.0e9, "10-K", 2025),  # no FY2024 10-K
        ("Revenues", "2024-01-01", "2024-12-31", 5.0e9, "10-K", 2025),
        ("Revenues", "2027-01-01", "2027-12-31", 8.0e9, "10-Q", 2027),  # two years after
    ])  # fmt: skip
    rows = facts.rows_for("NEW", "New Co", "0000000001", first)
    by_end = {(r["concept"], str(r["period_end"])): r["fiscal_year"] for r in rows}
    assert [by_end[("Revenues", f"{y}-12-31")] for y in (2021, 2022, 2023, 2024, 2025, 2027)] == [
        2021, 2022, 2023, 2024, 2025, 2027]  # fmt: skip
    assert by_end[("Assets", "2022-12-31")] == 2022


def test_a_query_without_order_by_returns_the_same_rows_every_time(tmp_path: Path) -> None:
    """Several threads reorder DISTINCT and GROUP BY output between runs; one thread doesn't,
    and an agent's cached conversation can only replay if its tool results repeat."""
    import duckdb

    store = tmp_path / "big.duckdb"
    con = duckdb.connect(str(store))
    con.execute("CREATE TABLE facts AS SELECT i % 997 AS a, (i * 7919) % 100003 AS b "
                "FROM range(1500000) t(i)")  # fmt: skip
    con.close()
    query = "SELECT DISTINCT a, b FROM facts WHERE b % 3 = 0"
    first = facts.sql(query, store)["rows"]
    assert len(first) == 200  # cut at the row limit, so the order is what is compared
    assert all(facts.sql(query, store)["rows"] == first for _ in range(8))
