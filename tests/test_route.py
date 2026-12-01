import pytest

from filing_analyst.retrieve.route import Filing, Router, filing_from_name

FILINGS = [
    filing_from_name("JOHNSON_JOHNSON_2022_10K", "Johnson & Johnson", 2022),
    filing_from_name("JOHNSON_JOHNSON_2023Q2_10Q", "Johnson & Johnson", 2023),
    filing_from_name("JOHNSON_JOHNSON_2023_10K", "Johnson & Johnson", 2023),
    filing_from_name("AMERICANEXPRESS_2022_10K", "American Express", 2022),
    filing_from_name("COCACOLA_2021_10K", "Coca-Cola", 2021),
    filing_from_name("BLOCK_2020_10K", "Block", 2020),
    filing_from_name("BESTBUY_2019_10K", "Best Buy", 2019),
]


@pytest.fixture
def router() -> Router:
    return Router(FILINGS)


def test_filing_name_parsing() -> None:
    assert filing_from_name("JPMORGAN_2021Q1_10Q", "JPMorgan", 2021) == Filing(
        "JPMORGAN_2021Q1_10Q", "JPMorgan", 2021, 1
    )
    assert filing_from_name("PEPSICO_2023_8K_dated-2023-05-05", "PepsiCo", 2023).quarter is None


@pytest.mark.parametrize(
    ("question", "company"),
    [
        ("Are JnJ's FY2022 financials those of a high growth company?", "Johnson & Johnson"),
        ("Does AMEX have an improving operating margin?", "American Express"),
        ("What is Coca Cola's dividend payout ratio?", "Coca-Cola"),
        ("How much did Block (formerly known as Square) generate?", "Block"),
        ("What did BESTBUY report?", "Best Buy"),
    ],
)
def test_company_aliases(router: Router, question: str, company: str) -> None:
    assert router.companies(question) == {company}


def test_common_words_need_capitals(router: Router) -> None:
    assert router.companies("Shares were sold in a block trade.") == set()


@pytest.mark.parametrize(
    ("question", "years"),
    [
        ("capex in FY2018", [2018]),
        ("from FY21 to FY22", [2021, 2022]),
        ("as of fiscal 2022", [2022]),
        ("between 2022 and the 2021 fiscal period", [2022, 2021]),
        ("no period here, 10-K only", []),
    ],
)
def test_years(question: str, years: list[int]) -> None:
    assert Router.years(question) == years


@pytest.mark.parametrize(
    ("question", "quarter"),
    [("in 2021 Q1", 1), ("the second fiscal quarter of 2023", 2), ("full year", None)],
)
def test_quarter(question: str, quarter: int | None) -> None:
    assert Router.quarter(question) == quarter


def test_levels_narrow_progressively(router: Router) -> None:
    q = "Did JnJ's net earnings rise in Q2 of FY2023?"
    assert router.route(q, "company") == {
        "JOHNSON_JOHNSON_2022_10K",
        "JOHNSON_JOHNSON_2023Q2_10Q",
        "JOHNSON_JOHNSON_2023_10K",
    }
    assert router.route(q, "company_year") == {
        "JOHNSON_JOHNSON_2023Q2_10Q",
        "JOHNSON_JOHNSON_2023_10K",
    }
    # A quarter keeps that quarter's filing plus annual filings.
    assert router.route(q, "company_year_quarter") == {
        "JOHNSON_JOHNSON_2023Q2_10Q",
        "JOHNSON_JOHNSON_2023_10K",
    }


def test_year_window_includes_the_next_annual_report(router: Router) -> None:
    assert router.route("JnJ revenue in FY2022", "company_year") == {
        "JOHNSON_JOHNSON_2022_10K",
        "JOHNSON_JOHNSON_2023Q2_10Q",
        "JOHNSON_JOHNSON_2023_10K",
    }


def test_empty_narrowing_falls_back_to_wider_set(router: Router) -> None:
    assert router.route("Best Buy results in FY2030", "company_year") == {"BESTBUY_2019_10K"}


def test_no_company_means_search_everything(router: Router) -> None:
    assert router.route("What is EBITDA?", "company_year") is None


# Known limits, pinned so a change to them is deliberate. Retrieval was frozen when
# the test split was evaluated (D-016), so these are recorded, not fixed (D-030).
def test_known_limit_any_19xx_or_20xx_number_counts_as_a_year(router: Router) -> None:
    question = "Did JnJ's FY2022 10-K describe its notes due 2030?"
    assert Router.years(question) == [2022, 2030]
    # The latest "year" wins; no filing is in 2030-31, so routing falls back to every
    # Johnson & Johnson filing instead of the FY2022 ones.
    assert router.route(question, "company_year") == {
        "JOHNSON_JOHNSON_2022_10K", "JOHNSON_JOHNSON_2023Q2_10Q", "JOHNSON_JOHNSON_2023_10K",
    }  # fmt: skip
    assert Router.years("Revenue was $2,050 million") == []  # a thousands comma breaks it


def test_known_limit_the_year_window_only_looks_forward(router: Router) -> None:
    # A question's year keeps that year's and the next year's filings, never the year
    # before, so a filing labelled earlier than the period it covers is left out.
    assert router.route("What was JnJ's FY2023 revenue?", "company_year") == {
        "JOHNSON_JOHNSON_2023Q2_10Q", "JOHNSON_JOHNSON_2023_10K",
    }  # fmt: skip
