from filing_analyst.retrieve.analyzer import analyze


def test_finance_analyzer_splits_years_and_keeps_numbers() -> None:
    [tokens] = analyze(["FY2017 capex of 1,577 in the 10-K"], "finance")
    assert tokens == ["fy", "2017", "capex", "1,577", "10", "k"]


def test_finance_analyzer_drops_instruction_words_and_stems() -> None:
    [tokens] = analyze(["What were the expenditures? Please round your answer."], "finance")
    assert tokens == ["expenditur"]


def test_query_and_document_forms_match_after_stemming() -> None:
    [q], [d] = (
        analyze(["capital expenditure"], "finance"),
        analyze(["Capital expenditures"], "finance"),
    )
    assert q == d
