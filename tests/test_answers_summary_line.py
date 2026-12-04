"""A run where every question failed still reports, instead of crashing."""

from filing_analyst.evals.answers import summarize, summarize_line


def test_all_errors_has_a_summary_line() -> None:
    result = summarize([{"label": "error"}], "gemini-3.8-flash", "gemini-4-argon")
    assert summarize_line(result) == "no judged answers (errors 1, unjudged 0)"
