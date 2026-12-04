"""Agreement between two judges counts only correct against not correct."""

from filing_analyst.evals.rejudge import agreement


def test_declined_and_incorrect_count_as_the_same_outcome() -> None:
    pairs = [("correct", "correct"), ("declined", "incorrect"), ("incorrect", "correct")]
    result = agreement(pairs)
    assert result["agree"] == 2 and result["share"] == 0.6667
    assert result["old_not_correct"] == 2 and result["of_them_new_not_correct"] == 1
