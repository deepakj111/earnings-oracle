from filing_analyst.ingest.pdf import normalize


def test_normalize_keeps_line_structure() -> None:
    raw = "Revenue   \r\n2023\t\r\n\r\n\r\n\r\nNet income\x00 \n"
    assert normalize(raw) == "Revenue\n2023\n\nNet income"


def test_normalize_keeps_table_columns_on_one_line() -> None:
    row = "Net sales $ 32,184 $ 32,765"
    assert normalize(row) == row
