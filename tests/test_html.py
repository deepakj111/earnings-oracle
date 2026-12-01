"""EDGAR inline-XBRL HTML: pages, paragraphs, tables and hidden XBRL metadata."""

from filing_analyst.ingest.html import clean_row, parse_html

FILING = """<?xml version='1.0' encoding='ASCII'?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL">
<head><title>nvda-20260125</title><style>div { color: black }</style></head>
<body>
<div style="display:none"><ix:header><ix:hidden>
  <ix:nonNumeric name="dei:AmendmentFlag">false</ix:nonNumeric>
</ix:hidden></ix:header></div>
<div><span>NVIDIA CORPORATION</span></div><div><span>ANNUAL REPORT</span></div>
<div style="text-align:center"><span>1</span></div>
<hr style="page-break-after:always"/>
<div><span style="font-weight:700">Item 7. Management&#8217;s Discussion</span></div>
<div><span>Revenue grew </span><span>65%</span><span> year on year.</span></div>
<table>
  <tr><td></td><td colspan="3">Year Ended</td></tr>
  <tr><td>Revenue</td><td>$</td>
    <td><ix:nonFraction name="us-gaap:Revenues">215,938</ix:nonFraction></td><td></td></tr>
  <tr><td>Net loss</td><td>$</td><td>(1,234</td><td>)</td></tr>
  <tr><td>Gross margin</td><td>71.1</td><td>%</td></tr>
  <tr><td></td><td></td></tr>
</table>
<div>After&#160;&#160;the   table.<br/>Second line.</div>
<hr style="page-break-after: always"/>
<div style="page-break-before:always"><span>Item 8.</span></div>
<hr style="page-break-after:always"/>
</body></html>
"""


def test_pages_split_at_page_breaks() -> None:
    pages = parse_html(FILING)
    assert [p.index for p in pages] == [0, 1, 2, 3]
    assert pages[0].text == "NVIDIA CORPORATION\nANNUAL REPORT\n1"
    assert pages[2].text == ""  # a break rule followed by a break-before block
    assert pages[3].text == "Item 8."


def test_paragraphs_are_lines_and_inline_spans_are_joined() -> None:
    text = parse_html(FILING)[1].text
    apostrophe = "\N{RIGHT SINGLE QUOTATION MARK}"  # from &#8217;
    assert f"Item 7. Management{apostrophe}s Discussion\nRevenue grew 65% year on year." in text
    assert "After the table.\nSecond line." in text


def test_tables_become_clean_rows() -> None:
    lines = parse_html(FILING)[1].text.splitlines()
    assert "Year Ended" in lines
    assert "Revenue | $215,938" in lines
    assert "Net loss | $(1,234)" in lines
    assert "Gross margin | 71.1%" in lines


def test_hidden_xbrl_metadata_and_head_are_dropped() -> None:
    text = "\n".join(p.text for p in parse_html(FILING))
    assert "AmendmentFlag" not in text and "false" not in text
    assert "nvda-20260125" not in text and "color" not in text


def test_clean_row() -> None:
    assert clean_row(["Revenue", "", "$", "60,922", ""]) == ["Revenue", "$60,922"]
    assert clean_row(["(", "12", ")", "%"]) == ["(12)%"]
    assert clean_row(["", " "]) == []


def test_malformed_markup_does_not_crash() -> None:
    pages = parse_html("<div>open <span>never closed<table><tr><td>a</td></div></p>tail")
    assert "open never closed" in pages[0].text
