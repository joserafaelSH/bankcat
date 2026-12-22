import csv
import datetime as dt
from decimal import Decimal
from pathlib import Path

from bankcat.categorize import Categorized
from bankcat.output import COLUMNS, format_amount, summarize, write_csv
from bankcat.records import Transaction


def item(line: int, description: str, amount: str, category: str) -> Categorized:
    t = Transaction(line, dt.date(2026, 11, line), description, Decimal(amount))
    return Categorized(t, category, "llm")


def test_format_amount() -> None:
    assert format_amount(Decimal("-1234.5")) == "-1234,50"


def test_write_csv(tmp_path: Path) -> None:
    out = tmp_path / "out.csv"
    items = [item(2, "PADARIA", "-12.50", "Groceries"), item(3, "=HYPERLINK(1)", "100", "Income")]
    items[1].transaction.flags.append("zero amount")

    write_csv(out, items)

    assert out.read_bytes().startswith(b"\xef\xbb\xbf")  # BOM, so Excel reads UTF-8
    with out.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    assert tuple(rows[0]) == COLUMNS
    assert rows[1] == ["2", "2026-11-02", "PADARIA", "-12,50", "Groceries", "llm", "", ""]
    assert rows[2][2] == "'=HYPERLINK(1)"  # formula neutralized
    assert rows[2][6:] == ["yes", "zero amount"]
    assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]  # no temp file left


def test_summarize_orders_by_absolute_total() -> None:
    items = [
        item(1, "A", "-10", "Groceries"),
        item(2, "B", "-20", "Groceries"),
        item(3, "C", "500", "Income"),
    ]
    assert summarize(items) == [
        ("Income", 1, Decimal(500)),
        ("Groceries", 2, Decimal(-30)),
    ]
