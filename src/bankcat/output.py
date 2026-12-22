"""Writing the categorized statement."""

import csv
import os
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

from bankcat.categorize import Categorized

COLUMNS = ("line", "date", "description", "amount", "category", "source", "needs_review", "flags")
# A cell starting with one of these is run as a formula by Excel. Descriptions come from the
# bank, and PIX messages are written by whoever sent the money, so they are not trusted.
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def _safe_text(value: str) -> str:
    return f"'{value}" if value.startswith(_FORMULA_START) else value


def format_amount(value: Decimal) -> str:
    """``-1234.5`` -> ``-1234,50``: decimal comma, as Excel in Portuguese expects."""
    return f"{value:.2f}".replace(".", ",")


def write_csv(path: Path, items: Sequence[Categorized]) -> None:
    """Write the result to ``path`` atomically: a failed run never leaves half a file."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(COLUMNS)
            for item in items:
                t = item.transaction
                writer.writerow(
                    [
                        t.line,
                        t.date.isoformat(),
                        _safe_text(t.description),
                        format_amount(t.amount),
                        item.category,
                        item.source,
                        "yes" if t.needs_review else "",
                        _safe_text(" | ".join(t.flags)),
                    ]
                )
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def summarize(items: Sequence[Categorized]) -> list[tuple[str, int, Decimal]]:
    """``(category, count, total)`` per category, largest absolute total first."""
    counts: dict[str, int] = defaultdict(int)
    totals: dict[str, Decimal] = defaultdict(Decimal)
    for item in items:
        counts[item.category] += 1
        totals[item.category] += item.transaction.amount
    return sorted(
        ((c, counts[c], totals[c]) for c in counts), key=lambda row: abs(row[2]), reverse=True
    )
