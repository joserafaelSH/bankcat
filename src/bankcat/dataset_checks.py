"""Stage 5: checks across all rows (bad-row ratio, month, duplicates, running balance)."""

import datetime as dt
from collections import Counter
from decimal import Decimal
from itertools import pairwise

from bankcat.exit_codes import ExitCode
from bankcat.records import CsvConfig, CsvError, RowIssue, Transaction

_MIN_BALANCE_AGREEMENT = 0.5


def check_dataset(
    config: CsvConfig,
    transactions: list[Transaction],
    rejects: list[RowIssue],
    balances: dict[int, Decimal],
    warnings: list[str],
) -> None:
    cfg = config
    total = len(transactions) + len(rejects)
    if not transactions or len(rejects) / total > cfg.max_bad_row_ratio:
        sample = "; ".join(f"line {r.line}: {r.reason}" for r in rejects[:3])
        msg = (
            f"{len(rejects)} of {total} rows are invalid (limit {cfg.max_bad_row_ratio:.0%}). "
            f"The column mapping or format is probably wrong. First problems: {sample}"
        )
        raise CsvError(msg, ExitCode.TOO_MANY_BAD_ROWS)

    flag_month_outliers(transactions, cfg.month)
    flag_duplicates(transactions)
    if balances:
        check_balances(transactions, balances, warnings)


def flag_month_outliers(transactions: list[Transaction], statement_month: str | None) -> None:
    if statement_month:
        year, month = (int(p) for p in statement_month.split("-"))
    else:
        months = Counter((t.date.year, t.date.month) for t in transactions)
        (year, month), _ = months.most_common(1)[0]
    for t in transactions:
        if (t.date.year, t.date.month) != (year, month):
            t.flags.append(f"outside statement month {year}-{month:02d}")


def flag_duplicates(transactions: list[Transaction]) -> None:
    # Flagged, not dropped: two identical coffees on the same day can be real.
    first_seen: dict[tuple[dt.date, Decimal, str], int] = {}
    for t in transactions:
        key = (t.date, t.amount, t.description)
        if key in first_seen:
            t.flags.append(f"possible duplicate of line {first_seen[key]}")
        else:
            first_seen[key] = t.line


def check_balances(
    transactions: list[Transaction], balances: dict[int, Decimal], warnings: list[str]
) -> None:
    with_balance = [t for t in transactions if t.line in balances]
    pairs = list(pairwise(with_balance))
    if not pairs:
        return
    # Oldest-first: balance moves by the later row's amount. Newest-first: by the earlier's.
    ascending = [b for a, b in pairs if balances[b.line] - balances[a.line] != b.amount]
    descending = [a for a, b in pairs if balances[a.line] - balances[b.line] != a.amount]
    bad = ascending if len(ascending) <= len(descending) else descending
    if (len(pairs) - len(bad)) / len(pairs) < _MIN_BALANCE_AGREEMENT:
        warnings.append(
            "The balance column does not reconcile with the amounts "
            f"({len(pairs) - len(bad)} of {len(pairs)} steps match); parsing may be wrong"
        )
        return
    for t in bad:
        t.flags.append("balance does not match the running balance")
