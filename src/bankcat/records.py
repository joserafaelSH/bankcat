"""Data types shared by the reader, the categorizer and the output.

Plain dataclasses: they hold values our own code builds. Data from outside (LLM replies,
the server's model list) is validated with pydantic at the boundary instead."""

import datetime as dt
import re
from dataclasses import dataclass, field
from decimal import Decimal

from bankcat.exit_codes import ExitCode


class CsvError(Exception):
    """A problem with the file as a whole. No rows are processed and no tokens are spent."""

    def __init__(self, message: str, exit_code: ExitCode) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@dataclass(frozen=True)
class CsvConfig:
    """Limits and overrides for reading a statement."""

    max_bytes: int = 5 * 1024 * 1024
    max_rows: int = 10_000
    max_columns: int = 50
    max_field_size: int = 2_000
    max_description_chars: int = 200
    max_amount: Decimal = Decimal(1_000_000)
    max_bad_row_ratio: float = 0.10
    header_search_lines: int = 20
    encoding: str | None = None
    delimiter: str | None = None
    # Role -> header name, overriding name guessing. Roles: date, description, amount,
    # debit, credit, dc, balance.
    columns: dict[str, str] = field(default_factory=dict)
    # "dmy" or "mdy". Required when every day in the file is 12 or less.
    date_order: str | None = None
    # Expected statement month as "YYYY-MM". Default: the most common month in the file.
    month: str | None = None

    def __post_init__(self) -> None:
        if self.date_order not in (None, "dmy", "mdy"):
            msg = f"date_order must be 'dmy' or 'mdy', got {self.date_order!r}"
            raise ValueError(msg)
        if self.month is not None and not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", self.month):
            msg = f"month must look like 'YYYY-MM', got {self.month!r}"
            raise ValueError(msg)


@dataclass
class Transaction:
    line: int
    date: dt.date
    description: str
    amount: Decimal
    flags: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return bool(self.flags)


@dataclass(frozen=True)
class RowIssue:
    line: int
    reason: str
    raw: tuple[str, ...]  # the row's cells, with personal data masked


@dataclass
class LoadResult:
    transactions: list[Transaction]
    rejects: list[RowIssue]
    skipped: list[RowIssue]
    warnings: list[str]


class RowError(ValueError):
    """A single row is unusable. Collected, never fatal on its own."""
