"""Reading and validating bank statement CSV files.

Checks run from cheapest to most expensive. This module runs stages 3-4 and calls the rest:

1. The file itself   -> ``CsvError`` (nothing is read yet)        [file_checks]
2. Raw bytes         -> ``CsvError``                              [file_checks]
3. Table structure   -> ``CsvError``
4. Each row          -> collected in ``LoadResult.rejects`` / ``skipped``, the run continues
5. The whole dataset -> ``CsvError`` (too many bad rows) or flags [dataset_checks]
"""

import contextlib
import csv
import datetime as dt
import io
import re
from collections import Counter
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

from bankcat.dataset_checks import check_dataset
from bankcat.exit_codes import ExitCode
from bankcat.file_checks import load_text
from bankcat.masking import mask_personal_data, mask_row
from bankcat.parsing import clean_description, normalize_name, parse_amount
from bankcat.records import (
    CsvConfig,
    CsvError,
    LoadResult,
    RowError,
    RowIssue,
    Transaction,
)

# Re-exported so ``from bankcat.csv_reader import ...`` keeps working.
__all__ = [
    "CsvConfig",
    "CsvError",
    "CsvReader",
    "ExitCode",
    "LoadResult",
    "RowIssue",
    "Transaction",
    "mask_personal_data",
]


_ALIASES: dict[str, frozenset[str]] = {
    "date": frozenset(
        {
            "data",
            "date",
            "dt",
            "data lancamento",
            "data movimento",
            "data mov",
            "data transacao",
            "data compra",
        }
    ),
    "description": frozenset(
        {
            "lancamento",
            "descricao",
            "historico",
            "description",
            "memo",
            "detalhes",
            "estabelecimento",
        }
    ),
    "amount": frozenset({"valor", "amount", "value", "montante", "valor r"}),
    "debit": frozenset({"debito", "debit", "saida", "saidas", "valor debito"}),
    "credit": frozenset({"credito", "credit", "entrada", "entradas", "valor credito"}),
    "dc": frozenset({"d/c", "dc", "c/d", "debito/credito", "deb/cred", "indicador", "natureza"}),
    "balance": frozenset({"saldo", "balance", "saldo r"}),
}
_DEBIT_MARKS = frozenset({"d", "deb", "debito", "debit", "saida", "-"})
_CREDIT_MARKS = frozenset({"c", "cred", "credito", "credit", "entrada", "+"})
_FOOTER = re.compile(r"^(saldo|total|subtotal)\b")
_ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_SLASH_DATE = re.compile(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})")
# +55 11 91234-5678, (11) 91234-5678, 11 3456-7890, +5511912345678
_DELIMITERS = ";,\t|"


class CsvReader:
    """Reads a bank statement CSV.

    ``read()`` returns the raw rows after the file and byte checks (stages 1-2).
    ``load()`` runs every stage and returns validated transactions.
    """

    def __init__(self, file: Path, config: CsvConfig | None = None) -> None:
        self.file = file
        self.config = config or CsvConfig()

    # ------------------------------------------------------------------ public

    def read(self) -> list[list[str]]:
        """Return the file as a list of rows, each row a list of column values."""
        text, _ = load_text(self.file, self.config)
        return [row for _, row in self._parse_rows(text)]

    def load(self) -> LoadResult:
        """Validate the file and return its transactions, rejected rows and warnings."""
        cfg = self.config
        text, warnings = load_text(self.file, self.config)
        rows = self._parse_rows(text)

        header_idx, mapping = self._find_header(rows)
        header = rows[header_idx][1]
        self._check_header(header)
        if header_idx:
            warnings.append(f"Skipped {header_idx} line(s) before the header row")

        candidates: list[tuple[int, list[str]]] = []
        skipped: list[RowIssue] = []
        desc_col = mapping["description"]
        for line, row in rows[header_idx + 1 :]:
            if not any(cell.strip() for cell in row):
                continue
            description = row[desc_col] if desc_col < len(row) else ""
            if _FOOTER.match(normalize_name(description)):
                skipped.append(RowIssue(line, "summary or footer row", mask_row(row)))
                continue
            candidates.append((line, row))
        if not candidates:
            msg = "The file has a header but no data rows"
            raise CsvError(msg, ExitCode.STRUCTURE)
        if len(candidates) > cfg.max_rows:
            msg = f"Too many rows: {len(candidates)} (limit {cfg.max_rows})"
            raise CsvError(msg, ExitCode.STRUCTURE)

        parse_date = self._date_parser(candidates, mapping["date"])
        mode = self._amount_mode(mapping)
        transactions: list[Transaction] = []
        rejects: list[RowIssue] = []
        balances: dict[int, Decimal] = {}
        for line, row in candidates:
            try:
                transactions.append(
                    self._parse_row(
                        line,
                        row=row,
                        width=len(header),
                        mapping=mapping,
                        mode=mode,
                        parse_date=parse_date,
                        balances=balances,
                    )
                )
            except RowError as exc:
                rejects.append(RowIssue(line, str(exc), mask_row(row)))

        check_dataset(self.config, transactions, rejects, balances, warnings)
        return LoadResult(transactions, rejects, skipped, warnings)

    # --------------------------------------------------------- stage 3: structure

    def _detect_delimiter(self, text: str) -> str:
        if self.config.delimiter:
            return self.config.delimiter
        lines = [line for line in text.splitlines() if line.strip()][:30]
        best, best_score = ",", (0, 0)
        for delimiter in _DELIMITERS:
            counts = Counter(line.count(delimiter) for line in lines if delimiter in line)
            if not counts:
                continue
            per_line, lines_at_that_count = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
            if (lines_at_that_count, per_line) > best_score:
                best, best_score = delimiter, (lines_at_that_count, per_line)
        return best

    def _parse_rows(self, text: str) -> list[tuple[int, list[str]]]:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=self._detect_delimiter(text))
        rows: list[tuple[int, list[str]]] = []
        try:
            for row in reader:
                if any(len(cell) > self.config.max_field_size for cell in row):
                    msg = (
                        f"A field near line {reader.line_num} is longer than "
                        f"{self.config.max_field_size} characters; the file is probably malformed"
                    )
                    raise CsvError(msg, ExitCode.STRUCTURE)
                rows.append((reader.line_num, row))
        except csv.Error as exc:
            msg = f"Malformed CSV near line {reader.line_num}: {exc}"
            raise CsvError(msg, ExitCode.STRUCTURE) from exc
        return rows

    def _map_columns(self, row: list[str]) -> dict[str, int] | None:
        names = [normalize_name(cell) for cell in row]
        mapping: dict[str, int] = {}
        for role, aliases in _ALIASES.items():
            wanted = self.config.columns.get(role)
            targets = {normalize_name(wanted)} if wanted else aliases
            for index, name in enumerate(names):
                if name in targets and index not in mapping.values():
                    mapping[role] = index
                    break
        has_amount = "amount" in mapping
        has_split = "debit" in mapping and "credit" in mapping
        if "date" in mapping and "description" in mapping and (has_amount or has_split):
            return mapping
        return None

    def _find_header(self, rows: list[tuple[int, list[str]]]) -> tuple[int, dict[str, int]]:
        # Many exports start with preamble lines (holder, branch, period) before the header.
        for index, (_, row) in enumerate(rows[: self.config.header_search_lines]):
            mapping = self._map_columns(row)
            if mapping:
                return index, mapping
        msg = (
            "Could not find a header row with a date, a description and an amount "
            f"(or debit and credit) column in the first {self.config.header_search_lines} lines. "
            "Map them explicitly with CsvConfig.columns."
        )
        raise CsvError(msg, ExitCode.STRUCTURE)

    def _check_header(self, header: list[str]) -> None:
        if len(header) > self.config.max_columns:
            msg = f"Too many columns: {len(header)} (limit {self.config.max_columns})"
            raise CsvError(msg, ExitCode.STRUCTURE)
        counts = Counter(n for n in (normalize_name(h) for h in header) if n)
        duplicates = sorted(name for name, count in counts.items() if count > 1)
        if duplicates:
            msg = f"Duplicate column names: {', '.join(duplicates)}"
            raise CsvError(msg, ExitCode.STRUCTURE)

    @staticmethod
    def _amount_mode(mapping: dict[str, int]) -> str:
        if "amount" in mapping:
            return "amount_dc" if "dc" in mapping else "amount"
        return "debit_credit"

    def _date_parser(
        self, candidates: list[tuple[int, list[str]]], col: int
    ) -> Callable[[str], dt.date]:
        """Decide dd/mm vs mm/dd once for the whole file, never row by row."""
        order = self.config.date_order
        if order is None:
            pairs = [
                (int(m[1]), int(m[2]))
                for _, row in candidates
                if col < len(row) and (m := _SLASH_DATE.fullmatch(row[col].strip()))
            ]
            first_big = any(a > 12 for a, _ in pairs)  # noqa: PLR2004
            second_big = any(b > 12 for _, b in pairs)  # noqa: PLR2004
            if first_big and second_big:
                msg = "Dates mix day-first and month-first values; pass date_order"
                raise CsvError(msg, ExitCode.DATE_FORMAT)
            if first_big or not pairs:
                order = "dmy"
            elif second_big:
                order = "mdy"
            else:
                msg = (
                    "Every day in the file is 12 or less, so dd/mm vs mm/dd is ambiguous. "
                    "Pass date_order='dmy' or 'mdy'."
                )
                raise CsvError(msg, ExitCode.DATE_FORMAT)

        def parse(value: str) -> dt.date:
            text = value.strip()
            if m := _ISO_DATE.fullmatch(text):
                year, month, day = (int(g) for g in m.groups())
            elif m := _SLASH_DATE.fullmatch(text):
                a, b, year = (int(g) for g in m.groups())
                day, month = (a, b) if order == "dmy" else (b, a)
            else:
                msg = f"invalid date {value!r}"
                raise RowError(msg)
            try:
                return dt.date(year, month, day)
            except ValueError:
                msg = f"impossible date {value!r}"
                raise RowError(msg) from None

        return parse

    # ------------------------------------------------------------ stage 4: rows

    def _parse_row(  # noqa: PLR0913
        self,
        line: int,
        *,
        row: list[str],
        width: int,
        mapping: dict[str, int],
        mode: str,
        parse_date: Callable[[str], dt.date],
        balances: dict[int, Decimal],
    ) -> Transaction:
        if len(row) != width:
            msg = f"expected {width} fields but found {len(row)} (unquoted delimiter in a field?)"
            raise RowError(msg)
        cfg = self.config
        date = parse_date(row[mapping["date"]])
        description = clean_description(row[mapping["description"]], cfg.max_description_chars)
        if not description:
            msg = "empty description"
            raise RowError(msg)
        amount = self._row_amount(row, mapping, mode)

        flags: list[str] = []
        if amount == 0:
            flags.append("zero amount")
        if abs(amount) > cfg.max_amount:
            flags.append(f"amount above {cfg.max_amount}")
        if "balance" in mapping:
            # An unreadable balance only disables the balance check for this row.
            with contextlib.suppress(RowError):
                balances[line] = parse_amount(row[mapping["balance"]])
        return Transaction(line, date, description, amount, flags)

    @staticmethod
    def _row_amount(row: list[str], mapping: dict[str, int], mode: str) -> Decimal:
        if mode == "amount":
            return parse_amount(row[mapping["amount"]])
        if mode == "amount_dc":
            amount = abs(parse_amount(row[mapping["amount"]]))
            mark = normalize_name(row[mapping["dc"]])
            if mark in _DEBIT_MARKS:
                return -amount
            if mark in _CREDIT_MARKS:
                return amount
            msg = f"unknown debit/credit indicator {row[mapping['dc']]!r}"
            raise RowError(msg)
        debit_raw, credit_raw = row[mapping["debit"]].strip(), row[mapping["credit"]].strip()
        if not debit_raw and not credit_raw:
            msg = "neither a debit nor a credit value"
            raise RowError(msg)
        debit = abs(parse_amount(debit_raw)) if debit_raw else Decimal(0)
        credit = abs(parse_amount(credit_raw)) if credit_raw else Decimal(0)
        if debit and credit:
            msg = "both debit and credit are set"
            raise RowError(msg)
        return -debit if debit else credit
