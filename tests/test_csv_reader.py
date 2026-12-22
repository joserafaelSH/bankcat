import datetime as dt
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from bankcat.csv_reader import (
    CsvConfig,
    CsvError,
    CsvReader,
    ExitCode,
    LoadResult,
)
from bankcat.masking import mask_personal_data
from bankcat.parsing import parse_amount


def read(fixture_path: Callable[[str], Path], name: str) -> list[list[str]]:
    return CsvReader(fixture_path(name)).read()


def test_read_semicolon_br(fixture_path: Callable[[str], Path]) -> None:
    rows = read(fixture_path, "statement_br_semicolon.csv")
    assert rows[0] == ["data", "lancamento", "valor"]
    assert rows[1] == ["01/11/2026", "SALARIO EMPRESA XYZ LTDA", "8.500,00"]
    assert all(len(r) == 3 for r in rows)


def test_read_comma_iso(fixture_path: Callable[[str], Path]) -> None:
    rows = read(fixture_path, "statement_iso_comma.csv")
    assert rows[0] == ["date", "description", "amount"]
    assert rows[1] == ["2026-11-11", "Smart Fit Mensalidade", "-119.90"]


def test_read_cp1252_keeps_accents(fixture_path: Callable[[str], Path]) -> None:
    rows = read(fixture_path, "statement_cp1252.csv")
    assert rows[0] == ["Data", "Histórico", "Valor"]
    assert rows[1][1] == "PADARIA SÃO JOÃO"


def test_read_utf8_bom_is_stripped(fixture_path: Callable[[str], Path]) -> None:
    rows = read(fixture_path, "statement_utf8_bom.csv")
    assert rows[0][0] == "data"  # no leading


def test_read_header_only(fixture_path: Callable[[str], Path]) -> None:
    assert read(fixture_path, "empty_header_only.csv") == [["data", "lancamento", "valor"]]


def test_read_edge_cases_keeps_empty_row(fixture_path: Callable[[str], Path]) -> None:
    rows = read(fixture_path, "edge_cases.csv")
    assert ["", "", ""] in rows
    assert all(len(r) == 3 for r in rows)


# ---------------------------------------------------------------- load(): helpers

HEADER = "data;lancamento;valor\n"


def write(tmp_path: Path, content: str | bytes, name: str = "statement.csv") -> Path:
    path = tmp_path / name
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8", newline="")
    else:
        path.write_bytes(content)
    return path


def load(path: Path, **config: Any) -> LoadResult:
    return CsvReader(path, CsvConfig(date_order="dmy", **config)).load()


def fails(path: Path, code: ExitCode, **config: Any) -> CsvError:
    with pytest.raises(CsvError) as exc:
        CsvReader(path, CsvConfig(**config)).load()
    assert exc.value.exit_code == code
    return exc.value


# ------------------------------------------------------------ stage 1: the file


def test_missing_file(tmp_path: Path) -> None:
    fails(tmp_path / "nope.csv", ExitCode.BAD_FILE)


def test_directory_is_not_a_file(tmp_path: Path) -> None:
    fails(tmp_path, ExitCode.BAD_FILE)


def test_empty_file(tmp_path: Path) -> None:
    fails(write(tmp_path, b""), ExitCode.BAD_FILE)


def test_file_over_size_limit(tmp_path: Path) -> None:
    fails(write(tmp_path, HEADER + "01/11/2026;X;1,00\n" * 50), ExitCode.BAD_FILE, max_bytes=100)


def test_odd_extension_is_only_a_warning(tmp_path: Path) -> None:
    path = write(tmp_path, HEADER + "13/11/2026;PADARIA;-5,00\n", name="statement.dat")
    result = load(path)
    assert len(result.transactions) == 1
    assert any("extension" in w for w in result.warnings)


# ------------------------------------------------------------- stage 2: the bytes


@pytest.mark.parametrize(
    ("content", "word"),
    [
        (b"PK\x03\x04rest", "xlsx"),
        (b"%PDF-1.7\n", "PDF"),
        (bytes.fromhex("D0CF11E0") + b"A1B1", "xls"),
        (b"<html><body><table>", "HTML"),
        (b"  <TABLE border=1>", "HTML"),
    ],
)
def test_wrong_file_type(tmp_path: Path, content: bytes, word: str) -> None:
    assert word in str(fails(write(tmp_path, content), ExitCode.WRONG_TYPE))


def test_binary_content(tmp_path: Path) -> None:
    fails(write(tmp_path, b"data;valor\n\x00\x01\x02;1\n"), ExitCode.WRONG_TYPE)


def test_undecodable_bytes(tmp_path: Path) -> None:
    # 0x81 is invalid UTF-8 and undefined in cp1252.
    fails(write(tmp_path, b"data;lancamento;valor\n01/11/2026;\x81;1\n"), ExitCode.ENCODING)


def test_explicit_encoding_is_honored(tmp_path: Path) -> None:
    raw = (HEADER + "13/11/2026;CAFÉ;-5,00\n").encode("latin-1")
    assert load(write(tmp_path, raw), encoding="latin-1").transactions[0].description == "CAFÉ"


def test_utf16_with_bom(tmp_path: Path) -> None:
    raw = (HEADER + "13/11/2026;CAFÉ;-5,00\n").encode("utf-16")
    assert load(write(tmp_path, raw)).transactions[0].description == "CAFÉ"


# ----------------------------------------------------------- stage 3: structure


def test_header_after_preamble(tmp_path: Path) -> None:
    text = "Titular: FULANO\nAgencia: 123\n\n" + HEADER + "13/11/2026;PADARIA;-5,00\n"
    result = load(write(tmp_path, text))
    assert result.transactions[0].description == "PADARIA"
    assert any("before the header" in w for w in result.warnings)


def test_missing_required_column(tmp_path: Path, fixture_path: Callable[[str], Path]) -> None:
    fails(fixture_path("malformed_missing_amount.csv"), ExitCode.STRUCTURE)


def test_header_only_has_no_data_rows(tmp_path: Path, fixture_path: Callable[[str], Path]) -> None:
    fails(fixture_path("empty_header_only.csv"), ExitCode.STRUCTURE)


def test_duplicate_column_names(tmp_path: Path) -> None:
    path = write(tmp_path, "data;lancamento;valor;valor\n13/11/2026;X;1,00;2,00\n")
    assert "valor" in str(fails(path, ExitCode.STRUCTURE, date_order="dmy"))


def test_too_many_columns(tmp_path: Path) -> None:
    path = write(tmp_path, "data;lancamento;valor;a;b;c\n13/11/2026;X;1,00;;;\n")
    fails(path, ExitCode.STRUCTURE, date_order="dmy", max_columns=5)


def test_field_size_cap(tmp_path: Path) -> None:
    path = write(tmp_path, HEADER + f"13/11/2026;{'X' * 500};1,00\n")
    fails(path, ExitCode.STRUCTURE, date_order="dmy", max_field_size=100)


def test_row_limit(tmp_path: Path) -> None:
    path = write(tmp_path, HEADER + "13/11/2026;X;1,00\n" * 5)
    fails(path, ExitCode.STRUCTURE, date_order="dmy", max_rows=3)


def test_columns_can_be_mapped_explicitly(tmp_path: Path) -> None:
    path = write(tmp_path, "quando;o que;quanto\n13/11/2026;PADARIA;-5,00\n")
    columns = {"date": "quando", "description": "o que", "amount": "quanto"}
    assert load(path, columns=columns).transactions[0].amount == Decimal("-5.00")


def test_tab_delimiter(tmp_path: Path) -> None:
    path = write(tmp_path, "data\tlancamento\tvalor\n13/11/2026\tPADARIA\t-5,00\n")
    assert load(path).transactions[0].amount == Decimal("-5.00")


def test_debit_and_credit_columns(tmp_path: Path) -> None:
    text = "data;historico;debito;credito\n13/11/2026;MERCADO;50,00;\n14/11/2026;SALARIO;;900,00\n"
    amounts = [t.amount for t in load(write(tmp_path, text)).transactions]
    assert amounts == [Decimal("-50.00"), Decimal("900.00")]


def test_amount_with_dc_indicator(tmp_path: Path) -> None:
    text = "data;historico;valor;d/c\n13/11/2026;MERCADO;50,00;D\n14/11/2026;SALARIO;900,00;C\n"
    amounts = [t.amount for t in load(write(tmp_path, text)).transactions]
    assert amounts == [Decimal("-50.00"), Decimal("900.00")]


# ---------------------------------------------------------------- stage 4: rows


def test_ragged_row_is_rejected_not_fatal(tmp_path: Path) -> None:
    text = HEADER + "".join(f"{d:02d}/11/2026;X{d};-1,00\n" for d in range(13, 30))
    text += "30/11/2026;PIX;FULANO;-1,00\n"
    result = load(write(tmp_path, text), max_bad_row_ratio=0.2)
    assert len(result.transactions) == 17
    assert "expected 3 fields" in result.rejects[0].reason


def test_blank_rows_skipped_silently_and_footers_recorded(tmp_path: Path) -> None:
    text = HEADER + "13/11/2026;A;-1,00\n\n;;\n14/11/2026;B;-2,00\n15/11/2026;SALDO DO DIA;100,00\n"
    text += "16/11/2026;TOTAL;-3,00\n"
    result = load(write(tmp_path, text))
    assert [t.description for t in result.transactions] == ["A", "B"]
    assert [s.line for s in result.skipped] == [6, 7]
    assert not result.rejects


def test_ambiguous_dates_require_a_flag(
    tmp_path: Path, fixture_path: Callable[[str], Path]
) -> None:
    fails(fixture_path("statement_utf8_bom.csv"), ExitCode.DATE_FORMAT)
    result = CsvReader(fixture_path("statement_utf8_bom.csv"), CsvConfig(date_order="dmy")).load()
    assert result.transactions[0].date == dt.date(2026, 11, 2)


def test_month_first_order(tmp_path: Path) -> None:
    path = write(tmp_path, HEADER + "11/02/2026;X;-1,00\n")
    result = CsvReader(path, CsvConfig(date_order="mdy")).load()
    assert result.transactions[0].date == dt.date(2026, 11, 2)


def test_order_is_inferred_from_a_day_above_12(tmp_path: Path) -> None:
    path = write(tmp_path, HEADER + "02/11/2026;A;-1,00\n25/11/2026;B;-1,00\n")
    result = CsvReader(path).load()
    assert result.transactions[0].date == dt.date(2026, 11, 2)


def test_mixed_date_orders_are_fatal(tmp_path: Path) -> None:
    path = write(tmp_path, HEADER + "25/11/2026;A;-1,00\n11/25/2026;B;-1,00\n")
    fails(path, ExitCode.DATE_FORMAT)


def test_impossible_and_invalid_dates_are_rejected(tmp_path: Path) -> None:
    text = HEADER + "".join(f"{d}/11/2026;X;-1,00\n" for d in range(13, 29))
    text += "31/11/2026;A;-1,00\nontem;B;-1,00\n"
    result = load(write(tmp_path, text), max_bad_row_ratio=0.2)
    assert [r.reason for r in result.rejects] == [
        "impossible date '31/11/2026'",
        "invalid date 'ontem'",
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.234,56", "1234.56"),
        ("-1.234,56", "-1234.56"),
        ("R$ -89,90", "-89.90"),
        ("-R$ 89,90", "-89.90"),
        ("(45,00)", "-45.00"),
        ("45,00-", "-45.00"),
        ("119.90", "119.90"),
        ("-119.90", "-119.90"),
        ("1,234.56", "1234.56"),
        ("1.234", "1234"),
        ("100", "100"),
        ("0,00", "0"),
        ("R$\u00a01.000,00", "1000"),
    ],
)
def test_amount_formats(raw: str, expected: str) -> None:
    assert parse_amount(raw) == Decimal(expected)


@pytest.mark.parametrize("raw", ["abc", "NaN", "inf", "-Infinity", "", "R$", "1,2,3x"])
def test_bad_amounts_are_rejected(raw: str) -> None:
    with pytest.raises(ValueError, match="amount"):
        parse_amount(raw)


def test_zero_and_huge_amounts_are_flagged(tmp_path: Path) -> None:
    text = HEADER + "13/11/2026;A;0,00\n14/11/2026;B;2.000.000,00\n15/11/2026;C;-1,00\n"
    flags = [t.flags for t in load(write(tmp_path, text)).transactions]
    assert flags[0] == ["zero amount"]
    assert flags[1] == ["amount above 1000000"]
    assert flags[2] == []


def test_description_is_cleaned_masked_and_truncated(tmp_path: Path) -> None:
    text = HEADER + (
        "13/11/2026;  UBER \u200b  *TRIP\x07 ;-1,00\n"
        "14/11/2026;PIX CPF 123.456.789-00 fulano@example.com;-1,00\n"
        f"15/11/2026;{'Y' * 400};-1,00\n"
        "16/11/2026; \x07\u200b ;-1,00\n"
    )
    result = load(write(tmp_path, text), max_bad_row_ratio=0.5, max_description_chars=50)
    assert result.transactions[0].description == "UBER *TRIP"
    assert result.transactions[1].description == "PIX CPF [CPF] [EMAIL]"
    assert len(result.transactions[2].description) == 50
    assert result.transactions[2].description.endswith("...")
    assert result.rejects[0].reason == "empty description"


# ----------------------------------------------------------- stage 5: the dataset


def test_too_many_bad_rows_stops_the_run(fixture_path: Callable[[str], Path]) -> None:
    error = fails(fixture_path("edge_cases.csv"), ExitCode.TOO_MANY_BAD_ROWS, date_order="dmy")
    assert "invalid" in str(error)


def test_edge_cases_when_the_limit_is_relaxed(fixture_path: Callable[[str], Path]) -> None:
    result = load(fixture_path("edge_cases.csv"), max_bad_row_ratio=1.0)
    by_desc = {t.description: t for t in result.transactions}
    assert by_desc["ESTORNO COMPRA"].amount == Decimal("-45.00")
    assert by_desc["COMPRA ONLINE"].amount == Decimal("-89.90")
    assert any("duplicate" in f for t in result.transactions for f in t.flags)
    assert any("outside statement month" in f for t in result.transactions for f in t.flags)
    assert any(t.flags == ["zero amount"] for t in result.transactions)
    assert {r.reason for r in result.rejects} == {
        "invalid amount 'abc'",
        "impossible date '31/11/2026'",
    }
    assert not any("CPF 123" in t.description for t in result.transactions)


def test_clean_fixture_has_no_flags(fixture_path: Callable[[str], Path]) -> None:
    result = load(fixture_path("statement_br_semicolon.csv"))
    assert len(result.transactions) == 20
    assert not result.rejects
    assert not any(t.needs_review for t in result.transactions)


def test_labeled_sample_loads_fully(fixture_path: Callable[[str], Path]) -> None:
    assert len(load(fixture_path("labeled_sample.csv")).transactions) == 50


def test_explicit_month_flags_outliers(tmp_path: Path) -> None:
    path = write(tmp_path, HEADER + "13/10/2026;A;-1,00\n13/11/2026;B;-1,00\n14/11/2026;C;-1,00\n")
    result = load(path, month="2026-10")
    assert result.transactions[0].flags == []
    assert result.transactions[1].flags == ["outside statement month 2026-10"]


def test_identical_rows_are_flagged_not_dropped(tmp_path: Path) -> None:
    path = write(tmp_path, HEADER + "13/11/2026;CAFE;-5,00\n13/11/2026;CAFE;-5,00\n")
    result = load(path)
    assert len(result.transactions) == 2
    assert result.transactions[1].flags == ["possible duplicate of line 2"]


def test_balance_check_flags_a_wrong_row(tmp_path: Path) -> None:
    text = (
        "data;lancamento;valor;saldo\n"
        "13/11/2026;A;-10,00;90,00\n"
        "14/11/2026;B;-5,00;85,00\n"
        "15/11/2026;C;-5,00;70,00\n"
        "16/11/2026;D;20,00;90,00\n"
    )
    result = load(write(tmp_path, text))
    assert [t.flags for t in result.transactions] == [
        [],
        [],
        ["balance does not match the running balance"],
        [],
    ]


def test_balance_check_accepts_newest_first(tmp_path: Path) -> None:
    text = (
        "data;lancamento;valor;saldo\n"
        "16/11/2026;D;20,00;90,00\n"
        "15/11/2026;C;-5,00;70,00\n"
        "14/11/2026;B;-5,00;75,00\n"
    )
    assert not any(t.needs_review for t in load(write(tmp_path, text)).transactions)


def test_unreconcilable_balance_is_only_a_warning(tmp_path: Path) -> None:
    text = (
        "data;lancamento;valor;saldo\n"
        "13/11/2026;A;-10,00;1,00\n"
        "14/11/2026;B;-5,00;500,00\n"
        "15/11/2026;C;-5,00;3,00\n"
    )
    result = load(write(tmp_path, text))
    assert any("does not reconcile" in w for w in result.warnings)
    assert not any(t.needs_review for t in result.transactions)


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="date_order"):
        CsvConfig(date_order="ymd")
    with pytest.raises(ValueError, match="month"):
        CsvConfig(month="2026-13")


# ----------------------------------------------------------- personal data masking


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("PIX CPF 123.456.789-00", "PIX CPF [CPF]"),  # formatted: masked on shape alone
        ("PIX 12345678909", "PIX [CPF]"),  # bare, valid check digits
        ("AUT 12345678900", "AUT 12345678900"),  # bare, invalid: an authorization code
        ("PIX 11.222.333/0001-81", "PIX [CNPJ]"),
        ("TED 11222333000181", "TED [CNPJ]"),
        ("NSU 11222333000199", "NSU 11222333000199"),
        ("PIX +55 11 91234-5678", "PIX [PHONE]"),
        ("PIX (11) 91234-5678", "PIX [PHONE]"),
        ("PIX 11 3456-7890", "PIX [PHONE]"),
        ("PIX +5511912345678", "PIX [PHONE]"),
        ("PIX 11912345678", "PIX [PHONE]"),  # bare mobile number
        ("PIX a1b2c3d4-e5f6-7890-abcd-ef1234567890", "PIX [KEY]"),
        ("PIX fulano.tal+pix@example.com.br", "PIX [EMAIL]"),
        ("COMPRA 1.234,56 PARC 05/12 2026-11-03", "COMPRA 1.234,56 PARC 05/12 2026-11-03"),
    ],
)
def test_mask_personal_data(text: str, masked: str) -> None:
    assert mask_personal_data(text) == masked


def test_rejected_and_skipped_rows_are_masked(tmp_path: Path) -> None:
    text = HEADER + (
        "13/11/2026;PIX CPF 123.456.789-00;abc\n"
        "14/11/2026;PADARIA;-1,00\n"
        "14/11/2026;MERCADO;-2,00\n"
        "14/11/2026;SALDO DO DIA fulano@example.com;10,00\n"
    )
    result = load(write(tmp_path, text), max_bad_row_ratio=1.0)
    assert result.rejects[0].raw == ("13/11/2026", "PIX CPF [CPF]", "abc")
    assert result.skipped[0].raw == ("14/11/2026", "SALDO DO DIA [EMAIL]", "10,00")
