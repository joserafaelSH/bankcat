import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from bankcat.cli import app
from bankcat.exit_codes import ExitCode
from bankcat.llm import LlmApi

runner = CliRunner()


def test_read_command(fixture_path: Callable[[str], Path]) -> None:
    result = runner.invoke(app, ["read", str(fixture_path("statement_iso_comma.csv"))])
    assert result.exit_code == 0
    assert "Read 20 transactions" in result.output


def test_read_command_missing_file(tmp_path: Path) -> None:
    result = runner.invoke(app, ["read", str(tmp_path / "nope.csv")])
    assert result.exit_code == ExitCode.BAD_FILE
    assert "File not found" in result.output


def test_read_command_wrong_file_type(tmp_path: Path) -> None:
    pdf = tmp_path / "statement.csv"
    pdf.write_bytes(b"%PDF-1.7\n")
    result = runner.invoke(app, ["read", str(pdf)])
    assert result.exit_code == ExitCode.WRONG_TYPE
    assert "PDF" in result.output


def test_read_command_ambiguous_dates_need_a_flag(fixture_path: Callable[[str], Path]) -> None:
    statement = str(fixture_path("statement_br_semicolon.csv"))
    failed = runner.invoke(app, ["read", statement])
    assert failed.exit_code == ExitCode.DATE_FORMAT
    assert "--date-order" in failed.output or "date_order" in failed.output

    ok = runner.invoke(app, ["read", statement, "--date-order", "dmy"])
    assert ok.exit_code == 0
    assert "Read 20 transactions" in ok.output


def test_read_command_reports_rejects_and_review(fixture_path: Callable[[str], Path]) -> None:
    result = runner.invoke(
        app, ["read", str(fixture_path("edge_cases.csv")), "--date-order", "dmy"]
    )
    assert result.exit_code == ExitCode.TOO_MANY_BAD_ROWS


def test_read_command_malformed_columns(fixture_path: Callable[[str], Path]) -> None:
    result = runner.invoke(app, ["read", str(fixture_path("malformed_missing_amount.csv"))])
    assert result.exit_code == ExitCode.STRUCTURE


def test_read_command_delimiter_option(tmp_path: Path) -> None:
    statement = tmp_path / "s.csv"
    statement.write_text("data|lancamento|valor\n13/11/2026|PADARIA|-5,00\n", encoding="utf-8")
    result = runner.invoke(app, ["read", str(statement), "--date-order", "dmy", "--delimiter", "|"])
    assert result.exit_code == 0
    assert "Read 1 transactions" in result.output


def test_read_command_rejects_bad_date_order(fixture_path: Callable[[str], Path]) -> None:
    statement = str(fixture_path("statement_iso_comma.csv"))
    assert runner.invoke(app, ["read", statement, "--date-order", "ymd"]).exit_code == 2


LLM_URL = "http://llm.test"


@pytest.fixture
def llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BANKCAT_LLM_API_TOKEN", "test-token")
    monkeypatch.setenv("BANKCAT_LLM_BASE_URL", LLM_URL)
    monkeypatch.setenv("BANKCAT_LLM_MODEL", "test-model")
    monkeypatch.setattr(LlmApi, "retry_initial_wait", 0)


def test_read_works_without_token(
    fixture_path: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BANKCAT_LLM_API_TOKEN", raising=False)
    result = runner.invoke(app, ["read", str(fixture_path("statement_iso_comma.csv"))])
    assert result.exit_code == 0


def test_models_without_token_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BANKCAT_LLM_API_TOKEN", raising=False)
    result = runner.invoke(app, ["models"])
    assert result.exit_code == ExitCode.CONFIG
    assert "BANKCAT_LLM_API_TOKEN" in result.output


def _fake_llm(request: httpx.Request) -> httpx.Response:
    """Answers like a well-behaved model: every id gets "Other"."""
    body = json.loads(request.content)
    ids = [row["id"] for row in json.loads(body["messages"][1]["content"])]
    content = json.dumps({"items": [{"id": i, "category": "Other"} for i in ids]})
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
        },
    )


@respx.mock
@pytest.mark.usefixtures("llm_env")
def test_tokens_command(fixture_path: Callable[[str], Path], tmp_path: Path) -> None:
    route = respx.post(f"{LLM_URL}/v1/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"usage": {"prompt_tokens": 321, "completion_tokens": 1, "total_tokens": 322}}
        )
    )
    rules = tmp_path / "rules.json"
    rules.write_text('{"smart fit": "Health"}', encoding="utf-8")
    statement = str(fixture_path("statement_iso_comma.csv"))
    result = runner.invoke(app, ["tokens", statement, "--batch-size", "8", "--rules", str(rules)])

    assert result.exit_code == 0, result.output
    assert route.call_count == 3  # 19 transactions to the model, 8 per batch
    assert "19 of 20 transactions go to the model" in result.output
    assert "963 prompt tokens" in result.output
    sent = json.loads(route.calls.last.request.content)
    assert sent["max_tokens"] == 1
    assert sent["model"] == "test-model"
    assert "response_format" in sent


@respx.mock
@pytest.mark.usefixtures("llm_env")
def test_tokens_command_server_down(fixture_path: Callable[[str], Path]) -> None:
    respx.post(f"{LLM_URL}/v1/chat/completions").mock(side_effect=httpx.ConnectError("refused"))
    result = runner.invoke(app, ["tokens", str(fixture_path("statement_iso_comma.csv"))])
    assert result.exit_code == ExitCode.LLM_UNAVAILABLE
    assert "Could not get a token count" in result.output


@respx.mock
@pytest.mark.usefixtures("llm_env")
def test_categorize_command(fixture_path: Callable[[str], Path], tmp_path: Path) -> None:
    respx.post(f"{LLM_URL}/v1/chat/completions").mock(side_effect=_fake_llm)
    out = tmp_path / "result.csv"
    statement = str(fixture_path("statement_iso_comma.csv"))
    result = runner.invoke(app, ["categorize", statement, "--output", str(out)])

    assert result.exit_code == 0, result.output
    assert "Saved to" in result.output
    lines = out.read_text(encoding="utf-8-sig").splitlines()
    assert len(lines) == 21
    assert lines[1].endswith(";Other;llm;;")


@pytest.mark.usefixtures("llm_env")
def test_categorize_refuses_to_overwrite_the_input(fixture_path: Callable[[str], Path]) -> None:
    statement = str(fixture_path("statement_iso_comma.csv"))
    result = runner.invoke(app, ["categorize", statement, "--output", statement])
    assert result.exit_code == ExitCode.CONFIG
    assert "must be different" in result.output


@pytest.mark.usefixtures("llm_env")
def test_categorize_rejects_rules_with_unknown_category(
    fixture_path: Callable[[str], Path], tmp_path: Path
) -> None:
    rules = tmp_path / "rules.json"
    rules.write_text('{"uber": "Cars"}', encoding="utf-8")
    statement = str(fixture_path("statement_iso_comma.csv"))
    result = runner.invoke(app, ["categorize", statement, "--rules", str(rules)])
    assert result.exit_code == ExitCode.CONFIG
    assert "Cars" in result.output


@respx.mock
@pytest.mark.usefixtures("llm_env")
def test_categorize_llm_error_exit_code(
    fixture_path: Callable[[str], Path], tmp_path: Path
) -> None:
    respx.post(f"{LLM_URL}/v1/chat/completions").mock(
        return_value=httpx.Response(400, json={"error": "Model not loaded"})
    )
    statement = str(fixture_path("statement_iso_comma.csv"))
    result = runner.invoke(app, ["categorize", statement, "--output", str(tmp_path / "o.csv")])
    assert result.exit_code == ExitCode.LLM_FAILED
    assert "Model not loaded" in result.output


@respx.mock
@pytest.mark.usefixtures("llm_env")
def test_categorize_output_error_exit_code(
    fixture_path: Callable[[str], Path], tmp_path: Path
) -> None:
    respx.post(f"{LLM_URL}/v1/chat/completions").mock(side_effect=_fake_llm)
    statement = str(fixture_path("statement_iso_comma.csv"))
    out = tmp_path / "missing-folder" / "o.csv"
    result = runner.invoke(app, ["categorize", statement, "--output", str(out)])
    assert result.exit_code == ExitCode.OUTPUT


def test_help_lists_exit_codes() -> None:
    result = runner.invoke(app, ["--help"])
    assert "Exit codes" in result.output
