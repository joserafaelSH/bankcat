"""Command-line entry point."""

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from bankcat.categorize import Categorizer, CategorizerConfig, CategorizeResult
from bankcat.csv_reader import CsvReader
from bankcat.exit_codes import EXIT_CODES_HELP, ExitCode
from bankcat.llm import LlmApi, LlmError, LlmUnavailableError
from bankcat.output import format_amount, summarize, write_csv
from bankcat.records import CsvConfig, CsvError, LoadResult

app = typer.Typer(
    help="Categorize bank transactions with a local LLM.",
    epilog=EXIT_CODES_HELP,
    no_args_is_help=True,
)
console = Console()


class DateOrder(StrEnum):
    DMY = "dmy"
    MDY = "mdy"


_MAX_LISTED = 20
err_console = Console(stderr=True)


def _fail(message: str, code: ExitCode) -> NoReturn:
    err_console.print(f"[bold red]Error:[/bold red] {escape(message)}")
    raise typer.Exit(code=int(code))


def _fail_llm(message: str, exc: LlmError) -> NoReturn:
    code = ExitCode.LLM_UNAVAILABLE if isinstance(exc, LlmUnavailableError) else ExitCode.LLM_FAILED
    _fail(f"{message}: {exc}", code)


def _print_report(result: LoadResult) -> None:
    review = [t for t in result.transactions if t.needs_review]
    console.print(
        f"[bold green]Read {len(result.transactions)} transactions[/bold green] "
        f"({len(result.rejects)} rejected, {len(result.skipped)} skipped, "
        f"{len(review)} need review)"
    )
    for warning in result.warnings:
        console.print(f"[yellow]Warning:[/yellow] {escape(warning)}")

    if result.rejects:
        table = Table(title="Rejected rows", title_justify="left")
        table.add_column("Line", justify="right")
        table.add_column("Reason")
        for reject in result.rejects[:_MAX_LISTED]:
            table.add_row(str(reject.line), reject.reason)
        console.print(table)
        if len(result.rejects) > _MAX_LISTED:
            console.print(f"... and {len(result.rejects) - _MAX_LISTED} more rejected rows")

    if review:
        table = Table(title="Needs review", title_justify="left")
        for column in ("Line", "Date", "Description", "Amount", "Why"):
            table.add_column(column)
        for t in review[:_MAX_LISTED]:
            table.add_row(
                str(t.line), str(t.date), t.description, str(t.amount), "; ".join(t.flags)
            )
        console.print(table)
        if len(review) > _MAX_LISTED:
            console.print(f"... and {len(review) - _MAX_LISTED} more rows to review")


def _llm() -> LlmApi:
    """Create the LLM client only for commands that need it."""
    try:
        return LlmApi()
    except KeyError as exc:
        _fail(f"Environment variable {exc} is not set", ExitCode.CONFIG)


def _load(file: Path, delimiter: str | None, date_order: DateOrder | None) -> LoadResult:
    config = CsvConfig(
        delimiter=delimiter,
        date_order=date_order.value if date_order else None,
    )
    try:
        return CsvReader(file, config).load()
    except CsvError as exc:
        _fail(str(exc), exc.exit_code)


DelimiterOption = Annotated[
    str | None, typer.Option(help="Field delimiter. Default: detected from ; , tab |.")
]
DateOrderOption = Annotated[
    DateOrder | None,
    typer.Option(help="dmy or mdy. Required when every day in the file is 12 or less."),
]
RulesOption = Annotated[
    Path | None,
    typer.Option(help='JSON file mapping keywords to categories, e.g. {"UBER": "Transport"}.'),
]
BatchSizeOption = Annotated[
    int, typer.Option(min=1, max=200, help="Transactions per request to the model.")
]


def _categorizer(rules: Path | None, batch_size: int) -> Categorizer:
    mapping: dict[str, str] = {}
    if rules is not None:
        try:
            data = json.loads(rules.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            _fail(f"Could not read the rules file {rules}: {exc}", ExitCode.CONFIG)
        if not isinstance(data, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in data.items()
        ):
            _fail(
                "The rules file must be a JSON object of keyword -> category strings",
                ExitCode.CONFIG,
            )
        mapping = data
    try:
        config = CategorizerConfig(batch_size=batch_size, rules=mapping)
    except ValueError as exc:
        _fail(str(exc), ExitCode.CONFIG)
    return Categorizer(_llm(), config)


def _print_outcome(outcome: CategorizeResult, output: Path) -> None:
    table = Table(title="By category", title_justify="left")
    table.add_column("Category")
    table.add_column("Count", justify="right")
    table.add_column("Total", justify="right")
    for category, count, total in summarize(outcome.items):
        table.add_row(category, str(count), format_amount(total))
    console.print(table)

    sources = {
        s: sum(1 for i in outcome.items if i.source == s) for s in ("rule", "llm", "fallback")
    }
    usage = outcome.usage
    console.print(
        f"{sources['rule']} by rules, {sources['llm']} by the model, "
        f"{sources['fallback']} left uncategorized"
    )
    console.print(
        f"{usage.calls} model calls: {usage.prompt_tokens} prompt + "
        f"{usage.completion_tokens} completion tokens"
    )
    for problem in outcome.problems[:_MAX_LISTED]:
        console.print(f"[yellow]Reply problem:[/yellow] {escape(problem)}")
    console.print(f"[bold green]Saved to {escape(str(output))}[/bold green]")


@app.command("read")
def read_command(
    file: Annotated[Path, typer.Argument(help="Path to the bank statement file.")],
    delimiter: DelimiterOption = None,
    date_order: DateOrderOption = None,
) -> None:
    """Read and validate a bank statement CSV. Works offline; no LLM calls.

    Problems with the file as a whole stop the run with exit codes 10-15 (see --help).
    Problems with single rows are listed and the run continues.
    """
    console.print(f"[bold blue]Reading bank statement from {escape(str(file))}...[/bold blue]")
    _print_report(_load(file, delimiter, date_order))


@app.command("categorize")
def categorize_command(  # noqa: PLR0913, PLR0917  (one parameter per CLI flag)
    file: Annotated[Path, typer.Argument(help="Path to the bank statement file.")],
    output: Annotated[
        Path | None,
        typer.Option(help="Where to write the result. Default: <file>_categorized.csv"),
    ] = None,
    rules: RulesOption = None,
    batch_size: BatchSizeOption = 30,
    delimiter: DelimiterOption = None,
    date_order: DateOrderOption = None,
) -> None:
    """Categorize a statement and write the result to a new CSV."""
    target = output or file.with_name(f"{file.stem}_categorized.csv")
    if target.resolve() == file.resolve():
        _fail("The output file must be different from the input file", ExitCode.CONFIG)
    result = _load(file, delimiter, date_order)
    _print_report(result)
    categorizer = _categorizer(rules, batch_size)
    try:
        with categorizer.llm, console.status("Categorizing..."):
            outcome = categorizer.run(result.transactions)
    except LlmError as exc:
        _fail_llm("The LLM server failed", exc)
    try:
        write_csv(target, outcome.items)
    except OSError as exc:
        _fail(f"Could not write {target}: {exc}", ExitCode.OUTPUT)
    _print_outcome(outcome, target)


@app.command("tokens")
def tokens_command(
    file: Annotated[Path, typer.Argument(help="Path to the bank statement file.")],
    rules: RulesOption = None,
    batch_size: BatchSizeOption = 30,
    delimiter: DelimiterOption = None,
    date_order: DateOrderOption = None,
) -> None:
    """Dry-run: count the exact prompt tokens of the real requests. Nothing is categorized."""
    result = _load(file, delimiter, date_order)
    categorizer = _categorizer(rules, batch_size)
    batches = categorizer.llm_batches(result.transactions)
    total = 0
    try:
        with categorizer.llm:
            for number, batch in enumerate(batches, start=1):
                tokens = categorizer.llm.probe_request(categorizer.build_body(batch))
                total += tokens
                console.print(
                    f"batch {number}: {len(batch)} transactions -> {tokens} prompt tokens"
                )
    except LlmError as exc:
        _fail_llm("Could not get a token count from the LLM server", exc)
    sent = sum(len(b) for b in batches)
    console.print(
        f"[bold blue]{sent} of {len(result.transactions)} transactions go to the model "
        f"({len(result.transactions) - sent} matched by rules): {total} prompt tokens, "
        f"~{sent * 12} completion tokens ({escape(categorizer.llm.model)})[/bold blue]"
    )


@app.command("models")
def models_command() -> None:
    """List available models."""
    try:
        with _llm() as llm:
            models = llm.get_models()
    except LlmError as exc:
        _fail_llm("Could not get models from the LLM server", exc)
    for model in models:
        console.print(f"- {model.display_name}")


@app.callback()
def main() -> None:
    """Categorize bank transactions with a local LLM."""
    pass
