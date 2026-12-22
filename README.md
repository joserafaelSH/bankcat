# bankcat

Categorize one month of bank CSV transactions with a local LLM in [LM Studio](https://lmstudio.ai),
using direct HTTP calls (no SDK).

## Setup (Windows, once)

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 for you if it's missing.

```powershell
# install uv (skip if `uv --version` already works)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

cd $HOME\Desktop\bankcat
uv sync                      # creates .venv and installs every dependency from uv.lock
git init
uv run pre-commit install    # run the quality checks on every commit
```

In LM Studio: load a model (e.g. Qwen3.5 9B), **turn thinking off**, and start the server
(Developer tab, or `lms server start`).

## Configuration

Environment variables (PowerShell: `$env:NAME = "value"`):

| Variable | Required | Default |
|---|---|---|
| `BANKCAT_LLM_API_TOKEN` | yes, for commands that call the model | |
| `BANKCAT_LLM_BASE_URL` | no | `http://localhost:1234` |
| `BANKCAT_LLM_MODEL` | no | `qwen/qwen3.5-9b` |

Never put the token in a file that git tracks. `.env` and `*.csv` are already ignored.

## Commands

```powershell
uv run bankcat read statement.csv                 # validate only, no model calls
uv run bankcat tokens statement.csv               # dry-run: exact prompt tokens per batch
uv run bankcat categorize statement.csv           # categorize and write a new CSV
uv run bankcat models                             # list the server's models
uv run bankcat --help                             # every option, plus the exit codes
```

Common options for `read`, `tokens` and `categorize`:

- `--date-order dmy|mdy`: needed when every day in the file is 12 or less
- `--delimiter ";"`: override the detected delimiter
- `--rules rules.json` (`tokens`, `categorize`): keyword rules applied before the model, e.g.
  `{"UBER": "Transport", "IFOOD": "Restaurants"}`. Case and accents are ignored; the longest
  keyword wins; matching rows never go to the model.
- `--batch-size 30` (`tokens`, `categorize`): transactions per request
- `--output path.csv` (`categorize`): default `<file>_categorized.csv`. The input file is
  never overwritten.

### Output

A new CSV: `;`-separated, UTF-8 with BOM and decimal comma, so Excel in Portuguese opens it
directly. Columns: `line, date, description, amount, category, source (rule|llm|fallback),
needs_review, flags`. Text that Excel would run as a formula is prefixed with `'`.

Rows the model couldn't categorize after 3 attempts get `Uncategorized` and `needs_review`.

### Exit codes

| Code | Meaning |
|---|---|
| 0 / 1 / 2 | ok / unexpected crash / bad command-line flags |
| 10-15 | input file: not found or too big, wrong type, encoding, structure, date format, too many bad rows |
| 20 | configuration: missing environment variable, bad rules file, bad output path |
| 21 | the output file couldn't be written |
| 30 | LLM server unreachable or timed out (after retries) |
| 31 | LLM server returned an error or an unexpected reply |

## How it works

```
read bytes -> file checks -> decode -> structure -> rows -> dataset checks
           -> keyword rules -> batches to the model -> validate replies -> output CSV
```

| Module | Responsibility |
|---|---|
| `file_checks.py` | Stages 1-2: size limit, bounded read, file type, encoding |
| `csv_reader.py` | Stages 3-4: delimiter, header search, column mapping, row parsing |
| `parsing.py` | Amounts (`1.234,56`, `R$ -89,90`, `(45,00)`), header names, descriptions |
| `masking.py` | CPF, CNPJ, phone, email and PIX keys masked before anything leaves the reader |
| `dataset_checks.py` | Stage 5: bad-row ratio, month outliers, duplicates, running balance |
| `categorize.py` | Rules, prompt, JSON schema, batching, reply validation and retries |
| `llm.py` | HTTP client: shared connection, timeouts, retries, typed errors |
| `output.py` | Atomic CSV writing and the per-category summary |
| `records.py`, `exit_codes.py` | Shared data types and exit codes |

Conventions: plain dataclasses for values our own code builds; pydantic only at boundaries
where outside data comes in (LLM replies, the server's model list).

## Development

| Command | What it does |
|---|---|
| `uv run pytest` | Tests + coverage. Live LLM tests are skipped by default |
| `uv run pytest -m llm` | Only the live tests against your running LM Studio (spends tokens) |
| `uv run pytest tests/test_cli.py -s` | One file, with `print` output shown |
| `uv run ruff format .` / `uv run ruff check . --fix` | Format / lint |
| `uv run mypy` | Strict type checking |
| `uv run bandit -c pyproject.toml -r src` | Security scan |
| `uv run pip-audit` | Known vulnerabilities in dependencies |
| `uv run pre-commit run --all-files` | Every hook at once |

Test fixtures (all fictional) are in `tests/fixtures/`; see its README.
