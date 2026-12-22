# Test fixtures

All data is fictional. The CPF, names and email are placeholders.

| File | Purpose |
|---|---|
| `statement_br_semicolon.csv` | Brazilian bank format: `;` separator, `dd/mm/yyyy`, decimal comma, thousands dot |
| `statement_iso_comma.csv` | International format: `,` separator, ISO dates, decimal point |
| `statement_cp1252.csv` | Windows-1252 encoding with accents (common in BR bank exports) |
| `statement_utf8_bom.csv` | UTF-8 with BOM (Excel "CSV UTF-8" export) |
| `labeled_sample.csv` | 50 transactions with `expected_category`, for model accuracy tests |
| `edge_cases.csv` | Parsing and guardrail cases: currency prefix, parentheses negatives, duplicates, empty row, CPF/PIX key to mask, prompt injection, long text, bad dates/amounts, control characters, zero amount |
| `malformed_missing_amount.csv` | Missing required column, should fail validation |
| `empty_header_only.csv` | Header with no rows |

Categories used in `labeled_sample.csv`: Income, Rent, Groceries, Restaurants, Transport, Utilities, Subscriptions, Health, Shopping, Transfer, Fees, Other.
