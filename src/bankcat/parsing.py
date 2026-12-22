"""Parsing single values: header names, amounts and descriptions."""

import re
import unicodedata
from decimal import Decimal, InvalidOperation

from bankcat.masking import mask_personal_data
from bankcat.records import RowError


def normalize_name(text: str) -> str:
    """Lowercase, accent-free, punctuation-free form used to compare header names."""
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()
    return re.sub(r"[^a-z0-9/]+", " ", plain).strip()


def parse_amount(raw: str) -> Decimal:
    """Parse ``1.234,56``, ``R$ -89,90``, ``(45,00)``, ``119.90``, ``45,00-`` and the like."""
    s = re.sub(r"r\$|\s", "", raw, flags=re.I)  # \s also covers non-breaking spaces
    if not s:
        msg = "empty amount"
        raise RowError(msg)
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1]
    if s.endswith("-"):
        negative, s = True, s[:-1]
    if s[:1] in "+-":
        negative = negative or s[0] == "-"
        s = s[1:]
    if not re.fullmatch(r"[\d.,]+", s):
        msg = f"invalid amount {raw!r}"
        raise RowError(msg)

    last_dot, last_comma = s.rfind("."), s.rfind(",")
    decimal_sep: str | None = None
    if last_dot >= 0 and last_comma >= 0:
        decimal_sep = "." if last_dot > last_comma else ","
    elif last_dot >= 0 or last_comma >= 0:
        sep = "," if last_comma >= 0 else "."
        parts = s.split(sep)
        # "1.234" and "1,234,567" are thousand separators, "119.90" and "89,9" are decimals.
        if len(parts) == 2 and len(parts[1]) != 3:  # noqa: PLR2004
            decimal_sep = sep

    if decimal_sep:
        whole, _, frac = s.rpartition(decimal_sep)
    else:
        whole, frac = s, ""
    digits = re.sub(r"[.,]", "", whole) or "0"
    try:
        value = Decimal(f"{digits}.{frac or '0'}")
    except InvalidOperation:
        msg = f"invalid amount {raw!r}"
        raise RowError(msg) from None
    if not value.is_finite():
        msg = f"invalid amount {raw!r}"
        raise RowError(msg)
    return -value if negative else value


def clean_description(raw: str, max_chars: int) -> str:
    """Strip control/zero-width characters, mask personal data, truncate."""
    text = re.sub(r"[\t\r\n\v\f]+", " ", raw)
    text = "".join(c for c in text if unicodedata.category(c) not in {"Cc", "Cf", "Cs", "Co"})
    text = mask_personal_data(" ".join(text.split()))
    if len(text) > max_chars:
        text = text[: max_chars - 3] + "..."
    return text
