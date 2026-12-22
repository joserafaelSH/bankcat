"""Masking personal data (CPF, CNPJ, phone numbers, emails, PIX random keys).

Formatted CPF/CNPJ are masked on shape alone; bare digit runs only when their check digits
are valid (or they look like a mobile number), so authorization codes and other long
numbers that help categorize a row survive.
"""

import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")

_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)

_CNPJ_FORMATTED = re.compile(r"(?<!\d)\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}(?!\d)")

_CPF_FORMATTED = re.compile(r"(?<!\d)\d{3}\.\d{3}\.\d{3}-\d{2}(?!\d)")

_PHONE_FORMATTED = re.compile(
    r"(?<![\d+])(?:\+?55[\s-]?)?(?:\(\d{2}\)\s?|\d{2}[\s-])9?\d{4}[\s-]\d{4}(?!\d)"
)

_PHONE_INTL = re.compile(r"\+55\d{10,11}(?!\d)")

_MOBILE = re.compile(r"[1-9]{2}9\d{8}")  # area code + 9 + 8 digits

_DIGIT_RUN = re.compile(r"(?<!\d)(?:\d{14}|\d{11})(?!\d)")

_CNPJ_WEIGHTS = ((5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2), (6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2))

_CPF_LENGTH = 11

_CNPJ_LENGTH = 14


def _cpf_valid(digits: str) -> bool:
    if len(digits) != _CPF_LENGTH or len(set(digits)) == 1:
        return False
    nums = [int(d) for d in digits]
    for n in (9, 10):
        total = sum(v * w for v, w in zip(nums[:n], range(n + 1, 1, -1), strict=True))
        if total * 10 % 11 % 10 != nums[n]:
            return False
    return True


def _cnpj_valid(digits: str) -> bool:
    if len(digits) != _CNPJ_LENGTH or len(set(digits)) == 1:
        return False
    nums = [int(d) for d in digits]
    for weights in _CNPJ_WEIGHTS:
        n = len(weights)
        remainder = sum(v * w for v, w in zip(nums[:n], weights, strict=True)) % 11
        if (0 if remainder < 2 else 11 - remainder) != nums[n]:  # noqa: PLR2004
            return False
    return True


def _mask_digit_run(match: re.Match[str]) -> str:
    digits = match.group()
    if _cnpj_valid(digits):
        return "[CNPJ]"
    if _cpf_valid(digits):
        return "[CPF]"
    if _MOBILE.fullmatch(digits):
        return "[PHONE]"
    return digits


def mask_personal_data(text: str) -> str:
    """Replace emails, PIX random keys, CPF, CNPJ and phone numbers with placeholders."""
    text = _EMAIL.sub("[EMAIL]", text)
    text = _UUID.sub("[KEY]", text)
    text = _CNPJ_FORMATTED.sub("[CNPJ]", text)
    text = _CPF_FORMATTED.sub("[CPF]", text)
    text = _PHONE_FORMATTED.sub("[PHONE]", text)
    text = _PHONE_INTL.sub("[PHONE]", text)
    return _DIGIT_RUN.sub(_mask_digit_run, text)


def mask_row(row: list[str]) -> tuple[str, ...]:
    return tuple(mask_personal_data(cell) for cell in row)
