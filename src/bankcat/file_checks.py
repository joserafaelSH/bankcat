"""Stages 1-2: the file itself and its raw bytes. Every failure here is a ``CsvError``."""

import codecs
from pathlib import Path

from bankcat.exit_codes import ExitCode
from bankcat.records import CsvConfig, CsvError


def load_text(path: Path, config: CsvConfig) -> tuple[str, list[str]]:
    warnings = check_file(path, config)
    raw = read_bounded(path, config)
    check_content(raw)
    return decode(raw, config), warnings


def check_file(path: Path, config: CsvConfig) -> list[str]:
    if not path.exists():
        msg = f"File not found: {path}"
        raise CsvError(msg, ExitCode.BAD_FILE)
    if not path.is_file():
        msg = f"Not a regular file: {path}"
        raise CsvError(msg, ExitCode.BAD_FILE)
    try:
        size = path.stat().st_size
    except OSError as exc:
        msg = f"Cannot read {path}: {exc.strerror or exc}"
        raise CsvError(msg, ExitCode.BAD_FILE) from exc
    if size == 0:
        msg = f"File is empty (0 bytes): {path}"
        raise CsvError(msg, ExitCode.BAD_FILE)
    if size > config.max_bytes:
        msg = f"File is too large: {size} bytes (limit {config.max_bytes})"
        raise CsvError(msg, ExitCode.BAD_FILE)
    if path.suffix.lower() not in {".csv", ".txt"}:
        return [f"Unusual file extension {path.suffix!r}; checking the content anyway"]
    return []


def read_bounded(path: Path, config: CsvConfig) -> bytes:
    limit = config.max_bytes
    try:
        with path.open("rb") as f:
            raw = f.read(limit + 1)  # bounded: never trust the size reported up front
    except OSError as exc:
        msg = f"Cannot read {path}: {exc.strerror or exc}"
        raise CsvError(msg, ExitCode.BAD_FILE) from exc
    if len(raw) > limit:
        msg = f"File is too large (more than {limit} bytes)"
        raise CsvError(msg, ExitCode.BAD_FILE)
    return raw


def check_content(raw: bytes) -> None:
    head = raw[:1024].lower()
    kind = None
    if raw.startswith(b"PK"):
        kind = "an .xlsx or .zip file"
    elif raw.startswith(b"%PDF"):
        kind = "a PDF"
    elif raw.startswith(bytes.fromhex("D0CF11E0")):
        kind = "an old .xls workbook"
    elif b"<html" in head or b"<table" in head:
        kind = "an HTML page (some banks export HTML named .xls)"
    if kind:
        msg = f"This is {kind}, not a CSV. Export the statement as CSV."
        raise CsvError(msg, ExitCode.WRONG_TYPE)
    is_utf16 = raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    if b"\x00" in raw and not is_utf16:
        msg = "The file contains binary data (NUL bytes), so it is not text"
        raise CsvError(msg, ExitCode.WRONG_TYPE)


def decode(raw: bytes, config: CsvConfig) -> str:
    explicit = config.encoding
    if explicit:
        candidates = [explicit]
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        candidates = ["utf-16"]
    else:
        candidates = ["utf-8-sig", "cp1252"]
    for encoding in candidates:
        try:
            return raw.decode(encoding).removeprefix("﻿")
        except (UnicodeDecodeError, LookupError):
            continue
    msg = f"Could not decode the file as {' or '.join(candidates)}. Pass the right encoding."
    raise CsvError(msg, ExitCode.ENCODING)
