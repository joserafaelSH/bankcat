"""Process exit codes.

0 is success. 1 and 2 belong to Typer/Click (unexpected crash, bad command-line flags), so
bankcat's own codes start at 10, grouped by where the problem is.
"""

from enum import IntEnum


class ExitCode(IntEnum):
    # 10-19: the input file
    BAD_FILE = 10
    WRONG_TYPE = 11
    ENCODING = 12
    STRUCTURE = 13
    DATE_FORMAT = 14
    TOO_MANY_BAD_ROWS = 15
    # 20-29: configuration and output
    CONFIG = 20  # missing environment variable, bad rules file, bad output path
    OUTPUT = 21  # the result file could not be written
    # 30-39: the LLM server
    LLM_UNAVAILABLE = 30  # unreachable or timed out, even after retries
    LLM_FAILED = 31  # answered with an error or an unexpected reply


EXIT_CODES_HELP = (
    "Exit codes: 0 ok; 1 crash; 2 bad flags; "
    "10 file, 11 wrong file type, 12 encoding, 13 structure, 14 date format, "
    "15 too many bad rows; 20 configuration, 21 writing the output; "
    "30 LLM server unreachable, 31 LLM server error."
)
