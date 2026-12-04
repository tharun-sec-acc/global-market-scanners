"""Allow ``python -m apex`` to launch the CLI."""

import sys

# Windows consoles default to cp1252 — CLI output contains unicode
# (→, —, ₹); reconfigure stdout/stderr to utf-8 with replacement so
# help and reports never crash on encode.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from apex.cli import cli

if __name__ == "__main__":
    cli()
