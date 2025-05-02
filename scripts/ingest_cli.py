#!/usr/bin/env python3
# scripts/ingest_cli.py
"""
CLI entry point for manual document ingestion.

Usage
-----
    # Ingest a single file:
    python scripts/ingest_cli.py path/to/file.pdf

    # Ingest all files currently in data/inbox/ (recursively):
    python scripts/ingest_cli.py

Output
------
    A summary line per file:
        [OK]  report.pdf  →  collection=pdfs  chunks=14
        [FAIL] broken.xyz  →  UnsupportedExtension: ...

Exit code
---------
    0  all files succeeded (or inbox was empty)
    1  one or more files failed
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path when called directly.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import settings
from src.ingest import ingest_file

logging.basicConfig(
    level=logging.WARNING,          # Suppress debug/info noise in CLI output.
    format="%(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _collect_inbox_files() -> list[Path]:
    """Return all regular files under INBOX_DIR, recursively."""
    inbox = settings.INBOX_DIR
    if not inbox.exists():
        print(f"Inbox directory does not exist: {inbox}", file=sys.stderr)
        return []
    return [p for p in inbox.rglob("*") if p.is_file()]


def main() -> int:
    """
    Parse CLI arguments, run ingestion, print summary.

    Returns
    -------
    int
        Exit code: 0 for all success, 1 if any failure occurred.
    """
    if len(sys.argv) > 2:
        print(
            "Usage: python scripts/ingest_cli.py [filepath]\n"
            "  filepath  — optional path to a single file\n"
            "  (no args) — process all files in data/inbox/",
            file=sys.stderr,
        )
        return 1

    if len(sys.argv) == 2:
        target = Path(sys.argv[1])
        if not target.exists():
            print(f"File not found: {target}", file=sys.stderr)
            return 1
        files = [target]
    else:
        files = _collect_inbox_files()

    if not files:
        print("Nothing to ingest — inbox is empty.")
        return 0

    failures = 0
    for file_path in sorted(files):
        try:
            result = ingest_file(file_path)
            print(
                f"[OK]   {result['source_file']:40s} "
                f"→  collection={result['collection']}  "
                f"chunks={result['chunks']}"
            )
        except Exception as exc:
            print(
                f"[FAIL] {file_path.name:40s} "
                f"→  {type(exc).__name__}: {exc}"
            )
            failures += 1

    print(
        f"\n{'─' * 60}\n"
        f"  Processed: {len(files)} file(s)  |  "
        f"Succeeded: {len(files) - failures}  |  "
        f"Failed: {failures}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
