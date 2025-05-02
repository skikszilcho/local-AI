# src/watcher.py
"""
Filesystem watcher for the RAG ingestion pipeline.

Monitors data/inbox/ (and all subdirectories) for newly created files
and automatically triggers ingestion via src.ingest.ingest_file().

Usage
-----
    # Run as a standalone process:
    python -m src.watcher

    # Or import and call watch() directly from another module.

The watcher uses the watchdog library's Observer with a recursive
file-creation event handler.  It runs until interrupted with Ctrl-C
(KeyboardInterrupt), at which point it shuts down cleanly.

Docker
------
In docker-compose the watcher runs as a separate service:
    command: ["python", "-m", "src.watcher"]
Use the "watcher" Compose profile to start it optionally.
"""
from __future__ import annotations

import logging
import time

from pathlib import Path
from watchdog.events import FileCreatedEvent, FileSystemEventHandler
from watchdog.observers import Observer

from src.config import settings
from src.ingest import ingest_file

# How long to wait between size checks when polling for a stable file (seconds).
_STABLE_POLL_INTERVAL = 0.5
# How many consecutive equal-size reads are required before we consider the
# file fully written and safe to ingest.
_STABLE_REQUIRED_COUNT = 3
# Maximum total time to wait for a file to stabilise before giving up (seconds).
_STABLE_TIMEOUT = 30

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _wait_for_stable(path: Path) -> bool:
    """
    Poll path until its file size stops changing, then return True.

    Returns False if the file does not stabilise within _STABLE_TIMEOUT seconds
    or disappears before we can read it (e.g. moved by another process).

    Parameters
    ----------
    path : Path
        The file to watch.

    Returns
    -------
    bool
        True if the file stabilised, False if it timed out or vanished.
    """
    deadline = time.monotonic() + _STABLE_TIMEOUT
    stable_count = 0
    last_size = -1

    while time.monotonic() < deadline:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            # File disappeared before we could read it — nothing to ingest.
            logger.debug("File '%s' disappeared while waiting for stable size.", path.name)
            return False

        if size == last_size and size > 0:
            stable_count += 1
            if stable_count >= _STABLE_REQUIRED_COUNT:
                return True
        else:
            stable_count = 0
            last_size = size

        time.sleep(_STABLE_POLL_INTERVAL)

    return False


# ---------------------------------------------------------------------------
# Event handler
# ---------------------------------------------------------------------------

class FileCreatedHandler(FileSystemEventHandler):
    """
    Watchdog event handler that triggers ingestion on FileCreatedEvent.

    Only reacts to file creation events (not modifications, deletions,
    or directory events).  Directories are explicitly ignored.
    """

    def on_created(self, event: FileCreatedEvent) -> None:
        """
        Called by watchdog when a new file or directory is created.

        Parameters
        ----------
        event : FileCreatedEvent
            The filesystem event.  Contains src_path (the new path).
        """
        if event.is_directory:
            return

        path = Path(event.src_path)
        logger.info("Detected new file: %s", path)

        # Wait for the file to be fully written before ingesting.
        # watchdog fires on_created as soon as the file is created (opened),
        # which may be before any content has been flushed to disk.
        # We poll the file size until it stops growing for _STABLE_REQUIRED_COUNT
        # consecutive checks, then proceed.
        if not _wait_for_stable(path):
            logger.warning(
                "File '%s' did not stabilise within %ds — skipping.",
                path.name,
                _STABLE_TIMEOUT,
            )
            return

        try:
            result = ingest_file(path)
            logger.info(
                "Ingested '%s' → collection='%s', chunks=%d, status=%s.",
                result["source_file"],
                result["collection"],
                result["chunks"],
                result["status"],
            )
        except Exception as exc:
            # ingest_file already moves the file to unprocessed/ and
            # logs the error.  We catch here so the watcher keeps running
            # rather than dying on the first failure.
            logger.error(
                "Watcher: ingestion failed for '%s': %s.  "
                "File moved to unprocessed/.",
                path,
                exc,
            )


# ---------------------------------------------------------------------------
# Main watch loop
# ---------------------------------------------------------------------------

def watch(inbox_dir: Path | None = None) -> None:
    """
    Start watching inbox_dir for new files and ingest them automatically.

    Blocks until a KeyboardInterrupt (Ctrl-C) is received, then stops
    the observer cleanly.

    Parameters
    ----------
    inbox_dir : Path, optional
        Directory to watch.  Defaults to settings.INBOX_DIR.
    """
    watch_path = inbox_dir or settings.INBOX_DIR
    watch_path.mkdir(parents=True, exist_ok=True)

    event_handler = FileCreatedHandler()
    observer = Observer()
    observer.schedule(event_handler, str(watch_path), recursive=True)
    observer.start()

    logger.info(
        "Watcher started.  Monitoring '%s' (recursive=True).  "
        "Press Ctrl-C to stop.",
        watch_path,
    )

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Watcher stopping (KeyboardInterrupt).")
    finally:
        observer.stop()
        observer.join()
        logger.info("Watcher stopped.")


# ---------------------------------------------------------------------------
# Entry point  (python -m src.watcher)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    watch()
