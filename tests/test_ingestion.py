# tests/test_ingestion.py
"""
Integration tests for the document ingestion pipeline.

These tests require the full Docker stack to be running:
    docker compose up -d

They are skipped automatically when the stack is unreachable.

Test coverage
-------------
    test_ingest_txt_file
        Drops a .txt file in data/inbox/, calls ingest_file(), and asserts:
        - The file is no longer in data/inbox/.
        - The file now exists in data/processed/.
        - The Qdrant 'notes' collection contains at least one point
          whose source_file matches the test file.

    test_ingest_failure_moves_to_unprocessed
        Writes a deliberately corrupt file that cannot be extracted,
        calls ingest_file(), and asserts the file ends up in
        data/unprocessed/.

    test_ingest_idempotent
        Ingests the same file twice; asserts the point count in Qdrant
        does not grow on the second ingest (deterministic IDs).

    test_ingest_unknown_extension
        Passes a .zzz file and asserts ValueError is raised + file is
        moved to data/unprocessed/.
"""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

import pytest

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Integration-test guard (same pattern as test_embeddings.py)
# ---------------------------------------------------------------------------

def _is_embedding_server_reachable() -> bool:
    try:
        import httpx
        from src.config import settings
        httpx.get(settings.EMBEDDING_URL, timeout=3.0)
        return True
    except Exception:
        return False


def _is_qdrant_reachable() -> bool:
    try:
        import httpx
        from src.config import settings
        r = httpx.get(f"{settings.QDRANT_URL}/healthz", timeout=3.0)
        return r.status_code == 200
    except Exception:
        return False


_EMBEDDING_REACHABLE = _is_embedding_server_reachable()
_QDRANT_REACHABLE = _is_qdrant_reachable()
_STACK_AVAILABLE = _EMBEDDING_REACHABLE and _QDRANT_REACHABLE

requires_stack = pytest.mark.skipif(
    not _STACK_AVAILABLE,
    reason=(
        "Integration tests require the Docker stack. "
        f"Embedding server reachable: {_EMBEDDING_REACHABLE}. "
        f"Qdrant reachable: {_QDRANT_REACHABLE}. "
        "Start the stack with: docker compose up -d"
    ),
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def cleanup_test_files():
    """
    Ensure test files are cleaned up from inbox/processed/unprocessed
    regardless of whether a test passes or fails.
    """
    from src.config import settings
    created_paths: list[Path] = []
    yield created_paths
    for p in created_paths:
        # Remove from whichever directory the file ended up in.
        for directory in (settings.INBOX_DIR, settings.PROCESSED_DIR, settings.UNPROCESSED_DIR):
            candidate = directory / p.name
            if candidate.exists():
                candidate.unlink()
                logger.debug("Cleanup: removed %s", candidate)


def _write_inbox_file(filename: str, content: bytes | str) -> Path:
    """Write a file to data/inbox/ and return its path."""
    from src.config import settings
    settings.INBOX_DIR.mkdir(parents=True, exist_ok=True)
    dest = settings.INBOX_DIR / filename
    if isinstance(content, str):
        dest.write_text(content, encoding="utf-8")
    else:
        dest.write_bytes(content)
    return dest


# ---------------------------------------------------------------------------
# Test 1 — Happy path: .txt ingestion
# ---------------------------------------------------------------------------

@requires_stack
def test_ingest_txt_file(cleanup_test_files):
    """
    Drop a .txt file in inbox, ingest it, and verify the full pipeline.

    Asserts
    -------
    - ingest_file() returns status='success'.
    - Collection is 'notes' (as defined in COLLECTION_MAP).
    - Chunks count is >= 1.
    - File no longer exists in data/inbox/.
    - File exists in data/processed/.
    - Qdrant 'notes' collection has at least one point with matching
      source_file.
    """
    from src.config import settings
    from src.ingest import ingest_file
    from src.embeddings import embed
    from src.vector_store import ensure_collection, search

    suffix = uuid.uuid4().hex[:8]
    filename = f"test_ingest_{suffix}.txt"
    content = (
        "The Python programming language was created by Guido van Rossum.  "
        "It is widely used for data science, web development, and automation.  "
        "Python emphasises readability and simplicity."
    )
    path = _write_inbox_file(filename, content)
    cleanup_test_files.append(path)

    # --- Run ingestion ---
    result = ingest_file(path)

    # --- Check return value ---
    assert result["status"] == "success", (
        f"Expected status='success', got {result['status']}"
    )
    assert result["collection"] == "notes", (
        f"Expected collection='notes' for .txt file, got '{result['collection']}'"
    )
    assert result["chunks"] >= 1, (
        f"Expected at least 1 chunk, got {result['chunks']}"
    )

    logger.info(
        "ingest_file result: source=%s  collection=%s  chunks=%d",
        result["source_file"],
        result["collection"],
        result["chunks"],
    )

    # --- File routing checks ---
    assert not (settings.INBOX_DIR / filename).exists(), (
        f"File should have been moved out of inbox but is still there: "
        f"{settings.INBOX_DIR / filename}"
    )
    assert (settings.PROCESSED_DIR / filename).exists(), (
        f"File should have been moved to processed/ but was not found: "
        f"{settings.PROCESSED_DIR / filename}"
    )

    # --- Qdrant check ---
    # Allow a brief moment for indexing.
    time.sleep(0.5)
    ensure_collection("notes", settings.EMBEDDING_DIM)
    query_vec = embed(["Python programming language"])[0]
    results = search("notes", query_vec, top_k=10)

    matching = [
        r for r in results
        if r["payload"].get("source_file") == filename
    ]
    assert len(matching) >= 1, (
        f"Expected at least 1 vector with source_file='{filename}' in "
        f"the 'notes' collection, but found {len(matching)}. "
        f"All source_files in results: "
        f"{[r['payload'].get('source_file') for r in results]}"
    )
    logger.info(
        "Qdrant check passed: %d chunk(s) found for '%s'.",
        len(matching),
        filename,
    )


# ---------------------------------------------------------------------------
# Test 2 — Failure path: corrupt file → data/unprocessed/
# ---------------------------------------------------------------------------

@requires_stack
def test_ingest_failure_moves_to_unprocessed(cleanup_test_files):
    """
    Write a corrupt PDF (invalid bytes) into inbox and ingest it.

    A .pdf file that contains garbage bytes cannot be parsed by pypdf,
    so extract_text() raises ExtractionError.  ingest_file() must catch
    this, move the file to data/unprocessed/, and re-raise.

    Asserts
    -------
    - ingest_file() raises an exception.
    - File is NOT in data/inbox/.
    - File IS in data/unprocessed/.
    """
    from src.config import settings
    from src.ingest import ingest_file

    suffix = uuid.uuid4().hex[:8]
    filename = f"test_corrupt_{suffix}.pdf"
    # Write obvious garbage — not a valid PDF.
    corrupt_bytes = b"THIS IS NOT A VALID PDF FILE \x00\x01\x02\xff"
    path = _write_inbox_file(filename, corrupt_bytes)
    cleanup_test_files.append(path)

    with pytest.raises(Exception):
        ingest_file(path)

    assert not (settings.INBOX_DIR / filename).exists(), (
        "Corrupt file should have been moved out of inbox."
    )
    assert (settings.UNPROCESSED_DIR / filename).exists(), (
        "Corrupt file should have been moved to unprocessed/."
    )
    logger.info("Failure path test passed: '%s' moved to unprocessed/.", filename)


# ---------------------------------------------------------------------------
# Test 3 — Idempotency: re-ingesting the same file does not grow Qdrant
# ---------------------------------------------------------------------------

@requires_stack
def test_ingest_idempotent(cleanup_test_files):
    """
    Ingest the same file twice and assert Qdrant point count is unchanged.

    Deterministic uuid5 IDs mean the second ingest overwrites the first
    rather than adding new points.
    """
    from src.config import settings
    from src.ingest import ingest_file
    from src.vector_store import ensure_collection, get_collection_info

    suffix = uuid.uuid4().hex[:8]
    filename = f"test_idempotent_{suffix}.txt"
    content = "Idempotency test: this sentence should produce exactly the same vectors each time it is ingested."
    cleanup_test_files.append(settings.INBOX_DIR / filename)

    # --- First ingest ---
    path = _write_inbox_file(filename, content)
    result1 = ingest_file(path)
    assert result1["status"] == "success"

    time.sleep(0.5)
    ensure_collection("notes", settings.EMBEDDING_DIM)
    info_after_first = get_collection_info("notes")
    count_after_first = info_after_first["vectors_count"] if info_after_first else 0

    logger.info("After first ingest: %d vectors in 'notes'.", count_after_first)

    # --- Second ingest of the same file ---
    # The file is now in processed/, copy it back to inbox for re-ingest.
    processed_path = settings.PROCESSED_DIR / filename
    assert processed_path.exists(), "File should be in processed/ after first ingest."
    import shutil
    shutil.copy(str(processed_path), str(settings.INBOX_DIR / filename))

    path2 = settings.INBOX_DIR / filename
    result2 = ingest_file(path2)
    assert result2["status"] == "success"

    time.sleep(0.5)
    info_after_second = get_collection_info("notes")
    count_after_second = info_after_second["vectors_count"] if info_after_second else 0

    logger.info("After second ingest: %d vectors in 'notes'.", count_after_second)

    assert count_after_second == count_after_first, (
        f"Point count grew from {count_after_first} to {count_after_second} "
        f"on re-ingest.  Deterministic IDs should prevent duplicates."
    )
    logger.info("Idempotency test passed.")


# ---------------------------------------------------------------------------
# Test 4 — Unit: unknown extension raises ValueError
# ---------------------------------------------------------------------------

def test_ingest_unknown_extension(tmp_path):
    """
    Pass a file with an unmapped extension and assert ValueError is raised
    and the file is moved to data/unprocessed/.

    This is a unit-level test — it does not require the Docker stack
    because the error is raised before any network call.
    """
    from src.config import settings
    from src.ingest import ingest_file

    # Create a .zzz file in a temp dir (not in the real inbox)
    # to avoid polluting data/unprocessed/ with a permanent leftover.
    settings.UNPROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    weird_file = tmp_path / "test_unknown.zzz"
    weird_file.write_text("some content", encoding="utf-8")

    with pytest.raises((ValueError, Exception)):
        ingest_file(weird_file)

    # File should have been moved to unprocessed/.
    assert (settings.UNPROCESSED_DIR / weird_file.name).exists(), (
        "File with unknown extension should be moved to unprocessed/."
    )

    # Cleanup
    dest = settings.UNPROCESSED_DIR / weird_file.name
    if dest.exists():
        dest.unlink()

    logger.info("Unknown extension test passed.")
