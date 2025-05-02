# src/ingest.py
"""
Document ingestion orchestrator for the RAG pipeline.

Public API
----------
    ingest_file(path: Path) -> dict
        Full pipeline: extract → chunk → embed → store → move file.

Flow
----
    1. Resolve the Qdrant collection from the file extension via
       settings.COLLECTION_MAP.
    2. Extract plain text with src.extractors.extract_text().
    3. Split into chunks with FixedSizeChunker.
    4. Embed all chunks via src.embeddings.embed_in_batches().
    5. Ensure the Qdrant collection exists.
    6. Upsert vectors with deterministic uuid5(NAMESPACE_URL, …) IDs.
    7. Move the source file to data/processed/ on success, or to
       data/unprocessed/ on any failure.

Returns
-------
    dict with keys: source_file, collection, chunks, status

Re-ingestion is idempotent: the same file produces the same point IDs
so upsert simply overwrites the existing vectors rather than creating
duplicates.
"""
from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Any

from src.chunker import FixedSizeChunker
from src.config import settings
from src.embeddings import embed_in_batches
from src.extractors import ExtractionError, extract_text
from src.vector_store import ensure_collection, upsert_vectors

logger = logging.getLogger(__name__)

# Single shared chunker instance.
_chunker = FixedSizeChunker()


def ingest_file(path: Path) -> dict[str, Any]:
    """
    Run the full ingestion pipeline for a single file.

    Parameters
    ----------
    path : Path
        Path to the file to ingest.  Typically inside data/inbox/.

    Returns
    -------
    dict
        ``{"source_file": str, "collection": str, "chunks": int,
           "status": "success"}``

    Raises
    ------
    ExtractionError
        If text extraction fails.  File is moved to data/unprocessed/.
    ValueError
        If the file extension is not in the collection map.  File is
        moved to data/unprocessed/.
    Exception
        Any other unexpected error.  File is moved to data/unprocessed/.
    """
    path = Path(path)
    source_file = path.name
    ext = path.suffix.lower()

    logger.info("Ingesting file: %s", path)

    try:
        # ------------------------------------------------------------------
        # 1. Resolve collection
        # ------------------------------------------------------------------
        collection = settings.COLLECTION_MAP.get(ext)
        if collection is None:
            raise ValueError(
                f"No collection mapping for extension '{ext}'. "
                f"Add it to COLLECTION_MAP in src/config.py."
            )

        # ------------------------------------------------------------------
        # 2. Extract text
        # ------------------------------------------------------------------
        text = extract_text(path)
        if not text.strip():
            logger.warning(
                "File '%s' produced empty text after extraction.  "
                "Skipping ingestion.",
                source_file,
            )
            _move_file(path, settings.UNPROCESSED_DIR)
            return {
                "source_file": source_file,
                "collection": collection,
                "chunks": 0,
                "status": "empty",
            }

        # ------------------------------------------------------------------
        # 3. Chunk
        # ------------------------------------------------------------------
        chunks = _chunker.split(text)
        logger.info(
            "Split '%s' into %d chunk(s) (collection=%s).",
            source_file,
            len(chunks),
            collection,
        )

        # ------------------------------------------------------------------
        # 4. Embed
        # ------------------------------------------------------------------
        vectors = embed_in_batches(chunks)

        # ------------------------------------------------------------------
        # 5. Ensure collection exists
        # ------------------------------------------------------------------
        ensure_collection(collection, settings.EMBEDDING_DIM)

        # ------------------------------------------------------------------
        # 6. Upsert vectors with deterministic IDs
        # ------------------------------------------------------------------
        points = []
        total_chunks = len(chunks)
        for i, (chunk_text, vector) in enumerate(zip(chunks, vectors)):
            point_id = _make_point_id(source_file, i)
            payload = {
                "source_file": source_file,
                "chunk_index": i,
                "total_chunks": total_chunks,
                "text": chunk_text,
                "collection": collection,
            }
            points.append((point_id, vector, payload))

        upsert_vectors(collection, points)

        # ------------------------------------------------------------------
        # 7. Move to processed/
        # ------------------------------------------------------------------
        _move_file(path, settings.PROCESSED_DIR)

        logger.info(
            "Successfully ingested '%s': %d chunk(s) → collection '%s'.",
            source_file,
            total_chunks,
            collection,
        )
        return {
            "source_file": source_file,
            "collection": collection,
            "chunks": total_chunks,
            "status": "success",
        }

    except Exception as exc:
        logger.error(
            "Failed to ingest '%s': %s.  Moving to unprocessed/.",
            source_file,
            exc,
        )
        try:
            _move_file(path, settings.UNPROCESSED_DIR)
        except Exception as move_exc:
            logger.error(
                "Also failed to move '%s' to unprocessed/: %s",
                source_file,
                move_exc,
            )
        raise


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_point_id(source_file: str, chunk_index: int) -> str:
    """
    Generate a deterministic uuid5 point ID from file name + chunk index.

    Using uuid5(NAMESPACE_URL, ...) ensures:
    - The same file + same chunk always maps to the same UUID.
    - Re-ingesting a file updates existing vectors (idempotent upsert).
    - No duplicate vectors accumulate over time.

    Parameters
    ----------
    source_file : str
        The file name (basename), e.g. "report.pdf".
    chunk_index : int
        Zero-based position of this chunk within the document.

    Returns
    -------
    str
        A stable UUID v5 string.
    """
    key = f"{source_file}::{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _move_file(src: Path, dest_dir: Path) -> Path:
    """
    Move src to dest_dir, creating dest_dir if it does not exist.

    If a file with the same name already exists in dest_dir it is
    overwritten (to keep re-ingestion idempotent).

    Parameters
    ----------
    src : Path
        Source file path.
    dest_dir : Path
        Destination directory.

    Returns
    -------
    Path
        The new location of the file.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    shutil.move(str(src), str(dest))
    logger.debug("Moved '%s' → '%s'.", src, dest)
    return dest
