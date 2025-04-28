# src/vector_store.py
"""
Qdrant vector store wrapper for the RAG pipeline.
This module provides three public functions:
    ensure_collection(name, vector_size)
        Create a Qdrant collection if it does not already exist.
    upsert_vectors(collection, points)
        Store vectors with their metadata in a collection.
    search(collection, query_vector, top_k)
        Find the most similar vectors to a query vector.
All functions read connection settings from src.config.settings.
Example
-------
    from src.vector_store import ensure_collection, upsert_vectors, search
    from src.embeddings import embed
    from src.config import settings
    # 1. Make sure the collection exists
    ensure_collection("documents", settings.EMBEDDING_DIM)
    # 2. Store a vector
    vectors = embed(["The Eiffel Tower is in Paris."])
    upsert_vectors("documents", [
        ("doc-001-chunk-0", vectors[0], {"text": "The Eiffel Tower is in Paris.", "source": "doc-001.pdf"})
    ])
    # 3. Search
    query_vectors = embed(["Where is the Eiffel Tower?"])
    results = search("documents", query_vectors[0], top_k=3)
    for r in results:
        print(r["score"], r["payload"]["text"])
"""
from __future__ import annotations
import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from qdrant_client.http.exceptions import UnexpectedResponse
from src.config import settings
logger = logging.getLogger(__name__)
# ---------------------------------------------------------------------------
# Client initialisation
# ---------------------------------------------------------------------------
# The client is created once at module import time.
# All functions in this module share the same client instance.
# This avoids the overhead of creating a new connection for every call.
#
# QdrantClient handles connection pooling internally so this is safe
# for concurrent use across multiple threads.
# ---------------------------------------------------------------------------
def _get_client() -> QdrantClient:
    """
    Create and return a Qdrant client instance.
    The client is configured from settings.QDRANT_URL.
    If QDRANT_API_KEY is set in the environment, it is passed
    to the client for authenticated connections.
    Returns
    -------
    QdrantClient
        Configured Qdrant client ready for use.
    """
    import os
    api_key = os.getenv("QDRANT_API_KEY") or None
    client = QdrantClient(
        url=settings.QDRANT_URL,
        api_key=api_key,
        # Timeout in seconds for all operations.
        # Upsert of large batches may take longer than the default.
        timeout=30,
    )
    logger.debug("Qdrant client initialised with URL: %s", settings.QDRANT_URL)
    return client
# Module-level client singleton.
# Initialised once when the module is first imported.
_client: Optional[QdrantClient] = None
def get_client() -> QdrantClient:
    """
    Return the shared Qdrant client, creating it if necessary.
    Uses a module-level singleton so the client is only created once
    per process. This is the standard pattern for database clients
    in Python applications.
    Returns
    -------
    QdrantClient
        The shared client instance.
    """
    global _client
    if _client is None:
        _client = _get_client()
    return _client
# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def ensure_collection(
    name: str,
    vector_size: int,
    distance: qdrant_models.Distance = qdrant_models.Distance.COSINE,
) -> bool:
    """
    Create a Qdrant collection if it does not already exist.
    Safe to call multiple times — if the collection already exists
    this function does nothing and returns False.
    Parameters
    ----------
    name : str
        The collection name, e.g. "documents" or "code".
        Must match a value in settings.COLLECTION_MAP.
    vector_size : int
        The dimension of vectors stored in this collection.
        Must match the embedding model output dimension exactly.
        For Qwen3-Embedding-0.6B this is 1024.
    distance : qdrant_models.Distance
        The distance metric used to compare vectors.
        COSINE is recommended for text embeddings because it measures
        the angle between vectors, which is independent of vector
        magnitude. This makes it robust to texts of different lengths.
        Alternatives:
          - DOT: dot product, faster but magnitude-sensitive
          - EUCLID: Euclidean distance, less common for text
    Returns
    -------
    bool
        True if the collection was created.
        False if it already existed.
    Raises
    ------
    UnexpectedResponse
        If Qdrant returns an unexpected error response.
    Exception
        If the connection to Qdrant fails entirely.
    Example
    -------
        created = ensure_collection("documents", 1024)
        if created:
            print("Collection created fresh.")
        else:
            print("Collection already existed.")
    """
    client = get_client()
    try:
        # Check if the collection already exists.
        # get_collection raises an exception if it does not exist.
        existing = client.get_collection(collection_name=name)
        logger.debug(
            "Collection '%s' already exists with %d points.",
            name,
            existing.points_count or 0,
        )
        return False
    except UnexpectedResponse as exc:
        # Qdrant returns 404 when the collection does not exist.
        # Any other status code is a genuine error we should re-raise.
        if exc.status_code != 404:
            logger.error(
                "Unexpected error checking collection '%s': HTTP %d — %s",
                name,
                exc.status_code,
                exc.content,
            )
            raise
        # Collection does not exist — create it.
        logger.info(
            "Collection '%s' not found. Creating with vector_size=%d, distance=%s.",
            name,
            vector_size,
            distance.value,
        )
        client.create_collection(
            collection_name=name,
            vectors_config=qdrant_models.VectorParams(
                size=vector_size,
                distance=distance,
            ),
        )
        logger.info("Collection '%s' created successfully.", name)
        return True
    except Exception as exc:
        logger.error(
            "Failed to ensure collection '%s': %s",
            name,
            str(exc),
        )
        raise
def upsert_vectors(
    collection: str,
    points: List[Tuple[str, List[float], Dict[str, Any]]],
) -> int:
    """
    Store vectors and their metadata in a Qdrant collection.
    "Upsert" means insert-or-update: if a point with the same ID
    already exists it is overwritten, otherwise it is inserted.
    This makes ingestion idempotent — re-processing a document
    updates its vectors rather than creating duplicates.
    Parameters
    ----------
    collection : str
        Target collection name, e.g. "documents".
    points : list of (id, vector, payload) tuples
        Each tuple contains:
          - id (str): A unique identifier for this chunk.
            Convention: "{document_id}-chunk-{index}"
            e.g. "invoice-2024-001-chunk-0"
          - vector (list[float]): The embedding vector.
            Length must match the collection's vector_size.
          - payload (dict): Metadata stored alongside the vector.
            Searchable and returnable in query results.
            Recommended keys:
              "text"      — the raw chunk text (required for context assembly)
              "source"    — original filename
              "chunk_index" — position of this chunk in the document
              "doc_id"    — parent document identifier
              "extension" — file extension e.g. ".pdf"
              "created_at" — ISO 8601 timestamp
    Returns
    -------
    int
        Number of points successfully upserted.
    Raises
    ------
    ValueError
        If points list is empty.
    Exception
        If the upsert operation fails.
    Example
    -------
        upsert_vectors("documents", [
            (
                "report-2024-chunk-0",
                [0.1, 0.2, ...],  # 1024 floats
                {
                    "text": "Q3 revenue increased by 12%.",
                    "source": "report-2024.pdf",
                    "chunk_index": 0,
                    "doc_id": "report-2024",
                }
            )
        ])
    """
    if not points:
        raise ValueError("upsert_vectors() received an empty points list.")
    client = get_client()
    # Convert our simple tuple format into Qdrant PointStruct objects.
    qdrant_points = []
    for point_id, vector, payload in points:
        # Validate vector dimension before sending to Qdrant.
        # A mismatch here gives a confusing server error, so we catch
        # it client-side with a clear message.
        if len(vector) != settings.EMBEDDING_DIM:
            raise ValueError(
                f"Vector for point '{point_id}' has dimension {len(vector)} "
                f"but collection '{collection}' expects {settings.EMBEDDING_DIM}. "
                f"Check that EMBEDDING_DIM in your .env matches the model output."
            )
        qdrant_points.append(
            qdrant_models.PointStruct(
                id=_str_id_to_uuid(point_id),
                vector=vector,
                payload={
                    # Always store the original string ID in the payload
                    # so we can recover it from search results without
                    # needing to reverse the UUID conversion.
                    "_id": point_id,
                    **payload,
                },
            )
        )
    logger.debug(
        "Upserting %d point(s) into collection '%s'.",
        len(qdrant_points),
        collection,
    )
    try:
        operation_info = client.upsert(
            collection_name=collection,
            points=qdrant_points,
            wait=True,  # Block until the operation is confirmed.
                        # wait=False is faster but you cannot be sure
                        # vectors are searchable immediately after return.
        )
        logger.info(
            "Upserted %d point(s) into '%s'. Status: %s.",
            len(qdrant_points),
            collection,
            operation_info.status,
        )
        return len(qdrant_points)
    except Exception as exc:
        logger.error(
            "Failed to upsert %d point(s) into '%s': %s",
            len(qdrant_points),
            collection,
            str(exc),
        )
        raise
def search(
    collection: str,
    query_vector: List[float],
    top_k: int = 5,
    score_threshold: Optional[float] = None,
    filter_payload: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Find the most similar vectors to a query vector.
    Performs a nearest-neighbour search in the specified collection
    and returns the top_k most similar results ranked by score.
    Parameters
    ----------
    collection : str
        Collection to search in, e.g. "documents".
    query_vector : list[float]
        The query embedding vector.
        Typically produced by embed([user_query])[0].
    top_k : int
        Maximum number of results to return.
        More results = more context for the LLM but higher latency.
        Typical values: 5-20 for retrieval, 3-5 after reranking.
    score_threshold : float, optional
        Minimum similarity score (0.0 to 1.0 for cosine).
        Results below this threshold are excluded.
        Use 0.7 as a starting point to filter irrelevant results.
        Leave as None to return all top_k results regardless of score.
    filter_payload : dict, optional
        Qdrant payload filter to narrow the search space.
        Example: {"source": "report-2024.pdf"} to search only within
        one document. Useful for scoped retrieval in multi-tenant systems.
    Returns
    -------
    list[dict]
        List of result dicts, each containing:
          "id"      — original string ID (from payload "_id" field)
          "score"   — similarity score (higher = more similar)
          "payload" — all metadata stored with the vector
          "text"    — shortcut to payload["text"] if present
        Results are sorted by score descending (best match first).
    Raises
    ------
    ValueError
        If query_vector dimension does not match EMBEDDING_DIM.
    Exception
        If the search operation fails.
    Example
    -------
        from src.embeddings import embed
        from src.vector_store import search
        query_vec = embed(["What was Q3 revenue?"])[0]
        results = search("documents", query_vec, top_k=5)
        for result in results:
            print(f"Score: {result['score']:.3f}")
            print(f"Text:  {result['text']}")
            print(f"Source: {result['payload']['source']}")
            print()
    """
    if len(query_vector) != settings.EMBEDDING_DIM:
        raise ValueError(
            f"Query vector has dimension {len(query_vector)} "
            f"but EMBEDDING_DIM is {settings.EMBEDDING_DIM}. "
            f"Embed your query with the same model used for ingestion."
        )
    client = get_client()
    # Build optional payload filter.
    # Qdrant filters let you restrict search to a subset of vectors
    # based on their stored metadata values.
    qdrant_filter = None
    if filter_payload:
        must_conditions = []
        for key, value in filter_payload.items():
            must_conditions.append(
                qdrant_models.FieldCondition(
                    key=key,
                    match=qdrant_models.MatchValue(value=value),
                )
            )
        qdrant_filter = qdrant_models.Filter(must=must_conditions)
    logger.debug(
        "Searching collection '%s' for top %d results. "
        "Score threshold: %s. Filter: %s.",
        collection,
        top_k,
        score_threshold,
        filter_payload,
    )
    try:
        # qdrant-client >= 1.10 removed client.search() in favour of
        # client.query_points(), which accepts the query vector directly
        # via the `query` parameter and returns a QueryResponse with a
        # `.points` attribute rather than a bare list.
        response = client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=qdrant_filter,
            with_payload=True,  # Return metadata with each result.
        )
        hits = response.points
    except Exception as exc:
        logger.error(
            "Search failed in collection '%s': %s",
            collection,
            str(exc),
        )
        raise
    # Convert Qdrant ScoredPoint objects into plain dicts.
    # Plain dicts are easier to work with downstream and do not
    # leak Qdrant types into other parts of the codebase.
    results: List[Dict[str, Any]] = []
    for hit in hits:
        payload = hit.payload or {}
        results.append(
            {
                # Use the original string ID stored in payload,
                # falling back to the UUID if not present.
                "id": payload.get("_id", str(hit.id)),
                "score": hit.score,
                "payload": payload,
                # Convenience shortcut — most callers need the text immediately.
                "text": payload.get("text", ""),
            }
        )
    logger.debug(
        "Search returned %d result(s) from '%s'. "
        "Top score: %s.",
        len(results),
        collection,
        f"{results[0]['score']:.4f}" if results else "N/A",
    )
    return results
def delete_collection(name: str) -> bool:
    """
    Delete a Qdrant collection and all its vectors.
    Used in tests to clean up after themselves.
    Use with caution in production.
    Parameters
    ----------
    name : str
        Collection name to delete.
    Returns
    -------
    bool
        True if deleted, False if it did not exist.
    """
    client = get_client()
    try:
        client.delete_collection(collection_name=name)
        logger.info("Collection '%s' deleted.", name)
        return True
    except UnexpectedResponse as exc:
        if exc.status_code == 404:
            logger.debug("Collection '%s' did not exist, nothing to delete.", name)
            return False
        raise
def get_collection_info(name: str) -> Optional[Dict[str, Any]]:
    """
    Return basic information about a collection.
    Useful for health checks and debugging.
    Parameters
    ----------
    name : str
        Collection name to inspect.
    Returns
    -------
    dict or None
        Dict with keys: name, points_count, status.
        None if the collection does not exist.
    """
    client = get_client()
    try:
        info = client.get_collection(collection_name=name)
        return {
            "name": name,
            "points_count": info.points_count or 0,
            "indexed_vectors_count": info.indexed_vectors_count or 0,
            "status": str(info.status),
            "vector_size": info.config.params.vectors.size,
            "distance": str(info.config.params.vectors.distance),
        }
    except UnexpectedResponse as exc:
        if exc.status_code == 404:
            logger.debug("Collection '%s' does not exist.", name)
            return None
        raise
# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _str_id_to_uuid(string_id: str) -> str:
    """
    Convert an arbitrary string ID to a deterministic UUID v5.
    Qdrant requires point IDs to be either unsigned integers or UUIDs.
    Our pipeline uses descriptive string IDs like "report-2024-chunk-0"
    which are not valid Qdrant IDs on their own.
    UUID v5 generates a deterministic UUID from a namespace and a name.
    The same input string always produces the same UUID, which means:
      - Re-ingesting the same chunk produces the same ID.
      - Qdrant upsert overwrites the existing point (idempotent).
      - We never create duplicate vectors for the same chunk.
    Parameters
    ----------
    string_id : str
        Any string, e.g. "report-2024-chunk-0".
    Returns
    -------
    str
        A deterministic UUID v5 string, e.g.
        "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
    Example
    -------
        uid = _str_id_to_uuid("report-2024-chunk-0")
        # uid is always the same for the same input
        assert _str_id_to_uuid("report-2024-chunk-0") == uid
    """
    # uuid.NAMESPACE_URL is the namespace specified in the plan.
    # Using the same namespace everywhere ensures IDs generated by
    # ingest.py and by this helper always match for the same input.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, string_id))