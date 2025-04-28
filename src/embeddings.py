# src/embeddings.py
"""
Embedding client for the RAG pipeline.
This module provides a single public function:
    embed(texts: list[str]) -> list[list[float]]
It sends texts to the llama.cpp embedding server and returns
one float vector per input text.
The embedding server exposes an OpenAI-compatible API at:
    POST {EMBEDDING_URL}/v1/embeddings
Example
-------
    from src.embeddings import embed
    vectors = embed(["Hello world", "How are you?"])
    # vectors[0] is a list of 1024 floats representing "Hello world"
    # vectors[1] is a list of 1024 floats representing "How are you?"
"""
from __future__ import annotations
import logging
from typing import List
import httpx
from src.config import settings
logger = logging.getLogger(__name__)
# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# The endpoint path appended to EMBEDDING_URL.
_EMBEDDINGS_PATH = "/v1/embeddings"
# HTTP timeout in seconds.
# Embedding 32 chunks should complete well within 30 seconds
# on a CPU-only machine. Raise this if you see timeout errors
# with large batches or slow hardware.
_HTTP_TIMEOUT_SECONDS = 60.0
# Track whether we have already logged the vector dimension.
# We log it once on the first successful call to help with debugging.
_dimension_logged = False
def embed(texts: list[str]) -> list[list[float]]:
    """
    Convert a list of text strings into embedding vectors.
    Sends the texts to the embedding server in a single HTTP request
    and returns one vector per input text in the same order.
    Parameters
    ----------
    texts : list[str]
        The texts to embed. Must not be empty. Each string should be
        a non-empty chunk of document text or a query string.
    Returns
    -------
    list[list[float]]
        A list of float vectors, one per input text.
        Each vector has length settings.EMBEDDING_DIM (default 1024).
        The order matches the input order exactly.
    Raises
    ------
    ValueError
        If texts is empty.
    httpx.HTTPStatusError
        If the embedding server returns a non-2xx HTTP status code.
    httpx.RequestError
        If the HTTP request fails entirely (connection refused, timeout, etc.).
    Example
    -------
        vectors = embed(["The capital of France is Paris."])
        assert len(vectors) == 1
        assert len(vectors[0]) == 1024
    """
    if not texts:
        raise ValueError(
            "embed() received an empty list. "
            "Pass at least one text string to embed."
        )
    url = f"{settings.EMBEDDING_URL}{_EMBEDDINGS_PATH}"
    # Build the request payload.
    # The embedding server follows the OpenAI embeddings API format.
    # "model" is required by the API spec even though only one model
    # is loaded — the server validates this field.
    payload = {
        "model": settings.EMBEDDING_MODEL_NAME,
        "input": texts,
    }
    logger.debug(
        "Requesting embeddings for %d text(s) from %s",
        len(texts),
        url,
    )
    try:
        response = httpx.post(
            url,
            json=payload,
            timeout=_HTTP_TIMEOUT_SECONDS,
        )
        # Raise an exception for 4xx and 5xx responses.
        # This converts HTTP error codes into Python exceptions
        # so callers do not need to check status codes manually.
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        logger.error(
            "Embedding server returned HTTP %d for URL %s. "
            "Response body: %s",
            exc.response.status_code,
            url,
            exc.response.text,
        )
        raise
    except httpx.RequestError as exc:
        logger.error(
            "Failed to reach embedding server at %s. "
            "Is the Docker stack running? Error: %s",
            url,
            str(exc),
        )
        raise
    # Parse the response body.
    # OpenAI-compatible response format:
    # {
    #   "object": "list",
    #   "data": [
    #     {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, ...]},
    #     {"object": "embedding", "index": 1, "embedding": [0.3, 0.4, ...]},
    #   ],
    #   "model": "Qwen3-Embedding-0.6B-Q8_0",
    #   "usage": {"prompt_tokens": 10, "total_tokens": 10}
    # }
    body = response.json()
    # Sort by index to guarantee output order matches input order.
    # The API spec does not guarantee ordering, so we sort explicitly.
    data = sorted(body["data"], key=lambda item: item["index"])
    vectors: list[list[float]] = [item["embedding"] for item in data]
    # Validate that we got the right number of vectors back.
    if len(vectors) != len(texts):
        raise ValueError(
            f"Embedding server returned {len(vectors)} vectors "
            f"but {len(texts)} texts were sent. "
            f"This indicates a server-side issue."
        )
    # Log the dimension once on the first successful call.
    # This helps confirm the model is producing the expected output size.
    global _dimension_logged
    if not _dimension_logged and vectors:
        actual_dim = len(vectors[0])
        logger.info(
            "Embedding server confirmed. "
            "Vector dimension: %d (expected %d).",
            actual_dim,
            settings.EMBEDDING_DIM,
        )
        if actual_dim != settings.EMBEDDING_DIM:
            logger.warning(
                "Vector dimension mismatch! "
                "Got %d but EMBEDDING_DIM is set to %d. "
                "Update EMBEDDING_DIM in your .env file or "
                "Qdrant will reject these vectors.",
                actual_dim,
                settings.EMBEDDING_DIM,
            )
        _dimension_logged = True
    logger.debug(
        "Received %d vector(s), each with %d dimensions.",
        len(vectors),
        len(vectors[0]) if vectors else 0,
    )
    return vectors
def embed_in_batches(
    texts: list[str],
    batch_size: int = 32,
) -> list[list[float]]:
    """
    Embed a large list of texts by splitting into batches.
    Sending thousands of texts in one request can exhaust server memory
    or hit timeout limits. This function splits the input into batches,
    embeds each batch separately, and concatenates the results.
    Parameters
    ----------
    texts : list[str]
        All texts to embed. Can be arbitrarily large.
    batch_size : int
        Maximum number of texts per HTTP request.
        Default 32 is a safe value for most hardware.
        Increase to 64 or 128 if your embedding server has ample RAM.
    Returns
    -------
    list[list[float]]
        All vectors in input order.
    Example
    -------
        # Embed 1000 chunks efficiently
        vectors = embed_in_batches(chunks, batch_size=32)
    """
    if not texts:
        raise ValueError("embed_in_batches() received an empty list.")
    if batch_size <= 0:
        raise ValueError(
            f"batch_size must be a positive integer, got {batch_size}."
        )
    all_vectors: list[list[float]] = []
    total_batches = (len(texts) + batch_size - 1) // batch_size
    for batch_index in range(total_batches):
        start = batch_index * batch_size
        end = start + batch_size
        batch = texts[start:end]
        logger.debug(
            "Embedding batch %d/%d (%d texts, indices %d-%d).",
            batch_index + 1,
            total_batches,
            len(batch),
            start,
            end - 1,
        )
        batch_vectors = embed(batch)
        all_vectors.extend(batch_vectors)
    logger.info(
        "Completed embedding %d texts in %d batch(es).",
        len(texts),
        total_batches,
    )
    return all_vectors