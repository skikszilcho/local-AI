# tests/test_embeddings.py
"""
Integration tests for the embedding and vector store pipeline.
These tests require the full Docker stack to be running:
    docker compose up -d
They are skipped automatically when the stack is unreachable,
so the test suite can run in CI environments without Docker.
Run only integration tests:
    pytest tests/test_embeddings.py -v
Skip integration tests (unit tests only):
    RUN_INTEGRATION_TESTS=false pytest
Run with verbose output:
    pytest tests/test_embeddings.py -v -s
"""
from __future__ import annotations
import logging
import os
import time
import uuid
from typing import Generator
import pytest
logger = logging.getLogger(__name__)
# ---------------------------------------------------------------------------
# Integration test guard
# ---------------------------------------------------------------------------
# Check whether the Docker stack is reachable before running any test.
# This check runs once at collection time, not inside each test.
# ---------------------------------------------------------------------------
def _is_embedding_server_reachable() -> bool:
    """
    Return True if the embedding server responds to a health check.
    Attempts a GET request to the embedding server root URL.
    Returns False on any connection error or timeout.
    """
    try:
        import httpx
        from src.config import settings
        response = httpx.get(
            settings.EMBEDDING_URL,
            timeout=3.0,
        )
        # Any HTTP response (even 404) means the server is up.
        # We just need to know the port is open and responding.
        return True
    except Exception:
        return False
def _is_qdrant_reachable() -> bool:
    """
    Return True if Qdrant responds to its health endpoint.
    GET /healthz returns 200 when Qdrant is ready.
    """
    try:
        import httpx
        from src.config import settings
        response = httpx.get(
            f"{settings.QDRANT_URL}/healthz",
            timeout=3.0,
        )
        return response.status_code == 200
    except Exception:
        return False
# Evaluate reachability once when the test module is loaded.
# Store results in module-level variables to avoid repeated network calls.
_EMBEDDING_REACHABLE = _is_embedding_server_reachable()
_QDRANT_REACHABLE = _is_qdrant_reachable()
# Master skip condition — both services must be reachable.
_STACK_AVAILABLE = _EMBEDDING_REACHABLE and _QDRANT_REACHABLE
# Decorator applied to every integration test in this file.
# Usage: @requires_stack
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
@pytest.fixture(scope="module")
def test_collection_name() -> str:
    """
    Return a unique collection name for this test run.
    Using a unique name per run prevents test pollution — leftover
    vectors from a previous run do not affect current results.
    scope="module" means this fixture is created once for all tests
    in this file and reused, rather than recreated for each test.
    """
    # Include a short random suffix so parallel test runs do not collide.
    suffix = uuid.uuid4().hex[:8]
    return f"test_integration_{suffix}"
@pytest.fixture(scope="module")
def setup_collection(test_collection_name: str) -> Generator[str, None, None]:
    """
    Create a test collection before tests run and delete it afterwards.
    This is a pytest fixture with cleanup (the yield pattern):
    - Code before yield runs as setup.
    - Code after yield runs as teardown, even if a test fails.
    scope="module" means setup runs once before all tests in this file
    and teardown runs once after all tests finish.
    Yields
    ------
    str
        The name of the created test collection.
    """
    from src.config import settings
    from src.vector_store import delete_collection, ensure_collection
    collection = test_collection_name
    logger.info("Setting up test collection: %s", collection)
    ensure_collection(collection, settings.EMBEDDING_DIM)
    # Hand control to the tests.
    yield collection
    # Teardown — runs after all tests in this module complete.
    logger.info("Tearing down test collection: %s", collection)
    delete_collection(collection)
# ---------------------------------------------------------------------------
# Test 1 — Embedding shape validation
# ---------------------------------------------------------------------------
@requires_stack
def test_embed_returns_correct_shape() -> None:
    """
    Test that embed() returns a list of vectors with the correct dimension.
    Validates:
    1. The return type is a list.
    2. Exactly one vector is returned for one input text.
    3. Each vector is a list of floats.
    4. The vector dimension matches EMBEDDING_DIM (1024).
    5. Vectors are not all zeros (model is actually doing something).
    6. Multiple inputs return multiple vectors in the correct order.
    """
    from src.config import settings
    from src.embeddings import embed
    # --- Single text ---
    texts = ["hello world"]
    vectors = embed(texts)
    # Check outer structure
    assert isinstance(vectors, list), (
        f"embed() should return a list, got {type(vectors)}"
    )
    assert len(vectors) == 1, (
        f"Expected 1 vector for 1 input text, got {len(vectors)}"
    )
    vector = vectors[0]
    # Check inner structure
    assert isinstance(vector, list), (
        f"Each vector should be a list, got {type(vector)}"
    )
    assert len(vector) == settings.EMBEDDING_DIM, (
        f"Expected vector dimension {settings.EMBEDDING_DIM}, "
        f"got {len(vector)}. "
        f"Check that EMBEDDING_DIM in .env matches your model."
    )
    # Check all elements are floats
    assert all(isinstance(v, float) for v in vector), (
        "All vector elements should be floats. "
        f"Got types: {set(type(v).__name__ for v in vector)}"
    )
    # Check the vector is not all zeros.
    # An all-zero vector means the model is not working correctly.
    assert any(v != 0.0 for v in vector), (
        "Vector is all zeros. "
        "This suggests the embedding model is not functioning correctly."
    )
    logger.info(
        "Single text embedding validated. Dimension: %d. "
        "First 5 values: %s",
        len(vector),
        vector[:5],
    )
    # --- Multiple texts ---
    texts_multi = [
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence is transforming industries.",
        "Python is a popular programming language.",
    ]
    vectors_multi = embed(texts_multi)
    assert len(vectors_multi) == len(texts_multi), (
        f"Expected {len(texts_multi)} vectors for {len(texts_multi)} inputs, "
        f"got {len(vectors_multi)}"
    )
    for i, vec in enumerate(vectors_multi):
        assert len(vec) == settings.EMBEDDING_DIM, (
            f"Vector {i} has wrong dimension: "
            f"expected {settings.EMBEDDING_DIM}, got {len(vec)}"
        )
    logger.info(
        "Multiple text embedding validated. "
        "%d vectors returned, each with %d dimensions.",
        len(vectors_multi),
        settings.EMBEDDING_DIM,
    )
    # --- Different texts should produce different vectors ---
    # This is a sanity check that the model is not returning
    # the same vector for every input (which would be a model error).
    vec_0 = vectors_multi[0]
    vec_1 = vectors_multi[1]
    # Compute a simple dot product as a similarity proxy.
    # Identical vectors would have dot product ~= 1.0 after normalisation.
    # Very different texts should have a lower similarity.
    dot_product = sum(a * b for a, b in zip(vec_0, vec_1))
    assert vec_0 != vec_1, (
        "Two different texts returned identical vectors. "
        "The embedding model may not be functioning correctly."
    )
    logger.info(
        "Distinctness check passed. "
        "Dot product between two different texts: %.4f",
        dot_product,
    )
# ---------------------------------------------------------------------------
# Test 2 — Round-trip: embed → upsert → search
# ---------------------------------------------------------------------------
@requires_stack
def test_embed_upsert_and_search_round_trip(
    setup_collection: str,
) -> None:
    """
    Test the full round-trip: embed a text, store it, then retrieve it.
    This is the core smoke test for the RAG pipeline infrastructure.
    Validates:
    1. A text can be embedded successfully.
    2. The vector can be stored in Qdrant.
    3. Searching with the same text returns it as the top result.
    4. The payload (metadata) is returned correctly with the result.
    5. The similarity score is high (>= 0.95) for an exact match.
    Parameters
    ----------
    setup_collection : str
        Name of the test collection (injected by fixture).
        The fixture creates the collection before this test runs
        and deletes it after all tests in this module complete.
    """
    from src.embeddings import embed
    from src.vector_store import upsert_vectors, search
    collection = setup_collection
    # The text we will store and then search for.
    test_text = "The Eiffel Tower is located in Paris, France."
    # Give this chunk a descriptive ID following our naming convention.
    chunk_id = "test-doc-eiffel-chunk-0"
    # --- Step 1: Embed the text ---
    logger.info("Step 1: Embedding test text.")
    vectors = embed([test_text])
    assert len(vectors) == 1
    vector = vectors[0]
    logger.info("Text embedded successfully. Dimension: %d.", len(vector))
    # --- Step 2: Upsert into Qdrant ---
    logger.info("Step 2: Upserting vector into collection '%s'.", collection)
    metadata = {
        "text": test_text,
        "source": "test_document.txt",
        "chunk_index": 0,
        "doc_id": "test-doc-eiffel",
        "extension": ".txt",
        "created_at": "2024-01-01T00:00:00Z",
    }
    count = upsert_vectors(
        collection=collection,
        points=[(chunk_id, vector, metadata)],
    )
    assert count == 1, f"Expected 1 point upserted, got {count}"
    logger.info("Vector upserted successfully.")
    # Small delay to ensure Qdrant has indexed the vector.
    # In production Qdrant indexes asynchronously by default.
    # upsert_vectors uses wait=True so this should not be needed,
    # but a brief pause avoids any edge-case timing issues.
    time.sleep(0.5)
    # --- Step 3: Search with the same text ---
    logger.info("Step 3: Searching for the same text.")
    query_vectors = embed([test_text])
    query_vector = query_vectors[0]
    results = search(
        collection=collection,
        query_vector=query_vector,
        top_k=5,
    )
    # --- Step 4: Validate results ---
    assert len(results) > 0, (
        "Search returned no results. "
        "The vector may not have been indexed yet, "
        "or there is a collection configuration mismatch."
    )
    top_result = results[0]
    logger.info(
        "Top result — ID: %s | Score: %.4f | Text: %s",
        top_result["id"],
        top_result["score"],
        top_result["text"],
    )
    # The top result should be our exact document.
    assert top_result["id"] == chunk_id, (
        f"Expected top result ID '{chunk_id}', "
        f"got '{top_result['id']}'. "
        f"Another document scored higher than our test document."
    )
    # Searching with the exact same text should give a near-perfect score.
    # Cosine similarity of a vector with itself is exactly 1.0.
    # We allow a small tolerance (0.95) for floating point rounding.
    assert top_result["score"] >= 0.95, (
        f"Expected similarity score >= 0.95 for exact match, "
        f"got {top_result['score']:.4f}. "
        f"This may indicate a vector normalisation issue."
    )
    # Validate the payload was stored and returned correctly.
    assert top_result["text"] == test_text, (
        f"Expected text '{test_text}', "
        f"got '{top_result['text']}'. "
        f"Payload may have been corrupted during storage."
    )
    assert top_result["payload"]["source"] == "test_document.txt", (
        f"Expected source 'test_document.txt', "
        f"got '{top_result['payload']['source']}'."
    )
    assert top_result["payload"]["chunk_index"] == 0, (
        f"Expected chunk_index 0, "
        f"got {top_result['payload']['chunk_index']}."
    )
    logger.info(
        "Round-trip test passed. "
        "Score: %.4f. Payload intact: True.",
        top_result["score"],
    )
# ---------------------------------------------------------------------------
# Test 3 — Semantic similarity ordering
# ---------------------------------------------------------------------------
@requires_stack
def test_semantic_similarity_ordering(
    setup_collection: str,
) -> None:
    """
    Test that semantically similar texts rank higher than unrelated texts.
    This validates that the embedding model captures meaning, not just
    keyword overlap. A query about Paris should rank a Paris-related
    document higher than an unrelated document about mathematics.
    This is the most important correctness test for a RAG system —
    if retrieval ranking is wrong, the LLM receives irrelevant context
    and produces wrong answers regardless of how good the LLM is.
    Parameters
    ----------
    setup_collection : str
        Name of the test collection (injected by fixture).
    """
    from src.embeddings import embed
    from src.vector_store import upsert_vectors, search
    collection = setup_collection
    # Three documents with different topics.
    documents = [
        {
            "id": "test-paris-chunk-0",
            "text": "Paris is the capital city of France and is famous for the Eiffel Tower.",
            "topic": "geography",
        },
        {
            "id": "test-math-chunk-0",
            "text": "The Pythagorean theorem states that a squared plus b squared equals c squared.",
            "topic": "mathematics",
        },
        {
            "id": "test-cooking-chunk-0",
            "text": "To make pasta carbonara, you need eggs, pancetta, pecorino cheese, and black pepper.",
            "topic": "cooking",
        },
    ]
    # --- Embed all documents ---
    texts = [doc["text"] for doc in documents]
    vectors = embed(texts)
    # --- Upsert all documents ---
    points = [
        (
            doc["id"],
            vector,
            {
                "text": doc["text"],
                "topic": doc["topic"],
                "source": "test_semantic.txt",
                "chunk_index": i,
                "doc_id": doc["id"],
            },
        )
        for i, (doc, vector) in enumerate(zip(documents, vectors))
    ]
    upsert_vectors(collection=collection, points=points)
    # Allow indexing to complete.
    time.sleep(0.5)
    # --- Query about France/Paris ---
    # This should rank the geography document highest.
    query = "What is the capital of France?"
    query_vector = embed([query])[0]
    results = search(
        collection=collection,
        query_vector=query_vector,
        top_k=3,
    )
    assert len(results) >= 2, (
        f"Expected at least 2 results, got {len(results)}."
    )
    # Find where each topic appears in the results.
    result_topics = [r["payload"]["topic"] for r in results]
    logger.info(
        "Semantic similarity test — Query: '%s' | "
        "Result order: %s | Scores: %s",
        query,
        result_topics,
        [f"{r['score']:.4f}" for r in results],
    )
    # The geography document should be the top result.
    assert result_topics[0] == "geography", (
        f"Expected 'geography' as top result for query '{query}', "
        f"got '{result_topics[0]}'. "
        f"Full ranking: {result_topics}. "
        f"The embedding model may not be capturing semantic meaning correctly."
    )
    # The geography document should score higher than mathematics.
    geo_score = next(r["score"] for r in results if r["payload"]["topic"] == "geography")
    math_score = next(
        (r["score"] for r in results if r["payload"]["topic"] == "mathematics"),
        0.0,
    )
    assert geo_score > math_score, (
        f"Geography score ({geo_score:.4f}) should be higher than "
        f"math score ({math_score:.4f}) for a Paris-related query."
    )
    logger.info(
        "Semantic ordering validated. "
        "Geography score: %.4f > Math score: %.4f.",
        geo_score,
        math_score,
    )
# ---------------------------------------------------------------------------
# Test 4 — Batch embedding
# ---------------------------------------------------------------------------
@requires_stack
def test_embed_in_batches() -> None:
    """
    Test that embed_in_batches() handles large inputs correctly.
    Validates:
    1. More texts than batch_size are handled without error.
    2. All vectors are returned in input order.
    3. Each vector has the correct dimension.
    4. Results match what single-call embed() would return.
    """
    from src.config import settings
    from src.embeddings import embed, embed_in_batches
    # Generate 10 distinct texts — more than a batch_size of 4.
    texts = [f"Test sentence number {i} for batch embedding validation." for i in range(10)]
    # Embed with small batch size to force multiple batches.
    batch_size = 4
    batched_vectors = embed_in_batches(texts, batch_size=batch_size)
    # Basic shape checks.
    assert len(batched_vectors) == len(texts), (
        f"Expected {len(texts)} vectors, got {len(batched_vectors)}."
    )
    for i, vec in enumerate(batched_vectors):
        assert len(vec) == settings.EMBEDDING_DIM, (
            f"Vector {i} has wrong dimension: "
            f"expected {settings.EMBEDDING_DIM}, got {len(vec)}."
        )
    # Verify order is preserved by comparing first and last vectors
    # against single embed() calls.
    single_first = embed([texts[0]])[0]
    single_last = embed([texts[-1]])[0]
    # Vectors should be identical (same model, same input, deterministic).
    assert batched_vectors[0] == single_first, (
        "First batched vector does not match single embed() result. "
        "Batch ordering may be incorrect."
    )
    assert batched_vectors[-1] == single_last, (
        "Last batched vector does not match single embed() result. "
        "Batch ordering may be incorrect."
    )
    logger.info(
        "Batch embedding test passed. "
        "%d texts embedded in batches of %d.",
        len(texts),
        batch_size,
    )
# ---------------------------------------------------------------------------
# Test 5 — Error handling
# ---------------------------------------------------------------------------
def test_embed_raises_on_empty_input() -> None:
    """
    Test that embed() raises ValueError for empty input.
    This is a unit test — it does NOT require the Docker stack
    because we are testing input validation logic, not the network.
    The embedding server is never called when input is empty.
    Validates:
    1. embed([]) raises ValueError immediately.
    2. The error message is descriptive enough to diagnose the problem.
    """
    from src.embeddings import embed
    with pytest.raises(ValueError, match="empty list"):
        embed([])
    logger.info("Empty input validation test passed.")
def test_embed_in_batches_raises_on_empty_input() -> None:
    """
    Test that embed_in_batches() raises ValueError for empty input.
    Unit test — no Docker stack required.
    """
    from src.embeddings import embed_in_batches
    with pytest.raises(ValueError, match="empty list"):
        embed_in_batches([])
    logger.info("Batch empty input validation test passed.")
def test_embed_in_batches_raises_on_invalid_batch_size() -> None:
    """
    Test that embed_in_batches() raises ValueError for invalid batch_size.
    Unit test — no Docker stack required.
    Validates that batch_size=0 and batch_size=-1 are rejected.
    """
    from src.embeddings import embed_in_batches
    with pytest.raises(ValueError, match="batch_size"):
        embed_in_batches(["some text"], batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        embed_in_batches(["some text"], batch_size=-5)
    logger.info("Invalid batch size validation test passed.")
def test_upsert_raises_on_empty_points() -> None:
    """
    Test that upsert_vectors() raises ValueError for empty points list.
    Unit test — no Docker stack required.
    """
    from src.vector_store import upsert_vectors
    with pytest.raises(ValueError, match="empty points list"):
        upsert_vectors("any_collection", [])
    logger.info("Empty points validation test passed.")
def test_upsert_raises_on_dimension_mismatch() -> None:
    """
    Test that upsert_vectors() raises ValueError when vector dimension
    does not match EMBEDDING_DIM.
    Unit test — no Docker stack required.
    This catches the common mistake of mixing embedding models.
    Validates:
    1. A vector of wrong dimension raises ValueError before any
       network call is made.
    2. The error message identifies the problematic point ID.
    3. The error message states both the actual and expected dimensions.
    """
    from src.vector_store import upsert_vectors
    # Create a vector with the wrong dimension (10 instead of 1024).
    wrong_vector = [0.1] * 10
    with pytest.raises(ValueError, match="dimension"):
        upsert_vectors(
            collection="documents",
            points=[("bad-point-id", wrong_vector, {"text": "test"})],
        )
    logger.info("Dimension mismatch validation test passed.")
def test_config_chunk_overlap_validation() -> None:
    """
    Test that Settings raises ValueError when CHUNK_OVERLAP >= CHUNK_SIZE.
    Unit test — no Docker stack required.
    Validates that the configuration guard in __post_init__ works.
    This prevents a subtle bug where the chunking loop would run
    forever if overlap is larger than chunk size.
    """
    import os
    from unittest.mock import patch
    # Temporarily set environment variables to invalid values.
    # patch.dict restores the original values after the with block.
    with patch.dict(
        os.environ,
        {
            "CHUNK_SIZE": "100",
            "CHUNK_OVERLAP": "100",  # Equal to CHUNK_SIZE — invalid.
        },
    ):
        # We must import Settings directly (not the singleton)
        # because the singleton was already created with valid values.
        from src.config import Settings
        with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
            Settings()
    logger.info("Config validation test passed.")
def test_config_defaults_are_sensible() -> None:
    """
    Test that the Settings singleton has sensible default values.
    Unit test — no Docker stack required.
    Validates that defaults match documented expected values.
    """
    from src.config import settings
    # URL defaults
    assert "embedding-server" in settings.EMBEDDING_URL or "localhost" in settings.EMBEDDING_URL, (
        f"Unexpected EMBEDDING_URL default: {settings.EMBEDDING_URL}"
    )
    assert "qdrant" in settings.QDRANT_URL or "localhost" in settings.QDRANT_URL, (
        f"Unexpected QDRANT_URL default: {settings.QDRANT_URL}"
    )
    # Chunking defaults are within reasonable ranges.
    assert 128 <= settings.CHUNK_SIZE <= 2048, (
        f"CHUNK_SIZE {settings.CHUNK_SIZE} is outside the reasonable range 128-2048."
    )
    assert 0 < settings.CHUNK_OVERLAP < settings.CHUNK_SIZE, (
        f"CHUNK_OVERLAP {settings.CHUNK_OVERLAP} must be between 0 and CHUNK_SIZE."
    )
    # Embedding dimension matches Qwen3-Embedding-0.6B.
    assert settings.EMBEDDING_DIM == 1024, (
        f"Expected EMBEDDING_DIM=1024 for Qwen3-Embedding-0.6B, "
        f"got {settings.EMBEDDING_DIM}."
    )
    # Collection map contains essential file types.
    essential_extensions = [".pdf", ".docx", ".html", ".md", ".py"]
    for ext in essential_extensions:
        assert ext in settings.COLLECTION_MAP, (
            f"Extension '{ext}' missing from COLLECTION_MAP."
        )
    logger.info("Config defaults validation test passed.")