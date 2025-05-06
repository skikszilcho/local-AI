# src/mcp_server.py
"""
MCP server for the local AI companion RAG pipeline.

Exposes three tools over HTTP/SSE transport using the official MCP Python SDK:

    search_knowledge(query, collection, top_k)
        Semantic search across a Qdrant collection.

    ingest_document(filepath)
        Trigger ingestion of a file from data/inbox/.

    list_knowledge_base()
        Report point counts and sample source files per collection.

Authentication is injected at startup via src.auth.get_auth_middleware().
Change MCP_AUTH_MODE and MCP_API_KEY in the environment to switch between
no-auth and bearer-token auth without code changes.

Running
-------
    python -m src.mcp_server
    # or via docker-compose:
    #   docker compose up mcp-server

Connect in Open WebUI
---------------------
    Admin → Settings → Tools → Add Tool Server
    URL: http://localhost:8082
    API Key: (leave blank for MCP_AUTH_MODE=none, or enter MCP_API_KEY)
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from mcp.server.mcpserver.server import MCPServer as FastMCP

from src.auth import get_auth_middleware
from src.config import settings
from src.embeddings import embed
from src.ingest import ingest_file
from src.vector_store import ensure_collection, get_client, search

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Auth — initialised once at module import / server startup.
# ---------------------------------------------------------------------------
_auth = get_auth_middleware()

# ---------------------------------------------------------------------------
# FastMCP server instance
# ---------------------------------------------------------------------------
mcp = FastMCP(
    name="local-agent-rag",
    instructions=(
        "RAG pipeline tools for the local AI companion.  "
        "Use search_knowledge to retrieve relevant document chunks, "
        "ingest_document to index a new file, and "
        "list_knowledge_base to inspect what has been indexed."
    ),
)


# ---------------------------------------------------------------------------
# Helper: auth guard
# ---------------------------------------------------------------------------

def _check_auth(headers: dict | None) -> None:
    """
    Raise PermissionError if the request is not authorised.

    Parameters
    ----------
    headers : dict or None
        HTTP headers from the incoming request.  Pass {} when the
        MCP SDK does not expose headers (NoAuthMiddleware will pass).
    """
    if not _auth.verify(headers or {}):
        raise PermissionError(
            "Unauthorised.  Provide a valid Authorization: Bearer <token> header."
        )


# ---------------------------------------------------------------------------
# Tool 1 — search_knowledge
# ---------------------------------------------------------------------------

@mcp.tool()
def search_knowledge(
    query: str,
    collection: str = "notes",
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """
    Semantic search across a Qdrant knowledge collection.

    Embeds the query with the local embedding model and returns the
    top_k most similar document chunks.

    Parameters
    ----------
    query : str
        The search query in natural language.
    collection : str
        Qdrant collection to search.  One of: notes, pdfs, docs,
        sheets, web, code.  Defaults to "notes".
    top_k : int
        Maximum number of results to return.  Default 5.

    Returns
    -------
    list[dict]
        Each dict has keys: text, source_file, score.
    """
    _check_auth({})

    if not query.strip():
        raise ValueError("query must not be empty.")

    logger.info(
        "search_knowledge: query='%s'  collection='%s'  top_k=%d",
        query[:80],
        collection,
        top_k,
    )

    query_vector = embed([query])[0]

    # Ensure collection exists before searching (returns immediately if present).
    ensure_collection(collection, settings.EMBEDDING_DIM)

    results = search(collection=collection, query_vector=query_vector, top_k=top_k)

    return [
        {
            "text": r["text"],
            "source_file": r["payload"].get("source_file", ""),
            "score": round(r["score"], 4),
        }
        for r in results
    ]


# ---------------------------------------------------------------------------
# Tool 2 — ingest_document
# ---------------------------------------------------------------------------

@mcp.tool()
def ingest_document(filepath: str) -> dict[str, Any]:
    """
    Ingest a document from data/inbox/ into the knowledge base.

    The file must already exist in data/inbox/ (or be given as an
    absolute path).  On success it is moved to data/processed/.
    On failure it is moved to data/unprocessed/.

    Parameters
    ----------
    filepath : str
        Filename (relative to data/inbox/) or absolute path.
        Examples:
          "report.pdf"
          "code/main.py"

    Returns
    -------
    dict
        ``{"status": "success", "collection": str, "chunks": int,
           "source_file": str}``
    """
    _check_auth({})

    # Resolve path: if not absolute, treat as relative to INBOX_DIR.
    path = Path(filepath)
    if not path.is_absolute():
        path = settings.INBOX_DIR / path

    logger.info("ingest_document: path=%s", path)

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}.  "
            f"Make sure the file is in {settings.INBOX_DIR}."
        )

    result = ingest_file(path)
    return {
        "status": result["status"],
        "collection": result["collection"],
        "chunks": result["chunks"],
        "source_file": result["source_file"],
    }


# ---------------------------------------------------------------------------
# Tool 3 — list_knowledge_base
# ---------------------------------------------------------------------------

@mcp.tool()
def list_knowledge_base() -> dict[str, Any]:
    """
    List all knowledge collections with their point counts and sample files.

    Iterates every collection defined in the COLLECTION_MAP, queries
    Qdrant for the current vector count, and scrolls up to 10 unique
    source_file values as samples.

    Returns
    -------
    dict
        ``{collection_name: {"count": int, "samples": list[str]}}``
        Collections that do not exist in Qdrant yet have count=0.
    """
    _check_auth({})

    client = get_client()
    # Unique collection names (multiple extensions can map to same collection).
    collection_names = sorted(set(settings.COLLECTION_MAP.values()))
    output: dict[str, Any] = {}

    for name in collection_names:
        try:
            info = client.get_collection(collection_name=name)
            count = info.points_count or 0
        except Exception:
            # Collection does not exist yet — report as empty.
            output[name] = {"count": 0, "samples": []}
            continue

        # Scroll up to 50 points to gather up to 10 unique source_files.
        try:
            scroll_result, _ = client.scroll(
                collection_name=name,
                limit=50,
                with_payload=True,
                with_vectors=False,
            )
            seen: list[str] = []
            for point in scroll_result:
                sf = (point.payload or {}).get("source_file", "")
                if sf and sf not in seen:
                    seen.append(sf)
                if len(seen) >= 10:
                    break
        except Exception:
            seen = []

        output[name] = {"count": count, "samples": seen}
        logger.debug("list_knowledge_base: %s → count=%d", name, count)

    return output


# ---------------------------------------------------------------------------
# Entry point  (python -m src.mcp_server)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    host = os.getenv("MCP_HOST", "0.0.0.0")
    port = int(os.getenv("MCP_PORT", "8082"))

    logger.info("Starting MCP server on %s:%d", host, port)
    # Open WebUI 0.10+ connects to MCP servers via Streamable HTTP transport
    # (mcp.client.streamable_http), not SSE.  Use transport="streamable-http"
    # so the server mounts at /mcp and speaks the protocol Open WebUI expects.
    # The SSE transport (/sse) is still accessible for other clients.
    mcp.run(transport="streamable-http", host=host, port=port)
