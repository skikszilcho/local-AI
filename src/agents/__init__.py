# src/agents/__init__.py
"""
Phase 2 stub — Agent architecture placeholder.

This package will house the agent orchestration layer built in Phase 2.

Design (Phase 2)
----------------
Agents are composed of three capabilities:

1. Tools (from MCP server, Sub-Task 4)
   Agents call mcp_server tools via the MCP client SDK:
   - search_knowledge  → retrieve relevant context from Qdrant
   - ingest_document   → add new knowledge on the fly
   - list_knowledge_base → inspect what is indexed

2. Memory (from src/memory.py, Phase 2 Mem0 integration)
   - Short-term: conversation history in the LLM context window
   - Long-term:  Mem0 stores facts and summaries across sessions
   - On each turn: relevant memories are fetched and injected into
     the system prompt alongside RAG context

3. RAG (Retrieval-Augmented Generation)
   Pipeline per query:
     user_query
       → embed(query)                        # src/embeddings.py
       → search(collection, query_vec)       # src/vector_store.py
       → top_k chunks assembled as context
       → memory.search(query)               # src/memory.py (Phase 2)
       → context + memories → LLM prompt    # llama-server:8080

Planned agent modes (Phase 2)
------------------------------
- ResearchAgent   : searches knowledge base, synthesises answers
- IngestAgent     : monitors inbox, enriches metadata, routes to collections
- JournalAgent    : integrates with Obsidian vault (see docs/phase2-notes.md)
- AnalyticsAgent  : queries Graphify knowledge graph (see docs/phase2-notes.md)

TODO (Phase 2):
    - Implement BaseAgent ABC with run(query) -> str
    - Implement ResearchAgent using search_knowledge + LLM generation
    - Wire agents into the MCP server as additional tools
    - Add Obsidian vault sync via watchdog observer on vault directory
    - Add Graphify client for knowledge graph queries
"""
