# README.md
# Local AI Companion — Phase 1

A fully local personal AI system running entirely in Docker.  
No cloud APIs.  No data leaves your machine.

---

## What It Is

A three-phase project to build a local AI companion with:

| Phase | Focus | Status |
|---|---|---|
| **Phase 1** | RAG pipeline, document ingestion, MCP server | ✅ Complete |
| **Phase 2** | Episodic memory (Mem0), agents, Obsidian sync, monitoring | 🔜 Planned |
| **Phase 3** | Knowledge graph (Graphify/Neo4j), hybrid retrieval | 🔜 Planned |

### Phase 1 Services

| Service | Port | Role |
|---|---|---|
| `llama-server` | 8080 | LLM inference (llama.cpp, OpenAI-compatible) |
| `embedding-server` | 8081 | Text embeddings (Qwen3-Embedding-0.6B, 1024-d) |
| `qdrant` | 6333 | Vector database |
| `open-webui` | 3000 | Chat UI connected to llama-server + Qdrant |
| `mcp-server` | 8082 | MCP tools: search, ingest, list collections |
| `watcher` *(optional)* | — | Auto-ingests files dropped in `data/inbox/` |

---

## Prerequisites

- **Docker** ≥ 24 and **Docker Compose** plugin (`docker compose`)
- Model files placed in the correct directories:
  - `models/llm/current.gguf` — LLM model (symlink or rename)
  - `models/embedding/Qwen3-Embedding-0.6B-Q8_0.gguf` — embedding model
- **Python 3.12+** (only needed for local CLI / testing without Docker)

---

## Quick Start

### 1. Configure environment

```bash
cp .env.example .env
# Edit .env if you need non-default service URLs or auth settings.
```

### 2. Start the core stack

```bash
docker compose up -d
```

Services started: `llama-server`, `embedding-server`, `qdrant`, `open-webui`, `mcp-server`.

### 3. Open the chat UI

Navigate to **http://localhost:3000**

---

## Document Ingestion

### Option A — Drop files and let the watcher pick them up

```bash
# Start the stack with the optional watcher service:
docker compose --profile watcher up -d

# Drop any supported file into data/inbox/:
cp ~/documents/report.pdf data/inbox/
# The watcher detects it and ingests automatically.
```

### Option B — Manual CLI ingestion

```bash
# Ingest a single file:
python scripts/ingest_cli.py data/inbox/report.pdf

# Ingest everything currently in data/inbox/ (recursively):
python scripts/ingest_cli.py
```

### Supported file types

| Collection | Extensions |
|---|---|
| `notes` | `.txt`, `.md` |
| `pdfs` | `.pdf` |
| `docs` | `.docx`, `.pptx` |
| `sheets` | `.xlsx`, `.csv` |
| `web` | `.html`, `.htm` |
| `code` | `.py` `.js` `.ts` `.go` `.java` `.c` `.cpp` `.h` `.sh` `.bash` `.sql` `.yaml` `.yml` `.json` `.toml` |

### Where files go

| Outcome | Destination |
|---|---|
| ✅ Ingested successfully | `data/processed/` |
| ❌ Failed to ingest | `data/unprocessed/` |

Files in `data/unprocessed/` can be inspected and manually retried.

---

## MCP Server — Connecting to Open WebUI

1. In Open WebUI go to **Admin → Settings → Tools**.
2. Click **Add Tool Server**.
3. Enter URL: `http://localhost:8082`
4. Leave API Key blank (Phase 1 runs without auth).
5. Save — the three tools appear in chat:
   - `search_knowledge` — semantic search across your documents
   - `ingest_document` — index a file from `data/inbox/`
   - `list_knowledge_base` — inspect collection sizes

### Enabling bearer token auth (post-testing)

Edit `docker-compose.yml` (or `.env`) and restart — no code changes needed:

```bash
MCP_AUTH_MODE=bearer
MCP_API_KEY=<output of: openssl rand -hex 32>
docker compose restart mcp-server
```

---

## Running Tests

```bash
# Unit tests only (no Docker required):
pytest -m "not integration"

# All tests (requires Docker stack running):
docker compose up -d
pytest

# Coverage report:
pytest --cov=src --cov-report=term-missing
```

---

## Project Layout

```
local-agent/
├── src/
│   ├── config.py          # Centralised settings (env vars + defaults)
│   ├── embeddings.py      # embed() → POST /v1/embeddings
│   ├── vector_store.py    # Qdrant: ensure_collection, upsert, search
│   ├── extractors.py      # Per-format text extraction + tree-sitter
│   ├── chunker.py         # Chunker ABC + FixedSizeChunker
│   ├── ingest.py          # ingest_file(): full extract→chunk→embed→store
│   ├── watcher.py         # watchdog observer on data/inbox/
│   ├── mcp_server.py      # FastMCP: search, ingest, list tools
│   ├── auth.py            # AuthMiddleware: NoAuth + BearerToken
│   ├── memory.py          # STUB — Phase 2 Mem0 placeholder
│   └── agents/
│       └── __init__.py    # STUB — Phase 2 agent architecture
├── scripts/
│   └── ingest_cli.py      # CLI: python scripts/ingest_cli.py [file]
├── tests/
│   ├── conftest.py
│   ├── test_embeddings.py
│   ├── test_ingestion.py
│   └── test_mcp_tools.py
├── monitoring/
│   └── prometheus.yml     # Scrape config (activate in Phase 2)
├── docs/
│   └── phase2-notes.md    # Deferred design decisions
├── data/
│   ├── inbox/             # Drop files here for ingestion
│   ├── processed/         # Successfully ingested files
│   └── unprocessed/       # Files that failed ingestion
├── Dockerfile             # Shared app container (mcp-server + watcher)
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## Phase 2 Preview

See [`docs/phase2-notes.md`](docs/phase2-notes.md) for detailed design notes on:

- **Mem0** — persistent episodic memory across sessions
- **Grafana + Prometheus** — operational dashboards
- **Graphify** — knowledge graph layer (entity relationships)
- **Obsidian** — live sync of your personal vault into the RAG pipeline
- **Extended watchdog observers** — auto-ingest from multiple directories
- **Agents** — ResearchAgent, IngestAgent, JournalAgent, AnalyticsAgent
