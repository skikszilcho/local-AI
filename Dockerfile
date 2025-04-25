# Dockerfile
# Builds the Python application container shared by the mcp-server
# and watcher services.
#
# docker-compose overrides CMD per service:
#   mcp-server: python -m src.mcp_server   (default CMD below)
#   watcher:    python -m src.watcher

FROM python:3.12-slim

# Prevents .pyc files and enables unbuffered stdout/stderr
# (makes logs appear immediately in docker compose logs).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first so this layer is cached separately
# from application code.  Rebuilds are fast when only src/ changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code.
COPY src/ ./src/
COPY scripts/ ./scripts/

# Default command — runs the MCP server.
# Override in docker-compose with:
#   command: ["python", "-m", "src.watcher"]
CMD ["python", "-m", "src.mcp_server"]
