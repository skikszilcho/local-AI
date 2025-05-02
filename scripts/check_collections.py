"""Quick diagnostic: print all Qdrant collection stats."""
import os, sys
sys.path.insert(0, "/app")
os.environ.setdefault("QDRANT_URL", "http://qdrant:6333")
os.environ.setdefault("EMBEDDING_URL", "http://embedding-server:8081")
os.environ.setdefault("EMBEDDING_MODEL_NAME", "Qwen3-Embedding-0.6B-Q8_0")
os.environ.setdefault("EMBEDDING_DIM", "1024")

from src.vector_store import get_client

client = get_client()
cols = client.get_collections().collections
if not cols:
    print("No collections found in Qdrant.")
else:
    for col in cols:
        info = client.get_collection(col.name)
        print(
            f"  {col.name:20s}  vectors_count={info.vectors_count!r:8}  "
            f"points_count={info.points_count!r:8}  status={info.status}"
        )
