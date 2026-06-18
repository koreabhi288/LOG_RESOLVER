from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

OLLAMA_MODEL = "qwen3:1.7b"
OLLAMA_HOST = "http://localhost:11434"

COLLECTION_NAME = "error_kb"
EMBEDDING_MODEL = "nomic-embed-text"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4

# Add documents in small batches so Ollama embedding does not crash on Windows.
EMBED_BATCH_SIZE = 8
EMBED_MAX_RETRIES = 3
