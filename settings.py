import os

QDRANT_HOST = os.getenv("QDRANT_HOST", "qdrant")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

# memory db path is volume-mounted so it persists per session across API calls
MEMORY_DB_PATH = os.getenv("MEMORY_DB_PATH", "/app/artifacts/memory.sqlite")

# optional Ollama host if you later add LLM summarization
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "ollama")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", "11434"))
