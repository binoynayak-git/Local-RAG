import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "samples"
CHROMA_PATH = PROJECT_ROOT / "chroma_data"
COLLECTION_NAME = "support_kb"
CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "120"))
TOP_K = int(os.environ.get("RAG_TOP_K", "6"))

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_CHAT_MODEL = os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
# ollama | openai | auto  (auto: OpenAI if OPENAI_API_KEY is set, else Ollama)
RAG_LLM = os.environ.get("RAG_LLM", "auto").strip().lower()
