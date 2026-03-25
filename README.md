# Local RAG (iServe)

Support knowledge chat with ChromaDB, local embeddings, and optional OpenAI or **Ollama** for answers.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Put documents in `data/samples` (`.md`, `.txt`, `.csv`, `.json`); the app reindexes incrementally on file change.

**Ollama prose:** `export RAG_LLM=ollama` and run `./scripts/run_with_ollama.sh`, or set `OLLAMA_MODEL` (default `llama3.2`).

**Manual full reindex:** `curl -X POST "http://127.0.0.1:8000/api/reindex?reset=true"`

## Requirements

Python 3.10+, [Ollama](https://ollama.com/) (optional), OpenAI API key (optional).
