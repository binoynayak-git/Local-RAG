"""Retrieve context from ChromaDB and produce an answer (LLM or fallback)."""

from __future__ import annotations

import chromadb
import httpx
from openai import OpenAI

from app.config import (
    COLLECTION_NAME,
    CHROMA_PATH,
    OLLAMA_MODEL,
    OLLAMA_URL,
    OPENAI_API_KEY,
    OPENAI_CHAT_MODEL,
    RAG_LLM,
    TOP_K,
)
from app.embeddings import get_embedding_function
from app.ingest import build_collection


SYSTEM_PROMPT = (
    "You are a precise internal support assistant. Answer only using the provided context. "
    "If the context does not contain the answer, say you do not have that information in the "
    "knowledge base. Keep answers concise and actionable for support agents. "
    "When citing policy, mention the document name if given in context headers."
)


def _get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    ef = get_embedding_function()
    return client.get_collection(name=COLLECTION_NAME, embedding_function=ef)


def retrieve(query: str, k: int | None = None) -> tuple[list[str], list[dict]]:
    k = k or TOP_K
    collection = _get_collection()
    result = collection.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    docs = (result.get("documents") or [[]])[0] or []
    metas = (result.get("metadatas") or [[]])[0] or []
    return docs, metas


def _format_context(documents: list[str], metadatas: list[dict]) -> str:
    blocks: list[str] = []
    for i, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        src = meta.get("filename") or meta.get("source", "unknown")
        kind = meta.get("kind", "")
        header = f"[{i}] source={src} type={kind}"
        blocks.append(f"{header}\n{doc}")
    return "\n\n---\n\n".join(blocks)


def _fallback_answer(query: str, documents: list[str], metadatas: list[dict]) -> str:
    lines = [
        "No LLM configured (set OPENAI_API_KEY or run Ollama). Here is the closest material from the knowledge base:",
        "",
        f"**Question:** {query}",
        "",
    ]
    for i, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        src = meta.get("filename") or meta.get("source", "unknown")
        lines.append(f"**[{i}] {src}**")
        lines.append(doc[:1200] + ("…" if len(doc) > 1200 else ""))
        lines.append("")
    return "\n".join(lines)


def _openai_answer(query: str, context: str) -> str:
    client = OpenAI(api_key=OPENAI_API_KEY)
    completion = client.chat.completions.create(
        model=OPENAI_CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nUser question: {query}",
            },
        ],
        temperature=0.2,
    )
    return (completion.choices[0].message.content or "").strip()


def _ollama_answer(query: str, context: str) -> str:
    user_content = f"Context:\n{context}\n\nUser question: {query}"
    with httpx.Client(timeout=180.0) as client:
        r = client.post(
            f"{OLLAMA_URL.rstrip('/')}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "stream": False,
                "options": {"temperature": 0.2},
            },
        )
        r.raise_for_status()
        data = r.json()
        msg = (data.get("message") or {}) if isinstance(data.get("message"), dict) else {}
        return (msg.get("content") or "").strip()


def answer(query: str, k: int | None = None) -> dict:
    documents, metadatas = retrieve(query, k=k)
    if not documents:
        build_collection(reset=False)
        documents, metadatas = retrieve(query, k=k)

    sources = []
    for doc, meta in zip(documents, metadatas):
        sources.append(
            {
                "source": meta.get("source"),
                "filename": meta.get("filename") or meta.get("source"),
                "kind": meta.get("kind"),
                "preview": doc[:280] + ("…" if len(doc) > 280 else ""),
            }
        )

    if not documents:
        return {
            "answer": "The knowledge base is empty. Add files under data/samples and call POST /api/reindex?reset=true.",
            "sources": [],
            "backend": "none",
        }

    context = _format_context(documents, metadatas)
    mode = RAG_LLM if RAG_LLM in ("auto", "ollama", "openai") else "auto"

    def _fb() -> tuple[str, str]:
        return _fallback_answer(query, documents, metadatas), "retrieval-only"

    text, backend = _fb()

    try:
        if mode == "ollama":
            text, backend = _ollama_answer(query, context), f"ollama:{OLLAMA_MODEL}"
        elif mode == "openai":
            if not OPENAI_API_KEY:
                raise RuntimeError("openai mode but OPENAI_API_KEY is unset")
            text, backend = _openai_answer(query, context), f"openai:{OPENAI_CHAT_MODEL}"
        elif OPENAI_API_KEY:
            text, backend = _openai_answer(query, context), f"openai:{OPENAI_CHAT_MODEL}"
        else:
            text, backend = _ollama_answer(query, context), f"ollama:{OLLAMA_MODEL}"
    except Exception:
        if mode == "ollama" and OPENAI_API_KEY:
            try:
                text, backend = _openai_answer(query, context), f"openai:{OPENAI_CHAT_MODEL}"
            except Exception:
                text, backend = _fb()
        elif mode == "openai":
            try:
                text, backend = _ollama_answer(query, context), f"ollama:{OLLAMA_MODEL}"
            except Exception:
                text, backend = _fb()
        elif mode == "auto" and OPENAI_API_KEY:
            try:
                text, backend = _ollama_answer(query, context), f"ollama:{OLLAMA_MODEL}"
            except Exception:
                text, backend = _fb()
        else:
            text, backend = _fb()

    return {"answer": text, "sources": sources, "backend": backend}
