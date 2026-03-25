"""Load structured and unstructured files from DATA_DIR into ChromaDB."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from pathlib import Path

import chromadb
import pandas as pd

from app.config import (
    CHROMA_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
)
from app.embeddings import get_embedding_function

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".txt", ".md", ".csv", ".json"}
MANIFEST_PATH = CHROMA_PATH / "ingest_manifest.json"
ingest_lock = threading.RLock()

_debounce_timer: threading.Timer | None = None
_debounce_lock = threading.Lock()


def _rel_key(path: Path, data_dir: Path) -> str:
    return path.resolve().relative_to(data_dir.resolve()).as_posix()


def _meta_base(rel_key: str, filename: str, kind: str) -> dict:
    return {"source": rel_key, "filename": filename, "kind": kind}


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap if end - overlap > start else end
    return [c for c in chunks if c]


def _load_plain(path: Path, data_dir: Path) -> list[tuple[str, dict]]:
    rel = _rel_key(path, data_dir)
    fn = path.name
    raw = path.read_text(encoding="utf-8", errors="replace")
    meta_kind = path.suffix.lower()
    out: list[tuple[str, dict]] = []
    for i, chunk in enumerate(_chunk_text(raw, CHUNK_SIZE, CHUNK_OVERLAP)):
        out.append((chunk, {**_meta_base(rel, fn, meta_kind), "chunk_index": str(i)}))
    return out


def _load_csv(path: Path, data_dir: Path) -> list[tuple[str, dict]]:
    rel = _rel_key(path, data_dir)
    fn = path.name
    df = pd.read_csv(path)
    rows: list[tuple[str, dict]] = []
    for idx, row in df.iterrows():
        parts = [f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])]
        text = " | ".join(parts)
        rows.append(
            (
                text,
                {**_meta_base(rel, fn, ".csv"), "row": str(int(idx))},
            )
        )
    return rows


def _load_json(path: Path, data_dir: Path) -> list[tuple[str, dict]]:
    rel = _rel_key(path, data_dir)
    fn = path.name
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    meta_kind = ".json"
    out: list[tuple[str, dict]] = []

    if isinstance(data, list):
        for i, item in enumerate(data):
            text = json.dumps(item, ensure_ascii=False, indent=2)
            for j, chunk in enumerate(_chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
                out.append(
                    (chunk, {**_meta_base(rel, fn, meta_kind), "list_index": str(i), "chunk_index": str(j)})
                )
    elif isinstance(data, dict):
        for key, val in data.items():
            blob = f"{key}: {json.dumps(val, ensure_ascii=False)}"
            for j, chunk in enumerate(_chunk_text(blob, CHUNK_SIZE, CHUNK_OVERLAP)):
                out.append((chunk, {**_meta_base(rel, fn, meta_kind), "key": key, "chunk_index": str(j)}))
    else:
        text = json.dumps(data, ensure_ascii=False)
        for j, chunk in enumerate(_chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)):
            out.append((chunk, {**_meta_base(rel, fn, meta_kind), "chunk_index": str(j)}))
    return out


def _load_file(path: Path, data_dir: Path) -> list[tuple[str, dict]]:
    suffix = path.suffix.lower()
    try:
        if suffix in {".txt", ".md"}:
            return _load_plain(path, data_dir)
        if suffix == ".csv":
            return _load_csv(path, data_dir)
        if suffix == ".json":
            return _load_json(path, data_dir)
    except Exception as e:
        try:
            rel = _rel_key(path, data_dir)
        except ValueError:
            rel = path.name
        return [
            (
                f"(ingest error for {path.name}: {e})",
                {**_meta_base(rel, path.name, suffix), "error": "true"},
            )
        ]
    return []


def _iter_tracked_files(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        return []
    out: list[Path] = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            out.append(path)
    return out


def _fingerprint(path: Path) -> dict:
    st = path.stat()
    return {"mtime_ns": st.st_mtime_ns, "size": st.st_size}


def _load_manifest() -> dict[str, dict]:
    if not MANIFEST_PATH.is_file():
        return {}
    try:
        raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _save_manifest(manifest: dict[str, dict]) -> None:
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def _manifest_nonempty() -> bool:
    m = _load_manifest()
    return len(m) > 0


def _add_pairs(collection, pairs: list[tuple[str, dict]]) -> None:
    if not pairs:
        return
    ids = [str(uuid.uuid4()) for _ in pairs]
    texts = [p[0] for p in pairs]
    metadatas = [p[1] for p in pairs]
    batch = 128
    for i in range(0, len(texts), batch):
        collection.add(
            ids=ids[i : i + batch],
            documents=texts[i : i + batch],
            metadatas=metadatas[i : i + batch],
        )


def _safe_delete_source(collection, rel_key: str) -> None:
    try:
        collection.delete(where={"source": rel_key})
    except Exception as e:
        logger.debug("delete source %s: %s", rel_key, e)


def _write_manifest_from_disk() -> None:
    data_dir = DATA_DIR.resolve()
    m: dict[str, dict] = {}
    for path in _iter_tracked_files(DATA_DIR):
        m[_rel_key(path, data_dir)] = _fingerprint(path)
    _save_manifest(m)


def _reconcile_all(collection) -> None:
    manifest = _load_manifest()
    data_dir = DATA_DIR.resolve()
    current: dict[str, dict] = {}
    for path in _iter_tracked_files(DATA_DIR):
        current[_rel_key(path, data_dir)] = _fingerprint(path)

    for rel in list(manifest.keys()):
        if rel not in current:
            _safe_delete_source(collection, rel)
            del manifest[rel]

    for rel, fp in current.items():
        if manifest.get(rel) != fp:
            _safe_delete_source(collection, rel)
            path = data_dir / rel
            pairs = _load_file(path, data_dir)
            if pairs:
                _add_pairs(collection, pairs)
            manifest[rel] = fp

    _save_manifest(manifest)


def load_all_documents(data_dir: Path | None = None) -> list[tuple[str, dict]]:
    data_dir = (data_dir or DATA_DIR).resolve()
    docs: list[tuple[str, dict]] = []
    for path in _iter_tracked_files(data_dir):
        docs.extend(_load_file(path, data_dir))
    return docs


def build_collection(reset: bool = False):
    """Create or update the Chroma collection. Uses incremental reconcile when data already exists."""
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    with ingest_lock:
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        ef = get_embedding_function()

        if reset:
            try:
                client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
            if MANIFEST_PATH.is_file():
                MANIFEST_PATH.unlink()

        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )

        if collection.count() == 0:
            pairs = load_all_documents(DATA_DIR)
            if pairs:
                _add_pairs(collection, pairs)
            _write_manifest_from_disk()
            return collection, collection.count()

        if not _manifest_nonempty():
            try:
                client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
            collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )
            pairs = load_all_documents(DATA_DIR)
            if pairs:
                _add_pairs(collection, pairs)
            _write_manifest_from_disk()
            return collection, collection.count()

        _reconcile_all(collection)
        return collection, collection.count()


def reconcile_from_filesystem() -> int:
    """Run manifest reconcile (called from file watcher). Returns chunk count."""
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    with ingest_lock:
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        ef = get_embedding_function()
        try:
            collection = client.get_collection(name=COLLECTION_NAME, embedding_function=ef)
        except Exception:
            collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )

        if collection.count() == 0:
            pairs = load_all_documents(DATA_DIR)
            if pairs:
                _add_pairs(collection, pairs)
            _write_manifest_from_disk()
            return collection.count()

        if not _manifest_nonempty():
            try:
                client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
            collection = client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )
            pairs = load_all_documents(DATA_DIR)
            if pairs:
                _add_pairs(collection, pairs)
            _write_manifest_from_disk()
            return collection.count()

        _reconcile_all(collection)
        return collection.count()


def schedule_reconcile_debounced(delay_sec: float = 1.2) -> None:
    global _debounce_timer

    def flush():
        global _debounce_timer
        with _debounce_lock:
            _debounce_timer = None
        try:
            n = reconcile_from_filesystem()
            logger.info("ingest reconcile finished, %s chunks in index", n)
        except Exception:
            logger.exception("ingest reconcile failed")

    with _debounce_lock:
        if _debounce_timer is not None:
            _debounce_timer.cancel()
        _debounce_timer = threading.Timer(delay_sec, flush)
        _debounce_timer.daemon = True
        _debounce_timer.start()
