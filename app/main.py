from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.ingest import build_collection
from app.rag import answer
from app.watcher import start_watcher, stop_watcher

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "static"

_watch_observer = None


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    backend: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _watch_observer
    build_collection(reset=False)
    _watch_observer = start_watcher()
    yield
    stop_watcher(_watch_observer)


app = FastAPI(title="Support RAG Chat", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    msg = (req.message or "").strip()
    if not msg:
        raise HTTPException(status_code=400, detail="message is required")
    result = answer(msg)
    return ChatResponse(**result)


@app.post("/api/reindex")
def reindex(reset: bool = True):
    _, n = build_collection(reset=reset)
    return {"indexed_chunks": n, "reset": reset}


@app.get("/")
def root():
    index = STATIC_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index)
