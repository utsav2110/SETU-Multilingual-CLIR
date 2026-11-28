# This file provides the FastAPI endpoints and RAG service for the SETU web application.
from __future__ import annotations
import os, threading, logging, json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from clir_core.config import get_paths
from clir_core.vector_db import VectorStore
from clir_core.rag import RAGService, hosted_generation_available

log = logging.getLogger(__name__)
app = FastAPI(title="CLIR · Hindi Evidence Chat", docs_url=None, redoc_url=None)
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
service = None
service_error = None
service_lock = threading.Lock()


class ChatMessage(BaseModel):
    role: str
    content: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1500)
    history: list[ChatMessage] = Field(default_factory=list, max_length=8)


def _generation_configured() -> bool:
    return hosted_generation_available()


def get_service():
    global service, service_error
    with service_lock:
        if service is None:
            try:
                p = get_paths()
                system = os.getenv("CLIR_LIVE_SYSTEM", "S2_me5_base")
                store = VectorStore(p, system=system)
                service = RAGService(
                    store,
                    rerank=os.getenv("CLIR_ENABLE_RERANK", "false").lower() == "true",
                    system=system,
                )
                service_error = None
            except Exception as e:
                service_error = f"{type(e).__name__}: {e}"
                log.error("Could not initialize retrieval: %s", service_error)
                raise HTTPException(
                    status_code=503,
                    detail="Vector DB not initialized. Run the Qdrant notebook cell and check CLIR_PROJECT_ROOT / CLIR_LIVE_SYSTEM.",
                )
        return service


@app.get("/")
def root():
    return FileResponse(str(STATIC / "index.html"))


@app.get("/api/health")
def health():
    p = get_paths()
    full = os.getenv("CLIR_USE_FULL_QDRANT", "false").lower() == "true"
    mf = (
        p.root / "artifacts" / "vector_db" / "qdrant_full_s4.manifest.json"
        if full
        else p.manifest
    )
    db = mf.exists()
    info = json.loads(mf.read_text(encoding="utf8")) if db else {}
    ready = db and (
        not full
        or (
            info.get("state") == "complete"
            and info.get("indexed") == info.get("pool_rows")
        )
    )
    return {
        "status": "ready" if ready else "setup_required",
        "vector_db_exists": db,
        "indexed_passages": info.get("indexed", 0),
        "generation_configured": _generation_configured(),
        "index_scope": info.get("scope", "not yet constructed"),
        "system": os.getenv("CLIR_LIVE_SYSTEM", "S2_me5_base"),
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        pipeline = get_service()
        history = [
            x.model_dump() for x in request.history if x.role in ("user", "assistant")
        ]
        return pipeline.answer(request.message.strip(), history=history)
    except HTTPException:
        raise
    except Exception:
        log.exception("Chat execution failed")
        raise HTTPException(
            status_code=500,
            detail="Retrieval failed; check Colab runtime logs and saved model artifacts.",
        )
