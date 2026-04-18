"""
main.py
FastAPI application — entry point for the Agentic RAG Assistant.

Endpoints:
  POST /query          - Run the full agentic loop
  POST /rag            - Direct RAG query (faster, no agent loop)
  POST /ingest/text    - Add raw text to the knowledge base
  POST /ingest/file    - Upload PDF or TXT file
  POST /index/build    - (Re)build FAISS index from documents/
  GET  /index/stats    - Show current index stats
  GET  /health         - Health check + LLM provider info
"""

import os
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.agent import run_agent, run_rag_only
from app.llm_adapter import get_provider_info
from app.rag_pipeline import add_document_text, build_index, index_stats

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Agentic RAG Assistant",
    description=(
        "Intelligent assistant combining Retrieval-Augmented Generation (RAG) "
        "with agentic tool-use. Supports Ollama (local) and Claude (Anthropic API)."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", "data/documents"))
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Schemas ───────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    max_steps: int = Field(3, ge=1, le=5, description="Max agent reasoning steps")


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)


class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Raw text to add to the knowledge base")
    source_name: str = Field("manual_input", description="Label for this content")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/app", response_class=HTMLResponse, tags=["UI"], include_in_schema=False)
def serve_frontend():
    """Serve the chat UI."""
    frontend = Path(__file__).parent.parent / "frontend" / "index.html"
    if not frontend.exists():
        return HTMLResponse("<h2>frontend/index.html not found</h2>", status_code=404)
    return HTMLResponse(content=frontend.read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root():
    return serve_frontend()


@app.get("/health", tags=["System"])
def health_check():
    """Returns service health and active LLM provider info."""
    stats = index_stats()
    return {
        "status": "ok",
        "llm": get_provider_info(),
        "index": stats,
    }


@app.post("/query", tags=["Agent"])
def agentic_query(req: QueryRequest):
    """
    Run the full ReAct agent loop.
    The agent reasons, selects a tool (calculator / doc_retriever / web_search),
    executes it, and synthesises a final answer.
    """
    try:
        result = run_agent(req.query, max_steps=req.max_steps)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rag", tags=["RAG"])
def rag_query(req: RAGRequest):
    """
    Direct RAG query — no agent loop. Faster for pure document Q&A.
    """
    try:
        result = run_rag_only(req.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/text", tags=["Ingestion"])
def ingest_text(req: IngestTextRequest):
    """
    Add raw text directly to the vector knowledge base.
    Useful for programmatic ingestion without uploading a file.
    """
    try:
        result = add_document_text(req.text, source_name=req.source_name)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/file", tags=["Ingestion"])
async def ingest_file(file: UploadFile = File(...)):
    """
    Upload a PDF or TXT file to the documents folder and rebuild the index.
    """
    allowed = {".pdf", ".txt", ".md"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed}",
        )

    dest = DOCUMENTS_DIR / file.filename
    try:
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File save error: {e}")

    try:
        result = build_index(force=True)
        result["filename"] = file.filename
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Index build error: {e}")


@app.post("/index/build", tags=["Index"])
def rebuild_index(force: bool = False):
    """
    (Re)build FAISS index from all files in the documents/ directory.
    Set force=true to force a full rebuild even if index exists.
    """
    try:
        return build_index(force=force)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/index/stats", tags=["Index"])
def get_index_stats():
    """Return current index statistics."""
    return index_stats()
