"""English, local-only inspection interface added during artifact preparation.

The original interactive application remains in rag_api.py. This wrapper calls
the supplied metadata-filtered dense retriever; it is not a BM25/hybrid baseline
or a replacement for the unprovided historical evaluation runner.
"""

from contextlib import asynccontextmanager
from dataclasses import asdict
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import psycopg2
import requests

from supercond_extractor.rag.answer_context import build_answer_context
from supercond_extractor.rag.embeddings import EmbeddingConfig, TextEmbedder
from supercond_extractor.rag.retrieval import retrieve_rag_rows, filters_to_public_dict
from supercond_extractor.rag.english_prompt import build_prompt
from supercond_extractor import __version__


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    top_k: int = Field(default=12, ge=1, le=50)
    max_papers: int = Field(default=5, ge=1, le=10)
    max_chunks_per_paper: int = Field(default=2, ge=1, le=2)
    use_llm: bool = True
    include_context: bool = False
    corpus_id: str = "superconductors"


def render_english_context(context, question):
    lines = [f"Question: {question}"]
    for s in context.sources:
        lines.extend([
            f"[{s.source_id}] arXiv:{s.arxiv_id}",
            f"Title: {s.title or 'unknown'}",
            f"Extracted metadata (may contain errors): material={s.material}; Tc_K={s.tc_K}",
        ])
        for c in s.chunks:
            lines.append(c.text)
    return "\n\n".join(lines)


def generate_answer(context):
    prompt = build_prompt(context)
    response = requests.post(
        os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate"),
        json={"model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"),
              "prompt": prompt, "stream": False,
              "options": {"temperature": 0.0, "top_p": 1.0, "num_ctx": 8192, "num_predict": 512}},
        timeout=(10, 180),
    )
    response.raise_for_status()
    answer = response.json().get("response", "").strip()
    if not answer:
        raise ValueError("Ollama returned an empty answer")
    return answer


@asynccontextmanager
async def lifespan(app):
    app.state.embedder = TextEmbedder(EmbeddingConfig(
        model_name=os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base"),
        device=os.getenv("EMBEDDING_DEVICE", "cpu"),
        batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "16")),
    ))
    yield


app = FastAPI(title="Superconductivity literature review interface", version=__version__, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                   allow_credentials=True, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.get("/api/me")
def me():
    return {"username": "local-review", "auth_enabled": False}


@app.post("/api/logout")
def logout():
    return {"ok": True}


@app.get("/api/corpora")
def corpora():
    return [{"corpus_id": "superconductors", "title": "Superconductivity literature", "kind": "superconductors"}]


@app.get("/api/health")
def health():
    try:
        conn = psycopg2.connect(os.getenv("DATABASE_URL", ""))
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM paper_chunks")
                count = cur.fetchone()[0]
        finally:
            conn.close()
    except psycopg2.Error as exc:
        raise HTTPException(status_code=503, detail="Database unavailable or schema not initialized") from exc
    return {"status": "ok", "chunks": count, "retriever": "supplied dense + metadata filters + reranking",
            "ollama_model": os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct"), "historical_reproduction": False}


@app.post("/api/ask")
def ask(request: AskRequest):
    if request.corpus_id != "superconductors":
        raise HTTPException(status_code=400, detail="This inspection interface supports only the superconductors corpus")
    conn = None
    try:
        conn = psycopg2.connect(os.getenv("DATABASE_URL", ""))
        rows, filters, fallback = retrieve_rag_rows(conn=conn, embedder=app.state.embedder,
                                                 question=request.question, top_k=request.top_k)
    except psycopg2.Error as exc:
        raise HTTPException(status_code=503, detail="Retrieval failed; check the schema and index") from exc
    finally:
        if conn is not None:
            conn.close()
    context = build_answer_context(rows, question=request.question, max_papers=request.max_papers,
                                   max_chunks_per_paper=request.max_chunks_per_paper)
    text = render_english_context(context, request.question)
    if not context.sources:
        answer = "The current index does not provide relevant evidence."
    elif request.use_llm:
        try:
            answer = generate_answer(text)
        except (requests.RequestException, ValueError) as exc:
            raise HTTPException(status_code=502, detail="Ollama generation failed") from exc
    else:
        answer = "Generation is disabled. Inspect the retrieved sources and evidence below."
    sources = []
    for source in context.sources:
        item = asdict(source)
        item["article_url"] = f"https://arxiv.org/abs/{source.arxiv_id}"
        sources.append(item)
    return {"answer": answer, "sources": sources, "detected_filters": filters_to_public_dict(filters),
            "used_fallback": fallback, "context": text if request.include_context else None}
