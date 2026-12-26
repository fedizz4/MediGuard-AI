"""
FastAPI Production Server - MediGuard AI
VRAI pipeline RAG : Qdrant + BM25 + RRF + Cross-Encoder + Ollama Mistral
"""
import queue
import threading
import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator
from uuid import uuid4

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from schemas import QueryRequest, QueryResponse, ChunkCitation, HealthCheckResponse
from database import engine, Base, AsyncSessionLocal
from models import ChatSessionModel, ChatMessageModel

# Import du VRAI moteur RAG (Séance 3)
sys.path.append(str(Path(__file__).parent.parent))
from scripts.rag_hybrid_poc import HybridRAGEngine

# Import Ollama pour la génération
from langchain_ollama import ChatOllama

# Services globaux
rag_engine = None
llm_generator = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise DB + VRAI RAG Engine + Ollama."""
    global rag_engine, llm_generator
    print("[INFO] Starting MediGuard AI FastAPI Server...")

    # 1. Créer les tables PostgreSQL
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("[INFO] PostgreSQL schema verified.")

    # 2. Initialiser le VRAI moteur RAG hybride
    try:
        rag_engine = HybridRAGEngine()
        bm25_path = str(Path(__file__).parent.parent / "data" / "chunks_for_bm25.json")
        rag_engine.load_chunks_for_bm25(bm25_path)
        print("[INFO] VRAI RAG Engine initialisé (Qdrant + BM25 + RRF + Cross-Encoder).")
    except Exception as e:
        print(f"[ERREUR] RAG Engine : {e}")
        rag_engine = None

    # 3. Initialiser Ollama/Mistral pour la génération
    try:
        llm_generator = ChatOllama(model="mistral", temperature=0.2)
        print("[INFO] Ollama/Mistral prêt pour la génération.")
    except Exception as e:
        print(f"[ERREUR] Ollama : {e}")
        llm_generator = None

    yield

    print("[INFO] Shutting down MediGuard AI...")
    await engine.dispose()


app = FastAPI(
    title="MediGuard AI - API Médicale",
    description="VRAI RAG Hybride : Dense (Qdrant) + Sparse (BM25) + RRF + Cross-Encoder + Ollama",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthCheckResponse, tags=["Observability"])
async def health_check():
    return HealthCheckResponse(
        status="healthy",
        services={
            "postgresql": True,
            "qdrant": rag_engine is not None,
            "ollama_llm": llm_generator is not None
        }
    )


async def generate_rag_stream(payload: QueryRequest) -> AsyncGenerator[str, None]:
    """
    VRAI générateur SSE : Recherche hybride + Reranking + Génération Ollama
    """
    start_time = time.perf_counter()

    # Étape 1 : Recherche hybride VRAIE
    yield json.dumps({
        "type": "status",
        "step": "retrieval",
        "message": "Recherche hybride Qdrant (dense) + BM25 (sparse) en cours..."
    })
    await asyncio.sleep(0.05)

    if rag_engine is None:
        yield json.dumps({"type": "error", "message": "RAG Engine non initialisé"})
        return

    # Appel du VRAI moteur RAG (Dense + Sparse + RRF + Cross-Encoder)
    try:
        _, results = rag_engine.search_hybrid_and_rerank(
            payload.prompt,
            final_top_k=payload.top_k
        )
    except Exception as e:
        yield json.dumps({"type": "error", "message": f"Erreur RAG: {str(e)}"})
        return

    if not results:
        yield json.dumps({"type": "error", "message": "Aucun document trouvé"})
        return

    # Étape 2 : Sources réelles
    yield json.dumps({
        "type": "status",
        "step": "reranking",
        "message": f"Reranking Cross-Encoder terminé : {len(results)} chunks retenus"
    })
    await asyncio.sleep(0.05)

    citations = []
    context_text = ""
    for i, res in enumerate(results):
        citations.append(ChunkCitation(
            chunk_id=res.get("doc_id", f"chunk_{i}"),
            document_id=res.get("source", "unknown"),
            score=min(res.get("score_cross", 0.0) / 10.0, 1.0),
            content_snippet=res.get("content", "")[:500],
            metadata={
                "source_type": res.get("source_type", ""),
                "score_cross": res.get("score_cross", 0.0)
            }
        ))
        context_text += f"[Source {i+1}: {res.get('source', 'unknown')}]\n{res.get('content', '')}\n\n"

    yield json.dumps({
        "type": "sources",
        "citations": [c.model_dump() for c in citations]
    })
    await asyncio.sleep(0.05)

    # Étape 3 : Génération Ollama avec le VRAI contexte
    yield json.dumps({
        "type": "status",
        "step": "generation",
        "message": "Génération par Ollama/Mistral-7B en streaming..."
    })

    if llm_generator is None:
        yield json.dumps({"type": "error", "message": "LLM Ollama non disponible"})
        return

    prompt = f"""Tu es MediGuard AI, un assistant médical expert.
Réponds UNIQUEMENT avec les informations des contextes médicaux fournis ci-dessous.
NE cite PAS de numéros de section ou de page (tu n'y as pas accès).
Si l'information n'est pas dans le contexte, dis "Je n'ai pas cette information dans ma base de connaissances médicales."

Contextes médicaux :
{context_text}

Question du médecin : {payload.prompt}

Réponse médicale précise :"""

    # 🔧 FIX THREAD-SAFE : Streaming Ollama dans un thread séparé
    # (évite de bloquer l'event loop async de FastAPI)
    def _sync_stream_llm(prompt_text, result_queue):
        try:
            for chunk in llm_generator.stream(prompt_text):
                result_queue.put(chunk.content)
        except Exception as e:
            result_queue.put(f"__ERROR__:{str(e)}")
        finally:
            result_queue.put(None)

    # Lancer le LLM dans un thread séparé
    q = queue.Queue()
    t = threading.Thread(target=_sync_stream_llm, args=(prompt, q), daemon=True)
    t.start()

    # Récupérer les tokens au fur et à mesure sans bloquer FastAPI
    full_response = ""
    while True:
        token_content = await asyncio.get_event_loop().run_in_executor(None, q.get)
        if token_content is None:
            break
        if token_content.startswith("__ERROR__:"):
            yield json.dumps({"type": "error", "message": token_content.replace("__ERROR__:", "")})
            break
        full_response += token_content
        yield json.dumps({"type": "token", "content": token_content})

    # Étape 4 : Sauvegarde en PostgreSQL
    try:
        async with AsyncSessionLocal() as session:
            session_id = payload.session_id or str(uuid4())
            chat_session = ChatSessionModel(id=session_id, title=payload.prompt[:50])
            session.add(chat_session)

            user_msg = ChatMessageModel(
                session_id=session_id,
                role="user",
                content=payload.prompt
            )
            assistant_msg = ChatMessageModel(
                session_id=session_id,
                role="assistant",
                content=full_response,
                citations_data=[c.model_dump() for c in citations]
            )
            session.add(user_msg)
            session.add(assistant_msg)
            await session.commit()
    except Exception as e:
        print(f"[WARNING] Sauvegarde DB échouée : {e}")

    # Étape 5 : Fin
    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    yield json.dumps({
        "type": "done",
        "session_id": payload.session_id,
        "total_latency_ms": elapsed_ms,
        "citations_count": len(citations)
    })


@app.post("/api/v1/chat/stream", tags=["RAG Serving"])
async def chat_stream(payload: QueryRequest):
    """Endpoint SSE streaming avec VRAI RAG + Ollama."""
    async def event_publisher():
        async for chunk in generate_rag_stream(payload):
            yield {"data": chunk}
    return EventSourceResponse(
        event_publisher(),
        media_type="text/event-stream"
    )


@app.post("/api/v1/chat/sync", response_model=QueryResponse, tags=["RAG Serving"])
async def chat_sync(payload: QueryRequest):
    """Endpoint synchrone pour tests/batch."""
    start_time = time.perf_counter()
    tokens = []
    citations = []

    async for raw_json in generate_rag_stream(payload):
        data = json.loads(raw_json)
        if data.get("type") == "token":
            tokens.append(data.get("content", ""))
        elif data.get("type") == "sources":
            citations = [ChunkCitation(**c) for c in data.get("citations", [])]

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return QueryResponse(
        session_id=payload.session_id,
        query=payload.prompt,
        response="".join(tokens).strip(),
        citations=citations,
        latency_ms=elapsed_ms
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)