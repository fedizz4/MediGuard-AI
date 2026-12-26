"""
PoC Moteur RAG Hybride & Reranking Cross-Encoder — MediGuard AI
Adapté au template M2 : Dense (Qdrant) + Sparse (BM25) + RRF (k=60) + Cross-Encoder
"""
import os
import sys
import json
import time
import logging
from typing import List, Dict, Any, Tuple
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RAGHybridEngine")

try:
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer, CrossEncoder
    from rank_bm25 import BM25Okapi
except ImportError as e:
    logger.error(f"Bibliothèque manquante : {e}")
    sys.exit(1)


class HybridRAGEngine:
    def __init__(
        self,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        collection_name: str = "mediguard_knowledge",
        embedding_model_name: str = "BAAI/bge-m3",
        reranker_model_name: str = "BAAI/bge-reranker-base"
    ):
        self.collection_name = collection_name
        logger.info(f"Connexion à Qdrant sur {qdrant_host}:{qdrant_port}...")
        self.client = QdrantClient(host=qdrant_host, port=qdrant_port)
        
        logger.info(f"Chargement du Bi-Encoder : {embedding_model_name}...")
        self.embedder = SentenceTransformer(embedding_model_name)
        
        logger.info(f"Chargement du Cross-Encoder : {reranker_model_name}...")
        self.reranker = CrossEncoder(reranker_model_name)
        
        self.bm25_corpus = []
        self.bm25_docs = []
        self.bm25_index = None

    def load_chunks_for_bm25(self, json_path: str = "data/chunks_for_bm25.json"):
        """Charge les chunks depuis le fichier exporté pour construire BM25."""
        path = Path(json_path)
        if not path.exists():
            logger.error(f"Fichier {json_path} introuvable. Lance d'abord export_chunks.py")
            return False
        
        logger.info(f"Chargement des chunks depuis {json_path}...")
        with open(path, "r", encoding="utf-8") as f:
            self.bm25_docs = json.load(f)
        
        logger.info(f"Construction de l'index BM25 sur {len(self.bm25_docs)} documents...")
        tokenized = [doc["content"].lower().split() for doc in self.bm25_docs]
        self.bm25_index = BM25Okapi(tokenized)
        logger.info("Index BM25 prêt.")
        return True

    def dense_search(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Recherche sémantique dense dans Qdrant."""
        t0 = time.perf_counter()
        query_vector = self.embedder.encode(query, normalize_embeddings=True).tolist()
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=limit
        )
        latency = (time.perf_counter() - t0) * 1000
        
        hits = []
        for r in results:
            payload = r.payload or {}
            hits.append({
                "doc_id": payload.get("doc_id", str(r.id)),
                "content": payload.get("content", ""),
                "source": payload.get("source", ""),
                "source_type": payload.get("source_type", ""),
                "score_dense": r.score
            })
        logger.info(f"Dense search : {latency:.1f} ms, {len(hits)} candidats.")
        return hits

    def sparse_search(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Recherche lexicale sparse via BM25."""
        if not self.bm25_index:
            logger.warning("Index BM25 non initialisé.")
            return []
        
        t0 = time.perf_counter()
        tokenized_query = query.lower().split()
        scores = self.bm25_index.get_scores(tokenized_query)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:limit]
        latency = (time.perf_counter() - t0) * 1000
        
        hits = []
        for idx in ranked:
            if scores[idx] > 0.0:
                doc = self.bm25_docs[idx]
                hits.append({
                    "doc_id": doc.get("doc_id", str(idx)),
                    "content": doc.get("content", ""),
                    "source": doc.get("source", ""),
                    "source_type": doc.get("source_type", ""),
                    "score_sparse": float(scores[idx])
                })
        logger.info(f"Sparse search : {latency:.1f} ms, {len(hits)} candidats.")
        return hits

    def reciprocal_rank_fusion(
        self,
        dense_hits: List[Dict],
        sparse_hits: List[Dict],
        k: int = 60,
        top_n: int = 20
    ) -> List[Dict]:
        """Fusion RRF avec k=60 (formule officielle du cours)."""
        t0 = time.perf_counter()
        rrf_scores: Dict[str, float] = {}
        doc_map: Dict[str, Dict] = {}
        
        for rank, hit in enumerate(dense_hits, 1):
            key = hit["content"]
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (k + rank))
            if key not in doc_map:
                doc_map[key] = hit
        
        for rank, hit in enumerate(sparse_hits, 1):
            key = hit["content"]
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (k + rank))
            if key not in doc_map:
                doc_map[key] = hit
        
        sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        fused = []
        for key, score in sorted_items:
            doc = doc_map[key].copy()
            doc["score_rrf"] = score
            fused.append(doc)
        
        latency = (time.perf_counter() - t0) * 1000
        logger.info(f"Fusion RRF (k={k}) : {latency:.1f} ms, {len(fused)} candidats.")
        return fused

    def rerank(self, query: str, candidates: List[Dict], top_k: int = 5) -> List[Dict]:
        """Reranking Cross-Encoder."""
        if not candidates:
            return []
        
        t0 = time.perf_counter()
        pairs = [[query, doc["content"]] for doc in candidates]
        cross_scores = self.reranker.predict(pairs)
        
        for doc, score in zip(candidates, cross_scores):
            doc["score_cross"] = float(score)
        
        reranked = sorted(candidates, key=lambda d: d["score_cross"], reverse=True)[:top_k]
        latency = (time.perf_counter() - t0) * 1000
        logger.info(f"Cross-Encoder rerank : {latency:.1f} ms, Top-{top_k} extrait.")
        return reranked

    def search_hybrid_and_rerank(self, query: str, final_top_k: int = 5) -> Tuple[List[Dict], List[Dict]]:
        """Pipeline complet : Dense + Sparse → RRF → Rerank."""
        dense = self.dense_search(query, limit=15)
        sparse = self.sparse_search(query, limit=15)
        fused = self.reciprocal_rank_fusion(dense, sparse, k=60, top_n=20)
        final_top = self.rerank(query, fused, top_k=final_top_k)
        return fused, final_top


def display_results(title: str, results: List[Dict]):
    print(f"\n{'='*80}")
    print(f" {title}")
    print(f"{'='*80}")
    for i, res in enumerate(results, 1):
        score_key = "score_cross" if "score_cross" in res else "score_rrf" if "score_rrf" in res else "score_dense"
        score = res.get(score_key, 0.0)
        print(f"\n[Rang {i}] Score : {score:.4f} | Source : {res.get('source')} ({res.get('source_type')})")
        print(f"  Extrait : {res['content'][:200]}...")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    engine = HybridRAGEngine()
    
    if not engine.load_chunks_for_bm25():
        sys.exit(1)
    
    # 3 questions de test (dont 1 "piège" pour le pitch)
    test_queries = [
        "Quel est le protocole de thrombolyse pour un AVC ischémique aigu ?",
        "Quels sont les symptômes de la douleur thoracique aiguë ?",
        "Comment prendre en charge un patient avec une fréquence cardiaque élevée ?"
    ]
    
    for q in test_queries:
        print(f"\n{'#'*80}")
        print(f" REQUÊTE : {q}")
        print(f"{'#'*80}")
        
        fused, final = engine.search_hybrid_and_rerank(q, final_top_k=3)
        display_results("TOP-3 APRÈS RERANKING CROSS-ENCODER", final)