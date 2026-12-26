"""
Module RAG autonome — MediGuard AI
Encapsule le pipeline complet : Dense + Sparse + RRF + Cross-Encoder
"""
from typing import List, Dict, Any, Tuple
from pathlib import Path
import json
import time

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi


class RAGEngine:
    """Pipeline RAG hybride production-ready."""
    
    def __init__(
        self,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        collection_name: str = "mediguard_knowledge",
        embedding_model: str = "BAAI/bge-m3",
        reranker_model: str = "BAAI/bge-reranker-base",
        bm25_path: str = "data/chunks_for_bm25.json"
    ):
        self.client = QdrantClient(host=qdrant_host, port=qdrant_port)
        self.collection_name = collection_name
        self.embedder = SentenceTransformer(embedding_model)
        self.reranker = CrossEncoder(reranker_model)
        self._load_bm25(bm25_path)
    
    def _load_bm25(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            self.bm25_docs = json.load(f)
        tokenized = [d["content"].lower().split() for d in self.bm25_docs]
        self.bm25_index = BM25Okapi(tokenized)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Pipeline complet : Dense + Sparse → RRF → Rerank."""
        dense = self._dense_search(query, limit=15)
        sparse = self._sparse_search(query, limit=15)
        fused = self._rrf_fusion(dense, sparse, k=60, top_n=20)
        return self._rerank(query, fused, top_k=top_k)
    
    # ... (copie les méthodes de rag_hybrid_poc.py)