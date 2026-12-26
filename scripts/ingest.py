"""
Pipeline d'Ingestion & Vectorisation — MediGuard AI
Conforme au template M2 : batching 64, HNSW, payload riche, UUID déterministe.
NOUVEAU : Chunking récursif avec overlap 64 tokens (chunk_size=512)
"""
import os
import sys
import uuid
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("IngestPipeline")

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels
    from sentence_transformers import SentenceTransformer
except ImportError as e:
    logger.error(f"Bibliothèque manquante : {e}")
    logger.error("pip install qdrant-client sentence-transformers")
    sys.exit(1)

# Import du chunker récursif
try:
    from scripts.chunker import chunk_text_recursive
except ImportError:
    logger.warning("Chunker non trouvé, utilisation du chunking simple")
    chunk_text_recursive = None

# Configuration via variables d'environnement
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_REST_PORT", 6333))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "mediguard_knowledge")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")

# Paramètres de chunking (conforme template M2)
CHUNK_SIZE = 512  # tokens
CHUNK_OVERLAP = 64  # tokens


class IngestionEngine:
    """Moteur d'ingestion industriel avec batching, HNSW et chunking récursif."""

    def __init__(self, host: str = QDRANT_HOST, port: int = QDRANT_PORT):
        logger.info(f"Connexion à Qdrant {host}:{port}...")
        self.client = QdrantClient(host=host, port=port)
        logger.info(f"Chargement du modèle {EMBEDDING_MODEL_NAME}...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.vector_dim = self.embedder.get_sentence_embedding_dimension()
        logger.info(f"Modèle prêt. Dimension : {self.vector_dim}")

    def create_collection_if_not_exists(self, collection_name: str = COLLECTION_NAME):
        """Crée la collection avec index HNSW et métrique Cosine."""
        collections = self.client.get_collections().collections
        exists = any(c.name == collection_name for c in collections)
        if not exists:
            logger.info(f"Création collection '{collection_name}' (HNSW m=16, ef=100)...")
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.vector_dim,
                    distance=qmodels.Distance.COSINE
                ),
                hnsw_config=qmodels.HnswConfigDiff(
                    m=16,
                    ef_construct=100
                )
            )
            logger.info("Collection créée.")
        else:
            logger.info(f"Collection '{collection_name}' déjà existante.")

    def chunk_if_needed(self, content: str, doc_id: str, source: str, source_type: str, chunk_index: int) -> List[Dict[str, Any]]:
        """
        Re-chunking récursif si le contenu dépasse CHUNK_SIZE.
        Retourne une liste de chunks avec métadonnées.
        """
        # Si le chunk est déjà de taille raisonnable, on le garde tel quel
        if len(content) <= CHUNK_SIZE:
            return [{
                "doc_id": doc_id,
                "source": source,
                "source_type": source_type,
                "category": "patient_dossier" if source_type == "synthea_patient" else "protocol_has",
                "chunk_index": chunk_index,
                "content": content,
                "char_count": len(content)
            }]
        
        # Sinon, on applique le chunking récursif avec overlap
        if chunk_text_recursive is not None:
            sub_chunks = chunk_text_recursive(content, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
            result = []
            for i, sub_chunk in enumerate(sub_chunks):
                result.append({
                    "doc_id": f"{doc_id}_sub{i}",
                    "source": source,
                    "source_type": source_type,
                    "category": "patient_dossier" if source_type == "synthea_patient" else "protocol_has",
                    "chunk_index": chunk_index * 1000 + i,  # Index unique
                    "content": sub_chunk,
                    "char_count": len(sub_chunk)
                })
            return result
        else:
            # Fallback : chunking simple par taille fixe
            sub_chunks = [content[i:i+CHUNK_SIZE] for i in range(0, len(content), CHUNK_SIZE - CHUNK_OVERLAP)]
            result = []
            for i, sub_chunk in enumerate(sub_chunks):
                result.append({
                    "doc_id": f"{doc_id}_sub{i}",
                    "source": source,
                    "source_type": source_type,
                    "category": "patient_dossier" if source_type == "synthea_patient" else "protocol_has",
                    "chunk_index": chunk_index * 1000 + i,
                    "content": sub_chunk,
                    "char_count": len(sub_chunk)
                })
            return result

    def ingest_from_jsonl(self, file_path: Path, source_type: str, batch_size: int = 64):
        """Ingestion par BATCHS DE 64 (critère US-02) avec payload riche et chunking récursif."""
        if not file_path.exists():
            logger.warning(f"Fichier absent : {file_path}")
            return 0

        logger.info(f"Traitement {file_path.name} ({source_type})...")
        all_points = []
        total_chunks_before = 0
        total_chunks_after = 0

        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                data = json.loads(line)
                content = data.get("content", "")
                metadata = data.get("metadata", {})
                doc_id = data.get("id", f"{source_type}_{i}")

                total_chunks_before += 1

                # Appliquer le chunking récursif si nécessaire
                chunks = self.chunk_if_needed(
                    content=content,
                    doc_id=doc_id,
                    source=file_path.name,
                    source_type=source_type,
                    chunk_index=i
                )

                total_chunks_after += len(chunks)

                # Créer les points Qdrant pour chaque chunk
                for chunk in chunks:
                    payload = {
                        **chunk,
                        "patient_id": metadata.get("patient_id", ""),
                        "document": metadata.get("document", "")
                    }

                    # UUID déterministe (pas de doublon si re-run)
                    point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_type}_{chunk['doc_id']}"))
                    all_points.append((point_id, chunk["content"], payload))

        total = len(all_points)
        if total == 0:
            logger.warning("Aucun chunk à indexer.")
            return 0

        logger.info(f"Chunking : {total_chunks_before} chunks → {total_chunks_after} chunks (avec overlap)")
        logger.info(f"Vectorisation de {total} points par batchs de {batch_size}...")
        
        for i in range(0, total, batch_size):
            batch = all_points[i:i + batch_size]
            texts = [b[1] for b in batch]
            embeddings = self.embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)

            qdrant_points = [
                qmodels.PointStruct(
                    id=b[0],
                    vector=embeddings[j].tolist(),
                    payload=b[2]
                )
                for j, b in enumerate(batch)
            ]

            self.client.upsert(collection_name=COLLECTION_NAME, points=qdrant_points)
            logger.info(f"  Progression : {min(i + batch_size, total)}/{total}")

        return total


if __name__ == "__main__":
    engine = IngestionEngine()
    engine.create_collection_if_not_exists()

    PROCESSED = Path("data/processed")
    n1 = engine.ingest_from_jsonl(PROCESSED / "chunks.jsonl", "synthea_patient")
    n2 = engine.ingest_from_jsonl(PROCESSED / "has_chunks.jsonl", "has_protocol")

    logger.info(f"✅ INGESTION TERMINÉE : {n1 + n2} points indexés en batchs de 64.")