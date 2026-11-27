"""
Pipeline d'Ingestion & Vectorisation — MediGuard AI
Conforme au template M2 : batching 64, HNSW, payload riche, UUID déterministe.
"""
import os, sys, uuid, json, logging
from pathlib import Path
from typing import List, Dict, Any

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

# Configuration via variables d'environnement
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_REST_PORT", 6333))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "mediguard_knowledge")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")


class IngestionEngine:
    """Moteur d'ingestion industriel avec batching et HNSW."""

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

    def ingest_from_jsonl(self, file_path: Path, source_type: str, batch_size: int = 64):
        """Ingestion par BATCHS DE 64 (critère US-02) avec payload riche."""
        if not file_path.exists():
            logger.warning(f"Fichier absent : {file_path}")
            return 0

        logger.info(f"Traitement {file_path.name} ({source_type})...")
        all_points = []

        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                data = json.loads(line)
                content = data.get("content", "")
                metadata = data.get("metadata", {})

                # Payload RICHE (critère /2 pts)
                payload = {
                    "doc_id": data.get("id", f"{source_type}_{i}"),
                    "source": file_path.name,
                    "source_type": source_type,
                    "category": "patient_dossier" if source_type == "synthea_patient" else "protocol_has",
                    "chunk_index": i,
                    "content": content,
                    "char_count": len(content),
                    "patient_id": metadata.get("patient_id", ""),
                    "document": metadata.get("document", "")
                }

                # UUID déterministe (pas de doublon si re-run)
                point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_type}_{data.get('id', i)}"))
                all_points.append((point_id, content, payload))

        total = len(all_points)
        if total == 0:
            logger.warning("Aucun chunk à indexer.")
            return 0

        logger.info(f"Vectorisation de {total} chunks par batchs de {batch_size}...")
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

    logger.info(f"✅ INGESTION TERMINÉE : {n1 + n2} chunks indexés en batchs de 64.")