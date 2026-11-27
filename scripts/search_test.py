import os
import sys
import argparse
import logging

from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('SearchTest')

QDRANT_HOST = os.getenv('QDRANT_HOST', 'localhost')
QDRANT_PORT = int(os.getenv('QDRANT_REST_PORT', 6333))
COLLECTION_NAME = os.getenv('QDRANT_COLLECTION_NAME', 'mediguard_knowledge')
EMBEDDING_MODEL_NAME = os.getenv('EMBEDDING_MODEL_NAME', 'BAAI/bge-m3')


def run_search_demo(query, top_k=5, source_filter=None):
    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    logger.info('Question utilisateur : %s', query)
    query_vector = embedder.encode(query, normalize_embeddings=True).tolist()

    query_filter = None
    if source_filter:
        query_filter = models.Filter(must=[
            models.FieldCondition(key='source_type', match=models.MatchValue(value=source_filter))
        ])
        logger.info('Filtre applique : source_type == %s', source_filter)

    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        query_filter=query_filter,
        limit=top_k
    )

    print('')
    print('=' * 80)
    print('RESULTATS DU RETRIEVAL TOP-%d (Collection: %s)' % (top_k, COLLECTION_NAME))
    print('=' * 80)
    if not results:
        print('Aucun resultat trouve.')
    else:
        for i, res in enumerate(results, 1):
            payload = res.payload or {}
            score = res.score if hasattr(res, 'score') else 1.0
            print('')
            print('[Rang %d] Score Cosine: %.4f | Source: %s' % (i, score, payload.get('source')))
            print('  Type: %s | Chunk #%s' % (payload.get('source_type'), payload.get('chunk_index')))
            print('  Extrait : %s...' % payload.get('content', '')[:250])
    print('=' * 80)
    print('')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test de recherche vectorielle Top-k')
    parser.add_argument('--query', type=str, default='Quel est le protocole de prise en charge d un AVC ischemique ?')
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--filter', type=str, default=None, help='has_protocol ou synthea_patient')
    args = parser.parse_args()
    run_search_demo(args.query, args.top_k, args.filter)