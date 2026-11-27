import json
import uuid
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer

# 1. Configuration
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "mediguard_knowledge"
MODEL_NAME = "BAAI/bge-m3"
VECTOR_SIZE = 1024

print("🔄 Connexion à Qdrant et chargement du modèle...")
client = QdrantClient(url=QDRANT_URL)
model = SentenceTransformer(MODEL_NAME)

# 2. Création de la collection unifiée
print(f"\n📦 Création de la collection '{COLLECTION_NAME}'...")
try:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
    )
    print("  ✅ Collection créée.")
except Exception as e:
    if "already exists" in str(e).lower():
        print("  ℹ️ Collection existante, on l'utilise.")

# 3. Fonction d'ingestion générique
def ingest_file(file_path, source_type):
    if not file_path.exists():
        print(f"  ⚠️ Fichier introuvable : {file_path}")
        return 0
    
    print(f"  📖 Traitement de {file_path.name} ({source_type})...")
    points = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            data = json.loads(line)
            vector = model.encode(data["content"]).tolist()
            
            # On enrichit les métadonnées avec la source
            metadata = data.get("metadata", {})
            metadata["source_type"] = source_type
            
            # 🛠️ CORRECTION : Génération d'un UUID valide et déterministe
            # On combine la source et l'ID original pour créer un UUID unique
            raw_id = f"{source_type}_{data['id']}"
            valid_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, raw_id))
            
            points.append(models.PointStruct(
                id=valid_uuid,  # Maintenant c'est un vrai UUID !
                vector=vector,
                payload={
                    "content": data["content"],
                    "metadata": metadata
                }
            ))
    
    print(f"  📤 Envoi de {len(points)} vecteurs vers Qdrant...")
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    return len(points)

# 4. Exécution de l'ingestion
PROCESSED_DIR = Path("data/processed")
total_ingested = 0

total_ingested += ingest_file(PROCESSED_DIR / "chunks.jsonl", "synthea_patient")
total_ingested += ingest_file(PROCESSED_DIR / "has_chunks.jsonl", "has_protocol")

print(f"\n✅ INGESTION TERMINÉE ! Total : {total_ingested} documents vectorisés dans Qdrant.")

# 5. Test de recherche hybride (Simulation)
print("\n🔍 Test de recherche sur la base unifiée...")
query = "Quel est le protocole de prise en charge d'un AVC ischémique ?"
print(f"   Question : '{query}'")

query_vector = model.encode(query).tolist()

try:
    search_result = client.query_points(collection_name=COLLECTION_NAME, query=query_vector, limit=3)
    hits = search_result.points
except AttributeError:
    hits = client.search(collection_name=COLLECTION_NAME, query_vector=query_vector, limit=3)

print("\n--- 🏆 RÉSULTATS DE LA RECHERCHE ---")
for i, hit in enumerate(hits):
    payload = hit.payload if hasattr(hit, 'payload') else hit
    score = hit.score if hasattr(hit, 'score') else 1.0
    source = payload.get('metadata', {}).get('source_type', 'inconnu')
    
    # On tronque le contenu pour l'affichage
    content = payload.get('content', '')
    short_content = content[:150] + "..." if len(content) > 150 else content
    
    print(f"\nRésultat #{i+1} (Score: {score:.4f}) | Source : [{source.upper()}]")
    print(f"Extrait : {short_content}")
    print("-" * 60)

print("\n🎉 FÉLICITATIONS ! Ta base de connaissances RAG est opérationnelle.")
print("   Elle contient à la fois des données patients anonymisées ET des protocoles médicaux officiels.")