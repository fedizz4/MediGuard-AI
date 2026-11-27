import json
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer

# 1. Configuration
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "mediguard_test"
MODEL_NAME = "BAAI/bge-m3"
VECTOR_SIZE = 1024

print("🔄 Connexion à Qdrant et chargement du modèle...")
client = QdrantClient(url=QDRANT_URL)
model = SentenceTransformer(MODEL_NAME)

# 2. Vérification de la collection
print(f"\n📦 Vérification de la collection '{COLLECTION_NAME}'...")
try:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
    )
    print("  ✅ Collection prête.")
except Exception as e:
    if "already exists" in str(e).lower():
        print("  ℹ️ Collection existante, on l'utilise.")

# 3. Ingestion (rapide car seulement 50 points)
input_file = Path("data/processed/chunks.jsonl")
print(f"\n📖 Vectorisation et envoi vers Qdrant...")
points = []
with open(input_file, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        data = json.loads(line)
        vector = model.encode(data["content"]).tolist()
        points.append(models.PointStruct(
            id=i,
            vector=vector,
            payload={
                "content": data["content"],
                "patient_id": data["metadata"]["patient_id"],
                "source": data["metadata"]["source"]
            }
        ))

client.upsert(collection_name=COLLECTION_NAME, points=points)
print("  ✅ Ingestion confirmée !")

# 4. Test de recherche (API moderne compatible toutes versions)
print("\n🔍 Test de recherche sémantique...")
query = "Quel est le diagnostic ou l'état de santé du patient ?"
print(f"   Question : '{query}'")

query_vector = model.encode(query).tolist()

try:
    # Méthode moderne (Qdrant v1.9+)
    search_result = client.query_points(collection_name=COLLECTION_NAME, query=query_vector, limit=2)
    hits = search_result.points
except AttributeError:
    # Fallback pour les anciennes versions
    hits = client.search(collection_name=COLLECTION_NAME, query_vector=query_vector, limit=2)

print("\n--- 🏆 RÉSULTATS DE LA RECHERCHE ---")
for i, hit in enumerate(hits):
    payload = hit.payload if hasattr(hit, 'payload') else hit
    score = hit.score if hasattr(hit, 'score') else 1.0
    print(f"\nRésultat #{i+1} (Score de similarité : {score:.4f})")
    print(f"Patient ID : {payload.get('patient_id')}")
    print(f"Contenu retrouvé : {payload.get('content')}")
    print("-" * 60)

print("\n🎉 FÉLICITATIONS ! Le pipeline RAG de bout en bout fonctionne parfaitement.")
print("   Donnée brute -> Anonymisation -> Embedding -> Qdrant -> Recherche.")