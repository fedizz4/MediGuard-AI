"""
Export des chunks depuis Qdrant vers un fichier JSON pour BM25.
"""
import json
from qdrant_client import QdrantClient

client = QdrantClient(host="localhost", port=6333)
collection = "mediguard_knowledge"

print(f"Récupération des chunks de '{collection}'...")
chunks = []
offset = None

while True:
    records, next_offset = client.scroll(
        collection_name=collection,
        limit=100,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )
    for r in records:
        payload = r.payload or {}
        chunks.append({
            "doc_id": payload.get("doc_id", str(r.id)),
            "source": payload.get("source", ""),
            "source_type": payload.get("source_type", ""),
            "content": payload.get("content", "")
        })
    if next_offset is None:
        break
    offset = next_offset

print(f"Total : {len(chunks)} chunks récupérés.")

output = "data/chunks_for_bm25.json"
with open(output, "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)
print(f"✅ Sauvegardé dans {output}")