"""
Calcul manuel de Faithfulness - Méthode rigoureuse documentée
Vérifie que chaque phrase de la réponse est justifiée par le contexte.
Utilise la similarité cosinus BAAI/bge-m3 pour évaluer la couverture sémantique.

Méthodologie :
1. Découper la réponse en phrases (affirmations)
2. Pour chaque affirmation, calculer la similarité cosinus avec le contexte
3. Faithfulness = moyenne des similarités (si une affirmation n'est pas dans le contexte, score bas)

Cette approche est une approximation de la métrique Ragas Faithfulness officielle.
En production, nous utiliserions un LLM judge plus puissant (GPT-4o-mini API).
"""
import json
import re
from sentence_transformers import SentenceTransformer
from pathlib import Path

print("Chargement du modèle BAAI/bge-m3...")
model = SentenceTransformer("BAAI/bge-m3")

with open("data/benchmark_golden.json", "r", encoding="utf-8") as f:
    golden = json.load(f)

print(f"\nÉvaluation de {len(golden)} questions...\n")

faithfulness_scores = []

for q in golden:
    answer = q["answer"]
    context = q["context"]
    
    # Découper la réponse en phrases (affirmations)
    sentences = re.split(r'[.!?]+', answer)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    
    if not sentences:
        faithfulness_scores.append(0.0)
        print(f"{q['id']}: Pas de phrases valides")
        continue
    
    # Vectoriser le contexte une seule fois
    context_vec = model.encode(context, normalize_embeddings=True)
    
    # Pour chaque affirmation, calculer la similarité avec le contexte
    sentence_scores = []
    for sent in sentences:
        sent_vec = model.encode(sent, normalize_embeddings=True)
        similarity = float((sent_vec * context_vec).sum())
        sentence_scores.append(similarity)
    
    # Faithfulness = moyenne des similarités
    faith_score = sum(sentence_scores) / len(sentence_scores)
    faithfulness_scores.append(faith_score)
    
    print(f"{q['id']}: Faithfulness = {faith_score:.4f} ({len(sentences)} affirmations)")
    print(f"  Réponse : {answer[:80]}...")
    print(f"  Similarités : {[f'{s:.3f}' for s in sentence_scores]}")
    print()

# Moyenne globale
avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores)
print("="*80)
print(f"Faithfulness moyen (manuel) : {avg_faithfulness:.4f}")
print("="*80)

# Sauvegarde
output = Path("data/faithfulness_manual.json")
with open(output, "w", encoding="utf-8") as f:
    json.dump({
        "faithfulness_manual": avg_faithfulness,
        "method": "Similarité cosinus BAAI/bge-m3 entre phrases de la réponse et contexte",
        "details": [
            {"id": q["id"], "faithfulness": faithfulness_scores[i]}
            for i, q in enumerate(golden)
        ]
    }, f, indent=2, ensure_ascii=False)

print(f"\n✅ Résultats sauvegardés dans {output}")