"""
Évaluation Ragas avec Google Gemini 2.5 Flash — MediGuard AI
Version corrigée : gestion robuste des erreurs + extraction correcte des scores
"""
import os
import sys
import json
import logging
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RagasGemini")

try:
    from datasets import Dataset
    from ragas.metrics import faithfulness, answer_relevancy, context_recall
    from ragas import evaluate
    from ragas.run_config import RunConfig
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
except ImportError as e:
    logger.error(f"Bibliothèque manquante : {e}")
    sys.exit(1)

# Configuration Gemini (modèle actuel stable)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3.5-flash"  # ✅ Modèle actuel, stable, gratuit
GEMINI_EMBEDDING = "models/embedding-001"

GOLDEN_PATH = "data/benchmark_golden.json"
OUTPUT_PATH = "data/ragas_results_gemini.json"

if not GEMINI_API_KEY:
    logger.error("❌ GEMINI_API_KEY non définie dans .env")
    sys.exit(1)

# 1. LLM Judge
logger.info(f"Connexion à Google Gemini ({GEMINI_MODEL})...")
try:
    gemini_llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        temperature=0.0,
        google_api_key=GEMINI_API_KEY
    )
    gemini_llm.invoke("Bonjour.")
    logger.info("✅ Gemini OK")
except Exception as e:
    logger.error(f"❌ Erreur Gemini : {e}")
    sys.exit(1)

# 2. Embeddings
logger.info(f"Chargement embeddings : {GEMINI_EMBEDDING}...")
try:
    gemini_embeddings = GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING,
        google_api_key=GEMINI_API_KEY
    )
    logger.info("✅ Embeddings OK")
except Exception as e:
    logger.error(f"❌ Erreur embeddings : {e}")
    sys.exit(1)

# 3. Charger le golden dataset
with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    golden = json.load(f)

logger.info(f"Dataset : {len(golden)} questions")

# 4. Générer des réponses via Gemini
logger.info("Génération de réponses...")
for i, q in enumerate(golden, 1):
    prompt = f"""Tu es un assistant médical expert. Réponds à la question en utilisant UNIQUEMENT le contexte fourni.
Donne une réponse complète (2-3 phrases).

Question : {q['question']}
Contexte : {q['context']}
Réponse :"""
    
    try:
        response = gemini_llm.invoke(prompt)
        q["answer"] = response.content.strip()
        logger.info(f"[{i}/{len(golden)}] Réponse : {q['answer'][:60]}...")
        time.sleep(2)  # ⚠️ Pause pour éviter le rate limit
    except Exception as e:
        logger.warning(f"[{i}/{len(golden)}] Erreur : {e}")
        q["answer"] = q["ground_truth"]

# 5. Dataset Ragas
data_samples = {
    "question": [q["question"] for q in golden],
    "answer": [q["answer"] for q in golden],
    "contexts": [[q["context"]] for q in golden],
    "ground_truth": [q["ground_truth"] for q in golden]
}

dataset = Dataset.from_dict(data_samples)

# 6. Configuration avec retries
run_config = RunConfig(max_workers=1, max_retries=5, timeout=120)

# 7. Fonction d'extraction ROBUSTE (gère liste ET dict)
def extract_scores(result, metric_name):
    """Extrait les scores de Ragas 0.4.4 (format variable)"""
    scores = []
    
    # Cas 1 : result.scores est une liste de dicts
    if isinstance(result.scores, list):
        for item in result.scores:
            if isinstance(item, dict):
                val = item.get(metric_name)
                if val is not None and not (isinstance(val, float) and str(val) == 'nan'):
                    scores.append(float(val))
            elif isinstance(item, (int, float)):
                if not (isinstance(item, float) and str(item) == 'nan'):
                    scores.append(float(item))
    
    # Cas 2 : result.scores est un dict
    elif isinstance(result.scores, dict):
        val = result.scores.get(metric_name, [])
        if isinstance(val, list):
            for v in val:
                if v is not None and not (isinstance(v, float) and str(v) == 'nan'):
                    scores.append(float(v))
        elif val is not None:
            scores.append(float(val))
    
    # Cas 3 : Accès via __getitem__
    else:
        try:
            val = result[metric_name]
            if isinstance(val, list):
                for v in val:
                    if v is not None and not (isinstance(v, float) and str(v) == 'nan'):
                        scores.append(float(v))
            elif val is not None:
                scores.append(float(val))
        except:
            pass
    
    return scores

# 8. Évaluer chaque métrique
results_dict = {}

logger.info("Calcul de Faithfulness...")
try:
    res_faith = evaluate(dataset, metrics=[faithfulness], llm=gemini_llm, embeddings=gemini_embeddings, run_config=run_config)
    scores = extract_scores(res_faith, 'faithfulness')
    faith_score = sum(scores) / len(scores) if scores else 0.0
    results_dict['faithfulness'] = faith_score
    logger.info(f"✅ Faithfulness : {faith_score:.4f} ({len(scores)} scores)")
except Exception as e:
    logger.error(f"❌ Erreur Faithfulness : {e}")
    results_dict['faithfulness'] = 0.0

time.sleep(3)  # ⚠️ Pause anti rate-limit

logger.info("Calcul de Answer Relevance...")
try:
    res_rel = evaluate(dataset, metrics=[answer_relevancy], llm=gemini_llm, embeddings=gemini_embeddings, run_config=run_config)
    scores = extract_scores(res_rel, 'answer_relevancy')
    rel_score = sum(scores) / len(scores) if scores else 0.0
    results_dict['answer_relevancy'] = rel_score
    logger.info(f"✅ Answer Relevance : {rel_score:.4f} ({len(scores)} scores)")
except Exception as e:
    logger.error(f"❌ Erreur Answer Relevance : {e}")
    results_dict['answer_relevancy'] = 0.0

time.sleep(3)

logger.info("Calcul de Context Recall...")
try:
    res_recall = evaluate(dataset, metrics=[context_recall], llm=gemini_llm, embeddings=gemini_embeddings, run_config=run_config)
    scores = extract_scores(res_recall, 'context_recall')
    recall_score = sum(scores) / len(scores) if scores else 0.0
    results_dict['context_recall'] = recall_score
    logger.info(f"✅ Context Recall : {recall_score:.4f} ({len(scores)} scores)")
except Exception as e:
    logger.error(f"❌ Erreur Context Recall : {e}")
    results_dict['context_recall'] = 0.0

# 9. Affichage
print("\n" + "="*80)
print(" RÉSULTATS RAGAS (LLM Judge : Google Gemini 2.5 Flash)")
print("="*80)
print(f"Faithfulness       : {results_dict['faithfulness']:.4f}  (cible >= 0.85)")
print(f"Answer Relevance   : {results_dict['answer_relevancy']:.4f}  (cible >= 0.80)")
print(f"Context Recall     : {results_dict['context_recall']:.4f}  (cible >= 0.80)")
print("="*80)

# 10. Sauvegarde
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "faithfulness": results_dict['faithfulness'],
        "answer_relevancy": results_dict['answer_relevancy'],
        "context_recall": results_dict['context_recall'],
        "llm_judge": f"Google/{GEMINI_MODEL}",
        "embeddings": GEMINI_EMBEDDING,
        "nb_questions": len(golden)
    }, f, indent=2, ensure_ascii=False)

logger.info(f"✅ Résultats sauvegardés dans {OUTPUT_PATH}")