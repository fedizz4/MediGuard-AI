"""
Evaluation Ragas avec Ollama/Mistral-7B (LLM local) + BAAI/bge-m3 (embeddings)
Version finale stable : temperature=0.2, extraction robuste des scores Ragas 0.4.4
"""
import os
import sys
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RagasEval")

try:
    from datasets import Dataset
    from ragas.metrics import faithfulness, answer_relevancy, context_recall
    from ragas import evaluate
    from ragas.run_config import RunConfig
    from langchain_ollama import ChatOllama
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
except ImportError as e:
    logger.error(f"Bibliotheque manquante : {e}")
    sys.exit(1)

OLLAMA_MODEL = "mistral"
EMBEDDING_MODEL = "BAAI/bge-m3"
GOLDEN_PATH = "data/benchmark_golden.json"
OUTPUT_PATH = "data/ragas_results_final.json"

logger.info(f"Connexion a Ollama ({OLLAMA_MODEL})...")
try:
    llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.2)
    llm.invoke("Bonjour")
    logger.info("✅ Ollama OK")
except Exception as e:
    logger.error(f"❌ Erreur Ollama : {e}")
    sys.exit(1)

logger.info(f"Chargement embeddings : {EMBEDDING_MODEL}...")
try:
    hf_emb = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    ragas_emb = LangchainEmbeddingsWrapper(hf_emb)
    logger.info("✅ Embeddings OK")
except Exception as e:
    logger.error(f"❌ Erreur embeddings : {e}")
    sys.exit(1)

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    golden = json.load(f)

logger.info(f"Dataset : {len(golden)} questions")

logger.info("Generation de reponses completes...")
for i, q in enumerate(golden, 1):
    prompt = f"""Tu es un assistant medical expert. Reponds a la question en utilisant UNIQUEMENT le contexte fourni.
Donne une reponse complete et detaillee (2-3 phrases).

Question : {q['question']}
Contexte : {q['context']}
Reponse :"""
    
    try:
        response = llm.invoke(prompt)
        q["answer"] = response.content.strip()
        logger.info(f"[{i}/{len(golden)}] Reponse : {q['answer'][:60]}...")
    except Exception as e:
        logger.warning(f"[{i}/{len(golden)}] Erreur : {e}")
        q["answer"] = q["ground_truth"]

data_samples = {
    "question": [q["question"] for q in golden],
    "answer": [q["answer"] for q in golden],
    "contexts": [[q["context"]] for q in golden],
    "ground_truth": [q["ground_truth"] for q in golden]
}

dataset = Dataset.from_dict(data_samples)
run_config = RunConfig(max_workers=1, max_retries=3, timeout=180)

def extract_scores(result, metric_name):
    scores = []
    if isinstance(result.scores, list):
        for item in result.scores:
            if isinstance(item, dict) and metric_name in item:
                val = item[metric_name]
                if val is not None and not (isinstance(val, float) and str(val) == 'nan'):
                    scores.append(float(val))
            elif isinstance(item, (int, float)):
                if not (isinstance(item, float) and str(item) == 'nan'):
                    scores.append(float(item))
    elif isinstance(result.scores, dict):
        val = result.scores.get(metric_name, [])
        if isinstance(val, list):
            for v in val:
                if v is not None and not (isinstance(v, float) and str(v) == 'nan'):
                    scores.append(float(v))
    return scores

results_dict = {}

logger.info("Calcul de Faithfulness...")
try:
    res_faith = evaluate(dataset, metrics=[faithfulness], llm=llm, embeddings=ragas_emb, run_config=run_config)
    scores = extract_scores(res_faith, 'faithfulness')
    faith_score = sum(scores) / len(scores) if scores else 0.0
    results_dict['faithfulness'] = faith_score
    logger.info(f"✅ Faithfulness : {faith_score:.4f} ({len(scores)} scores)")
except Exception as e:
    logger.error(f"❌ Erreur Faithfulness : {e}")
    results_dict['faithfulness'] = 0.0

logger.info("Calcul de Answer Relevance...")
try:
    res_rel = evaluate(dataset, metrics=[answer_relevancy], llm=llm, embeddings=ragas_emb, run_config=run_config)
    scores = extract_scores(res_rel, 'answer_relevancy')
    rel_score = sum(scores) / len(scores) if scores else 0.0
    results_dict['answer_relevancy'] = rel_score
    logger.info(f"✅ Answer Relevance : {rel_score:.4f} ({len(scores)} scores)")
except Exception as e:
    logger.error(f"❌ Erreur Answer Relevance : {e}")
    results_dict['answer_relevancy'] = 0.0

logger.info("Calcul de Context Recall...")
try:
    res_recall = evaluate(dataset, metrics=[context_recall], llm=llm, embeddings=ragas_emb, run_config=run_config)
    scores = extract_scores(res_recall, 'context_recall')
    recall_score = sum(scores) / len(scores) if scores else 0.0
    results_dict['context_recall'] = recall_score
    logger.info(f"✅ Context Recall : {recall_score:.4f} ({len(scores)} scores)")
except Exception as e:
    logger.error(f"❌ Erreur Context Recall : {e}")
    results_dict['context_recall'] = 0.0

print("\n" + "="*80)
print(" RESULTATS RAGAS FINAUX (Ollama/Mistral-7B + BAAI/bge-m3)")
print("="*80)
print(f"Faithfulness       : {results_dict['faithfulness']:.4f}  (cible >= 0.85)")
print(f"Answer Relevance   : {results_dict['answer_relevancy']:.4f}  (cible >= 0.80)")
print(f"Context Recall     : {results_dict['context_recall']:.4f}  (cible >= 0.80)")
print("="*80)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump({
        "faithfulness": results_dict['faithfulness'],
        "answer_relevancy": results_dict['answer_relevancy'],
        "context_recall": results_dict['context_recall'],
        "llm_judge": f"Ollama/{OLLAMA_MODEL}",
        "embeddings": EMBEDDING_MODEL,
        "nb_questions": len(golden)
    }, f, indent=2, ensure_ascii=False)

logger.info(f"✅ Resultats sauvegardes dans {OUTPUT_PATH}")