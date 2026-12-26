"""
Génération de réponses complètes via Ollama/Mistral pour le golden dataset.
Remplace les ground_truth courts par des réponses naturelles complètes.
"""
import json
import logging
from pathlib import Path
from langchain_ollama import ChatOllama

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AnswerGenerator")

OLLAMA_MODEL = "mistral"
GOLDEN_PATH = "data/benchmark_golden.json"
OUTPUT_PATH = "data/benchmark_golden_with_answers.json"

logger.info(f"Connexion à Ollama ({OLLAMA_MODEL})...")
llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.2)

with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
    golden = json.load(f)

logger.info(f"Chargement de {len(golden)} questions...")

for i, q in enumerate(golden, 1):
    logger.info(f"[{i}/{len(golden)}] Génération réponse pour : {q['question'][:50]}...")
    
    prompt = f"""Tu es un assistant médical expert. Réponds à la question suivante en utilisant UNIQUEMENT le contexte fourni.
Donne une réponse complète, naturelle et détaillée (2-3 phrases).

Question : {q['question']}

Contexte : {q['context']}

Réponse :"""
    
    try:
        response = llm.invoke(prompt)
        q["answer"] = response.content.strip()
        logger.info(f"  Réponse générée : {q['answer'][:80]}...")
    except Exception as e:
        logger.error(f"  Erreur : {e}")
        q["answer"] = q["ground_truth"]

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(golden, f, indent=2, ensure_ascii=False)

logger.info(f"Dataset sauvegardé dans {OUTPUT_PATH}")