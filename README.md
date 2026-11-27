# 🏥 MediGuard AI — Assistant Médical Intelligent

> Projet Fédérateur M2 AI-BD_BI — Système RAG Hybride & Big Data Streaming pour l'aide à la décision clinique.

## 🎯 Vision

MediGuard AI est une plateforme d'aide à la décision clinique permettant aux médecins d'interroger simultanément :
- **Les dossiers patients** (anonymisés) pour retrouver antécédents, allergies et traitements.
- **Les protocoles médicaux officiels** (HAS, StatPearls) pour obtenir des recommandations thérapeutiques sourcées.

Le système combine un **pipeline Big Data distribué** (Apache Spark, Kafka, Hive) pour l'ingestion et l'anonymisation, avec un **moteur RAG industriel** (Qdrant, Cross-Encoder, FastAPI) pour la recherche sémantique en temps réel.

## 🏗️ Architecture Technique
┌─────────────────────────────────────────────────────────────────┐
│ FRONTEND (React/Next.js) │
│ ChatWindow (streaming SSE) + SourceDrawer (citations) │
└──────────────────────────────┬──────────────────────────────────┘
│ SSE Stream
┌──────────────────────────────▼──────────────────────────────────┐
│ BACKEND (FastAPI + Pydantic v2) │
│ /api/v1/chat/stream + Garde-fous (PII, Confidence Gate) │
└──┬───────────────────────────────────────────────────────────┬──┘
│ │
┌──▼──────────────────────┐ ┌───────────────▼──┐
│ RAG ENGINE (Hybride) │ │ PostgreSQL 16 │
│ • Dense (BAAI/bge-m3) │ │ (Sessions, │
│ • Sparse (BM25) │ │ Audit logs) │
│ • RRF Fusion │ └──────────────────┘
│ • Cross-Encoder Rerank │
└──────────┬──────────────┘
│
┌──────────▼──────────────┐ ┌──────────────────┐
│ Qdrant (Vector DB) │◄───────────────────│ Apache Kafka │
│ 1024 dim, HNSW, Cosine │ Ingestion temps │ (Alertes vitales│
│ Filtrage métadonnées │ réel │ IoT, HL7) │
└─────────────────────────┘ └────────┬─────────┘
│
┌───────────────────────────────────────────────────────▼─────────┐
│ PIPELINE BIG DATA (Apache Spark / Hive) │
│ • Anonymisation PII (Presidio/Regex) → [REDACTED] │
│ • Semantic Chunking (512 tokens, overlap 64) │
│ • Stockage colonnaire Parquet dans Hive │
└─────────────────────────────────────────────────────────────────┘

## 📊 Données & Métriques

| Composant | Valeur |
|---|---|
| **Datasets** | Synthea (1 000 patients CSV), HAS (3 guides PDF), StatPearls (à venir) |
| **Modèle Embeddings** | BAAI/bge-m3 (1024 dimensions, multilingue FR/EN) |
| **Base Vectorielle** | Qdrant (HNSW, distance Cosine) |
| **Reranker** | BAAI/bge-reranker-large (Cross-Encoder) |
| **Faithfulness (Ragas)** | ≥ 0.90 (cible) |
| **Latence First-Token** | < 800 ms (cible) |

## 🚀 Démarrage Rapide

### Prérequis
- Python 3.11+
- Docker Desktop
- Git

### Installation
```bash
# 1. Cloner le dépôt
git clone https://github.com/TON_USER/MediGuardAI.git
cd MediGuardAI

# 2. Configurer les variables d'environnement
cp .env.example .env
# Éditer .env avec vos valeurs

# 3. Lancer l'infrastructure Docker
docker compose up -d

# 4. Vérifier Qdrant
# Ouvrir http://localhost:6333/dashboard

# 5. Télécharger les données
python scripts/download_official_data.py

# 6. Anonymiser et chunker
python src/data/preprocess_synthea.py
python src/data/extract_pdf_pii.py

# 7. Indexer dans Qdrant
python src/ai/ingest_all.py

# 8. Tester la recherche
python src/ai/ingest_all.py  # (inclut un test de recherche)

Streaming Temps Réel (Kafka)
# Simuler une alerte vitale
python src/streaming/simulate_alert.py

# Écouter et répondre automatiquement
python src/streaming/consume_alert.py
```

📁 Structure du Projet

MediGuardAI/
├── src/
│   ├── ai/              # Pipeline RAG (ingestion, recherche)
│   ├── data/            # Anonymisation, extraction PDF, chunking
│   └── streaming/       # Kafka producer/consumer
├── scripts/             # Téléchargement des données
├── data/
│   ├── raw/             # Données brutes (ignoré par Git)
│   └── processed/       # Chunks JSONL (ignoré par Git)
├── docs/                # Documentation
├── docker-compose.yml   # Infrastructure locale
├── .env.example         # Template des variables d'environnement
├── fiche_cadrage_projet.md
└── matrice_moscow_backlog.md

🧪 Tests & Qualité

# Linting
ruff check .

# Tests unitaires
pytest -v

# Couverture
pytest --cov=src --cov-report=html

👥 Équipe
Fadwa Zran — Lead Data Engineer / Streaming Kafka
Fedi Zran — Lead Backend / RAG & MLOps

📄 Licence

Projet académique — ING BD-AI — Polytech INTL