# Fiche de Cadrage d'Ingénierie — Projet Fédérateur AI-BD_BI
## Spécification du Moteur RAG / Data Intelligent

### 1. Fiche d'Identité du Projet
**Nom du Projet :** `MediGuard AI — Assistant Médical pour Protocoles et Dossiers Patients`

**Membres de l'Équipe :**
- *Fadwa Zran — Rôle : Lead Data Engineer / Streaming Kafka*
- *Fedi Zran — Rôle : Lead Backend / RAG & MLOps*

**Lien du Dépôt GitHub :** `https://github.com/TON_USER/MediGuardAI`
**Branche de travail principale :** `main` (protégée)

### 2. Cadrage du Problème Métier ("Problem-First")

#### 2.1 Persona Cible & Contexte Opérationnel
**Utilisateur visé :** Médecin urgentiste ou chef de clinique en service d'urgence hospitalier.

**Point de douleur majeur (*Pain point*) :** 
Lors d'une prise en charge urgente (AVC, infarctus, tachycardie), le médecin doit :
1. Consulter l'historique complet du patient (antécédents, allergies, traitements en cours) dispersé dans plusieurs systèmes (Dossier Patient Informatisé, comptes-rendus PDF, résultats biologiques).
2. Retrouver instantanément le protocole HAS à jour correspondant à la pathologie.
3. Croiser ces deux sources en moins de 3 minutes pour prendre une décision thérapeutique.

Aujourd'hui, cette recherche manuelle prend 15 à 30 minutes et expose à des erreurs d'oubli (allergie non vue, contre-indication médicamenteuse manquée).

**Limite des approches classiques (Pourquoi l'IA générative ?) :**
- Une recherche Ctrl+F ou Elasticsearch échoue face aux **synonymes cliniques** (ex: "AVC" = "accident vasculaire cérébral" = "stroke" = "ischémie cérébrale").
- Les **abréviations médicales** (SSR, HTA, SpO2, INR) ne sont pas indexées sémantiquement.
- La **recherche lexicale pure** ne comprend pas qu'une question sur "tachycardie" doit remonter des protocoles parlant de "trouble du rythme cardiaque".
- Le **croisement patient + protocole** nécessite deux recherches séparées et une synthèse manuelle.

#### 2.2 Proposition de Valeur
Fournir une interface conversationnelle médicale qui, à partir d'une question naturelle (ex: "Patient de 68 ans avec tachycardie à 140 bpm, quels sont les protocoles HAS applicables ?"), **synthétise en streaming** :
- Les éléments pertinents du dossier patient anonymisé (antécédents, allergies).
- Les protocoles HAS officiels cités avec leur source exacte et score de confiance.
- Avec un score de fidélité (Faithfulness) ≥ 0.90 et une latence First-Token < 800 ms.

### 3. Données & Volumétrie

**Format des données sources :** `[x] PDF multi-colonnes` `[x] JSON/CSV` `[ ] Tables relationnelles SQL` `[x] Markdown` `[ ] Images/Scans`

**Volumétrie initiale (PoC S1-S3) :** 
- 1 000 patients synthétiques (Synthea CSV, ~7 Mo)
- 3 guides cliniques HAS (PDF, ~5 Mo)
- Total : ~1 200 chunks vectorisés

**Volumétrie cible en production :** 
- 100 000 patients (Synthea/Asclepius, ~2 Go)
- 10 000 protocoles HAS + StatPearls (PDF/JSON, ~15 Go)
- Total : ~2 000 000 chunks vectorisés

**Fréquence de mise à jour des données :** `[x] Batch quotidien` `[x] Temps réel / Streaming` `[ ] Statique`
- Batch quotidien : ingestion des nouveaux protocoles HAS et mises à jour de dossiers.
- Temps réel : streaming Kafka des alertes vitales et résultats biologiques.

### 4. Architecture Technique & Composants RAG

**Stratégie de Chunking :** `[x] Recursive Character` `[x] Semantic Chunking` `[ ] Parent-Document / Hierarchical`
- *Taille de chunk visée :* `512 tokens` | *Overlap :* `64 tokens`
- Chunking sémantique pour les protocoles HAS (respect des sections cliniques).

**Modèle d'Embeddings :** `BAAI/bge-m3` (Dimension: `1024`)
- Choisi pour son support multilingue (FR/EN) et ses performances sur le benchmark MTEB.

**Base Vectorielle retenue :** `[x] Qdrant` `[ ] Milvus` `[ ] pgvector`
- *Justification du choix :* Qdrant offre un filtrage par métadonnées à chaud ultra-rapide (ex: filtrage par spécialité médicale, date de validité du protocole), une API gRPC native, et une intégration Docker simple. Supporte la recherche hybride dense + sparse (BM25) nécessaire au retrieval médical.

**Reranker (Cross-Encoder) :** `BAAI/bge-reranker-large`
- Réordonne le Top-20 issu de la recherche hybride pour extraire le Top-5 cliniquement pertinent.

**LLM de Génération :** `Mistral-7B via vLLM local` (ou `GPT-4o-mini via API` en phase de test)
- Génération de la synthèse clinique avec citations sourcées.

### 5. Métriques Quantitatives & SLAs

| Métrique | Définition / Outil | Objectif Cible (KPI) |
|---|---|---|
| **Recall@10 (Retrieval)** | Présence du protocole de vérité dans le top-10 | ≥ 85% |
| **Faithfulness (Ragas)** | Absence d'hallucinations non sourcées | ≥ 0.90 / 1.00 |
| **Answer Relevance (Ragas)** | Adéquation directe à la question posée | ≥ 0.85 / 1.00 |
| **Latence First-Token (TTFT)** | Temps d'affichage du premier token en streaming | < 800 ms |
| **Latence E2E P95** | Temps total de complétion de la requête | < 3.5 s |

### 6. Gestion des Risques & Garde-fous

**Prévention des Hallucinations :** 
- Injection systématique de la directive : *"Si l'information n'est pas présente dans les extraits ci-dessus, répondez explicitement que le corpus ne permet pas de conclure."*
- **Confidence Gate** : blocage automatique si le score du Cross-Encoder est < 0.65.
- **Citations obligatoires** : chaque affirmation clinique doit référencer [Protocole HAS | Page].

**Protection des Secrets & PII :** 
- Anonymisation irréversible des données patients (noms, NSS, adresses) via Presidio/Regex avant toute indexation.
- Utilisation exclusive de variables d'environnement étanches via `.env` (aucun token dans le code source).
- Détection PII sur les prompts entrants pour empêcher l'injection de données sensibles.

**Isolation Réseau :** 
- Base vectorielle (Qdrant) et base PostgreSQL confinées dans un réseau Docker interne privé.
- Authentification JWT et cloisonnement par rôle hospitalier (RBAC) pour l'API.