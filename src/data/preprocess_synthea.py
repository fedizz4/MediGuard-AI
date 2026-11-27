import pandas as pd
import json
import re
from pathlib import Path

# Chemins des fichiers
RAW_DIR = Path("data/raw/synthea/csv")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(exist_ok=True)

print("📖 Chargement des données Synthea brutes...")
# On charge les patients et les conditions médicales pour créer un "compte-rendu" réaliste
df_patients = pd.read_csv(RAW_DIR / "patients.csv")
df_conditions = pd.read_csv(RAW_DIR / "conditions.csv")

# On garde seulement les 50 premiers patients pour que le test soit rapide (Hello World)
df_patients = df_patients.head(50)

print("🔒 Anonymisation des données PII (Protection des Identités)...")
def mask_pii(row):
    # On remplace les vraies valeurs par des balises [REDACTED]
    return {
        "patient_id": str(row["Id"]),
        "nom": "[REDACTED_NOM]",
        "prenom": "[REDACTED_PRENOM]",
        "nss": "[REDACTED_SSN]",
        "date_naissance": str(row["BIRTHDATE"]),
        "ville": "[REDACTED_VILLE]"
    }

print("🧩 Création des chunks (paragraphes) pour le RAG...")
chunks = []
for index, row in df_patients.iterrows():
    # 1. On anonymise la ligne
    anon = mask_pii(row)
    
    # 2. On trouve une condition médicale pour ce patient (pour donner du contexte au RAG)
    patient_conditions = df_conditions[df_conditions["PATIENT"] == row["Id"]]
    if not patient_conditions.empty:
        # On prend la première condition trouvée
        condition_desc = patient_conditions.iloc[0]["DESCRIPTION"]
    else:
        condition_desc = "Bilan de santé standard"

    # 3. On rédige un "compte-rendu" synthétique en français
    compte_rendu = (
        f"Compte-rendu d'hospitalisation. "
        f"Patient {anon['prenom']} {anon['nom']}, né(e) le {anon['date_naissance']}, "
        f"Numéro de Sécurité Sociale : {anon['nss']}. "
        f"Ville de résidence : {anon['ville']}. "
        f"Diagnostic principal : {condition_desc}."
    )

    # 4. On crée le chunk final au format JSON (idéal pour Qdrant)
    chunk = {
        "id": f"chunk_{anon['patient_id']}",
        "content": compte_rendu,
        "metadata": {
            "source": "synthea_patients",
            "patient_id": anon['patient_id'],
            "date_naissance": anon['date_naissance']
        }
    }
    chunks.append(chunk)

# 5. Sauvegarde en format JSONL (JSON Lines, le standard pour l'ingestion IA)
output_file = PROCESSED_DIR / "chunks.jsonl"
with open(output_file, "w", encoding="utf-8") as f:
    for chunk in chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print(f"\n✅ SUCCÈS ! {len(chunks)} chunks générés et sauvegardés dans :")
print(f"   -> {output_file}")
print("\n🔍 Aperçu du premier chunk anonymisé :")
print(chunks[0]["content"])