import re
import json
from pathlib import Path
from pypdf import PdfReader

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(exist_ok=True)

def mask_pii(text):
    """Simulation de Presidio avec des Regex pour le PoC (Masquage PII)"""
    # Masquage des numéros de téléphone (format FR approximatif)
    text = re.sub(r'\b0[1-9](?:[ -]?\d{2}){4}\b', '[REDACTED_PHONE]', text)
    # Masquage des emails
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[REDACTED_EMAIL]', text)
    # Masquage des numéros de sécurité sociale (15 chiffres avec espaces)
    text = re.sub(r'\b\d\s?\d{2}\s?\d{2}\s?\d{2}\s?\d{3}\s?\d{3}\s?\d{2}\b', '[REDACTED_SSN]', text)
    return text

def chunk_text(text, chunk_size=800):
    """Découpage sémantique simplifié (par paragraphes)"""
    paragraphs = text.split('\n')
    chunks = []
    current_chunk = ""
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += para + " "
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para + " "
            
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
        
    return chunks

print("📖 Extraction et traitement des guides HAS (PDF)...")
pdf_files = list(RAW_DIR.glob("*.pdf"))
all_chunks = []

for pdf_path in pdf_files:
    print(f"  -> Traitement de {pdf_path.name}...")
    try:
        reader = PdfReader(pdf_path)
        full_text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                full_text += extracted + "\n"
        
        # 1. Masquage PII sur le texte extrait
        clean_text = mask_pii(full_text)
        
        # 2. Chunking sémantique
        chunks = chunk_text(clean_text, chunk_size=800)
        
        for i, chunk in enumerate(chunks):
            if len(chunk) > 100:  # Ignorer les fragments trop petits
                all_chunks.append({
                    "id": f"has_{pdf_path.stem}_chunk_{i}",
                    "content": chunk,
                    "metadata": {
                        "source": "has_protocol",
                        "document": pdf_path.name,
                        "chunk_index": i
                    }
                })
        print(f"     ✅ {len(chunks)} chunks générés.")
    except Exception as e:
        print(f"     ⚠️ Erreur lors de la lecture du PDF : {e}")

# 3. Sauvegarde en JSONL
output_file = PROCESSED_DIR / "has_chunks.jsonl"
with open(output_file, "w", encoding="utf-8") as f:
    for chunk in all_chunks:
        f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print(f"\n🎉 SUCCÈS ! {len(all_chunks)} chunks de guides HAS sauvegardés dans :")
print(f"   -> {output_file}")