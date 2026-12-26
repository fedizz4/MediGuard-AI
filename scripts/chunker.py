"""
Chunker récursif avec overlap — MediGuard AI
Conforme au template officiel : chunk_size=512, overlap=64
"""
import re
from typing import List


def chunk_text_recursive(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    separators: List[str] = None
) -> List[str]:
    """
    Découpage récursif par séparateurs hiérarchiques.
    Ordre de priorité : \n\n > \n > . > espace
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]
    
    # Cas de base : le texte tient dans un chunk
    if len(text) <= chunk_size:
        return [text.strip()]
    
    # Essayer chaque séparateur du plus grossier au plus fin
    for sep in separators:
        parts = text.split(sep)
        if len(parts) > 1:
            # Reconstruire les chunks avec overlap
            chunks = []
            current_chunk = ""
            
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                
                # Ajouter le séparateur si ce n'est pas le premier
                if current_chunk:
                    candidate = current_chunk + sep + part
                else:
                    candidate = part
                
                if len(candidate) <= chunk_size:
                    current_chunk = candidate
                else:
                    # Sauvegarder le chunk actuel
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    
                    # Gérer l'overlap : prendre les derniers caractères
                    if overlap > 0 and current_chunk:
                        # Prendre les derniers 'overlap' caractères du chunk précédent
                        overlap_text = current_chunk[-overlap:]
                        # Trouver le dernier séparateur dans l'overlap pour ne pas couper un mot
                        for s in separators:
                            last_sep = overlap_text.rfind(s)
                            if last_sep > 0:
                                overlap_text = overlap_text[last_sep + len(s):]
                                break
                        current_chunk = overlap_text + sep + part
                    else:
                        current_chunk = part
            
            # Ajouter le dernier chunk
            if current_chunk:
                chunks.append(current_chunk.strip())
            
            # Si on a produit des chunks, on arrête la récursion
            if chunks:
                return chunks
    
    # Fallback : découpage par taille fixe si aucun séparateur ne fonctionne
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size - overlap)]


def chunk_text_with_metadata(
    text: str,
    source: str,
    source_type: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64
) -> List[dict]:
    """Chunking avec métadonnées riches pour Qdrant."""
    chunks = chunk_text_recursive(text, chunk_size, overlap)
    
    result = []
    for i, chunk in enumerate(chunks):
        result.append({
            "doc_id": doc_id,
            "source": source,
            "source_type": source_type,
            "chunk_index": i,
            "content": chunk,
            "char_count": len(chunk)
        })
    
    return result


if __name__ == "__main__":
    # Test rapide
    test_text = "Premier paragraphe.\n\nDeuxième paragraphe.\n\nTroisième paragraphe."
    chunks = chunk_text_recursive(test_text, chunk_size=50, overlap=10)
    print(f"Nombre de chunks : {len(chunks)}")
    for i, c in enumerate(chunks):
        print(f"[{i}] ({len(c)} chars) : {c[:50]}...")