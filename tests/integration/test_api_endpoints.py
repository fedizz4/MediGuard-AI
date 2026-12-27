"""
VRAIS tests d'intégration pour MediGuard AI via requêtes HTTP réelles.
Appelle le VRAI pipeline RAG (Qdrant + BM25 + Cross-Encoder + Ollama/Mistral).
Nécessite : Backend lancé sur le port 8000 + Docker + Ollama.
"""

import json
import pytest
import httpx


def test_health_check_endpoint(http_client: httpx.Client):
    """Health check doit retourner 200 avec tous les services healthy."""
    response = http_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "postgresql" in data["services"]
    assert "qdrant" in data["services"]


def test_sync_chat_endpoint_avc(http_client: httpx.Client):
    """VRAI TEST : question AVC doit retourner une réponse médicale sourcée."""
    payload = {"prompt": "Quel est le protocole de thrombolyse pour un AVC ischémique ?", "top_k": 3}
    response = http_client.post("/api/v1/chat/sync", json=payload)
    assert response.status_code == 200
    data = response.json()

    # Vérifier que la réponse contient des mots-clés médicaux AVC
    assert len(data["response"]) > 0, "La réponse ne doit pas être vide"
    response_lower = data["response"].lower()
    assert "thrombolyse" in response_lower or "avc" in response_lower or "ischémique" in response_lower, (
        f"La réponse doit mentionner la thrombolyse ou l'AVC. Reçu: {data['response'][:200]}"
    )

    # Vérifier que les citations sont présentes
    assert len(data["citations"]) > 0, "Il doit y avoir au moins une citation"
    assert data["latency_ms"] > 0, "La latence doit être positive"


def test_chat_invalid_payload_triggers_422(http_client: httpx.Client):
    """Payload invalide doit retourner 422 Unprocessable Entity."""
    payload = {
        "prompt": "   ",  # invalide : vide
        "top_k": 50,  # invalide : > 20
    }
    response = http_client.post("/api/v1/chat/sync", json=payload)
    assert response.status_code == 422


def test_chat_stream_protocol_avc(http_client: httpx.Client):
    """VRAI TEST : streaming SSE doit retourner les événements lifecycle."""
    payload = {"prompt": "Quels sont les signes d'alerte d'un AVC ?", "top_k": 5}
    with http_client.stream("POST", "/api/v1/chat/stream", json=payload) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

        received_types = []
        for line in response.iter_lines():
            if line.startswith("data:"):
                raw_json = line.replace("data:", "").strip()
                if raw_json:
                    packet = json.loads(raw_json)
                    received_types.append(packet.get("type"))

        # Vérifier les événements SSE lifecycle
        assert "status" in received_types, f"Événement 'status' manquant. Reçu: {received_types}"
        assert "sources" in received_types, f"Événement 'sources' manquant. Reçu: {received_types}"
        assert "token" in received_types, f"Événement 'token' manquant. Reçu: {received_types}"
        assert "done" in received_types, f"Événement 'done' manquant. Reçu: {received_types}"


def test_anti_hallucination_cancer(http_client: httpx.Client):
    """VRAI TEST : question hors périmètre doit refuser de répondre."""
    payload = {"prompt": "Quel est le traitement du cancer du poumon ?", "top_k": 5}
    response = http_client.post("/api/v1/chat/sync", json=payload)
    assert response.status_code == 200
    data = response.json()

    # Le LLM doit refuser de répondre (anti-hallucination)
    response_lower = data["response"].lower()
    assert "pas cette information" in response_lower or "n'ai pas" in response_lower, (
        f"Le LLM doit refuser de répondre hors périmètre. Reçu: {data['response'][:200]}"
    )
