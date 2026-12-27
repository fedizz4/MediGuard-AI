"""
Pytest configuration pour MediGuard AI — VRAIS tests via HTTP.
Utilise le backend FastAPI DÉJÀ LANCÉ sur le port 8000.
Nécessite :
  1. Docker tournant (Qdrant + PostgreSQL)
  2. Ollama tournant (ollama serve)
  3. Backend lancé : python -m uvicorn backend.main:app --port 8000
"""

import sys
import os
import pytest
import httpx

# Backend URL (doit être lancé manuellement avant les tests)
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")


@pytest.fixture(scope="session")
def backend_url():
    """Vérifie que le backend est accessible avant de lancer les tests."""
    print(f"[conftest] Backend URL : {BACKEND_URL}")
    try:
        response = httpx.get(f"{BACKEND_URL}/health", timeout=5.0)
        if response.status_code == 200:
            print("[conftest] ✅ Backend accessible")
        else:
            raise RuntimeError(f"Backend retourne {response.status_code}")
    except httpx.ConnectError:
        raise RuntimeError(
            f"Backend non accessible sur {BACKEND_URL}. "
            "Lance d'abord : cd backend && python -m uvicorn main:app --port 8000"
        )
    return BACKEND_URL


@pytest.fixture
def http_client(backend_url):
    """Client HTTP synchrone pour les tests."""
    with httpx.Client(base_url=backend_url, timeout=180.0) as client:
        yield client


@pytest.fixture
def http_stream_client(backend_url):
    """Client HTTP synchrone pour les tests de streaming."""
    with httpx.Client(base_url=backend_url, timeout=180.0) as client:
        yield client
