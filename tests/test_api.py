"""
Tests automatiques de l'API FastAPI
====================================
Ces tests sont lancés automatiquement par GitHub Actions
à chaque git push.

Lancer manuellement :
    pip install pytest httpx
    pytest tests/test_api.py -v
"""

import pytest
from fastapi.testclient import TestClient
import sys
import os

# Ajouter le dossier parent au path pour importer main.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app

client = TestClient(app)


# ══════════════════════════════════════════════════════════════
# TEST 1 — L'API est bien démarrée
# ══════════════════════════════════════════════════════════════
def test_accueil():
    """Vérifie que l'API répond sur /"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    print("✅ Test accueil OK")


# ══════════════════════════════════════════════════════════════
# TEST 2 — Le modèle est bien chargé
# ══════════════════════════════════════════════════════════════
def test_health():
    """Vérifie que le modèle est chargé et le seuil calculé"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["features"] == 9
    assert data["seuil_actuel"] > 0
    print(f"✅ Test health OK — seuil={data['seuil_actuel']}")


# ══════════════════════════════════════════════════════════════
# TEST 3 — Le seuil est accessible
# ══════════════════════════════════════════════════════════════
def test_seuil():
    """Vérifie que le seuil est bien retourné"""
    response = client.get("/seuil")
    assert response.status_code == 200
    data = response.json()
    assert "seuil" in data
    assert data["seuil"] > 0
    print(f"✅ Test seuil OK — seuil={data['seuil']}")


# ══════════════════════════════════════════════════════════════
# TEST 4 — Transaction NORMALE détectée comme normale
# ══════════════════════════════════════════════════════════════
def test_transaction_normale():
    """
    Une transaction normale doit retourner anomalie=False
    200 DT, Guichet, 10h = comportement normal
    """
    response = client.post("/predict", json={
        "montant": 200.0,
        "type_operation": "Versement",
        "canal": "Guichet",
        "heure": 10,
        "jour_semaine": 1
    })
    assert response.status_code == 200
    data = response.json()
    assert data["anomalie"] == False
    assert data["score"] < data["seuil"]
    print(f"✅ Test normale OK — score={data['score']} < seuil={data['seuil']}")


# ══════════════════════════════════════════════════════════════
# TEST 5 — Transaction SUSPECTE détectée comme anomalie
# ══════════════════════════════════════════════════════════════
def test_transaction_suspecte():
    """
    Une transaction suspecte doit retourner anomalie=True
    50000 DT, GAB, 23h = Retrait Hors-Norme (scénario 3)
    """
    response = client.post("/predict", json={
        "montant": 50000.0,
        "type_operation": "Retrait",
        "canal": "GAB",
        "heure": 23,
        "jour_semaine": 4
    })
    assert response.status_code == 200
    data = response.json()
    assert data["anomalie"] == True
    assert data["score"] > data["seuil"]
    print(f"✅ Test suspecte OK — score={data['score']} > seuil={data['seuil']}")


# ══════════════════════════════════════════════════════════════
# TEST 6 — Validation des données incorrectes
# ══════════════════════════════════════════════════════════════
def test_donnees_invalides():
    """
    Des données invalides doivent retourner une erreur 422
    heure=99 est invalide (doit être entre 0 et 23)
    """
    response = client.post("/predict", json={
        "montant": 200.0,
        "type_operation": "Versement",
        "canal": "Guichet",
        "heure": 99,        # invalide !
        "jour_semaine": 1
    })
    assert response.status_code == 422
    print("✅ Test validation OK — erreur 422 bien retournée")


# ══════════════════════════════════════════════════════════════
# TEST 7 — La réponse contient tous les champs attendus
# ══════════════════════════════════════════════════════════════
def test_structure_reponse():
    """Vérifie que la réponse contient tous les champs"""
    response = client.post("/predict", json={
        "montant": 500.0,
        "type_operation": "Virement",
        "canal": "Web",
        "heure": 14,
        "jour_semaine": 2
    })
    assert response.status_code == 200
    data = response.json()

    # Vérifier tous les champs obligatoires
    assert "anomalie" in data
    assert "score" in data
    assert "seuil" in data
    assert "alerte" in data
    assert "detail" in data

    # Vérifier le détail
    assert "montant" in data["detail"]
    assert "ratio_seuil" in data["detail"]
    print("✅ Test structure OK — tous les champs présents")
