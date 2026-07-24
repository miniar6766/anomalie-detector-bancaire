"""
Étape 6 : API FastAPI — Détection d'Anomalies Bancaires
========================================================
Expose le modèle Autoencoder PyTorch via une API HTTP.

Endpoints :
  GET  /          → Status de l'API
  GET  /health    → Santé du modèle
  POST /predict   → Prédire si une transaction est une anomalie
  GET  /seuil     → Consulter le seuil actuel
"""

import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal

# ── Chemins des fichiers ──────────────────────────────────────────────────────
MODEL_PATH  = "autoencoder_model.pth"
SCALER_PATH = "scaler.pkl"
DB_PATH     = "banking_transactions.db"

# ── Architecture Autoencoder (identique à train_autoencoder.py) ───────────────
class Autoencoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, 16),        nn.ReLU(),
            nn.Linear(16, 8),         nn.ReLU()
        )
        self.decodeur = nn.Sequential(
            nn.Linear(8, 16),          nn.ReLU(),
            nn.Linear(16, 32),         nn.ReLU(),
            nn.Linear(32, input_dim),  nn.Sigmoid()
        )

    def forward(self, x):
        return self.decodeur(self.encodeur(x))


# ── Chargement du modèle au démarrage ────────────────────────────────────────
def charger_modele():
    """Charge le modèle PyTorch et le scaler une seule fois."""
    try:
        ckpt = torch.load(MODEL_PATH, map_location="cpu")
        input_dim   = ckpt["input_dim"]
        feature_cols = ckpt["feature_cols"]

        model = Autoencoder(input_dim)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)

        # Calculer le seuil depuis les données normales
        import sqlite3
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql("SELECT * FROM transactions WHERE is_anomalie = 0", conn)
        conn.close()

        df["date_heure"]   = pd.to_datetime(df["date_heure"])
        df["heure"]        = df["date_heure"].dt.hour
        df["jour_semaine"] = df["date_heure"].dt.dayofweek
        df = pd.get_dummies(df, columns=["type_operation", "canal"], dtype=float)

        X_normal = scaler.transform(df[feature_cols])
        with torch.no_grad():
            t     = torch.tensor(X_normal, dtype=torch.float32)
            recon = model(t).numpy()
        errors_normal = np.mean((X_normal - recon) ** 2, axis=1)
        seuil = float(np.percentile(errors_normal, 95))

        print(f"✅ Modèle chargé      : {input_dim} features")
        print(f"✅ Seuil calculé      : {seuil:.6f}")
        print(f"✅ Features attendues : {feature_cols}")

        return model, scaler, feature_cols, seuil

    except Exception as e:
        print(f"❌ Erreur chargement modèle : {e}")
        raise e


# ── Chargement au démarrage ───────────────────────────────────────────────────
model, scaler, feature_cols, SEUIL = charger_modele()

# ── Application FastAPI ───────────────────────────────────────────────────────
app = FastAPI(
    title="🏦 API Détection d'Anomalies Bancaires",
    description="Autoencoder PyTorch — Détecte les transactions suspectes",
    version="1.0.0"
)


# ── Schéma d'entrée ───────────────────────────────────────────────────────────
class Transaction(BaseModel):
    montant: float = Field(..., example=50000.0, description="Montant en DT")
    type_operation: Literal["Retrait", "Versement", "Virement"] = Field(
        ..., example="Retrait", description="Type d'opération"
    )
    canal: Literal["Guichet", "GAB", "Web"] = Field(
        ..., example="GAB", description="Canal de la transaction"
    )
    heure: int = Field(..., ge=0, le=23, example=23, description="Heure (0-23)")
    jour_semaine: int = Field(..., ge=0, le=6, example=4, description="Jour semaine (0=Lundi, 6=Dimanche)")


# ── Schéma de sortie ──────────────────────────────────────────────────────────
class ResultatPrediction(BaseModel):
    anomalie: bool
    score: float
    seuil: float
    alerte: str
    detail: dict


# ── Fonction de préparation des features ─────────────────────────────────────
def preparer_transaction(transaction: Transaction) -> np.ndarray:
    """
    Transforme une transaction en vecteur de features,
    exactement comme dans train_autoencoder.py.
    """
    # Créer un DataFrame avec une seule ligne
    data = {
        "montant":        [transaction.montant],
        "heure":          [transaction.heure],
        "jour_semaine":   [transaction.jour_semaine],
        "type_operation": [transaction.type_operation],
        "canal":          [transaction.canal],
    }
    df = pd.DataFrame(data)

    # One-Hot Encoding (même logique que train_autoencoder.py)
    df = pd.get_dummies(df, columns=["type_operation", "canal"], dtype=float)

    # Ajouter les colonnes manquantes avec 0 (pour correspondre aux features du modèle)
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    # Garder uniquement les colonnes du modèle, dans le bon ordre
    df = df[feature_cols]

    # Normalisation MinMaxScaler
    X = scaler.transform(df)

    return X


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

# ── GET / — Page d'accueil ────────────────────────────────────────────────────
@app.get("/")
def accueil():
    return {
        "message": "🏦 API Détection d'Anomalies Bancaires",
        "status":  "opérationnelle",
        "endpoints": {
            "POST /predict": "Analyser une transaction",
            "GET  /health":  "Vérifier l'état du modèle",
            "GET  /seuil":   "Consulter le seuil actuel",
            "GET  /docs":    "Documentation interactive"
        }
    }


# ── GET /health — Santé du modèle ────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":         "ok",
        "modele":         "Autoencoder PyTorch",
        "features":       len(feature_cols),
        "seuil_actuel":   round(SEUIL, 6),
    }


# ── GET /seuil — Consulter le seuil ──────────────────────────────────────────
@app.get("/seuil")
def get_seuil():
    return {
        "seuil":       round(SEUIL, 6),
        "description": "95e percentile des erreurs de reconstruction sur données normales",
        "logique":     "score > seuil → anomalie détectée"
    }


# ── POST /predict — Prédiction principale ────────────────────────────────────
@app.post("/predict", response_model=ResultatPrediction)
def predict(transaction: Transaction):
    """
    Analyse une transaction bancaire et retourne :
    - anomalie : True si suspecte, False sinon
    - score    : erreur de reconstruction MSE
    - seuil    : valeur de référence
    - alerte   : message lisible
    """
    try:
        # 1. Préparer les features
        X = preparer_transaction(transaction)

        # 2. Passer dans le modèle
        with torch.no_grad():
            t     = torch.tensor(X, dtype=torch.float32)
            recon = model(t).numpy()

        # 3. Calcul de l'erreur de reconstruction (MSE)
        score = float(np.mean((X - recon) ** 2))

        # 4. Décision : anomalie ou normal ?
        est_anomalie = score > SEUIL

        # 5. Message d'alerte
        if est_anomalie:
            alerte = "⚠️ Transaction suspecte — Anomalie détectée"
        else:
            alerte = "✅ Transaction normale"

        return ResultatPrediction(
            anomalie = est_anomalie,
            score    = round(score, 6),
            seuil    = round(SEUIL, 6),
            alerte   = alerte,
            detail   = {
                "montant":       transaction.montant,
                "type_operation": transaction.type_operation,
                "canal":         transaction.canal,
                "heure":         transaction.heure,
                "jour_semaine":  transaction.jour_semaine,
                "ratio_seuil":   round(score / SEUIL, 3)
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de prédiction : {str(e)}")


# ── Lancement direct ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
