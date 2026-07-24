"""
Étape 5 : Détection et Évaluation du Modèle
- Calcul du score d'anomalie (erreur de reconstruction)
- Détermination du seuil (95e percentile)
- Métriques : AUC-ROC, F1-Score, Précision, Rappel
- Visualisations : Matrice de confusion, Courbe ROC, Histogramme des erreurs
"""

import sqlite3
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, confusion_matrix, roc_curve
)


DB_PATH    = "banking_transactions.db"
MODEL_PATH = "autoencoder_model.pth"
SCALER_PATH = "scaler.pkl"


# ── Architecture (identique à l'étape 4) ────────────────────────────────────
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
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


# ── 1. Chargement modèle + données ──────────────────────────────────────────
def charger_tout():
    print("─" * 55)
    print("  5A. Chargement du modèle et des données")
    print("─" * 55)

    # Modèle
    ckpt      = torch.load(MODEL_PATH)
    input_dim = ckpt["input_dim"]
    fcols     = ckpt["feature_cols"]

    model = Autoencoder(input_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Modèle chargé        : {MODEL_PATH}")

    # Scaler
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    # Données
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql("SELECT * FROM transactions", conn)
    conn.close()

    df["date_heure"]    = pd.to_datetime(df["date_heure"])
    df["heure"]         = df["date_heure"].dt.hour
    df["jour_semaine"]  = df["date_heure"].dt.dayofweek
    df = pd.get_dummies(df, columns=["type_operation", "canal"], dtype=float)

    y = df["is_anomalie"].values
    X = scaler.transform(df[fcols])

    print(f"  Total transactions   : {len(X):,}")
    print(f"  Normales (label=0)   : {sum(y==0):,}")
    print(f"  Anomalies (label=1)  : {sum(y==1):,}")

    return model, X, y


# ── 2. Calcul des erreurs de reconstruction ──────────────────────────────────
def calculer_erreurs(model, X):
    print()
    print("─" * 55)
    print("  5B. Calcul du Score d'Anomalie")
    print("─" * 55)

    with torch.no_grad():
        t     = torch.tensor(X, dtype=torch.float32)
        recon = model(t).numpy()

    # Erreur MSE par transaction
    errors = np.mean((X - recon) ** 2, axis=1)
    return errors


# ── 3. Détermination du seuil ────────────────────────────────────────────────
def determiner_seuil(errors, y):
    print()
    print("─" * 55)
    print("  5C. Détermination du Seuil")
    print("─" * 55)

    # Seuil = 95e percentile des erreurs sur les transactions NORMALES
    seuil = np.percentile(errors[y == 0], 95)

    print(f"  Erreur moy normales  : {errors[y==0].mean():.6f}")
    print(f"  Erreur moy anomalies : {errors[y==1].mean():.6f}")
    print(f"  Seuil (95e pctile)   : {seuil:.6f}")
    print()
    print("  Logique de détection :")
    print(f"    Erreur > {seuil:.6f}  →  Alerte = OUI  (Anomalie)")
    print(f"    Erreur ≤ {seuil:.6f}  →  Alerte = NON  (Normal)")

    return seuil


# ── 4. Métriques ─────────────────────────────────────────────────────────────
def evaluer(errors, y, seuil):
    print()
    print("─" * 55)
    print("  5D. Évaluation des Performances")
    print("─" * 55)

    # Prédictions
    y_pred = (errors > seuil).astype(int)

    # Métriques
    auc       = roc_auc_score(y, errors)
    precision = precision_score(y, y_pred, zero_division=0)
    rappel    = recall_score(y, y_pred, zero_division=0)
    f1        = f1_score(y, y_pred, zero_division=0)
    cm        = confusion_matrix(y, y_pred)

    print(f"  AUC-ROC    : {auc:.4f}")
    print(f"  Précision  : {precision:.4f}")
    print(f"  Rappel     : {rappel:.4f}")
    print(f"  F1-Score   : {f1:.4f}")
    print()
    print("  Matrice de confusion :")
    print(f"    VN={cm[0,0]:,}  FP={cm[0,1]:,}")
    print(f"    FN={cm[1,0]:,}  VP={cm[1,1]:,}")

    return y_pred, auc, precision, rappel, f1, cm


# ── 5. Visualisations ────────────────────────────────────────────────────────
def visualiser(errors, y, y_pred, seuil, auc, cm):
    print()
    print("─" * 55)
    print("  5E. Génération des Visualisations")
    print("─" * 55)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Étape 5 — Détection et Évaluation du Modèle Autoencoder",
                 fontsize=14, fontweight="bold")

    # ── Graphique 1 : Histogramme des erreurs ────────────────────────────────
    ax = axes[0]
    ax.hist(errors[y==0], bins=100, alpha=0.7, color="#2196F3",
            label=f"Normal (n={sum(y==0):,})", density=True)
    ax.hist(errors[y==1], bins=100, alpha=0.7, color="#F44336",
            label=f"Anomalie (n={sum(y==1):,})", density=True)
    ax.axvline(seuil, color="black", linestyle="--", linewidth=2,
               label=f"Seuil = {seuil:.5f}")
    ax.set_title("Distribution des Erreurs de Reconstruction", fontweight="bold")
    ax.set_xlabel("Erreur MSE")
    ax.set_ylabel("Densité")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── Graphique 2 : Matrice de confusion ───────────────────────────────────
    ax = axes[1]
    labels = [["Vrai Négatif\n(Normal détecté)", "Faux Positif\n(Fausse alarme)"],
              ["Faux Négatif\n(Fraude manquée)", "Vrai Positif\n(Fraude détectée)"]]
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i,j]:,}\n{labels[i][j]}",
                    ha="center", va="center", fontsize=9,
                    color="white" if cm[i,j] > cm.max()/2 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Prédit Normal", "Prédit Anomalie"])
    ax.set_yticklabels(["Réel Normal", "Réel Anomalie"])
    ax.set_title("Matrice de Confusion", fontweight="bold")
    plt.colorbar(im, ax=ax)

    # ── Graphique 3 : Courbe ROC ─────────────────────────────────────────────
    ax = axes[2]
    fpr, tpr, _ = roc_curve(y, errors)
    ax.plot(fpr, tpr, color="#4CAF50", linewidth=2,
            label=f"AUC = {auc:.4f}")
    ax.plot([0,1], [0,1], "k--", linewidth=1, label="Aléatoire (AUC=0.5)")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#4CAF50")
    ax.set_title("Courbe ROC", fontweight="bold")
    ax.set_xlabel("Taux de Faux Positifs")
    ax.set_ylabel("Taux de Vrais Positifs (Rappel)")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("evaluation_finale.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Graphique sauvegardé : evaluation_finale.png ✅")


# ── Pipeline principal ───────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Étape 5 : Détection et Évaluation")
    print("=" * 55)

    model, X, y        = charger_tout()
    errors             = calculer_erreurs(model, X)
    seuil              = determiner_seuil(errors, y)
    y_pred, auc, precision, rappel, f1, cm = evaluer(errors, y, seuil)
    visualiser(errors, y, y_pred, seuil, auc, cm)

    print()
    print("═" * 55)
    print("  RAPPORT FINAL")
    print("═" * 55)
    print(f"  AUC-ROC    : {auc:.4f}   {'🟢 Excellent' if auc>0.95 else '🟡 Bon' if auc>0.85 else '🔴 À améliorer'}")
    print(f"  F1-Score   : {f1:.4f}   {'🟢 Excellent' if f1>0.85 else '🟡 Bon' if f1>0.70 else '🔴 À améliorer'}")
    print(f"  Précision  : {precision:.4f}")
    print(f"  Rappel     : {rappel:.4f}")
    print()
    print("  Étape 5 terminée ✅  —  Projet ML complet !")
    print("═" * 55)


if __name__ == "__main__":
    main()
