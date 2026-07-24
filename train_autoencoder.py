"""
Étape 4 : Développement du Modèle Deep Learning
Autoencoder PyTorch pour la détection d'anomalies bancaires.

Pipeline :
  1. Chargement des données depuis SQLite
  2. Préparation (feature engineering + encodage + normalisation)
  3. Architecture Autoencoder (Encodeur + Décodeur)
  4. Entraînement uniquement sur les transactions normales
  5. Sauvegarde du modèle
"""

import sqlite3
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

DB_PATH     = "banking_transactions.db"
MODEL_PATH  = "autoencoder_model.pth"
SCALER_PATH = "scaler.pkl"

# ── Reproductibilité ─────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Hyperparamètres ──────────────────────────────────────────────────────────
BATCH_SIZE  = 256
EPOCHS      = 50
LEARNING_RATE = 1e-3


# ════════════════════════════════════════════════════════════════════════════
# 1. CHARGEMENT DES DONNÉES
# ════════════════════════════════════════════════════════════════════════════
def charger_donnees(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM transactions", conn)
    conn.close()
    return df


# ════════════════════════════════════════════════════════════════════════════
# 2. PRÉPARATION DES DONNÉES
# ════════════════════════════════════════════════════════════════════════════
def preparer_features(df: pd.DataFrame):
    """
    Transformations demandées dans le cahier de stage :
      - Extraction heure + jour de la semaine depuis date_heure
      - One-Hot Encoding sur type_operation et canal
      - MinMaxScaler sur toutes les variables numériques → [0, 1]
    """

    # ── Transformation des dates ─────────────────────────────────────────
    df["date_heure"] = pd.to_datetime(df["date_heure"])
    df["heure"]      = df["date_heure"].dt.hour          # 0-23
    df["jour_semaine"] = df["date_heure"].dt.dayofweek   # 0=Lundi … 6=Dimanche

    # ── One-Hot Encoding ─────────────────────────────────────────────────
    df = pd.get_dummies(df, columns=["type_operation", "canal"])

    # ── Colonnes à garder pour le modèle ─────────────────────────────────
    colonnes_a_exclure = ["id_transaction", "id_compte", "date_heure", "is_anomalie"]
    feature_cols = [c for c in df.columns if c not in colonnes_a_exclure]

    X = df[feature_cols].astype(float)
    y = df["is_anomalie"].values

    # ── Normalisation MinMaxScaler ────────────────────────────────────────
    # Fit uniquement sur les données normales (is_anomalie == 0)
    X_normal = X[y == 0]
    scaler = MinMaxScaler()
    scaler.fit(X_normal)
    X_scaled = scaler.transform(X)

    return X_scaled, y, scaler, feature_cols


# ════════════════════════════════════════════════════════════════════════════
# 3. ARCHITECTURE DU RÉSEAU
# ════════════════════════════════════════════════════════════════════════════
class Autoencoder(nn.Module):
    """
      Encodeur : Input → 32 → 16 → 8
      Décodeur : 8 → 16 → 32 → Input
    """

    def __init__(self, input_dim: int):
        super(Autoencoder, self).__init__()

        # Encodeur : compression progressive
        self.encodeur = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )

        # Décodeur : reconstruction progressive
        self.decodeur = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
            nn.Sigmoid()   # sortie entre 0 et 1 (données normalisées)
        )

    def forward(self, x):
        code = self.encodeur(x)
        reconstruction = self.decodeur(code)
        return reconstruction


# ════════════════════════════════════════════════════════════════════════════
# 4. ENTRAÎNEMENT
# ════════════════════════════════════════════════════════════════════════════
def entrainer(model: Autoencoder, train_loader: DataLoader, epochs: int, lr: float):
    """
    Entraînement avec :
      - Fonction de perte : MSELoss (erreur de reconstruction)
      - Optimiseur       : Adam
      - Entraîné UNIQUEMENT sur les transactions normales
    """
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    historique_pertes = []

    print(f"\n  Entraînement sur {epochs} époques...")
    print(f"  {'Époque':<10} {'Perte (MSE)':<15}")
    print(f"  {'─'*25}")

    for epoch in range(1, epochs + 1):
        model.train()
        perte_totale = 0.0

        for batch in train_loader:
            x_batch = batch[0]
            optimizer.zero_grad()
            x_reconstruit = model(x_batch)
            perte = criterion(x_reconstruit, x_batch)
            perte.backward()
            optimizer.step()
            perte_totale += perte.item()

        perte_moy = perte_totale / len(train_loader)
        historique_pertes.append(perte_moy)

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Époque {epoch:<5}   MSE = {perte_moy:.6f}")

    return historique_pertes


# ════════════════════════════════════════════════════════════════════════════
# 5. PIPELINE PRINCIPAL
# ════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 55)
    print("  Étape 4 : Modèle Deep Learning — Autoencoder")
    print("=" * 55)

    # 1. Chargement
    print("\n  [1/5] Chargement des données...")
    df = charger_donnees(DB_PATH)
    print(f"        Total transactions : {len(df):,}")
    print(f"        Normales           : {(df['is_anomalie']==0).sum():,}")
    print(f"        Anomalies          : {(df['is_anomalie']==1).sum():,}")

    # 2. Préparation
    print("\n  [2/5] Préparation des features...")
    X, y, scaler, feature_cols = preparer_features(df)
    print(f"        Features créées    : {len(feature_cols)}")
    print(f"        Colonnes           : {feature_cols}")

    # 3. Séparation train/test
    # Le modèle s'entraîne UNIQUEMENT sur les données normales
    print("\n  [3/5] Séparation des données...")
    X_normal = X[y == 0]

    X_train, X_val = train_test_split(X_normal, test_size=0.1, random_state=SEED)

    # Conversion en tenseurs PyTorch
    X_train_t = torch.FloatTensor(X_train)
    X_val_t   = torch.FloatTensor(X_val)
    X_all_t   = torch.FloatTensor(X)

    train_loader = DataLoader(
        TensorDataset(X_train_t),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    print(f"        Train (normal)     : {len(X_train):,} transactions")
    print(f"        Validation         : {len(X_val):,} transactions")
    print(f"        Dimension input    : {X.shape[1]}")

    # 4. Modèle
    print("\n  [4/5] Construction du modèle...")
    input_dim = X.shape[1]
    model = Autoencoder(input_dim)

    nb_params = sum(p.numel() for p in model.parameters())
    print(f"        Architecture       : {input_dim} → 32 → 16 → 8 → 16 → 32 → {input_dim}")
    print(f"        Paramètres totaux  : {nb_params:,}")
    print(f"        Optimiseur         : Adam (lr={LEARNING_RATE})")
    print(f"        Fonction de perte  : MSELoss")
    print(f"        Entraîné sur       : is_anomalie == 0 uniquement ✅")

    # 5. Entraînement
    historique = entrainer(model, train_loader, EPOCHS, LEARNING_RATE)

    # 6. Sauvegarde du modèle
    print("\n  [5/5] Sauvegarde du modèle...")
    torch.save({
        "model_state_dict" : model.state_dict(),
        "input_dim"        : input_dim,
        "feature_cols"     : feature_cols,
        "epochs"           : EPOCHS,
        "final_loss"       : historique[-1],
        "historique_pertes": historique,
    }, MODEL_PATH)

    import pickle
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    print(f"        Modèle sauvegardé  : {MODEL_PATH} ✅")
    print(f"        Scaler sauvegardé  : {SCALER_PATH} ✅")

    # ── Rapport final ────────────────────────────────────────────────────
    print()
    print("─" * 55)
    print("  RAPPORT D'ENTRAÎNEMENT")
    print("─" * 55)
    print(f"  Perte initiale (époque 1)  : {historique[0]:.6f}")
    print(f"  Perte finale  (époque {EPOCHS}) : {historique[-1]:.6f}")
    reduction = (historique[0] - historique[-1]) / historique[0] * 100
    print(f"  Réduction de la perte      : {reduction:.1f}% ✅")
    print()
    print("  Étape 4 terminée avec succès ✅")
    print("  Prochaine étape → Étape 5 : Évaluation (AUC / F1)")
    print("─" * 55)

    return model, scaler, X, y, feature_cols


if __name__ == "__main__":
    main()
