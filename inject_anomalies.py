import sqlite3
import uuid
import random
from datetime import datetime, timedelta

import numpy as np

from init_database import init_database

# ── Reproductibilité ─────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

DB_PATH = "banking_transactions.db"

# Taux d'anomalies cible : 2 % du dataset total
TAUX_ANOMALIES = 0.02

# Seuil réglementaire pour le smurfing (en DT)
SEUIL_REGLEMENTAIRE = 5000.0


# ── Utilitaire ───────────────────────────────────────────────────────────────
def str_to_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")

def dt_to_str(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


# ── Scénario 1 : Smurfing ────────────────────────────────────────────────────
def injecter_smurfing(cursor, clients: list, nb: int) -> list:
    """
    Pour chaque cas :
      - Choisir un client aléatoire
      - Créer 4 à 5 versements successifs
      - Répartis sur 48 heures maximum
      - Somme totale proche du seuil d'alerte (5000 DT)
    """
    anomalies = []
    clients_choisis = random.sample(clients, min(nb, len(clients)))

    for id_compte in clients_choisis:
        # Date de départ aléatoire dans l'année
        debut = datetime(2024, 1, 1) + timedelta(days=random.randint(10, 340))
        debut = debut.replace(hour=random.randint(9, 20), minute=random.randint(0, 59))

        nb_versements = random.randint(4, 5)

        # Montants qui totalisent juste en dessous du seuil
        total_cible = SEUIL_REGLEMENTAIRE * random.uniform(0.88, 0.97)
        montants = []
        reste = total_cible
        for i in range(nb_versements - 1):
            part = reste * random.uniform(0.15, 0.35)
            montants.append(round(part, 2))
            reste -= part
        montants.append(round(reste, 2))
        random.shuffle(montants)

        # Répartir sur 48h max
        heure_courante = debut
        for montant in montants:
            heure_courante += timedelta(hours=random.uniform(1, 48 / nb_versements))
            canal = random.choice(["Guichet", "GAB", "Web"])
            anomalies.append((
                str(uuid.uuid4()),
                id_compte,
                "Versement",
                round(montant, 2),
                dt_to_str(heure_courante),
                canal,
                1   # is_anomalie = 1
            ))

    return anomalies


# ── Scénario 2 : Virement en Doublon ────────────────────────────────────────
def injecter_doublons(cursor, nb: int) -> list:
    """
    Pour chaque cas :
      - Copier une transaction Virement existante
      - Conserver les mêmes caractéristiques
      - Modifier uniquement l'heure : décalage de 2 à 3 minutes
    """
    # Récupérer des virements existants aléatoirement
    cursor.execute("""
        SELECT id_compte, type_operation, montant, date_heure, canal
        FROM transactions
        WHERE type_operation = 'Virement'
        ORDER BY RANDOM()
        LIMIT ?
    """, (nb,))
    virements = cursor.fetchall()

    anomalies = []
    for (id_compte, type_op, montant, date_heure_str, canal) in virements:
        dt_original = str_to_dt(date_heure_str)
        # Décalage de 2 à 3 minutes
        decalage = timedelta(minutes=random.uniform(2, 3))
        dt_doublon = dt_original + decalage

        anomalies.append((
            str(uuid.uuid4()),
            id_compte,
            type_op,
            montant,
            dt_to_str(dt_doublon),
            canal,
            1   # is_anomalie = 1
        ))

    return anomalies


# ── Scénario 3 : Retrait Hors-Norme ─────────────────────────────────────────
def injecter_retraits_hors_norme(cursor, clients: list, nb: int) -> list:
    """
    Pour chaque cas :
      - Choisir un client existant
      - Calculer son montant moyen de retrait
      - Générer un retrait = 10x la moyenne
      - Horaire suspect : 23h30
      - Canal : GAB
    """
    anomalies = []

    # Récupérer les clients qui ont au moins 5 retraits
    cursor.execute("""
        SELECT id_compte, AVG(montant) as moy
        FROM transactions
        WHERE type_operation = 'Retrait'
        GROUP BY id_compte
        HAVING COUNT(*) >= 5
        ORDER BY RANDOM()
        LIMIT ?
    """, (nb,))
    resultats = cursor.fetchall()

    for (id_compte, moy_retrait) in resultats:
        # Montant = 10x la moyenne habituelle
        montant_suspect = round(moy_retrait * 10, 2)

        # Date aléatoire dans l'année, à 23h30
        date = datetime(2024, 1, 1) + timedelta(days=random.randint(10, 340))
        date = date.replace(hour=23, minute=30, second=random.randint(0, 59))

        anomalies.append((
            str(uuid.uuid4()),
            id_compte,
            "Retrait",
            montant_suspect,
            dt_to_str(date),
            "GAB",
            1   # is_anomalie = 1
        ))

    return anomalies


# ── Pipeline principal ───────────────────────────────────────────────────────
def injecter_anomalies(db_path: str = DB_PATH):
    print("=" * 55)
    print("  Étape 3 : Injection des Anomalies")
    print("=" * 55)

    conn = init_database(db_path)
    cursor = conn.cursor()

    # Supprimer les anomalies existantes (re-run propre)
    cursor.execute("DELETE FROM transactions WHERE is_anomalie = 1")
    conn.commit()

    # Nombre total de transactions normales
    cursor.execute("SELECT COUNT(*) FROM transactions WHERE is_anomalie = 0")
    nb_normal = cursor.fetchone()[0]
    print(f"Transactions normales en base : {nb_normal:,}")

    # Nombre cible d'anomalies (2%)
    nb_anomalies_cible = int(nb_normal * TAUX_ANOMALIES)
    print(f"Anomalies à injecter (2%)     : {nb_anomalies_cible:,}")
    print()

    # Répartition entre les 3 scénarios
    nb_smurfing  = nb_anomalies_cible // 3
    nb_doublons  = nb_anomalies_cible // 3
    nb_hors_norm = nb_anomalies_cible - nb_smurfing - nb_doublons

    # Liste de tous les clients
    cursor.execute("SELECT DISTINCT id_compte FROM transactions")
    clients = [row[0] for row in cursor.fetchall()]

    # --- Scénario 1 : Smurfing ---
    print(f"  [1/3] Smurfing          → {nb_smurfing} cas (~{nb_smurfing*4} transactions)")
    anomalies_smurfing = injecter_smurfing(cursor, clients, nb_smurfing)

    # --- Scénario 2 : Doublons ---
    print(f"  [2/3] Virement doublon  → {nb_doublons} transactions")
    anomalies_doublons = injecter_doublons(cursor, nb_doublons)

    # --- Scénario 3 : Retrait hors-norme ---
    print(f"  [3/3] Retrait hors-norm → {nb_hors_norm} transactions")
    anomalies_hors_norme = injecter_retraits_hors_norme(cursor, clients, nb_hors_norm)

    # --- Insertion ---
    toutes = anomalies_smurfing + anomalies_doublons + anomalies_hors_norme
    cursor.executemany(
        "INSERT INTO transactions VALUES (?,?,?,?,?,?,?)",
        toutes
    )
    conn.commit()

    # --- Vérifications finales ---
    cursor.execute("SELECT COUNT(*) FROM transactions")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM transactions WHERE is_anomalie = 1")
    nb_injecte = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM transactions WHERE is_anomalie = 0")
    nb_norm_final = cursor.fetchone()[0]

    taux_reel = nb_injecte / total * 100

    # Vérifier les retraits hors-norme à 23h30 via GAB
    cursor.execute("""
        SELECT COUNT(*) FROM transactions
        WHERE is_anomalie = 1
          AND canal = 'GAB'
          AND strftime('%H', date_heure) = '23'
    """)
    nb_gab_nuit = cursor.fetchone()[0]

    conn.close()

    print()
    print("─" * 55)
    print("  RAPPORT D'INJECTION")
    print("─" * 55)
    print(f"  Total transactions          : {total:,}")
    print(f"  Transactions normales       : {nb_norm_final:,}  (is_anomalie=0)")
    print(f"  Anomalies injectées         : {nb_injecte:,}  (is_anomalie=1)")
    print(f"  Taux d'anomalies réel       : {taux_reel:.2f}%  (cible : 2%)")
    print()
    print(f"  Détail des anomalies :")
    print(f"    Smurfing (versements)     : {len(anomalies_smurfing)}")
    print(f"    Virement doublon          : {len(anomalies_doublons)}")
    print(f"    Retrait hors-norme (GAB)  : {len(anomalies_hors_norme)}")
    print(f"    Retraits GAB nocturnes ✅ : {nb_gab_nuit}")
    print()
    print("  is_anomalie = 1 sur toutes  : ✅")
    print()
    print("  Étape 3 terminée avec succès ✅")
    print("  Livrable : inject_anomalies.py")
    print("─" * 55)


if __name__ == "__main__":
    injecter_anomalies(DB_PATH)
