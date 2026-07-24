import sqlite3
import uuid
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

from init_database import init_database

# ── Reproductibilité ────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

fake = Faker("fr_FR")
Faker.seed(SEED)

DB_PATH = "banking_transactions.db"

# ── Paramètres métier ────────────────────────────────────────────────────────
NB_CLIENTS          = 700          # entre 500 et 1000
NB_JOURS            = 365          # 1 an
OPS_PAR_JOUR_MOY    = 200          # ~200 opérations/jour au total
DATE_DEBUT          = datetime(2024, 1, 1)

# Montants ronds pour les retraits (en DT)
MONTANTS_RETRAITS   = [50, 100, 200, 300, 500]

# Heures ouverture guichet
HEURE_GUICHET_DEBUT = 8
HEURE_GUICHET_FIN   = 16


# ── Génération des clients ───────────────────────────────────────────────────
def generer_clients(nb: int) -> list[str]:
    """Retourne une liste d'identifiants de comptes clients."""
    return [f"CPT-{str(i).zfill(5)}" for i in range(1, nb + 1)]


# ── Règles métier ────────────────────────────────────────────────────────────
def choisir_type_operation(date: datetime) -> str:
    """
    - Virements : forte activité début et fin de mois.
    - Retraits/Versements : répartition ordinaire.
    """
    jour = date.day
    nb_jours_mois = 28 if date.month == 2 else 30

    # Début ou fin du mois → plus de virements
    if jour <= 5 or jour >= nb_jours_mois - 4:
        return random.choices(
            ["Retrait", "Versement", "Virement"],
            weights=[35, 25, 40]
        )[0]
    else:
        return random.choices(
            ["Retrait", "Versement", "Virement"],
            weights=[50, 35, 15]
        )[0]


def choisir_montant(type_op: str) -> float:
    """
    - Retraits : montants ronds (50, 100, 200, 300, 500 DT).
    - Versements : distribution normale centrée sur 500 DT.
    - Virements  : distribution normale centrée sur 800 DT.
    """
    if type_op == "Retrait":
        return float(random.choice(MONTANTS_RETRAITS))
    elif type_op == "Versement":
        montant = abs(np.random.normal(loc=500, scale=200))
        return round(max(10.0, montant), 2)
    else:  # Virement
        montant = abs(np.random.normal(loc=800, scale=300))
        return round(max(50.0, montant), 2)


def choisir_canal(type_op: str, heure: int) -> str:
    """
    - Guichet uniquement entre 08h00 et 16h00.
    - GAB disponible 24h/24.
    - Web pour les virements essentiellement.
    """
    if type_op == "Virement":
        return random.choices(["Guichet", "Web"], weights=[30, 70])[0] \
               if HEURE_GUICHET_DEBUT <= heure < HEURE_GUICHET_FIN \
               else "Web"

    if HEURE_GUICHET_DEBUT <= heure < HEURE_GUICHET_FIN:
        return random.choices(["Guichet", "GAB"], weights=[70, 30])[0]
    else:
        return "GAB"


def choisir_heure(canal_force: str | None = None) -> int:
    """
    La majorité des opérations guichet : 08h00-16h00.
    GAB/Web : répartition sur 24h avec pic en journée.
    """
    if canal_force == "Guichet":
        return random.randint(HEURE_GUICHET_DEBUT, HEURE_GUICHET_FIN - 1)
    # Distribution bimodale : pic matin (9h) + pic soir (20h)
    pics = [9, 20]
    pic = random.choice(pics)
    h = int(np.random.normal(loc=pic, scale=3))
    return max(0, min(23, h))


# ── Génération d'une journée ─────────────────────────────────────────────────
def generer_transactions_jour(
    date: datetime,
    clients: list[str],
    nb_ops: int
) -> list[tuple]:
    """Génère nb_ops transactions pour une journée donnée."""
    transactions = []

    for _ in range(nb_ops):
        id_compte  = random.choice(clients)
        type_op    = choisir_type_operation(date)

        # Déterminer l'heure selon le type d'opération
        if type_op in ("Retrait", "Versement"):
            # 70 % des opérations guichet en journée
            if random.random() < 0.70:
                heure   = random.randint(HEURE_GUICHET_DEBUT, HEURE_GUICHET_FIN - 1)
                canal   = "Guichet"
            else:
                heure   = choisir_heure()
                canal   = "GAB"
        else:
            heure = choisir_heure()
            canal = choisir_canal(type_op, heure)

        minute  = random.randint(0, 59)
        seconde = random.randint(0, 59)
        dt      = date.replace(hour=heure, minute=minute, second=seconde)

        montant = choisir_montant(type_op)

        transactions.append((
            str(uuid.uuid4()),   # id_transaction
            id_compte,           # id_compte
            type_op,             # type_operation
            montant,             # montant
            dt.strftime("%Y-%m-%d %H:%M:%S"),  # date_heure
            canal,               # canal
            0                    # is_anomalie = 0  (IMPORTANT)
        ))

    return transactions


# ── Pipeline principal ───────────────────────────────────────────────────────
def generer_dataset_normal(db_path: str = DB_PATH):
    print("=" * 55)
    print("  Étape 2 : Génération du Dataset Normal")
    print("=" * 55)

    # 1. Connexion / initialisation DB
    conn = init_database(db_path)
    cursor = conn.cursor()

    # Vider les données existantes (re-run propre)
    cursor.execute("DELETE FROM transactions WHERE is_anomalie = 0")
    conn.commit()
    print(f"Base prête. Anciens enregistrements normaux supprimés.")

    # 2. Créer les clients
    clients = generer_clients(NB_CLIENTS)
    print(f"Clients générés : {NB_CLIENTS}")

    # 3. Boucle sur les jours
    toutes_transactions = []
    for i in range(NB_JOURS):
        date = DATE_DEBUT + timedelta(days=i)

        # Variation du volume journalier : ±30 %
        nb_ops = int(np.random.normal(loc=OPS_PAR_JOUR_MOY, scale=OPS_PAR_JOUR_MOY * 0.15))
        nb_ops = max(50, nb_ops)

        transactions_jour = generer_transactions_jour(date, clients, nb_ops)
        toutes_transactions.extend(transactions_jour)

    print(f"Transactions générées : {len(toutes_transactions):,}")

    # 4. Insertion en base (par batch)
    BATCH = 5000
    for start in range(0, len(toutes_transactions), BATCH):
        batch = toutes_transactions[start:start + BATCH]
        cursor.executemany(
            "INSERT INTO transactions VALUES (?,?,?,?,?,?,?)",
            batch
        )
    conn.commit()

    # 5. Vérifications finales
    cursor.execute("SELECT COUNT(*) FROM transactions")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM transactions WHERE is_anomalie != 0")
    anomalies = cursor.fetchone()[0]

    cursor.execute("SELECT type_operation, COUNT(*), ROUND(AVG(montant),2) FROM transactions GROUP BY type_operation")
    stats = cursor.fetchall()

    cursor.execute("""
        SELECT strftime('%H', date_heure) as heure, COUNT(*) as nb
        FROM transactions
        WHERE canal = 'Guichet'
        GROUP BY heure
        ORDER BY heure
    """)
    heure_guichet = cursor.fetchall()

    conn.close()

    # 6. Affichage du rapport
    print()
    print("─" * 55)
    print("  RAPPORT DE GÉNÉRATION")
    print("─" * 55)
    print(f"  Total transactions    : {total:,}")
    print(f"  Transactions normales : {total - anomalies:,}")
    print(f"  is_anomalie != 0      : {anomalies}   (doit être 0)")
    print()
    print("  Répartition par type d'opération :")
    for row in stats:
        print(f"    {row[0]:<12} → {row[1]:>6,} transactions  |  montant moy : {row[2]} DT")

    # Vérifier que les opérations guichet sont bien entre 08h et 16h
    hors_horaire = [(h, n) for h, n in heure_guichet if int(h) < 8 or int(h) >= 16]
    if hors_horaire:
        print(f"\n  ⚠️  Opérations Guichet hors 08h-16h : {hors_horaire}")
    else:
        print(f"\n  Horaires Guichet (08h-16h)          :  respectés")

    print()
    print("  Étape 2 terminée avec succès ")
    print("  Livrable : banking_transactions.db (dataset normal complet)")
    print("─" * 55)


if __name__ == "__main__":
    generer_dataset_normal(DB_PATH)
