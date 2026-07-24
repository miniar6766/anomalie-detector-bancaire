import sqlite3
import uuid
import os

DB_PATH = "banking_transactions.db"


def init_database(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id_transaction TEXT PRIMARY KEY,
            id_compte      TEXT NOT NULL,
            type_operation TEXT NOT NULL CHECK(type_operation IN ('Retrait', 'Versement', 'Virement')),
            montant        REAL NOT NULL CHECK(montant > 0),
            date_heure     TIMESTAMP NOT NULL,
            canal          TEXT NOT NULL CHECK(canal IN ('Guichet', 'GAB', 'Web')),
            is_anomalie    INTEGER NOT NULL DEFAULT 0 CHECK(is_anomalie IN (0, 1))
        )
    """)

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_id_compte
        ON transactions(id_compte)
    """)

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_date_heure
        ON transactions(date_heure)
    """)

    conn.commit()
    return conn


def verify_database(conn: sqlite3.Connection):
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='transactions'")
    table = cursor.fetchone()
    assert table is not None, "Table 'transactions' non trouvée"

    cursor.execute("PRAGMA table_info(transactions)")
    columns = {row[1]: row[2] for row in cursor.fetchall()}

    expected = {
        "id_transaction": "TEXT",
        "id_compte":      "TEXT",
        "type_operation": "TEXT",
        "montant":        "REAL",
        "date_heure":     "TIMESTAMP",
        "canal":          "TEXT",
        "is_anomalie":    "INTEGER",
    }
    for col, typ in expected.items():
        assert col in columns, f"Colonne manquante : {col}"
        assert columns[col] == typ, f"Type incorrect pour {col} : attendu {typ}, trouvé {columns[col]}"

    # Insert a test row then delete it
    test_id = str(uuid.uuid4())
    cursor.execute("""
        INSERT INTO transactions VALUES (?, ?, ?, ?, datetime('now'), ?, ?)
    """, (test_id, "TEST-001", "Retrait", 100.0, "Guichet", 0))
    conn.commit()

    cursor.execute("SELECT * FROM transactions WHERE id_transaction = ?", (test_id,))
    row = cursor.fetchone()
    assert row is not None, "Insertion de test échouée"

    cursor.execute("DELETE FROM transactions WHERE id_transaction = ?", (test_id,))
    conn.commit()

    print("Vérification réussie : structure et contraintes OK")


if __name__ == "__main__":
    print(f"Initialisation de la base de données : {DB_PATH}")
    conn = init_database(DB_PATH)
    print("Base de données créée avec succès")

    verify_database(conn)
    conn.close()

    size = os.path.getsize(DB_PATH)
    print(f"Fichier : {DB_PATH}  ({size} octets)")
    print("Étape 1 terminée.")
