import sqlite3
from datetime import datetime

# ─────────────────────────────────────────────
# DB_PATH is just the filename of your database.
# SQLite will create this file automatically
# the first time you connect to it.
# ─────────────────────────────────────────────
DB_PATH = "ueba_database.db"


def init_db():
    """
    Creates the predictions table if it doesn't exist.
    We call this ONCE when the server starts up.

    'IF NOT EXISTS' is the key phrase here —
    if you restart the server, this function runs again
    but does NOT delete existing data. Safe to call repeatedly.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            dur REAL,
            sbytes INTEGER,
            dbytes INTEGER,
            sload REAL,
            dload REAL,
            risk_score REAL,
            threat_level TEXT,
            is_anomaly INTEGER
        )
    """)
    # Breaking down each column:
    # id INTEGER PRIMARY KEY AUTOINCREMENT
    #    → unique number for each row, auto-counts up (1, 2, 3...)
    #    → you never set this yourself, database handles it
    # timestamp TEXT → stored as text "2026-06-25T10:30:00"
    # dur REAL → REAL means decimal number (SQLite's version of float)
    # sbytes INTEGER → whole number
    # dbytes INTEGER → whole number
    # sload REAL → decimal
    # dload REAL → decimal
    # risk_score REAL → 0.0 to 100.0
    # threat_level TEXT → "LOW", "MEDIUM", "HIGH", "CRITICAL"
    # is_anomaly INTEGER → 0 (false) or 1 (true)
    #   SQLite has no boolean type, so we store 0/1 instead

    conn.commit()  # save the table creation
    conn.close()
    print("✅ Database initialized — ueba_database.db ready")


def save_prediction(connection_data, result):
    """
    Inserts one prediction permanently into the database.
    Called every time /predict endpoint is hit.

    connection_data → the ConnectionData object (the input features)
    result → the PredictionResponse object (the model's output)
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions
        (timestamp, dur, sbytes, dbytes, sload, dload, risk_score, threat_level, is_anomaly)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),   # current time as text
        connection_data.dur,
        connection_data.sbytes,
        connection_data.dbytes,
        connection_data.sload,
        connection_data.dload,
        result.risk_score,
        result.threat_level,
        int(result.is_anomaly)        # True/False → 1/0 for SQLite
    ))
    # The ? marks are placeholders — they get replaced by the tuple values
    # in the same order. This is called "parameterized queries."
    # NEVER put values directly in the SQL string like f"VALUES ({value})"
    # — that's a security hole called SQL injection. Always use ? placeholders.

    conn.commit()   # must commit or the insert doesn't actually save
    conn.close()


def get_stats():
    """
    Returns summary numbers for your dashboard KPI cards.
    Uses SQL to calculate directly in the database — fast.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            COUNT(*),           -- total number of rows
            AVG(risk_score),    -- average of all risk scores
            SUM(is_anomaly)     -- sum of 0s and 1s = count of anomalies
        FROM predictions
    """)
    # COUNT, AVG, SUM are SQL "aggregate functions"
    # They process ALL rows and return ONE summary value each

    row = cursor.fetchone()
    # fetchone() gets the single result row back
    # row is a tuple: (total, avg_risk, total_threats)

    conn.close()

    total, avg_risk, threats = row
    # Unpack the tuple into three named variables

    # Handle the case where the table is empty
    # (AVG of nothing returns None, not 0)
    if total == 0:
        return {"total_scored": 0, "threats_detected": 0, "avg_risk_score": 0}

    return {
        "total_scored":     total,
        "threats_detected": int(threats or 0),
        "avg_risk_score":   round(avg_risk, 2) if avg_risk else 0,
        "threat_rate_pct":  round((threats / total) * 100, 2) if threats else 0
    }


def get_recent(limit=50):
    """
    Returns the most recent N predictions, newest first.
    Used by your dashboard's live feed / history page.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    # ORDER BY id DESC → sort by id, largest first = newest first
    # LIMIT ? → only return this many rows
    # (limit,) → tuple with one item — the ? placeholder value
    # Note the comma after limit — Python needs it to know it's a tuple, not just brackets

    columns = [description[0] for description in cursor.description]
    # cursor.description gives info about each column
    # [0] gets just the column name from each
    # Result: ['id', 'timestamp', 'dur', 'sbytes', ...]

    rows = cursor.fetchall()
    # fetchall() gets ALL result rows as a list of tuples

    conn.close()

    # Convert list of tuples into list of dicts
    # so JSON can serialize them properly
    # zip(columns, row) pairs each column name with its value:
    # [('id', 1), ('timestamp', '2026...'), ('dur', 0.5), ...]
    return [dict(zip(columns, row)) for row in rows]


def clear_all():
    """
    Deletes all rows from the predictions table.
    Useful for demo resets or testing.
    The table itself stays — just the data is removed.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()
    print("🗑️ All predictions cleared")