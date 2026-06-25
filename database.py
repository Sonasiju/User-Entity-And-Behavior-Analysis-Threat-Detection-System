import sqlite3
from datetime import datetime

DB_PATH = "ueba_database.db"


def init_db():
    """
    Creates the database table if it doesn't already exist.
    Safe to call every time the server starts — it won't
    overwrite existing data, 'IF NOT EXISTS' guards that.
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
    conn.commit()
    conn.close()
    print("✅ Database ready")


def save_prediction(connection_data, result):
    """Insert one scored connection permanently into the database"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO predictions
        (timestamp, dur, sbytes, dbytes, sload, dload, risk_score, threat_level, is_anomaly)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        connection_data.dur, connection_data.sbytes, connection_data.dbytes,
        connection_data.sload, connection_data.dload,
        result.risk_score, result.threat_level, int(result.is_anomaly)
    ))
    conn.commit()
    conn.close()


def get_stats():
    """Calculate summary stats directly using SQL — fast and simple"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*), AVG(risk_score), SUM(is_anomaly) FROM predictions")
    total, avg_risk, threats = cursor.fetchone()
    conn.close()
    return {
        "total_scored": total or 0,
        "avg_risk_score": round(avg_risk, 2) if avg_risk else 0,
        "threats_detected": threats or 0
    }


def get_recent(limit=50):
    """Fetch the most recent N predictions, newest first"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
    columns = [d[0] for d in cursor.description]
    rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
    conn.close()
    return rows


def clear_all():
    """Wipe the table — useful for testing/demos"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()