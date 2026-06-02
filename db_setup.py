"""
db_setup.py
Sets up SQLite database for accuracy tracking & user feedback logging.

Run once:  python db_setup.py
Output:    accuracy_logs.db

Can also be imported:
    from db_setup import log_response, get_average_scores, get_all_logs
"""

import sqlite3
import json
import os
from datetime import datetime

# ============================================================
# CONFIG
# ============================================================
DB_PATH = "accuracy_logs.db"
USE_CASE = "Book Recommendation Engine"

# ============================================================
# CREATE TABLE
# ============================================================
def init_db(db_path: str = DB_PATH):
    """Create the accuracy_logs table if it doesn't exist."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS accuracy_logs (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp           DATETIME DEFAULT CURRENT_TIMESTAMP,
            query               TEXT NOT NULL,
            response            TEXT NOT NULL,
            faithfulness_score  FLOAT,
            relevance_score     FLOAT,
            confidence_level    TEXT CHECK(confidence_level IN ('HIGH', 'MEDIUM', 'LOW')),
            user_rating         INTEGER CHECK(user_rating BETWEEN 1 AND 5),
            sources_used        TEXT,
            validation_result   TEXT CHECK(validation_result IN ('PASS', 'REVISE', 'REJECT')),
            use_case            TEXT DEFAULT 'Book Recommendation Engine'
        )
    """)

    conn.commit()
    conn.close()
    print(f"Database initialised at: {db_path}")

# ============================================================
# LOG A RESPONSE (called by Accuracy Checker agent)
# ============================================================
def log_response(
    query: str,
    response: str,
    faithfulness_score: float,
    relevance_score: float,
    confidence_level: str,
    sources_used: list,
    validation_result: str,
    user_rating: int = None,
    db_path: str = DB_PATH
) -> int:
    """
    Log a response and its accuracy metrics to the database.
    Returns the row ID of the inserted record.
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO accuracy_logs 
            (query, response, faithfulness_score, relevance_score,
             confidence_level, user_rating, sources_used, 
             validation_result, use_case)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        query,
        response,
        faithfulness_score,
        relevance_score,
        confidence_level,
        user_rating,
        json.dumps(sources_used),
        validation_result,
        USE_CASE
    ))

    row_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return row_id

# ============================================================
# UPDATE USER RATING (called from Streamlit UI)
# ============================================================
def update_user_rating(row_id: int, rating: int, db_path: str = DB_PATH):
    """Update the user_rating for a specific log entry."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        UPDATE accuracy_logs
        SET user_rating = ?
        WHERE id = ?
    """, (rating, row_id))

    conn.commit()
    conn.close()

# ============================================================
# GET AVERAGE SCORES (for dashboard / analytics)
# ============================================================
def get_average_scores(db_path: str = DB_PATH) -> dict:
    """Get average accuracy metrics across all logged responses."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT 
            COUNT(*) as total_queries,
            ROUND(AVG(faithfulness_score), 1) as avg_faithfulness,
            ROUND(AVG(relevance_score), 1) as avg_relevance,
            ROUND(AVG(user_rating), 1) as avg_user_rating,
            SUM(CASE WHEN validation_result = 'PASS' THEN 1 ELSE 0 END) as pass_count,
            SUM(CASE WHEN validation_result = 'REVISE' THEN 1 ELSE 0 END) as revise_count,
            SUM(CASE WHEN validation_result = 'REJECT' THEN 1 ELSE 0 END) as reject_count,
            SUM(CASE WHEN confidence_level = 'HIGH' THEN 1 ELSE 0 END) as high_confidence,
            SUM(CASE WHEN confidence_level = 'MEDIUM' THEN 1 ELSE 0 END) as medium_confidence,
            SUM(CASE WHEN confidence_level = 'LOW' THEN 1 ELSE 0 END) as low_confidence
        FROM accuracy_logs
    """)

    row = cursor.fetchone()
    conn.close()

    if row and row[0] > 0:
        return {
            "total_queries": row[0],
            "avg_faithfulness": row[1] or 0,
            "avg_relevance": row[2] or 0,
            "avg_user_rating": row[3] or 0,
            "pass_count": row[4],
            "revise_count": row[5],
            "reject_count": row[6],
            "high_confidence": row[7],
            "medium_confidence": row[8],
            "low_confidence": row[9],
        }
    return {"total_queries": 0}

# ============================================================
# GET ALL LOGS (for review / export)
# ============================================================
def get_all_logs(limit: int = 50, db_path: str = DB_PATH) -> list[dict]:
    """Fetch recent log entries as a list of dictionaries."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM accuracy_logs
        ORDER BY timestamp DESC
        LIMIT ?
    """, (limit,))

    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows

# ============================================================
# GET SINGLE LOG (for displaying with response)
# ============================================================
def get_log_by_id(row_id: int, db_path: str = DB_PATH) -> dict:
    """Fetch a single log entry by its ID."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM accuracy_logs WHERE id = ?", (row_id,))
    row = cursor.fetchone()
    conn.close()

    return dict(row) if row else None

# ============================================================
# MAIN — Run standalone to initialise + test
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("ACCURACY TRACKING DATABASE SETUP")
    print("=" * 60 + "\n")

    # --- Initialise DB ---
    init_db()

    # --- Insert a test record ---
    print("\nInserting test record ...")
    test_id = log_response(
        query="Recommend a sci-fi book about space survival",
        response="I recommend 'The Martian' by Andy Weir. It follows astronaut Mark Watney who is stranded on Mars and must use science and ingenuity to survive.",
        faithfulness_score=95.0,
        relevance_score=92.0,
        confidence_level="HIGH",
        sources_used=["book_003: The Martian", "book_008: Project Hail Mary"],
        validation_result="PASS",
        user_rating=5
    )
    print(f"Test record inserted with ID: {test_id}")

    # --- Retrieve and display ---
    print("\nFetching test record ...")
    log = get_log_by_id(test_id)
    if log:
        print(f"   ID:                 {log['id']}")
        print(f"   Timestamp:          {log['timestamp']}")
        print(f"   Query:              {log['query']}")
        print(f"   Response:           {log['response'][:80]}...")
        print(f"   Faithfulness:       {log['faithfulness_score']}%")
        print(f"   Relevance:          {log['relevance_score']}%")
        print(f"   Confidence:         {log['confidence_level']}")
        print(f"   User Rating:        {log['user_rating']} star")
        print(f"   Sources:            {log['sources_used']}")
        print(f"   Validation:         {log['validation_result']}")
        print(f"   Use Case:           {log['use_case']}")

    # --- Show averages ---
    print("\nAverage Scores:")
    scores = get_average_scores()
    for key, value in scores.items():
        print(f"   {key}: {value}")

    # --- Clean up test data ---
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM accuracy_logs WHERE id = ?", (test_id,))
    conn.commit()
    conn.close()
    print("\nTest record cleaned up.")

    print("\nDatabase is ready for the recommendation engine!\n")
