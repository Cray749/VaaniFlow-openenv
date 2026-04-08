"""
Learner Agent — SHA-256 Hash-Based Self-Healing Memory.
Hash = SHA256(intent + ':' + failed_endpoint)[:16]
Stores successful fallbacks in SQLite for future reuse.
"""

import hashlib
import os
import sqlite3
from typing import Optional

DB_PATH = os.environ.get("LEARNING_DB", "/tmp/intentflow_learning.db")

ALTERNATIVE_CATALOG = {
    "billing_dispute:POST /api/billing/refund":       "/api/support/manual-ticket",
    "billing_dispute:/api/billing/refund":            "/api/support/manual-ticket",
    "unauthorized_charge:POST /api/billing/refund":   "/api/support/manual-ticket",
    "unauthorized_charge:/api/billing/refund":        "/api/support/manual-ticket",
    "refund_request:/api/billing/refund":             "/api/support/manual-ticket",
}


class LearnerAgent:
    def __init__(self):
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """CREATE TABLE IF NOT EXISTS learning_memory (
                hash               TEXT PRIMARY KEY,
                intent             TEXT,
                failed_endpoint    TEXT,
                successful_endpoint TEXT,
                created_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        conn.commit()
        conn.close()

    def _make_hash(self, intent: str, failed_endpoint: str) -> str:
        raw = f"{intent}:{failed_endpoint}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def get_fallback(self, intent: str, failed_endpoint: str) -> Optional[str]:
        """Check learned DB first, then static catalog."""
        h    = self._make_hash(intent, failed_endpoint)
        conn = sqlite3.connect(DB_PATH)
        row  = conn.execute(
            "SELECT successful_endpoint FROM learning_memory WHERE hash=?", (h,)
        ).fetchone()
        conn.close()
        if row:
            return row[0]
        return ALTERNATIVE_CATALOG.get(f"{intent}:{failed_endpoint}")

    def record_success(self, intent: str, failed_endpoint: str, successful_endpoint: str):
        """Persist a successful fallback path to the learning DB."""
        h    = self._make_hash(intent, failed_endpoint)
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """INSERT OR REPLACE INTO learning_memory
               (hash, intent, failed_endpoint, successful_endpoint)
               VALUES (?, ?, ?, ?)""",
            (h, intent, failed_endpoint, successful_endpoint),
        )
        conn.commit()
        conn.close()
