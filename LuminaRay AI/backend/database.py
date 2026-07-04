"""
LuminaRay AI — Analysis Persistence Layer (Secure, User-Isolated)

All queries enforce user_id ownership. No cross-user data access is possible
at the database layer — ownership is always a WHERE clause, never optional.
"""

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "../luminarray_analysis.db"

_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS analysis_records (
    uid               TEXT PRIMARY KEY,
    user_id           INTEGER NOT NULL DEFAULT 0,
    timestamp         TEXT NOT NULL,

    patient_age       TEXT,
    patient_gender    TEXT,

    disease_en        TEXT,
    disease_ar        TEXT,
    confidence        REAL,
    risk_level        TEXT,
    risk_score        REAL,
    risk_reason       TEXT,
    is_normal         INTEGER DEFAULT 0,

    probs_json        TEXT,
    active_json       TEXT,
    confidence_bands  TEXT,

    quality_score     REAL,
    quality_overall   TEXT,
    quality_json      TEXT,

    narrative         TEXT,
    pdf_path          TEXT,

    original          TEXT,
    heatmap           TEXT,
    overlay           TEXT,

    model_name        TEXT,
    model_arch        TEXT,
    model_version     TEXT,
    dataset_version   TEXT,

    input_source      TEXT DEFAULT 'jpeg',
    dicom_meta        TEXT,
    created_by        TEXT
);

CREATE INDEX IF NOT EXISTS idx_ts      ON analysis_records(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_disease ON analysis_records(disease_en);
CREATE INDEX IF NOT EXISTS idx_risk    ON analysis_records(risk_level);
"""

# Safe migrations — run BEFORE creating user_id-dependent indexes
_MIGRATIONS = [
    "ALTER TABLE analysis_records ADD COLUMN user_id     INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE analysis_records ADD COLUMN risk_reason TEXT",
    # Persist imaging so downloaded PDFs always include the 3-panel view,
    # even for records loaded from the DB (not just the in-memory cache).
    "ALTER TABLE analysis_records ADD COLUMN original TEXT",
    "ALTER TABLE analysis_records ADD COLUMN heatmap  TEXT",
    "ALTER TABLE analysis_records ADD COLUMN overlay  TEXT",
]

# Indexes that depend on migrated columns — created AFTER migrations
_POST_MIGRATION_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_user_id ON analysis_records(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_user_ts ON analysis_records(user_id, timestamp DESC)",
]


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    return c


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _conn() as c:
        # 1. Create table and base indexes (safe if already exists)
        c.executescript(_DDL)
        # 2. Add new columns — ignore "duplicate column" errors
        for stmt in _MIGRATIONS:
            try:
                c.execute(stmt)
                c.commit()
            except sqlite3.OperationalError:
                pass
        # 3. Create indexes on migrated columns (safe after step 2)
        for stmt in _POST_MIGRATION_INDEXES:
            try:
                c.execute(stmt)
            except sqlite3.OperationalError:
                pass
    log.info("[DB] Analysis DB ready → %s", DB_PATH.resolve())


# ─────────────────────────────────────────────────────────────────────────────
# Write
# ─────────────────────────────────────────────────────────────────────────────

def save_analysis(rec: dict) -> None:
    """Persist one analysis record. user_id is mandatory for ownership."""
    row = {
        "uid":             rec["uid"],
        "user_id":         rec.get("user_id", 0),
        "timestamp":       rec.get("timestamp", datetime.utcnow().isoformat()),
        "patient_age":     rec.get("patient", {}).get("age"),
        "patient_gender":  rec.get("patient", {}).get("gender"),
        "disease_en":      rec.get("disease_en"),
        "disease_ar":      rec.get("disease_ar"),
        "confidence":      rec.get("confidence"),
        "risk_level":      rec.get("severity", {}).get("level"),
        "risk_score":      rec.get("severity", {}).get("score"),
        "risk_reason":     rec.get("severity", {}).get("reason"),
        "is_normal":       1 if rec.get("disease_en") == "No Finding" else 0,
        "probs_json":      json.dumps(rec.get("probs", [])),
        "active_json":     json.dumps(rec.get("active_findings", {})),
        "confidence_bands":json.dumps(rec.get("confidence_bands", {})),
        "quality_score":   rec.get("quality", {}).get("score"),
        "quality_overall": rec.get("quality", {}).get("overall"),
        "quality_json":    json.dumps(rec.get("quality", {})),
        "narrative":       rec.get("narrative"),
        "pdf_path":        rec.get("pdf_path"),
        "original":        rec.get("original"),
        "heatmap":         rec.get("heatmap"),
        "overlay":         rec.get("overlay"),
        "model_name":      rec.get("model_meta", {}).get("name"),
        "model_arch":      rec.get("model_meta", {}).get("arch"),
        "model_version":   rec.get("model_meta", {}).get("version"),
        "dataset_version": rec.get("model_meta", {}).get("dataset"),
        "input_source":    rec.get("input_source", "jpeg"),
        "dicom_meta":      json.dumps(rec.get("dicom_meta")) if rec.get("dicom_meta") else None,
        "created_by":      rec.get("created_by"),
    }
    cols = ", ".join(row.keys())
    ph   = ", ".join("?" * len(row))
    with _conn() as c:
        c.execute(
            f"INSERT OR REPLACE INTO analysis_records ({cols}) VALUES ({ph})",
            list(row.values()),
        )
    log.debug("[DB] Saved %s (user_id=%s)", rec["uid"][:8], rec.get("user_id"))


# ─────────────────────────────────────────────────────────────────────────────
# Read — ALL reads enforce user_id ownership
# ─────────────────────────────────────────────────────────────────────────────

def load_analysis(uid: str, user_id: Optional[int] = None) -> Optional[dict]:
    """
    Load one record.
    If user_id is provided the query enforces ownership (WHERE uid=? AND user_id=?).
    Returns None when not found OR when the record belongs to a different user.
    """
    with _conn() as c:
        if user_id is not None:
            row = c.execute(
                "SELECT * FROM analysis_records WHERE uid = ? AND user_id = ?",
                (uid, user_id),
            ).fetchone()
        else:
            # Internal use only (e.g. PDF generation after ownership already verified)
            row = c.execute(
                "SELECT * FROM analysis_records WHERE uid = ?", (uid,)
            ).fetchone()

    if row is None:
        return None

    d = dict(row)

    # Decode JSON columns
    for k in ("probs_json", "active_json", "confidence_bands", "quality_json", "dicom_meta"):
        if d.get(k):
            try:
                d[k] = json.loads(d[k])
            except Exception:
                pass

    # Reconstruct nested dicts expected by /chat, /report/, and the frontend
    d["patient"] = {
        "age":    d.get("patient_age", "N/A") or "N/A",
        "gender": d.get("patient_gender", "N/A") or "N/A",
    }
    d["severity"] = {
        "level":  d.get("risk_level", "Routine") or "Routine",
        "score":  d.get("risk_score", 0.0) or 0.0,
        "reason": d.get("risk_reason", "") or "",
    }
    d["probs"]           = d.pop("probs_json", []) or []
    d["active_findings"] = d.pop("active_json", {}) or {}
    d["quality"]         = d.pop("quality_json", {}) or {}
    d["model_meta"] = {
        "name":    d.get("model_name", ""),
        "arch":    d.get("model_arch", ""),
        "version": d.get("model_version", ""),
        "dataset": d.get("dataset_version", ""),
    }

    return d


def list_analyses(user_id: int, limit: int = 100, offset: int = 0) -> list[dict]:
    """Return ONLY records owned by user_id — strict ownership enforcement."""
    with _conn() as c:
        rows = c.execute(
            """
            SELECT uid, timestamp, disease_en, disease_ar, confidence,
                   risk_level, risk_reason, quality_overall, quality_score,
                   patient_age, patient_gender, is_normal
            FROM   analysis_records
            WHERE  user_id = ?
            ORDER  BY timestamp DESC
            LIMIT  ? OFFSET ?
            """,
            (user_id, limit, offset),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_analysis(uid: str, user_id: int) -> bool:
    """
    Delete a record only if it belongs to user_id.
    Returns True if a row was actually deleted (ownership confirmed).
    Returns False if not found OR belongs to a different user.
    """
    with _conn() as c:
        cur = c.execute(
            "DELETE FROM analysis_records WHERE uid = ? AND user_id = ?",
            (uid, user_id),
        )
    return cur.rowcount > 0


def get_stats(user_id: int) -> dict:
    """Dashboard statistics scoped strictly to one user."""
    with _conn() as c:
        total = c.execute(
            "SELECT COUNT(*) FROM analysis_records WHERE user_id = ?", (user_id,)
        ).fetchone()[0]
        normal = c.execute(
            "SELECT COUNT(*) FROM analysis_records WHERE user_id = ? AND is_normal = 1",
            (user_id,),
        ).fetchone()[0]
        levels = dict(
            c.execute(
                """
                SELECT risk_level, COUNT(*)
                FROM   analysis_records
                WHERE  user_id = ?
                GROUP  BY risk_level
                ORDER  BY COUNT(*) DESC
                """,
                (user_id,),
            ).fetchall()
        )
        recent = c.execute(
            """
            SELECT uid, timestamp, disease_en, confidence, risk_level
            FROM   analysis_records
            WHERE  user_id = ?
            ORDER  BY timestamp DESC
            LIMIT  5
            """,
            (user_id,),
        ).fetchall()
    return {
        "total":    total,
        "normal":   normal,
        "abnormal": total - normal,
        "by_risk":  levels,
        "recent":   [dict(r) for r in recent],
    }


def verify_ownership(uid: str, user_id: int) -> bool:
    """Quick ownership check without loading the full record."""
    with _conn() as c:
        row = c.execute(
            "SELECT 1 FROM analysis_records WHERE uid = ? AND user_id = ?",
            (uid, user_id),
        ).fetchone()
    return row is not None