"""SQLite schema (workers, violations, analyses) + read/write helpers."""

import sqlite3
from datetime import datetime, timezone

from src.settings import Settings, get_settings, resolve_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS workers (
    worker_id INTEGER PRIMARY KEY,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    worker_id INTEGER NOT NULL,
    missing_ppe TEXT NOT NULL,
    zone TEXT,
    timestamp TEXT NOT NULL,
    snapshot_path TEXT,
    duration REAL NOT NULL DEFAULT 0,
    analysis_id TEXT,
    FOREIGN KEY (worker_id) REFERENCES workers(worker_id)
);

CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    video_path TEXT,
    uploaded_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    duration_seconds REAL,
    fps REAL,
    width INTEGER,
    height INTEGER,
    sample_interval_seconds REAL NOT NULL DEFAULT 0,
    sample_interval_frames INTEGER NOT NULL DEFAULT 1,
    total_frames INTEGER,
    processed_frames INTEGER,
    violation_count INTEGER NOT NULL DEFAULT 0,
    compliance_rate REAL,
    settings_json TEXT,
    error_message TEXT,
    completed_at TEXT
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, settings: Settings | None = None):
        settings = settings or get_settings()
        self.path = resolve_path(settings.database.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            self._migrate(conn)

    def _migrate(self, conn: sqlite3.Connection):
        """Idempotent, additive schema migrations for existing DB files
        created before a column existed (SQLite has no ADD COLUMN IF NOT EXISTS)."""
        violation_columns = {row["name"] for row in conn.execute("PRAGMA table_info(violations)").fetchall()}
        if "analysis_id" not in violation_columns:
            conn.execute("ALTER TABLE violations ADD COLUMN analysis_id TEXT")

        analysis_columns = {row["name"] for row in conn.execute("PRAGMA table_info(analyses)").fetchall()}
        if "sample_interval_frames" not in analysis_columns:
            conn.execute("ALTER TABLE analyses ADD COLUMN sample_interval_frames INTEGER NOT NULL DEFAULT 1")
            # Backfill existing rows (recorded as seconds) using their own
            # probed fps, so old history entries still show a sensible frame count.
            conn.execute(
                """UPDATE analyses SET sample_interval_frames =
                   MAX(1, CAST(ROUND(fps * sample_interval_seconds) AS INTEGER))
                   WHERE fps IS NOT NULL AND sample_interval_seconds > 0"""
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        return conn

    def upsert_worker(self, worker_id: int, timestamp: str | None = None):
        ts = timestamp or _now()
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO workers (worker_id, first_seen, last_seen) VALUES (?, ?, ?)
                   ON CONFLICT(worker_id) DO UPDATE SET last_seen = excluded.last_seen""",
                (worker_id, ts, ts),
            )

    def log_violation(
        self,
        worker_id: int,
        missing_ppe: list[str],
        zone: str | None,
        snapshot_path: str | None,
        duration: float = 0.0,
        timestamp: str | None = None,
        analysis_id: str | None = None,
    ) -> int:
        ts = timestamp or _now()
        self.upsert_worker(worker_id, ts)
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO violations (worker_id, missing_ppe, zone, timestamp, snapshot_path, duration, analysis_id)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (worker_id, ",".join(missing_ppe), zone, ts, snapshot_path, duration, analysis_id),
            )
            return cur.lastrowid

    def update_violation_duration(self, violation_id: int, duration: float):
        with self._connect() as conn:
            conn.execute(
                "UPDATE violations SET duration = ? WHERE id = ?", (duration, violation_id)
            )

    def get_violations(
        self,
        start: str | None = None,
        end: str | None = None,
        analysis_id: str | None = None,
    ) -> list[dict]:
        query = "SELECT * FROM violations"
        conditions, params = [], []
        if start:
            conditions.append("timestamp >= ?")
            params.append(start)
        if end:
            conditions.append("timestamp <= ?")
            params.append(end)
        if analysis_id is not None:
            conditions.append("analysis_id = ?")
            params.append(analysis_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY timestamp DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_workers(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM workers ORDER BY last_seen DESC").fetchall()
            return [dict(r) for r in rows]

    def compliance_stats(self, start: str | None = None, end: str | None = None) -> dict:
        """Worker-level compliance rate: fraction of monitored workers who
        had zero logged violations in the period."""
        query = "SELECT worker_id, first_seen FROM workers"
        conditions, params = [], []
        if start:
            conditions.append("first_seen >= ?")
            params.append(start)
        if end:
            conditions.append("first_seen <= ?")
            params.append(end)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        with self._connect() as conn:
            worker_ids = {r["worker_id"] for r in conn.execute(query, params).fetchall()}

        violations = self.get_violations(start, end)
        violating_ids = {v["worker_id"] for v in violations}

        total_workers = len(worker_ids)
        workers_with_violations = len(violating_ids & worker_ids)
        compliance_rate = (
            1.0 - workers_with_violations / total_workers if total_workers else 1.0
        )

        return {
            "total_workers": total_workers,
            "workers_with_violations": workers_with_violations,
            "compliance_rate": compliance_rate,
            "total_violations": len(violations),
            "total_violation_seconds": sum(v["duration"] for v in violations),
        }

    # --- video analysis history -------------------------------------------------

    def create_analysis(
        self,
        id: str,
        filename: str,
        video_path: str | None,
        sample_interval_frames: int = 1,
        fps: float | None = None,
        width: int | None = None,
        height: int | None = None,
        duration_seconds: float | None = None,
        total_frames: int | None = None,
        settings_json: str | None = None,
        status: str = "pending",
        uploaded_at: str | None = None,
    ):
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO analyses (
                    id, filename, video_path, uploaded_at, status, duration_seconds,
                    fps, width, height, sample_interval_frames, total_frames,
                    processed_frames, violation_count, compliance_rate, settings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, NULL, ?)""",
                (
                    id, filename, video_path, uploaded_at or _now(), status, duration_seconds,
                    fps, width, height, sample_interval_frames, total_frames, settings_json,
                ),
            )

    def update_analysis(self, analysis_id: str, **fields):
        if not fields:
            return
        columns = ", ".join(f"{k} = ?" for k in fields)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE analyses SET {columns} WHERE id = ?",
                (*fields.values(), analysis_id),
            )

    def get_analyses(self, search: str | None = None, status: str | None = None) -> list[dict]:
        query = "SELECT * FROM analyses"
        conditions, params = [], []
        if search:
            conditions.append("filename LIKE ?")
            params.append(f"%{search}%")
        if status:
            conditions.append("status = ?")
            params.append(status)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY uploaded_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_analysis(self, analysis_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
            return dict(row) if row else None

    def delete_analysis(self, analysis_id: str):
        with self._connect() as conn:
            conn.execute("DELETE FROM violations WHERE analysis_id = ?", (analysis_id,))
            conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
