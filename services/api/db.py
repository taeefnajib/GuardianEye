"""SQLite incident store (local demo persistence)."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from .schemas import Incident, IncidentStatus, ReviewerFeedback

_SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    incident_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    media_timestamp_seconds REAL NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    feedback TEXT,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_incidents_session ON incidents(session_id);
"""


class IncidentStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def add(self, incident: Incident) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    incident.incident_id,
                    incident.session_id,
                    incident.video_id,
                    incident.media_timestamp_seconds,
                    incident.created_at.isoformat(),
                    incident.status.value,
                    incident.feedback.value if incident.feedback else None,
                    incident.model_dump_json(),
                ),
            )
            self._conn.commit()

    def get(self, incident_id: str) -> Incident | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM incidents WHERE incident_id = ?", (incident_id,)
            ).fetchone()
        return Incident.model_validate_json(row[0]) if row else None

    def list(self, session_id: str | None = None, limit: int = 200) -> list[Incident]:
        query = "SELECT payload FROM incidents"
        params: tuple = ()
        if session_id:
            query += " WHERE session_id = ?"
            params = (session_id,)
        query += " ORDER BY created_at DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(query, (*params, limit)).fetchall()
        return [Incident.model_validate_json(r[0]) for r in rows]

    def _save(self, incident: Incident) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE incidents SET status = ?, feedback = ?, payload = ? WHERE incident_id = ?",
                (
                    incident.status.value,
                    incident.feedback.value if incident.feedback else None,
                    incident.model_dump_json(),
                    incident.incident_id,
                ),
            )
            self._conn.commit()

    def acknowledge(self, incident_id: str) -> Incident | None:
        incident = self.get(incident_id)
        if incident is None:
            return None
        incident.status = IncidentStatus.ACKNOWLEDGED
        incident.reviewed_at = incident.reviewed_at or datetime.now(timezone.utc)
        self._save(incident)
        return incident

    def set_feedback(self, incident_id: str, feedback: ReviewerFeedback, note: str | None) -> Incident | None:
        incident = self.get(incident_id)
        if incident is None:
            return None
        incident.feedback = feedback
        incident.feedback_note = note
        incident.status = IncidentStatus.ACKNOWLEDGED
        incident.reviewed_at = datetime.now(timezone.utc)
        self._save(incident)
        return incident

    def export_feedback(self) -> str:
        """JSON lines of reviewed incidents, for evaluation."""
        return "\n".join(json.dumps(i.model_dump(mode="json")) for i in self.list() if i.feedback)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
