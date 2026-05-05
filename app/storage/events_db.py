from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class Event:
    ts_ms: int
    seat_id: str
    roll: str
    name: str
    event_type: str
    severity: float
    details: Dict[str, Any]
    evidence_path: Optional[str] = None


class EventsDB:
    def __init__(self, db_path: Path, jsonl_path: Path) -> None:
        self.db_path = db_path
        self.jsonl_path = jsonl_path
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS events (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              ts_ms INTEGER NOT NULL,
              seat_id TEXT NOT NULL,
              roll TEXT NOT NULL,
              name TEXT NOT NULL,
              event_type TEXT NOT NULL,
              severity REAL NOT NULL,
              details_json TEXT NOT NULL,
              evidence_path TEXT
            )
            """
        )
        self._conn.commit()

    def add(self, ev: Event) -> None:
        details_json = json.dumps(ev.details, ensure_ascii=False)
        self._conn.execute(
            """
            INSERT INTO events(ts_ms, seat_id, roll, name, event_type, severity, details_json, evidence_path)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ev.ts_ms, ev.seat_id, ev.roll, ev.name, ev.event_type, float(ev.severity), details_json, ev.evidence_path),
        )
        self._conn.commit()
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "ts_ms": ev.ts_ms,
                        "seat_id": ev.seat_id,
                        "roll": ev.roll,
                        "name": ev.name,
                        "event_type": ev.event_type,
                        "severity": ev.severity,
                        "details": ev.details,
                        "evidence_path": ev.evidence_path,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    def list_recent(self, limit: int = 100) -> list[dict]:
        cur = self._conn.execute(
            "SELECT ts_ms, seat_id, roll, name, event_type, severity, details_json, evidence_path FROM events ORDER BY id DESC LIMIT ?",
            (int(limit),),
        )
        out: list[dict] = []
        for row in cur.fetchall():
            ts_ms, seat_id, roll, name, event_type, severity, details_json, evidence_path = row
            out.append(
                {
                    "ts_ms": int(ts_ms),
                    "seat_id": seat_id,
                    "roll": roll,
                    "name": name,
                    "event_type": event_type,
                    "severity": float(severity),
                    "details": json.loads(details_json),
                    "evidence_path": evidence_path,
                }
            )
        return out

    def stats_per_student(self) -> list[dict]:
        cur = self._conn.execute(
            """
            SELECT seat_id, roll, name,
                   COUNT(*) as n_events,
                   AVG(severity) as avg_sev,
                   MAX(severity) as max_sev
            FROM events
            GROUP BY seat_id, roll, name
            ORDER BY max_sev DESC, n_events DESC
            """
        )
        return [
            {
                "seat_id": r[0],
                "roll": r[1],
                "name": r[2],
                "n_events": int(r[3]),
                "avg_severity": float(r[4] or 0.0),
                "max_severity": float(r[5] or 0.0),
            }
            for r in cur.fetchall()
        ]

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

