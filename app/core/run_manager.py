from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from collections import deque
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from app.core.run_context import get_or_create_run_dir
from app.cv.pipeline import CvPipeline
from app.storage.events_db import Event, EventsDB


@dataclass
class StudentRef:
    seat_id: str
    name: str
    roll: str


def _now_ms() -> int:
    return int(time.time() * 1000)


def _jpeg_from_bgr(bgr: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return buf.tobytes()


def _placeholder_frame(width: int, height: int, run_active: bool) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (18, 26, 48)
    title = "Run: ACTIVE" if run_active else "Run: STOPPED"
    subtitle = "CV pipeline will stream annotated frames here."
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    cv2.putText(img, "Classroom Cheating Detection Demo", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (235, 236, 255), 2)
    cv2.putText(img, title, (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (110, 168, 255), 2)
    cv2.putText(img, subtitle, (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 176, 255), 2)
    cv2.putText(img, ts, (30, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 176, 255), 2)
    return img


class RunManager:
    """
    Orchestrates a single run:
    - run dir creation
    - events persistence
    - latest annotated frame for MJPEG streaming

    In the next todos, this will host the real CV pipeline loop.
    """

    def __init__(self, runs_root: Path = Path("runs")) -> None:
        self._runs_root = runs_root
        self._lock = threading.Lock()
        self._active = False
        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_status: dict[str, Any] = {"run_active": False, "seats": [], "ts_ms": _now_ms()}
        self._run_dir: Optional[Path] = None
        self._db: Optional[EventsDB] = None
        self._pending_events: list[dict[str, Any]] = []
        self._clip_pre_seconds = 3.0
        self._clip_fps = 15
        self._exam_meta: dict[str, Any] = {}

    def is_active(self) -> bool:
        with self._lock:
            return bool(self._active)

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def latest_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latest_status)

    def pop_events(self, max_items: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            out = self._pending_events[: int(max_items)]
            self._pending_events = self._pending_events[int(max_items) :]
        return out

    def run_dir(self) -> Optional[str]:
        with self._lock:
            return str(self._run_dir) if self._run_dir else None

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._active:
                return {"ok": True, "already_running": True, "run_dir": self.run_dir()}
            self._pending_events = []
            self._active = True
            self._stop_evt.clear()
            self._run_dir = get_or_create_run_dir(self._runs_root)
            self._db = EventsDB(self._run_dir / "events.sqlite", self._run_dir / "events.jsonl")
            self._latest_status = {"run_active": True, "seats": self._latest_status.get("seats", []), "ts_ms": _now_ms(), "error": None}
            # snapshot config + metadata for audit
            try:
                cfg_path = Path("config/classroom.yaml")
                if cfg_path.exists():
                    (self._run_dir / "config_snapshot.yaml").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
            except Exception:
                pass
            try:
                (self._run_dir / "exam_meta.json").write_text(json.dumps(self._exam_meta, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

        self._thread = threading.Thread(target=self._loop, name="RunManagerLoop", daemon=True)
        self._thread.start()
        return {"ok": True, "already_running": False, "run_dir": self.run_dir()}

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if not self._active:
                return {"ok": True, "already_stopped": True, "run_dir": self.run_dir()}
            self._active = False
            self._stop_evt.set()

        t = self._thread
        if t:
            t.join(timeout=2.0)

        with self._lock:
            self._latest_status["run_active"] = False
            self._latest_status["ts_ms"] = _now_ms()
            self._latest_status["error"] = self._latest_status.get("error")
            db = self._db
            self._db = None
        if db:
            db.close()

        return {"ok": True, "already_stopped": False, "run_dir": self.run_dir()}

    def export_report(self) -> dict[str, Any]:
        with self._lock:
            run_dir = self._run_dir
            db = self._db
        if not run_dir or not db:
            return {"ok": False, "error": "no_run"}

        recent = db.list_recent(limit=2000)
        # build top events per student
        per_student: dict[str, list[dict[str, Any]]] = {}
        for e in recent:
            sid = str(e.get("seat_id", ""))
            if sid == "SYSTEM":
                continue
            per_student.setdefault(sid, []).append(e)
        top_events: dict[str, list[dict[str, Any]]] = {}
        for sid, evs in per_student.items():
            evs_sorted = sorted(evs, key=lambda x: float(x.get("severity", 0.0)), reverse=True)
            top_events[sid] = evs_sorted[:5]

        # thresholds/profile snapshot (audit)
        cfg_snap = None
        try:
            cfg_path = run_dir / "config_snapshot.yaml"
            cfg_snap = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else None
        except Exception:
            cfg_snap = None

        report = {
            "run_id": run_dir.name,
            "generated_ts_ms": _now_ms(),
            "exam_meta": self._exam_meta,
            "artifacts": {
                "config_snapshot": str((run_dir / "config_snapshot.yaml")),
                "exam_meta_json": str((run_dir / "exam_meta.json")),
            },
            "stats_per_student": db.stats_per_student(),
            "recent_events": recent,
            "top_events_per_student": top_events,
            "audit": {"config_snapshot_text": cfg_snap},
        }
        (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        html = _report_html(report)
        (run_dir / "report.html").write_text(html, encoding="utf-8")
        return {"ok": True, "run_dir": str(run_dir), "report_json": str(run_dir / "report.json"), "report_html": str(run_dir / "report.html")}

    def _loop(self) -> None:
        try:
            pipeline = CvPipeline()
        except Exception as e:
            self._set_error(f"pipeline_init_failed: {type(e).__name__}: {e}")
            return

        width, height = pipeline._config.camera.width, pipeline._config.camera.height  # placeholder size

        cap = cv2.VideoCapture(int(pipeline._config.camera.device_index))
        if not cap.isOpened():
            self._set_error(f"camera_open_failed: device_index={pipeline._config.camera.device_index}")
            return

        try:
            if pipeline._config.camera.width and pipeline._config.camera.height:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(pipeline._config.camera.width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(pipeline._config.camera.height))
            if pipeline._config.camera.fps:
                cap.set(cv2.CAP_PROP_FPS, float(pipeline._config.camera.fps))

            frame_idx = 0
            ring = deque(maxlen=max(1, int(self._clip_pre_seconds * max(1, self._clip_fps))))
            while not self._stop_evt.is_set():
                try:
                    out = pipeline.run_step(cap, frame_idx=frame_idx)
                    frame_idx += 1
                except Exception as e:
                    self._set_error(f"pipeline_step_failed: {type(e).__name__}: {e}")
                    time.sleep(0.2)
                    continue
                if out is None:
                    frame = _placeholder_frame(width, height, run_active=self.is_active())
                    jpeg = _jpeg_from_bgr(frame, quality=80)
                    status = {
                        "run_active": bool(self._active),
                        "ts_ms": _now_ms(),
                        "seats": self._latest_status.get("seats", []),
                        "error": self._latest_status.get("error"),
                    }
                    with self._lock:
                        self._latest_jpeg = jpeg
                        self._latest_status = status
                    time.sleep(0.10)
                    continue

                # evidence ring buffer (annotated frames)
                ring.append(out.annotated_bgr)

                with self._lock:
                    self._latest_jpeg = out.jpeg
                    self._latest_status = dict(out.status)
                    self._latest_status["error"] = self._latest_status.get("error")
                    if out.events:
                        # attach evidence paths before publishing/persisting
                        run_dir = self._run_dir
                        enriched: list[dict[str, Any]] = []
                        for e in out.events:
                            if run_dir:
                                ev_path = self._write_evidence_clip(run_dir=run_dir, event=e, frames=list(ring))
                                if ev_path:
                                    e = dict(e)
                                    e["evidence_path"] = ev_path
                            enriched.append(e)
                        self._pending_events.extend(enriched)
                        out.events = enriched
                # persist events (best-effort)
                if out.events:
                    with self._lock:
                        db = self._db
                    if db:
                        for e in out.events:
                            st = e.get("student") or {}
                            db.add(
                                Event(
                                    ts_ms=int(e.get("ts_ms", _now_ms())),
                                    seat_id=str(e.get("seat_id", "")),
                                    roll=str(st.get("roll", "")),
                                    name=str(st.get("name", "")),
                                    event_type=str(e.get("type", "")),
                                    severity=float(e.get("severity", 0.0)),
                                    details=dict(e.get("details") or {}),
                                    evidence_path=e.get("evidence_path"),
                                )
                            )
                time.sleep(0.001)
        finally:
            cap.release()
            with self._lock:
                self._active = False
                self._latest_status["run_active"] = False
                self._latest_status["ts_ms"] = _now_ms()

    def _set_error(self, msg: str) -> None:
        with self._lock:
            self._latest_status = {
                "run_active": bool(self._active),
                "ts_ms": _now_ms(),
                "seats": self._latest_status.get("seats", []),
                "error": str(msg),
            }

    def _write_evidence_clip(self, *, run_dir: Path, event: dict[str, Any], frames: list[np.ndarray]) -> Optional[str]:
        if not frames:
            return None
        clips_dir = run_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        ts_ms = int(event.get("ts_ms", _now_ms()))
        seat_id = str(event.get("seat_id", "seat"))
        ev_type = str(event.get("type", "event"))
        safe = "".join(c for c in f"{ts_ms}_{seat_id}_{ev_type}" if c.isalnum() or c in ("-", "_"))
        out_path = clips_dir / f"{safe}.mp4"

        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(out_path), fourcc, float(self._clip_fps), (int(w), int(h)))
        try:
            for f in frames:
                if f is None:
                    continue
                if f.shape[0] != h or f.shape[1] != w:
                    f = cv2.resize(f, (w, h))
                vw.write(f)
        finally:
            vw.release()

        # store as relative path for dashboard usage later
        return str(out_path.relative_to(run_dir))


def _report_html(report: dict[str, Any]) -> str:
    stats = report.get("stats_per_student", [])
    rows = "\n".join(
        f"<tr><td>{s['seat_id']}</td><td>{s['name']}</td><td>{s['roll']}</td><td>{s['n_events']}</td><td>{s['max_severity']:.1f}</td></tr>"
        for s in stats
    )
    empty_row = '<tr><td colspan="5">No events recorded.</td></tr>'
    # Add evidence links if present
    ev_rows = ""
    for e in report.get("recent_events", []):
        evp = e.get("evidence_path")
        link = f'<a href="/api/run/clip/{evp}">clip</a>' if evp else ""
        ev_rows += f"<tr><td>{e.get('seat_id','')}</td><td>{e.get('name','')}</td><td>{e.get('event_type','')}</td><td>{e.get('severity',0):.2f}</td><td>{link}</td></tr>\n"

    meta = report.get("exam_meta") or {}
    meta_html = "".join(f"<div><b>{k}:</b> {meta.get(k,'')}</div>" for k in ["subject", "invigilator", "room"])

    # Top events per student (product-like summary)
    tops = report.get("top_events_per_student") or {}
    top_html = ""
    for sid, evs in tops.items():
        items = "".join(
            f"<li>{e.get('event_type','')} (sev={float(e.get('severity',0.0)):.2f})</li>" for e in evs
        )
        top_html += f"<div><b>{sid}</b><ul>{items}</ul></div>"

    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Run report {report.get('run_id','')}</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, Segoe UI, Roboto, Arial; margin: 24px; }}
    h1 {{ margin: 0 0 10px 0; }}
    .muted {{ color: #555; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 14px; }}
    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
    th {{ background: #f4f6fb; }}
  </style>
</head>
<body>
  <h1>Cheating Detection Report</h1>
  <div class="muted">Run: <b>{report.get('run_id','')}</b> • Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}</div>
  {meta_html}
  <h2>Per-student summary</h2>
  <table>
    <thead><tr><th>Seat</th><th>Name</th><th>Roll</th><th>#Events</th><th>Max severity</th></tr></thead>
    <tbody>{rows if rows else empty_row}</tbody>
  </table>

  <h2>Top events per student</h2>
  {top_html if top_html else '<div>No student events.</div>'}

  <h2>Evidence timeline (latest)</h2>
  <table>
    <thead><tr><th>Seat</th><th>Name</th><th>Type</th><th>Severity</th><th>Evidence</th></tr></thead>
    <tbody>{ev_rows if ev_rows else '<tr><td colspan="5">No events.</td></tr>'}</tbody>
  </table>
</body>
</html>"""

