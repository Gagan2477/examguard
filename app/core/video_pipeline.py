from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.behavior.scoring import BehaviorScorer
from app.core.config import AppConfig, Seat, load_config
from app.core.geometry import bbox_center_xyxy, point_in_polygon, polygon_to_np
from app.infer.head_pose import HeadPoseEstimator
from app.infer.yolo import Det, YoloDetector
from app.storage.events_db import Event, EventsDB


PERSON_CLS = 0
PHONE_CLS = 67  # COCO


@dataclass(frozen=True)
class SeatSignals:
    has_person: bool
    person_det: Optional[Det]
    yaw_deg: Optional[float]
    pitch_deg: Optional[float]
    has_phone: bool


class FrameHub:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._ts_ms: int = 0

    def update(self, frame_bgr: np.ndarray, ts_ms: int) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        with self._lock:
            self._jpeg = buf.tobytes()
            self._ts_ms = ts_ms

    def get(self) -> Tuple[Optional[bytes], int]:
        with self._lock:
            return self._jpeg, self._ts_ms


class EvidenceWriter:
    """
    Simple global ring buffer of recent frames.
    On event: saves pre_seconds and post_seconds around the trigger as a mp4.
    """

    def __init__(self, run_dir: Path, enabled: bool, pre_s: float, post_s: float, target_fps: int) -> None:
        self.enabled = enabled
        self.pre_s = pre_s
        self.post_s = post_s
        self.target_fps = max(5, int(target_fps))
        self.run_dir = run_dir
        self._lock = threading.Lock()
        self._buf: List[Tuple[int, np.ndarray]] = []
        self._max_len = int((pre_s + post_s + 2.0) * self.target_fps)

    def push(self, ts_ms: int, frame_bgr: np.ndarray) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._buf.append((ts_ms, frame_bgr.copy()))
            if len(self._buf) > self._max_len:
                self._buf = self._buf[-self._max_len :]

    def save_clip_async(self, trigger_ts_ms: int, filename_stem: str) -> Optional[str]:
        if not self.enabled:
            return None
        with self._lock:
            frames = list(self._buf)
        if not frames:
            return None

        pre_ms = int(self.pre_s * 1000)
        post_ms = int(self.post_s * 1000)
        start = trigger_ts_ms - pre_ms
        end = trigger_ts_ms + post_ms
        selected = [(ts, fr) for ts, fr in frames if start <= ts <= end]
        if len(selected) < max(3, int(self.target_fps * 0.8)):
            return None

        out_path = (self.run_dir / "evidence" / f"{filename_stem}.mp4").as_posix()

        def _writer() -> None:
            h, w = selected[0][1].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(out_path, fourcc, float(self.target_fps), (w, h))
            for _, fr in selected:
                vw.write(fr)
            vw.release()

        threading.Thread(target=_writer, daemon=True).start()
        return out_path


class VideoPipeline:
    def __init__(self, app_root: Path, run_dir: Path) -> None:
        self.app_root = app_root
        self.run_dir = run_dir

        self.cfg: AppConfig = load_config(app_root / "config" / "classroom.yaml")
        self.seats: List[Seat] = self.cfg.classroom.seats
        self.seat_polys_np: Dict[str, np.ndarray] = {s.seat_id: polygon_to_np(s.polygon) for s in self.seats}

        self.detector = YoloDetector(self.cfg.run.yolo_model, imgsz=self.cfg.run.yolo_imgsz)
        self.headpose = HeadPoseEstimator()
        self.scorer = BehaviorScorer(self.seats, self.cfg.thresholds)

        self.events = EventsDB(
            db_path=run_dir / "events.sqlite",
            jsonl_path=run_dir / "events.jsonl",
        )
        self.evidence = EvidenceWriter(
            run_dir=run_dir,
            enabled=self.cfg.evidence.enabled,
            pre_s=self.cfg.evidence.pre_seconds,
            post_s=self.cfg.evidence.post_seconds,
            target_fps=self.cfg.run.target_fps,
        )

        self.frame_hub = FrameHub()

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._latest_scores: Dict[str, float] = {s.seat_id: 0.0 for s in self.seats}
        self._scores_lock = threading.Lock()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def get_scores(self) -> Dict[str, float]:
        with self._scores_lock:
            return dict(self._latest_scores)

    def _assign_persons_to_seats(self, persons: List[Det]) -> Dict[str, Det]:
        assigned: Dict[str, Det] = {}
        for det in sorted(persons, key=lambda d: d.conf, reverse=True):
            c = bbox_center_xyxy(det.xyxy)
            for seat in self.seats:
                if seat.seat_id in assigned:
                    continue
                if point_in_polygon(c, seat.polygon):
                    assigned[seat.seat_id] = det
                    break
        return assigned

    def _phones_in_seats(self, phones: List[Det]) -> Dict[str, bool]:
        out = {s.seat_id: False for s in self.seats}
        for ph in phones:
            c = bbox_center_xyxy(ph.xyxy)
            for seat in self.seats:
                if out[seat.seat_id]:
                    continue
                if point_in_polygon(c, seat.polygon):
                    out[seat.seat_id] = True
        return out

    def _run_loop(self) -> None:
        cap = cv2.VideoCapture(int(self.cfg.run.camera_index))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        target_dt = 1.0 / max(5, int(self.cfg.run.target_fps))

        frame_i = 0
        last_infer_s = 0.0
        while not self._stop.is_set():
            t0 = time.time()
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            ts_ms = int(time.time() * 1000)
            self.evidence.push(ts_ms, frame)

            do_infer = (frame_i % max(1, int(self.cfg.run.inference_every_n_frames))) == 0
            frame_i += 1

            seat_signals: Dict[str, SeatSignals] = {
                s.seat_id: SeatSignals(False, None, None, None, False) for s in self.seats
            }

            if do_infer:
                last_infer_s = t0
                dets = self.detector.infer(frame, classes=[PERSON_CLS, PHONE_CLS], conf=0.25)
                persons = [d for d in dets if d.cls == PERSON_CLS]
                phones = [d for d in dets if d.cls == PHONE_CLS]

                assigned = self._assign_persons_to_seats(persons)
                phone_map = self._phones_in_seats(phones)

                for seat in self.seats:
                    pdet = assigned.get(seat.seat_id)
                    if pdet is None:
                        seat_signals[seat.seat_id] = SeatSignals(False, None, None, None, phone_map[seat.seat_id])
                        continue

                    x1, y1, x2, y2 = [int(v) for v in pdet.xyxy]
                    # Use upper part of the person bbox as face ROI heuristic
                    roi = (x1, y1, x2, y1 + int((y2 - y1) * 0.6))
                    hp = self.headpose.estimate(frame, roi)
                    yaw = hp.yaw_deg if hp else None
                    pitch = hp.pitch_deg if hp else None

                    seat_signals[seat.seat_id] = SeatSignals(True, pdet, yaw, pitch, phone_map[seat.seat_id])

            # Update scoring and generate events
            now_s = time.time()
            for seat in self.seats:
                sig = seat_signals[seat.seat_id]
                upd = self.scorer.update(
                    seat_id=seat.seat_id,
                    now_s=now_s,
                    has_person=sig.has_person,
                    yaw_deg=sig.yaw_deg,
                    pitch_deg=sig.pitch_deg,
                    has_phone=sig.has_phone,
                )
                with self._scores_lock:
                    self._latest_scores[seat.seat_id] = float(upd["score"])

                event_type = str(upd.get("event") or "")
                if event_type:
                    sev = float(upd.get("severity") or 0.0)
                    student = seat.student
                    evidence_path = None
                    if self.cfg.evidence.enabled:
                        evidence_path = self.evidence.save_clip_async(
                            trigger_ts_ms=ts_ms,
                            filename_stem=f"{ts_ms}_{seat.seat_id}_{event_type}",
                        )
                    self.events.add(
                        Event(
                            ts_ms=ts_ms,
                            seat_id=seat.seat_id,
                            roll=student.roll,
                            name=student.name,
                            event_type=event_type,
                            severity=sev,
                            details={
                                "yaw_deg": sig.yaw_deg,
                                "pitch_deg": sig.pitch_deg,
                                "has_phone": sig.has_phone,
                                "last_infer_s": last_infer_s,
                            },
                            evidence_path=evidence_path,
                        )
                    )

            # Draw overlays
            overlay = frame.copy()
            for seat in self.seats:
                poly = self.seat_polys_np[seat.seat_id]
                score = self.get_scores().get(seat.seat_id, 0.0)
                color = (0, 220, 0)
                if score >= 2.5:
                    color = (0, 0, 255)
                elif score >= 1.2:
                    color = (0, 165, 255)
                cv2.polylines(overlay, [poly], isClosed=True, color=color, thickness=2)
                cx, cy = seat.polygon[0]
                cv2.putText(
                    overlay,
                    f"{seat.seat_id} {seat.student.roll} {seat.student.name}  score={score:.2f}",
                    (int(cx), int(cy) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            self.frame_hub.update(overlay, ts_ms)

            # Frame pacing
            elapsed = time.time() - t0
            sleep_s = target_dt - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

        cap.release()

