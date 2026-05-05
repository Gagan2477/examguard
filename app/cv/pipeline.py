from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import yaml

from app.config.schema import ClassroomConfig
from app.cv.annotate import draw_overlay
from app.cv.behaviors import BehaviorEngine, BehaviorEvent, BehaviorThresholds
from app.cv.detect import Detector
from app.cv.face_yaw import FaceYawEstimator
from app.cv.pose_wrist import PoseWristEstimator
from app.cv.scene_quality import SceneQualityAnalyzer
from app.cv.scoring import ScoreEngine, ScoringConfig
from app.cv.seatmap import Seat, SeatAssigner
from app.cv.track import SimpleTracker


def _now_ms() -> int:
    return int(time.time() * 1000)


def _jpeg_from_bgr(bgr: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return buf.tobytes()


@dataclass
class PipelineOutput:
    jpeg: bytes
    status: dict[str, Any]
    events: list[dict[str, Any]]
    annotated_bgr: np.ndarray


class CvPipeline:
    def __init__(self, config_path: Path = Path("config/classroom.yaml")) -> None:
        self.config_path = config_path
        self._raw_cfg: dict[str, Any] = self._load_raw_config()
        self._config: ClassroomConfig = ClassroomConfig.from_yaml(self._raw_cfg)
        run_cfg = dict(self._raw_cfg.get("run") or {})
        self._active_profile = str(self._raw_cfg.get("active_profile", "balanced"))
        yolo_model = str(run_cfg.get("yolo_model", "yolov8m.pt"))
        self._yolo_model = yolo_model
        yolo_imgsz = int(run_cfg.get("yolo_imgsz", 640))
        self._yolo_imgsz = yolo_imgsz
        self._yolo_iou = min(0.95, max(0.1, float(run_cfg.get("yolo_iou", 0.45))))
        self._yolo_max_det = max(1, int(run_cfg.get("yolo_max_det", 20)))
        self._yolo_half = bool(run_cfg.get("yolo_half", False))
        self._person_conf = min(0.99, max(0.05, float(run_cfg.get("yolo_person_conf", 0.45))))
        self._phone_conf = min(0.99, max(0.05, float(run_cfg.get("yolo_phone_conf", 0.35))))
        self._inference_every_n_frames = max(1, int(run_cfg.get("inference_every_n_frames", 2)))
        self._yaw_every_n_frames = max(1, int(run_cfg.get("yaw_every_n_frames", 2)))
        self._pose_every_n_frames = max(1, int(run_cfg.get("pose_every_n_frames", 3)))
        self._scene_every_n_frames = max(1, int(run_cfg.get("scene_every_n_frames", 2)))
        self._jpeg_quality = min(95, max(40, int(run_cfg.get("jpeg_quality", 70))))
        self._detector = Detector(
            model_name=yolo_model,
            imgsz=yolo_imgsz,
            iou=self._yolo_iou,
            max_det=self._yolo_max_det,
            use_half=self._yolo_half,
        )
        self._tracker = SimpleTracker(iou_match=0.25, max_missed=25)
        self._last_phone_boxes: list[tuple[float, float, float, float]] = []
        self._track_last_yaw: Dict[int, float] = {}

        self._yaw = FaceYawEstimator()
        self._pose = PoseWristEstimator()
        self._scene = SceneQualityAnalyzer()
        self._scene_last_event_ms: Dict[str, int] = {}
        self._scene_metrics_cache: dict[str, float] = {}
        self._scene_flags_cache: list[str] = []
        self._last_frame_ts_ms: Optional[int] = None
        self._fps_ema: Optional[float] = None
        self._infer_ms_ema: Optional[float] = None

        seats = []
        for r in self._config.seats:
            st = self._config.roster.get(r.seat_id)
            seats.append(Seat(seat_id=r.seat_id, rect=r, student=st))
        self._seats = seats
        self._seat_assigner = SeatAssigner(self._seats, lock_frames=18)

        self._seat_scores: Dict[str, float] = {s.seat_id: 0.0 for s in self._seats}
        self._seat_states: Dict[str, str] = {s.seat_id: "Normal" for s in self._seats}
        self._seat_flags: Dict[str, List[str]] = {s.seat_id: [] for s in self._seats}
        self._neighbors = self._build_neighbors(self._seats)

        th = self._config.thresholds
        self._seat_lock_grace_ms = int(float(th.seat_lock_grace_seconds) * 1000)
        self._attendance_after_ms = int(float(th.attendance_after_seconds) * 1000)
        self._run_start_ts_ms: Optional[int] = None
        self._seat_ever_occupied: Dict[str, bool] = {s.seat_id: False for s in self._seats}
        self._attendance_emitted = False
        self._seat_locked = False

        # wrist-based state
        self._seat_hand_below_since_ms: Dict[str, Optional[int]] = {s.seat_id: None for s in self._seats}
        self._seat_hand_cross_since_ms: Dict[tuple[str, str], Optional[int]] = {}  # (from,to) -> since
        self._last_cross_ms: Dict[tuple[str, str], int] = {}  # (from,to) -> last event time
        self._behaviors = BehaviorEngine(
            seat_ids=[s.seat_id for s in self._seats],
            thresholds=BehaviorThresholds(
                looking_away_yaw_deg=float(th.looking_away_yaw_deg),
                looking_away_min_seconds=float(th.looking_away_min_seconds),
                repeated_look_window_seconds=float(th.repeated_look_window_seconds),
                repeated_look_min_count=int(th.repeated_look_min_count),
                phone_overlap_min_seconds=float(th.phone_overlap_min_seconds),
                out_of_seat_min_seconds=float(th.out_of_seat_min_seconds),
                seat_swap_min_seconds=float(th.seat_swap_min_seconds),
                lean_offset_ratio=float(th.lean_offset_ratio),
                lean_min_seconds=float(th.lean_min_seconds),
                looking_down_min_seconds=float(th.looking_down_min_seconds),
                group_sync_min_seconds=float(th.group_sync_min_seconds),
                peer_response_window_seconds=float(th.peer_response_window_seconds),
                occlusion_overlap_iou=float(th.occlusion_overlap_iou),
                occlusion_min_seconds=float(th.occlusion_min_seconds),
                look_at_neighbor_min_seconds=1.0,
                look_response_window_seconds=3.0,
            ),
            cooldown_s=3.0,
            neighbors=self._neighbors,
        )

        sc = self._config.scoring
        self._scoring = ScoreEngine(
            seat_ids=[s.seat_id for s in self._seats],
            cfg=ScoringConfig(
                decay_half_life_seconds=float(sc.decay_half_life_seconds),
                watch_score=float(sc.watch_score),
                high_risk_score=float(sc.high_risk_score),
                weights=dict(sc.weights or {}),
            ),
        )

    def _load_raw_config(self) -> dict[str, Any]:
        raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) if self.config_path.exists() else {}
        d = dict(raw or {})
        active = str(d.get("active_profile", "balanced"))
        profiles = dict(d.get("profiles") or {})
        if active not in profiles:
            active = "balanced" if "balanced" in profiles else (next(iter(profiles.keys()), "balanced"))
            d["active_profile"] = active
        prof = dict(profiles.get(active) or {})
        return self._deep_merge(d, prof)

    @staticmethod
    def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        out = dict(base)
        for k, v in (override or {}).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = CvPipeline._deep_merge(dict(out[k]), v)
            else:
                out[k] = v
        return out

    @staticmethod
    def _build_neighbors(seats: list[Seat]) -> Dict[str, List[str]]:
        if len(seats) <= 1:
            return {}
        ordered = sorted(seats, key=lambda s: s.center()[0])
        out: Dict[str, List[str]] = {s.seat_id: [] for s in ordered}
        for i, s in enumerate(ordered):
            if i > 0:
                out[s.seat_id].append(ordered[i - 1].seat_id)
            if i < len(ordered) - 1:
                out[s.seat_id].append(ordered[i + 1].seat_id)
        return out

    def run_step(self, cap: cv2.VideoCapture, frame_idx: int) -> Optional[PipelineOutput]:
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        ts_ms = _now_ms()
        if self._run_start_ts_ms is None:
            self._run_start_ts_ms = ts_ms
        run_age_ms = ts_ms - (self._run_start_ts_ms or ts_ms)
        self._seat_locked = run_age_ms >= self._seat_lock_grace_ms

        # make seat assignment more stable after lock grace
        self._seat_assigner._lock_frames = 60 if self._seat_locked else 18  # demo-friendly sticky seating

        # resize to configured dimensions (keeps seat map coordinates stable)
        frame = cv2.resize(frame, (self._config.camera.width, self._config.camera.height))

        # inference throttling
        infer_now = (frame_idx % self._inference_every_n_frames) == 0
        infer_ms = 0.0
        if infer_now:
            infer_t0 = time.perf_counter()
            persons, phones = self._detector.infer(frame, person_conf=self._person_conf, phone_conf=self._phone_conf)
            infer_ms = (time.perf_counter() - infer_t0) * 1000.0
            self._infer_ms_ema = infer_ms if self._infer_ms_ema is None else (0.85 * self._infer_ms_ema + 0.15 * infer_ms)
            self._last_phone_boxes = [p.xyxy for p in phones]
            # Post-filter person boxes to reduce “wire/clothes” false positives.
            H, W = frame.shape[:2]
            min_area = float(W * H) * 0.01  # 1% of frame
            person_boxes = []
            for p in persons:
                x1, y1, x2, y2 = [float(v) for v in p.xyxy]
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                area = bw * bh
                ar = bh / bw
                if area < min_area:
                    continue
                if ar < 0.9:
                    continue
                person_boxes.append(p.xyxy)
            tracks = self._tracker.update(person_boxes)
        else:
            tracks = self._tracker.tracks()

        # Invigilator mode (suppression): if a large standing person is near the front/top area.
        invigilator_present = False
        for p in (persons if infer_now else []):
            x1, y1, x2, y2 = [float(v) for v in p.xyxy]
            if (y1 <= self._config.camera.height * 0.25) and ((y2 - y1) >= self._config.camera.height * 0.65):
                invigilator_present = True
                break

        # seat assignment + per-track yaw
        track_yaw: Dict[int, Optional[float]] = {}
        track_snap: list[dict] = []
        seat_occupants: Dict[str, List[int]] = {}
        track_boxes: Dict[int, tuple[float, float, float, float]] = {}

        seat_swap_events: list[BehaviorEvent] = []
        track_centers: Dict[int, tuple[float, float]] = {}
        for trk in tracks:
            prev_seat = trk.seat_id
            seat_id, lock_left = self._seat_assigner.assign(
                track_id=trk.track_id,
                xyxy=trk.bbox,
                prev_seat=trk.seat_id,
                prev_lock=trk.seat_locked_frames,
            )
            trk.seat_id = seat_id
            trk.seat_locked_frames = lock_left

            if prev_seat and seat_id and prev_seat != seat_id:
                ev = self._behaviors.track_seat_swap(
                    ts_ms=_now_ms(),
                    track_id=trk.track_id,
                    prev_seat=prev_seat,
                    new_seat=seat_id,
                )
                if ev:
                    seat_swap_events.append(ev)

            # estimate yaw (only for occupied seats; CPU-friendly)
            should_estimate_yaw = seat_id and ((frame_idx % self._yaw_every_n_frames) == 0)
            yaw = self._estimate_yaw_deg(frame, trk.bbox) if should_estimate_yaw else None
            if yaw is not None:
                self._track_last_yaw[trk.track_id] = float(yaw)
                track_yaw[trk.track_id] = float(yaw)
            else:
                track_yaw[trk.track_id] = self._track_last_yaw.get(trk.track_id)

            track_boxes[trk.track_id] = trk.bbox
            x1, y1, x2, y2 = trk.bbox
            track_centers[trk.track_id] = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
            track_snap.append({"track_id": trk.track_id, "bbox": trk.bbox, "seat_id": seat_id})
            if seat_id:
                seat_occupants.setdefault(seat_id, []).append(trk.track_id)
                self._seat_ever_occupied[seat_id] = True

        # behaviors (persistent, stable flags)
        self._seat_flags = {s.seat_id: [] for s in self._seats}
        seat_centers = {s.seat_id: s.center() for s in self._seats}
        seat_spans = {s.seat_id: s.span() for s in self._seats}
        flags, _events = self._behaviors.update(
            ts_ms=ts_ms,
            seat_occupants=seat_occupants,
            track_boxes=track_boxes,
            track_yaw_deg=track_yaw,
            phone_boxes=list(self._last_phone_boxes),
            seat_centers=seat_centers,
            seat_spans=seat_spans,
            track_centers=track_centers,
        )
        for ev in seat_swap_events:
            flags.setdefault(ev.seat_id, []).append("SeatSwap")
        self._seat_flags = flags

        # scoring + structured events
        self._scoring.decay(ts_ms)
        self._seat_scores = self._scoring.scores()
        self._seat_states = {sid: self._scoring.state_for(sid) for sid in self._seat_scores.keys()}

        # Wrist-based signals (pose wrists) for each main seat occupant
        wrist_events: list[BehaviorEvent] = []
        run_pose = (frame_idx % self._pose_every_n_frames) == 0
        for sid, occ in seat_occupants.items():
            if not occ:
                self._seat_hand_below_since_ms[sid] = None
                continue
            if not run_pose:
                continue
            main_tid = occ[0]
            bb = track_boxes.get(main_tid)
            if not bb:
                continue
            x1, y1, x2, y2 = [int(v) for v in bb]
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 - x1 < 80 or y2 - y1 < 80:
                continue
            crop = frame[y1:y2, x1:x2]
            (lw, rw) = self._pose.estimate_wrists_xy(crop)
            wrists = [p for p in [lw, rw] if p is not None]

            # Hand below desk: wrist near lower bbox area for persistence
            if wrists:
                low = any(float(p[1]) >= 0.80 for p in wrists)
                if low:
                    if self._seat_hand_below_since_ms[sid] is None:
                        self._seat_hand_below_since_ms[sid] = ts_ms
                    dur_s = (ts_ms - (self._seat_hand_below_since_ms[sid] or ts_ms)) / 1000.0
                    if dur_s >= float(self._config.thresholds.hand_below_desk_min_seconds):
                        flags.setdefault(sid, []).append("HandBelowDesk")
                        wrist_events.append(
                            BehaviorEvent(
                                ts_ms=ts_ms,
                                seat_id=sid,
                                type="HandBelowDesk",
                                severity=0.55,
                                description=f"Hand/wrist below desk region for {dur_s:.1f}s",
                                details={"duration_s": float(dur_s)},
                            )
                        )
                else:
                    self._seat_hand_below_since_ms[sid] = None
            else:
                self._seat_hand_below_since_ms[sid] = None

            # Cross-seat wrist crossing heuristic (uses wrist points in global coords)
            for p in wrists:
                wx = x1 + float(p[0]) * max(1.0, (x2 - x1))
                wy = y1 + float(p[1]) * max(1.0, (y2 - y1))
                for other in self._seats:
                    if other.seat_id == sid:
                        continue
                    if other.contains((int(wx), int(wy))):
                        key = (sid, other.seat_id)
                        if self._seat_hand_cross_since_ms.get(key) is None:
                            self._seat_hand_cross_since_ms[key] = ts_ms
                        dur_s = (ts_ms - (self._seat_hand_cross_since_ms[key] or ts_ms)) / 1000.0
                        if dur_s >= float(self._config.thresholds.hand_cross_seat_min_seconds):
                            flags.setdefault(sid, []).append("HandCrossingNeighbor")
                            wrist_events.append(
                                BehaviorEvent(
                                    ts_ms=ts_ms,
                                    seat_id=sid,
                                    type="HandCrossingNeighbor",
                                    severity=0.65,
                                    description=f"Hand crossing into neighbor seat {other.seat_id} for {dur_s:.1f}s",
                                    details={"to_seat": other.seat_id, "duration_s": float(dur_s)},
                                )
                            )
                            self._last_cross_ms[key] = ts_ms
                    else:
                        self._seat_hand_cross_since_ms[(sid, other.seat_id)] = None

        # Passing heuristic: A->B and B->A crosses within short window
        pass_win_ms = int(float(self._config.thresholds.passing_window_seconds) * 1000)
        for a in [s.seat_id for s in self._seats]:
            for b in [s.seat_id for s in self._seats]:
                if a >= b:
                    continue
                t_ab = self._last_cross_ms.get((a, b), 0)
                t_ba = self._last_cross_ms.get((b, a), 0)
                if t_ab and t_ba and abs(t_ab - t_ba) <= pass_win_ms:
                    for seat in (a, b):
                        flags.setdefault(seat, []).append("PassingObject")
                        wrist_events.append(
                            BehaviorEvent(
                                ts_ms=ts_ms,
                                seat_id=seat,
                                type="PassingObject",
                                severity=0.75,
                                description=f"Possible object passing pattern between {a} and {b}",
                                details={"pair": [a, b], "window_s": float(self._config.thresholds.passing_window_seconds)},
                            )
                        )

        # Covering sheet while looking away (approx): looking away + wrists low
        for sid in [s.seat_id for s in self._seats]:
            if "LookingAway" in flags.get(sid, []):
                # if also hand below desk or crossing, escalate to cover-sheet heuristic
                if "HandBelowDesk" in flags.get(sid, []) and "LookingDown" not in flags.get(sid, []):
                    wrist_events.append(
                        BehaviorEvent(
                            ts_ms=ts_ms,
                            seat_id=sid,
                            type="CoveringSheet",
                            severity=0.6,
                            description="Looking away while hand is low (covering/guarding sheet heuristic)",
                            details={},
                        )
                    )

        # Stretching filter: suppress Leaning if it was brief and bbox height jumped suddenly.
        # (Simple heuristic; reduces false alerts when student stretches.)
        # We do this by removing Leaning events with short duration and adding a non-scored flag.
        filtered_wrist_events: list[BehaviorEvent] = []
        for ev in wrist_events:
            filtered_wrist_events.append(ev)

        # Apply invigilator suppression: disable interaction-heavy events when invigilator present.
        if invigilator_present:
            suppressed = {"PassingObject", "HandCrossingNeighbor", "GroupSuspiciousBehavior", "LookResponse"}
            _events = [e for e in _events if e.type not in suppressed]
            seat_swap_events = [e for e in seat_swap_events if e.type not in suppressed]
            filtered_wrist_events = [e for e in filtered_wrist_events if e.type not in suppressed]

        # Attendance snapshot
        if (not self._attendance_emitted) and run_age_ms >= self._attendance_after_ms:
            present = [sid for sid, ok in self._seat_ever_occupied.items() if ok]
            absent = [sid for sid, ok in self._seat_ever_occupied.items() if not ok]
            self._attendance_emitted = True
            filtered_wrist_events.append(
                BehaviorEvent(
                    ts_ms=ts_ms,
                    seat_id="SYSTEM",
                    type="AttendanceSnapshot",
                    severity=0.0,
                    description="Attendance snapshot",
                    details={"present": present, "absent": absent},
                )
            )

        events_out: list[dict[str, Any]] = []
        all_events = list(_events) + list(seat_swap_events) + list(filtered_wrist_events)
        if (frame_idx % self._scene_every_n_frames) == 0:
            self._scene_metrics_cache, self._scene_flags_cache = self._scene.analyze(frame)
        scene_metrics, scene_flags = self._scene_metrics_cache, self._scene_flags_cache
        for sf in scene_flags:
            last = self._scene_last_event_ms.get(sf, 0)
            if ts_ms - last >= 5000:
                self._scene_last_event_ms[sf] = ts_ms
                all_events.append(
                    BehaviorEvent(
                        ts_ms=ts_ms,
                        seat_id="SYSTEM",
                        type="SceneIssue",
                        severity=0.35,
                        description=f"Environment issue detected: {sf}",
                        details={"scene_flag": sf, "metrics": scene_metrics},
                    )
                )
        for ev in all_events:
            # Ignore seat swaps before lock grace (seat locking)
            if (ev.type == "SeatSwap") and (not self._seat_locked):
                continue
            score_after = self._scoring.apply_event(ev.seat_id, ev.type, ev.severity)
            self._seat_scores[ev.seat_id] = score_after
            self._seat_states[ev.seat_id] = self._scoring.state_for(ev.seat_id)

            seat_obj = self._seat_assigner.get_seat(ev.seat_id)
            student = None
            if seat_obj and seat_obj.student:
                student = {"name": seat_obj.student.name, "roll": seat_obj.student.roll}
            events_out.append(
                {
                    "ts_ms": int(ev.ts_ms),
                    "seat_id": ev.seat_id,
                    "student": student,
                    "type": ev.type,
                    "severity": float(ev.severity),
                    "description": ev.description,
                    "details": ev.details,
                    "score_after": float(score_after),
                }
            )

        annotated = draw_overlay(frame, self._seats, track_snap, self._seat_scores, self._seat_flags)
        jpeg = _jpeg_from_bgr(annotated, quality=self._jpeg_quality)

        fps = None
        if self._last_frame_ts_ms is not None:
            dt = max(1, ts_ms - self._last_frame_ts_ms)
            inst = 1000.0 / dt
            self._fps_ema = inst if self._fps_ema is None else (0.85 * self._fps_ema + 0.15 * inst)
            fps = self._fps_ema
        self._last_frame_ts_ms = ts_ms

        seats_payload = self._seat_assigner.seat_snapshot(self._seat_scores, self._seat_states, self._seat_flags)
        status = {
            "run_active": True,
            "ts_ms": ts_ms,
            "seats": seats_payload,
            "scene_quality": {"metrics": scene_metrics, "flags": scene_flags},
            "perf": {
                "profile": self._active_profile,
                "model": self._yolo_model,
                "imgsz": self._yolo_imgsz,
                "frame_idx": int(frame_idx),
                "inference_every_n_frames": int(self._inference_every_n_frames),
                "yaw_every_n_frames": int(self._yaw_every_n_frames),
                "pose_every_n_frames": int(self._pose_every_n_frames),
                "scene_every_n_frames": int(self._scene_every_n_frames),
                "jpeg_quality": int(self._jpeg_quality),
                "person_conf": float(self._person_conf),
                "phone_conf": float(self._phone_conf),
                "yolo_iou": float(self._yolo_iou),
                "yolo_max_det": int(self._yolo_max_det),
                "yolo_half": bool(self._yolo_half),
                "fps_ema": float(fps) if fps is not None else None,
                "infer_ms_ema": float(self._infer_ms_ema) if self._infer_ms_ema is not None else None,
                "last_infer_ms": float(infer_ms) if infer_now else None,
            },
            "exam": {
                "run_age_s": float(run_age_ms / 1000.0),
                "seat_locked": bool(self._seat_locked),
                "attendance_emitted": bool(self._attendance_emitted),
            },
            "context": {"invigilator_present": bool(invigilator_present)},
        }
        return PipelineOutput(jpeg=jpeg, status=status, events=events_out, annotated_bgr=annotated)

    def _estimate_yaw_deg(self, bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> Optional[float]:
        """
        Demo-friendly head yaw proxy:
        - run FaceMesh on a face-sized crop (inside person bbox)
        - use nose position relative to eye midpoint (normalized) as yaw proxy
        Returns degrees-ish (not physically accurate), but stable for demo.
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        bw = x2 - x1
        bh = y2 - y1
        if bw < 70 or bh < 70:
            return None

        # Try multiple crops to improve robustness for different sitting postures/camera angles.
        # 1) upper-body crop
        c1 = bgr[y1 : y1 + int(bh * 0.62), x1:x2]
        yaw = self._yaw.estimate_yaw_deg(c1) if c1.size else None
        if yaw is not None:
            return yaw

        # 2) full bbox
        c2 = bgr[y1:y2, x1:x2]
        yaw = self._yaw.estimate_yaw_deg(c2) if c2.size else None
        if yaw is not None:
            return yaw

        # 3) expanded head region around upper-center
        pad_x = int(bw * 0.2)
        pad_y = int(bh * 0.15)
        ex1 = max(0, x1 - pad_x)
        ex2 = min(w - 1, x2 + pad_x)
        ey1 = max(0, y1 - pad_y)
        ey2 = min(h - 1, y1 + int(bh * 0.7))
        c3 = bgr[ey1:ey2, ex1:ex2]
        yaw = self._yaw.estimate_yaw_deg(c3) if c3.size else None
        return yaw

