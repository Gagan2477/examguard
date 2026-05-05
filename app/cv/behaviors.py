from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def _now_ms() -> int:
    return int(time.time() * 1000)


Box = Tuple[float, float, float, float]


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _iou_xyxy(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a_area = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    b_area = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    return float(inter / (a_area + b_area - inter + 1e-9))


@dataclass(frozen=True)
class BehaviorThresholds:
    looking_away_yaw_deg: float = 28.0
    looking_away_min_seconds: float = 2.0
    repeated_look_window_seconds: float = 20.0
    repeated_look_min_count: int = 3
    phone_overlap_min_seconds: float = 1.0
    out_of_seat_min_seconds: float = 3.0
    seat_swap_min_seconds: float = 3.0
    lean_offset_ratio: float = 0.28
    lean_min_seconds: float = 1.2
    looking_down_min_seconds: float = 2.5
    group_sync_min_seconds: float = 1.2
    peer_response_window_seconds: float = 3.0
    occlusion_overlap_iou: float = 0.35
    occlusion_min_seconds: float = 1.0
    look_at_neighbor_min_seconds: float = 1.0
    look_response_window_seconds: float = 3.0


@dataclass(frozen=True)
class BehaviorEvent:
    ts_ms: int
    seat_id: str
    type: str
    severity: float
    description: str
    details: dict


class BehaviorEngine:
    """
    Produces stable, demo-friendly behaviors using temporal persistence and cooldowns.

    Signals:
    - LookingAway (yaw proxy)
    - PhoneDetected (overlap with person bbox)
    - OutOfSeat (seat has no occupant)
    - SeatSwap (track moved to different seat and stayed)
    - MultiplePeopleInSeat (2+ tracks assigned same seat)
    """

    def __init__(
        self,
        seat_ids: List[str],
        thresholds: BehaviorThresholds,
        cooldown_s: float = 3.0,
        neighbors: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self.t = thresholds
        self.cooldown_ms = int(cooldown_s * 1000)

        self._seat_ids = seat_ids
        self._neighbors = neighbors or {}
        self._seat_last_seen_ms: Dict[str, int] = {sid: 0 for sid in seat_ids}
        self._seat_empty_since_ms: Dict[str, Optional[int]] = {sid: None for sid in seat_ids}
        self._seat_last_event_ms: Dict[tuple[str, str], int] = {}

        self._seat_look_away_since_ms: Dict[str, Optional[int]] = {sid: None for sid in seat_ids}
        self._seat_look_away_marked: Dict[str, bool] = {sid: False for sid in seat_ids}
        self._seat_look_episodes_ms: Dict[str, List[int]] = {sid: [] for sid in seat_ids}
        self._seat_phone_since_ms: Dict[str, Optional[int]] = {sid: None for sid in seat_ids}
        self._seat_multi_since_ms: Dict[str, Optional[int]] = {sid: None for sid in seat_ids}
        self._seat_lean_since_ms: Dict[str, Optional[int]] = {sid: None for sid in seat_ids}
        self._seat_face_missing_since_ms: Dict[str, Optional[int]] = {sid: None for sid in seat_ids}
        self._pair_sync_since_ms: Dict[tuple[str, str], Optional[int]] = {}
        self._pair_occlusion_since_ms: Dict[tuple[str, str], Optional[int]] = {}
        self._pair_last_look_ms: Dict[tuple[str, str], int] = {}
        self._seat_look_at_since_ms: Dict[tuple[str, str], Optional[int]] = {}
        self._pair_last_look_at_ms: Dict[tuple[str, str], int] = {}

        self._track_seat_change: Dict[int, tuple[Optional[str], Optional[str], Optional[int]]] = {}
        # track_id -> (from_seat, to_seat, since_ms)

    def _cooldown_ok(self, seat_id: str, ev_type: str, ts_ms: int) -> bool:
        k = (seat_id, ev_type)
        last = self._seat_last_event_ms.get(k, 0)
        if ts_ms - last < self.cooldown_ms:
            return False
        self._seat_last_event_ms[k] = ts_ms
        return True

    def update(
        self,
        *,
        ts_ms: int,
        seat_occupants: Dict[str, List[int]],
        track_boxes: Dict[int, Box],
        track_yaw_deg: Dict[int, Optional[float]],
        phone_boxes: List[Box],
        seat_centers: Dict[str, Tuple[float, float]],
        seat_spans: Dict[str, float],
        track_centers: Dict[int, Tuple[float, float]],
    ) -> tuple[Dict[str, List[str]], List[BehaviorEvent]]:
        flags: Dict[str, List[str]] = {sid: [] for sid in self._seat_ids}
        events: List[BehaviorEvent] = []

        # Out-of-seat
        for sid in self._seat_ids:
            occ = seat_occupants.get(sid, [])
            if occ:
                self._seat_last_seen_ms[sid] = ts_ms
                self._seat_empty_since_ms[sid] = None
            else:
                if self._seat_empty_since_ms[sid] is None:
                    self._seat_empty_since_ms[sid] = ts_ms
                dur_s = (ts_ms - (self._seat_empty_since_ms[sid] or ts_ms)) / 1000.0
                if dur_s >= self.t.out_of_seat_min_seconds:
                    flags[sid].append("OutOfSeat")
                    if self._cooldown_ok(sid, "OutOfSeat", ts_ms):
                        events.append(
                            BehaviorEvent(
                                ts_ms=ts_ms,
                                seat_id=sid,
                                type="OutOfSeat",
                                severity=0.7,
                                description=f"Seat empty for {dur_s:.1f}s",
                                details={"empty_for_s": float(dur_s)},
                            )
                        )

        # MultiplePeopleInSeat
        for sid, occ in seat_occupants.items():
            if len(occ) >= 2:
                if self._seat_multi_since_ms[sid] is None:
                    self._seat_multi_since_ms[sid] = ts_ms
                dur_s = (ts_ms - (self._seat_multi_since_ms[sid] or ts_ms)) / 1000.0
                if dur_s >= 1.0:
                    flags[sid].append("MultiplePeopleInSeat")
                    if self._cooldown_ok(sid, "MultiplePeopleInSeat", ts_ms):
                        events.append(
                            BehaviorEvent(
                                ts_ms=ts_ms,
                                seat_id=sid,
                                type="MultiplePeopleInSeat",
                                severity=0.9,
                                description=f"{len(occ)} people in same seat region",
                                details={"n_people": int(len(occ)), "track_ids": list(occ)},
                            )
                        )
            else:
                self._seat_multi_since_ms[sid] = None

        # Looking away + phone overlap for seats with one main occupant
        for sid, occ in seat_occupants.items():
            main_tid = occ[0] if occ else None

            # Looking away
            yaw = track_yaw_deg.get(main_tid) if main_tid is not None else None
            if yaw is not None and abs(float(yaw)) >= self.t.looking_away_yaw_deg:
                if self._seat_look_away_since_ms[sid] is None:
                    self._seat_look_away_since_ms[sid] = ts_ms
                    self._seat_look_away_marked[sid] = False
                dur_s = (ts_ms - (self._seat_look_away_since_ms[sid] or ts_ms)) / 1000.0
                if dur_s >= self.t.looking_away_min_seconds:
                    flags[sid].append("LookingAway")
                    if self._cooldown_ok(sid, "LookingAway", ts_ms):
                        events.append(
                            BehaviorEvent(
                                ts_ms=ts_ms,
                                seat_id=sid,
                                type="LookingAway",
                                severity=_clamp(abs(float(yaw)) / 60.0, 0.4, 1.0),
                                description=f"Head turned (yaw={float(yaw):.1f}°) for {dur_s:.1f}s",
                                details={"yaw_deg": float(yaw), "duration_s": float(dur_s)},
                            )
                        )
                    if not self._seat_look_away_marked[sid]:
                        self._seat_look_episodes_ms[sid].append(ts_ms)
                        self._seat_look_away_marked[sid] = True
            else:
                self._seat_look_away_since_ms[sid] = None
                self._seat_look_away_marked[sid] = False

            # Neighbor look directionality (A -> B)
            if yaw is not None and sid in seat_centers:
                sx, _ = seat_centers[sid]
                # choose nearest neighbor based on yaw sign + seat x positions
                candidates = self._neighbors.get(sid, [])
                target = None
                if candidates:
                    if float(yaw) > 0:
                        # looking right: pick neighbor with higher x center
                        rights = [nb for nb in candidates if seat_centers.get(nb, (sx, 0))[0] > sx]
                        if rights:
                            target = min(rights, key=lambda nb: seat_centers.get(nb, (1e9, 0))[0])
                    else:
                        lefts = [nb for nb in candidates if seat_centers.get(nb, (sx, 0))[0] < sx]
                        if lefts:
                            target = max(lefts, key=lambda nb: seat_centers.get(nb, (-1e9, 0))[0])

                if target:
                    k = (sid, target)
                    if self._seat_look_at_since_ms.get(k) is None:
                        self._seat_look_at_since_ms[k] = ts_ms
                    dur_s = (ts_ms - (self._seat_look_at_since_ms[k] or ts_ms)) / 1000.0
                    if dur_s >= self.t.look_at_neighbor_min_seconds:
                        flags[sid].append("LookAtNeighbor")
                        if self._cooldown_ok(sid, "LookAtNeighbor", ts_ms):
                            events.append(
                                BehaviorEvent(
                                    ts_ms=ts_ms,
                                    seat_id=sid,
                                    type="LookAtNeighbor",
                                    severity=0.55,
                                    description=f"Looking toward neighbor {target}",
                                    details={"target_seat": target, "yaw_deg": float(yaw), "duration_s": float(dur_s)},
                                )
                            )
                        self._pair_last_look_at_ms[tuple(sorted((sid, target)))] = ts_ms
                # reset other targets
                for nb in self._neighbors.get(sid, []):
                    if nb != target:
                        self._seat_look_at_since_ms[(sid, nb)] = None
            else:
                for nb in self._neighbors.get(sid, []):
                    self._seat_look_at_since_ms[(sid, nb)] = None

            # Repeated looking around (pattern-based, not single glance)
            window_ms = int(self.t.repeated_look_window_seconds * 1000)
            self._seat_look_episodes_ms[sid] = [t for t in self._seat_look_episodes_ms[sid] if ts_ms - t <= window_ms]
            if len(self._seat_look_episodes_ms[sid]) >= int(self.t.repeated_look_min_count):
                flags[sid].append("RepeatedLookingAround")
                if self._cooldown_ok(sid, "RepeatedLookingAround", ts_ms):
                    events.append(
                        BehaviorEvent(
                            ts_ms=ts_ms,
                            seat_id=sid,
                            type="RepeatedLookingAround",
                            severity=0.65,
                            description=f"{len(self._seat_look_episodes_ms[sid])} repeated look-away episodes in {self.t.repeated_look_window_seconds:.0f}s",
                            details={"episodes": len(self._seat_look_episodes_ms[sid]), "window_s": self.t.repeated_look_window_seconds},
                        )
                    )

            # Phone overlap
            if main_tid is not None and main_tid in track_boxes and phone_boxes:
                pb = track_boxes[main_tid]
                overlap = max((_iou_xyxy(pb, ph) for ph in phone_boxes), default=0.0)
                if overlap >= 0.05:
                    if self._seat_phone_since_ms[sid] is None:
                        self._seat_phone_since_ms[sid] = ts_ms
                    dur_s = (ts_ms - (self._seat_phone_since_ms[sid] or ts_ms)) / 1000.0
                    if dur_s >= self.t.phone_overlap_min_seconds:
                        flags[sid].append("PhoneDetected")
                        if self._cooldown_ok(sid, "PhoneDetected", ts_ms):
                            events.append(
                                BehaviorEvent(
                                    ts_ms=ts_ms,
                                    seat_id=sid,
                                    type="PhoneDetected",
                                    severity=_clamp(overlap * 6.0, 0.6, 1.0),
                                    description=f"Phone overlap detected for {dur_s:.1f}s",
                                    details={"overlap_iou": float(overlap), "duration_s": float(dur_s)},
                                )
                            )
                else:
                    self._seat_phone_since_ms[sid] = None
            else:
                self._seat_phone_since_ms[sid] = None

            # Leaning / body shift proxy (track center away from seat center)
            if main_tid is not None and sid in seat_centers and sid in seat_spans and main_tid in track_centers:
                sx, sy = seat_centers[sid]
                tx, ty = track_centers[main_tid]
                span = max(10.0, seat_spans[sid])
                shift = ((tx - sx) ** 2 + (ty - sy) ** 2) ** 0.5 / span
                if shift >= self.t.lean_offset_ratio:
                    if self._seat_lean_since_ms[sid] is None:
                        self._seat_lean_since_ms[sid] = ts_ms
                    dur_s = (ts_ms - (self._seat_lean_since_ms[sid] or ts_ms)) / 1000.0
                    if dur_s >= self.t.lean_min_seconds:
                        flags[sid].append("Leaning")
                        if self._cooldown_ok(sid, "Leaning", ts_ms):
                            events.append(
                                BehaviorEvent(
                                    ts_ms=ts_ms,
                                    seat_id=sid,
                                    type="Leaning",
                                    severity=_clamp(shift, 0.45, 0.9),
                                    description=f"Body shift from seat center for {dur_s:.1f}s",
                                    details={"shift_ratio": float(shift), "duration_s": float(dur_s)},
                                )
                            )
                else:
                    self._seat_lean_since_ms[sid] = None
            else:
                self._seat_lean_since_ms[sid] = None

            # LookingDown / face-not-visible proxy
            if main_tid is not None and track_yaw_deg.get(main_tid) is None:
                if self._seat_face_missing_since_ms[sid] is None:
                    self._seat_face_missing_since_ms[sid] = ts_ms
                dur_s = (ts_ms - (self._seat_face_missing_since_ms[sid] or ts_ms)) / 1000.0
                if dur_s >= self.t.looking_down_min_seconds:
                    flags[sid].append("LookingDown")
                    if self._cooldown_ok(sid, "LookingDown", ts_ms):
                        events.append(
                            BehaviorEvent(
                                ts_ms=ts_ms,
                                seat_id=sid,
                                type="LookingDown",
                                severity=0.5,
                                description=f"Face not clearly visible for {dur_s:.1f}s while seated",
                                details={"duration_s": float(dur_s)},
                            )
                        )
            else:
                self._seat_face_missing_since_ms[sid] = None

        # Group suspicious behavior: synchronized look-away among neighbor seats
        looking_now = {sid for sid in self._seat_ids if "LookingAway" in flags.get(sid, [])}
        for sid in self._seat_ids:
            for nb in self._neighbors.get(sid, []):
                if sid >= nb:
                    continue
                pair = (sid, nb)
                if sid in looking_now and nb in looking_now:
                    if self._pair_sync_since_ms.get(pair) is None:
                        self._pair_sync_since_ms[pair] = ts_ms
                    dur_s = (ts_ms - (self._pair_sync_since_ms[pair] or ts_ms)) / 1000.0
                    if dur_s >= self.t.group_sync_min_seconds:
                        for seat in pair:
                            flags[seat].append("GroupSuspiciousBehavior")
                            if self._cooldown_ok(seat, "GroupSuspiciousBehavior", ts_ms):
                                events.append(
                                    BehaviorEvent(
                                        ts_ms=ts_ms,
                                        seat_id=seat,
                                        type="GroupSuspiciousBehavior",
                                        severity=0.75,
                                        description=f"Synchronized suspicious orientation with neighbor {pair[1] if seat == pair[0] else pair[0]}",
                                        details={"pair": list(pair), "duration_s": float(dur_s)},
                                    )
                                )
                else:
                    self._pair_sync_since_ms[pair] = None

        # Group suspicious behavior: look-response sequence between neighbors
        for sid in self._seat_ids:
            if "LookingAway" in flags.get(sid, []):
                for nb in self._neighbors.get(sid, []):
                    pair = tuple(sorted((sid, nb)))
                    self._pair_last_look_ms[pair] = ts_ms

        response_window_ms = int(self.t.peer_response_window_seconds * 1000)
        for sid in self._seat_ids:
            for nb in self._neighbors.get(sid, []):
                if sid >= nb:
                    continue
                pair = (sid, nb)
                last = self._pair_last_look_ms.get(pair, 0)
                both_active = "LookingAway" in flags.get(sid, []) and "LookingAway" in flags.get(nb, [])
                # If both are suspicious in short succession, raise collaborative signal.
                if both_active and ts_ms - last <= response_window_ms:
                    for seat in pair:
                        if "GroupSuspiciousBehavior" not in flags[seat]:
                            flags[seat].append("GroupSuspiciousBehavior")
                        if self._cooldown_ok(seat, "GroupSuspiciousBehavior", ts_ms):
                            events.append(
                                BehaviorEvent(
                                    ts_ms=ts_ms,
                                    seat_id=seat,
                                    type="GroupSuspiciousBehavior",
                                    severity=0.8,
                                    description=f"Neighbor response pattern detected with {pair[1] if seat == pair[0] else pair[0]}",
                                    details={"pair": list(pair), "response_window_s": self.t.peer_response_window_seconds},
                                )
                            )

        # Occlusion risk: heavy overlap between two different-seat tracks.
        track_to_seat: Dict[int, str] = {}
        for sid, occ in seat_occupants.items():
            for tid in occ:
                track_to_seat[tid] = sid

        tids = list(track_boxes.keys())
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                ta, tb = tids[i], tids[j]
                sa, sb = track_to_seat.get(ta), track_to_seat.get(tb)
                if not sa or not sb or sa == sb:
                    continue
                pair = tuple(sorted((sa, sb)))
                ov = _iou_xyxy(track_boxes[ta], track_boxes[tb])
                if ov >= self.t.occlusion_overlap_iou:
                    if self._pair_occlusion_since_ms.get(pair) is None:
                        self._pair_occlusion_since_ms[pair] = ts_ms
                    dur_s = (ts_ms - (self._pair_occlusion_since_ms[pair] or ts_ms)) / 1000.0
                    if dur_s >= self.t.occlusion_min_seconds:
                        for seat in pair:
                            flags[seat].append("OcclusionRisk")
                            if self._cooldown_ok(seat, "OcclusionRisk", ts_ms):
                                events.append(
                                    BehaviorEvent(
                                        ts_ms=ts_ms,
                                        seat_id=seat,
                                        type="OcclusionRisk",
                                        severity=0.45,
                                        description=f"High overlap/visibility obstruction with neighbor seat for {dur_s:.1f}s",
                                        details={"pair": list(pair), "iou": float(ov), "duration_s": float(dur_s)},
                                    )
                                )
                else:
                    self._pair_occlusion_since_ms[pair] = None

        # Look-response event: A looked at B, B looked back within window.
        resp_win_ms = int(self.t.look_response_window_seconds * 1000)
        for sid in self._seat_ids:
            for nb in self._neighbors.get(sid, []):
                if sid >= nb:
                    continue
                pair = (sid, nb)
                t_pair = self._pair_last_look_at_ms.get(pair, 0)
                if t_pair and ts_ms - t_pair <= resp_win_ms:
                    # both have had look-at events recently (directional proxy)
                    if "LookAtNeighbor" in flags.get(sid, []) and "LookAtNeighbor" in flags.get(nb, []):
                        for seat in pair:
                            flags[seat].append("LookResponse")
                            if self._cooldown_ok(seat, "LookResponse", ts_ms):
                                events.append(
                                    BehaviorEvent(
                                        ts_ms=ts_ms,
                                        seat_id=seat,
                                        type="LookResponse",
                                        severity=0.7,
                                        description=f"Mutual look-response pattern between {sid} and {nb}",
                                        details={"pair": [sid, nb], "window_s": self.t.look_response_window_seconds},
                                    )
                                )

        return flags, events

    def track_seat_swap(
        self,
        *,
        ts_ms: int,
        track_id: int,
        prev_seat: Optional[str],
        new_seat: Optional[str],
    ) -> Optional[BehaviorEvent]:
        if prev_seat == new_seat:
            self._track_seat_change.pop(track_id, None)
            return None
        if not prev_seat or not new_seat:
            self._track_seat_change.pop(track_id, None)
            return None

        from_seat, to_seat, since_ms = self._track_seat_change.get(track_id, (prev_seat, new_seat, ts_ms))
        if from_seat != prev_seat or to_seat != new_seat:
            since_ms = ts_ms
        self._track_seat_change[track_id] = (prev_seat, new_seat, since_ms)

        dur_s = (ts_ms - (since_ms or ts_ms)) / 1000.0
        if dur_s >= self.t.seat_swap_min_seconds and self._cooldown_ok(new_seat, "SeatSwap", ts_ms):
            return BehaviorEvent(
                ts_ms=ts_ms,
                seat_id=new_seat,
                type="SeatSwap",
                severity=0.8,
                description=f"Track moved {prev_seat} → {new_seat} for {dur_s:.1f}s",
                details={"track_id": int(track_id), "from": prev_seat, "to": new_seat, "duration_s": float(dur_s)},
            )
        return None

