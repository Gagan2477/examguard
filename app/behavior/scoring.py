from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, Optional

from app.core.config import Seat, Thresholds


@dataclass
class SeatState:
    seat_id: str
    score: float = 0.0
    last_update_s: float = field(default_factory=time.time)

    look_away_since_s: Optional[float] = None
    phone_since_s: Optional[float] = None

    last_event_s: float = 0.0

    last_yaw: Optional[float] = None
    last_pitch: Optional[float] = None


def _exp_decay(value: float, dt: float, half_life: float) -> float:
    if half_life <= 0:
        return value
    lam = math.log(2.0) / half_life
    return float(value * math.exp(-lam * dt))


class BehaviorScorer:
    """
    Converts low-level signals into a smoothed per-seat suspicion score.
    Uses:
    - decayed score
    - dwell timers for look-away / phone presence
    - cooldown to avoid spammy events
    """

    def __init__(self, seats: list[Seat], thresholds: Thresholds) -> None:
        self.thresholds = thresholds
        self.state: Dict[str, SeatState] = {s.seat_id: SeatState(seat_id=s.seat_id) for s in seats}

    def update(
        self,
        seat_id: str,
        now_s: float,
        has_person: bool,
        yaw_deg: Optional[float],
        pitch_deg: Optional[float],
        has_phone: bool,
    ) -> Dict[str, float | str | bool]:
        st = self.state[seat_id]
        dt = max(0.0, now_s - st.last_update_s)
        st.score = _exp_decay(st.score, dt, self.thresholds.score_decay_half_life_s)
        st.last_update_s = now_s

        if not has_person:
            st.look_away_since_s = None
            st.phone_since_s = None
            st.last_yaw = None
            st.last_pitch = None
            return {"seat_id": seat_id, "score": st.score, "event": ""}

        st.last_yaw = yaw_deg
        st.last_pitch = pitch_deg

        look_away = False
        if yaw_deg is not None and pitch_deg is not None:
            if abs(yaw_deg) > self.thresholds.look_away_yaw_deg or abs(pitch_deg) > self.thresholds.look_away_pitch_deg:
                look_away = True

        if look_away:
            if st.look_away_since_s is None:
                st.look_away_since_s = now_s
        else:
            st.look_away_since_s = None

        if has_phone:
            if st.phone_since_s is None:
                st.phone_since_s = now_s
        else:
            st.phone_since_s = None

        event = ""
        severity = 0.0
        if st.look_away_since_s is not None and (now_s - st.look_away_since_s) >= self.thresholds.look_away_min_s:
            event = "LOOK_AWAY"
            severity = 0.6
            st.score += 0.6
            st.look_away_since_s = now_s  # keep running but avoid instant re-trigger

        if st.phone_since_s is not None and (now_s - st.phone_since_s) >= self.thresholds.phone_min_s:
            event = "PHONE_DETECTED"
            severity = max(severity, 1.0)
            st.score += 1.0
            st.phone_since_s = now_s

        if event and (now_s - st.last_event_s) < self.thresholds.event_cooldown_s:
            event = ""
            severity = 0.0

        if event:
            st.last_event_s = now_s

        return {"seat_id": seat_id, "score": float(st.score), "event": event, "severity": float(severity)}

