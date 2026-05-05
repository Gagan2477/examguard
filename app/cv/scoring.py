from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ScoringConfig:
    decay_half_life_seconds: float = 8.0
    watch_score: float = 25.0
    high_risk_score: float = 60.0
    weights: Dict[str, float] = None  # type: ignore[assignment]


class ScoreEngine:
    def __init__(self, seat_ids: List[str], cfg: ScoringConfig) -> None:
        self.cfg = cfg
        self.weights = dict(cfg.weights or {})
        self._scores: Dict[str, float] = {sid: 0.0 for sid in seat_ids}
        self._last_ts_ms: Optional[int] = None

    def scores(self) -> Dict[str, float]:
        return dict(self._scores)

    def decay(self, ts_ms: int) -> None:
        if self._last_ts_ms is None:
            self._last_ts_ms = ts_ms
            return
        dt_s = max(0.0, (ts_ms - self._last_ts_ms) / 1000.0)
        self._last_ts_ms = ts_ms
        hl = max(0.1, float(self.cfg.decay_half_life_seconds))
        factor = math.pow(0.5, dt_s / hl)
        for k in list(self._scores.keys()):
            self._scores[k] *= factor

    def apply_event(self, seat_id: str, event_type: str, severity: float) -> float:
        w = float(self.weights.get(event_type, 10.0))
        self._scores[seat_id] = float(self._scores.get(seat_id, 0.0) + w * float(severity))
        return float(self._scores[seat_id])

    def state_for(self, seat_id: str) -> str:
        s = float(self._scores.get(seat_id, 0.0))
        if s >= float(self.cfg.high_risk_score):
            return "HighRisk"
        if s >= float(self.cfg.watch_score):
            return "Watch"
        return "Normal"

