from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.config.schema import SeatRect, Student


Point = Tuple[int, int]


@dataclass(frozen=True)
class Seat:
    seat_id: str
    rect: SeatRect
    student: Optional[Student]

    def contains(self, p: Point) -> bool:
        x, y = p
        return self.rect.x1 <= x <= self.rect.x2 and self.rect.y1 <= y <= self.rect.y2

    def center(self) -> tuple[float, float]:
        return ((self.rect.x1 + self.rect.x2) * 0.5, (self.rect.y1 + self.rect.y2) * 0.5)

    def span(self) -> float:
        w = max(1.0, float(self.rect.x2 - self.rect.x1))
        h = max(1.0, float(self.rect.y2 - self.rect.y1))
        return max(w, h)


def center_xyxy(xyxy: tuple[float, float, float, float]) -> Point:
    x1, y1, x2, y2 = xyxy
    return (int((x1 + x2) * 0.5), int((y1 + y2) * 0.5))


class SeatAssigner:
    def __init__(self, seats: List[Seat], lock_frames: int = 15) -> None:
        self._seats = seats
        self._lock_frames = int(lock_frames)

    def assign(self, track_id: int, xyxy: tuple[float, float, float, float], prev_seat: Optional[str], prev_lock: int) -> tuple[Optional[str], int]:
        c = center_xyxy(xyxy)

        # If locked, keep seat unless centroid leaves the seat.
        if prev_seat and prev_lock > 0:
            seat = self.get_seat(prev_seat)
            if seat and seat.contains(c):
                return prev_seat, prev_lock - 1

        # Find seat containing centroid
        for s in self._seats:
            if s.contains(c):
                if s.seat_id == prev_seat:
                    return s.seat_id, max(prev_lock - 1, 0)
                return s.seat_id, self._lock_frames
        return None, 0

    def get_seat(self, seat_id: str) -> Optional[Seat]:
        for s in self._seats:
            if s.seat_id == seat_id:
                return s
        return None

    def seat_snapshot(self, seat_scores: Dict[str, float], seat_states: Dict[str, str], seat_flags: Dict[str, List[str]]) -> List[dict]:
        out: List[dict] = []
        for s in self._seats:
            st = s.student
            out.append(
                {
                    "seat_id": s.seat_id,
                    "name": st.name if st else None,
                    "roll": st.roll if st else None,
                    "score": float(seat_scores.get(s.seat_id, 0.0)),
                    "state": seat_states.get(s.seat_id, "Normal"),
                    "flags": list(seat_flags.get(s.seat_id, [])),
                }
            )
        return out

