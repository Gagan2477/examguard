from __future__ import annotations

from typing import Iterable, Optional

import cv2
import numpy as np

from app.cv.seatmap import Seat


def draw_overlay(
    bgr: np.ndarray,
    seats: Iterable[Seat],
    tracks: list[dict],
    seat_scores: dict[str, float],
    seat_flags: dict[str, list[str]],
) -> np.ndarray:
    img = bgr.copy()

    # seats
    for s in seats:
        r = s.rect
        cv2.rectangle(img, (r.x1, r.y1), (r.x2, r.y2), (90, 120, 255), 2)
        label = s.seat_id
        if s.student:
            label += f" • {s.student.name}"
        cv2.putText(img, label, (r.x1 + 4, max(r.y1 - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 255), 1)

    # tracks
    for t in tracks:
        x1, y1, x2, y2 = [int(v) for v in t["bbox"]]
        seat_id: Optional[str] = t.get("seat_id")
        cv2.rectangle(img, (x1, y1), (x2, y2), (110, 168, 255), 2)
        tid = t.get("track_id", "?")
        tag = f"id={tid}"
        if seat_id:
            score = seat_scores.get(seat_id, 0.0)
            flags = seat_flags.get(seat_id, [])
            tag += f" • {seat_id} • {score:.1f}"
            if flags:
                tag += f" • {','.join(flags[:2])}"
        cv2.putText(img, tag, (x1, max(y1 - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 236, 255), 2)

    return img

