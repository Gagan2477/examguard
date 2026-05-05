from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


Box = Tuple[float, float, float, float]  # xyxy


def iou_xyxy(a: Box, b: Box) -> float:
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
    den = a_area + b_area - inter + 1e-9
    return float(inter / den)


@dataclass
class Track:
    track_id: int
    bbox: Box
    age: int = 0
    missed: int = 0
    seat_id: Optional[str] = None
    seat_locked_frames: int = 0


class SimpleTracker:
    """
    Lightweight multi-person tracker:
    - IoU-based association
    - stable IDs for mostly-stationary seated students
    """

    def __init__(self, iou_match: float = 0.25, max_missed: int = 20) -> None:
        self._iou_match = float(iou_match)
        self._max_missed = int(max_missed)
        self._next_id = 1
        self._tracks: Dict[int, Track] = {}

    def tracks(self) -> List[Track]:
        return list(self._tracks.values())

    def update(self, det_bboxes: Iterable[Box]) -> List[Track]:
        dets = list(det_bboxes)
        used_det = set()

        # greedy association: for each existing track, pick best matching det
        for tid, trk in list(self._tracks.items()):
            best_iou = 0.0
            best_j = None
            for j, bb in enumerate(dets):
                if j in used_det:
                    continue
                v = iou_xyxy(trk.bbox, bb)
                if v > best_iou:
                    best_iou = v
                    best_j = j
            if best_j is not None and best_iou >= self._iou_match:
                trk.bbox = dets[best_j]
                trk.missed = 0
                trk.age += 1
                used_det.add(best_j)
            else:
                trk.missed += 1
                trk.age += 1

        # add new tracks for unmatched dets
        for j, bb in enumerate(dets):
            if j in used_det:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = Track(track_id=tid, bbox=bb, age=1, missed=0)

        # remove stale tracks
        for tid, trk in list(self._tracks.items()):
            if trk.missed > self._max_missed:
                del self._tracks[tid]

        return self.tracks()

