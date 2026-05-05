from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np


Point = Tuple[int, int]


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    x0, y0 = polygon[0]
    for i in range(1, n + 1):
        x1, y1 = polygon[i % n]
        if ((y0 > y) != (y1 > y)) and (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-9) + x0):
            inside = not inside
        x0, y0 = x1, y1
    return inside


def polygon_to_np(poly: Sequence[Point]) -> np.ndarray:
    return np.array(poly, dtype=np.int32).reshape((-1, 1, 2))


def bbox_center_xyxy(xyxy: Iterable[float]) -> Point:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    return (int((x1 + x2) * 0.5), int((y1 + y2) * 0.5))

