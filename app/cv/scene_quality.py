from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class SceneQualityThresholds:
    low_light_mean: float = 45.0
    glare_mean: float = 215.0
    blur_laplacian_var: float = 40.0
    shake_diff_mean: float = 16.0


class SceneQualityAnalyzer:
    def __init__(self, th: SceneQualityThresholds = SceneQualityThresholds()) -> None:
        self.th = th
        self._prev_gray: Optional[np.ndarray] = None

    def analyze(self, bgr: np.ndarray) -> Tuple[Dict[str, float], list[str]]:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mean_luma = float(gray.mean())
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        shake = 0.0
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            shake = float(cv2.absdiff(gray, self._prev_gray).mean())
        self._prev_gray = gray

        flags: list[str] = []
        if mean_luma <= self.th.low_light_mean:
            flags.append("LowLight")
        if mean_luma >= self.th.glare_mean:
            flags.append("HighGlare")
        if lap_var <= self.th.blur_laplacian_var:
            flags.append("MotionBlur")
        if shake >= self.th.shake_diff_mean:
            flags.append("CameraShake")

        metrics = {
            "mean_luma": mean_luma,
            "blur_laplacian_var": lap_var,
            "frame_diff_mean": shake,
        }
        return metrics, flags

