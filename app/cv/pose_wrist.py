from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


POSE_LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"


@dataclass(frozen=True)
class PoseWristConfig:
    model_path: Path = Path("models/pose_landmarker_lite.task")
    min_confidence: float = 0.5


class PoseWristEstimator:
    """
    Lightweight wrist extraction using MediaPipe Tasks PoseLandmarker.
    We use wrists as a proxy for:
    - hand below desk (wrist too low)
    - hand crossing into neighbor seat region
    - cover-sheet style behavior (wrist near desk/torso while looking away)
    """

    LEFT_WRIST = 15
    RIGHT_WRIST = 16

    def __init__(self, cfg: PoseWristConfig = PoseWristConfig()) -> None:
        self.cfg = cfg
        self._landmarker = None
        self._last_init_err: Optional[str] = None

    def _ensure_model(self) -> None:
        p = self.cfg.model_path
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size > 1024 * 1024:
            return
        urllib.request.urlretrieve(POSE_LANDMARKER_URL, str(p))

    def _ensure_init(self) -> None:
        if self._landmarker is not None or self._last_init_err is not None:
            return
        try:
            self._ensure_model()
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision  # type: ignore

            base_options = mp_python.BaseOptions(model_asset_path=str(self.cfg.model_path))
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                min_pose_detection_confidence=float(self.cfg.min_confidence),
                min_pose_presence_confidence=float(self.cfg.min_confidence),
                min_tracking_confidence=float(self.cfg.min_confidence),
                num_poses=1,
                output_segmentation_masks=False,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)
        except Exception as e:  # pragma: no cover
            self._last_init_err = f"{type(e).__name__}: {e}"

    def available(self) -> bool:
        self._ensure_init()
        return self._landmarker is not None

    def estimate_wrists_xy(self, bgr_crop: np.ndarray) -> tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
        """
        Returns wrists in crop-normalized coordinates (x,y in [0,1]).
        """
        self._ensure_init()
        if self._landmarker is None:
            return None, None
        try:
            import cv2
            import mediapipe as mp  # type: ignore
        except Exception:
            return None, None

        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_image)
        if not res.pose_landmarks:
            return None, None
        lm = res.pose_landmarks[0]
        lw = lm[self.LEFT_WRIST]
        rw = lm[self.RIGHT_WRIST]
        return (float(lw.x), float(lw.y)), (float(rw.x), float(rw.y))

