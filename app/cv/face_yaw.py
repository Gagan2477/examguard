from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


FACE_LANDMARKER_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"


@dataclass(frozen=True)
class FaceYawConfig:
    model_path: Path = Path("models/face_landmarker.task")
    min_face_confidence: float = 0.5


class FaceYawEstimator:
    """
    MediaPipe on Windows (pip) may ship as tasks-only package (no mp.solutions).
    This estimator uses MediaPipe Tasks FaceLandmarker and outputs a stable yaw proxy.
    """

    def __init__(self, cfg: FaceYawConfig = FaceYawConfig()) -> None:
        self.cfg = cfg
        self._landmarker = None
        self._last_init_err: Optional[str] = None

    def _ensure_model(self) -> None:
        p = self.cfg.model_path
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size > 1024 * 1024:
            return
        # download once (demo convenience)
        urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(p))

    def _ensure_init(self) -> None:
        if self._landmarker is not None or self._last_init_err is not None:
            return
        try:
            self._ensure_model()
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision  # type: ignore

            base_options = mp_python.BaseOptions(model_asset_path=str(self.cfg.model_path))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=float(self.cfg.min_face_confidence),
                min_face_presence_confidence=float(self.cfg.min_face_confidence),
                min_tracking_confidence=float(self.cfg.min_face_confidence),
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception as e:  # pragma: no cover
            self._last_init_err = f"{type(e).__name__}: {e}"

    def available(self) -> bool:
        self._ensure_init()
        return self._landmarker is not None

    def estimate_yaw_deg(self, bgr_crop: np.ndarray) -> Optional[float]:
        """
        Returns a degrees-ish yaw proxy.
        Uses nose position relative to eye midpoint, normalized by eye distance.
        """
        self._ensure_init()
        if self._landmarker is None:
            return None

        try:
            import cv2
            import mediapipe as mp  # type: ignore
        except Exception:
            # if mediapipe tasks internals differ, just disable yaw
            return None

        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_image)
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]

        # indices consistent with FaceMesh topology
        nose = lm[1]
        le = lm[33]
        re = lm[263]
        mid_x = (le.x + re.x) * 0.5
        half_eye_dist = max(1e-6, abs(le.x - re.x) * 0.5)
        norm = (nose.x - mid_x) / half_eye_dist
        return float(norm * 35.0)

