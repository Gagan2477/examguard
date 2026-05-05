from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


@dataclass(frozen=True)
class HeadPose:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    face_bbox_xyxy: Tuple[int, int, int, int]


class HeadPoseEstimator:
    """
    Lightweight head pose estimation using MediaPipe FaceMesh + solvePnP.
    This is a pragmatic demo approximation, robust enough for 'look-away' detection.
    """

    def __init__(self) -> None:
        self._mp_face_mesh = mp.solutions.face_mesh
        self._mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Sparse landmark indices
        self._idx_nose_tip = 1
        self._idx_chin = 152
        self._idx_left_eye_outer = 33
        self._idx_right_eye_outer = 263
        self._idx_left_mouth = 61
        self._idx_right_mouth = 291

        # Generic 3D face model points (approx)
        self._model_3d = np.array(
            [
                (0.0, 0.0, 0.0),  # nose tip
                (0.0, -63.6, -12.5),  # chin
                (-43.3, 32.7, -26.0),  # left eye outer
                (43.3, 32.7, -26.0),  # right eye outer
                (-28.9, -28.9, -24.1),  # left mouth
                (28.9, -28.9, -24.1),  # right mouth
            ],
            dtype=np.float64,
        )

    def estimate(self, bgr: np.ndarray, roi_xyxy: Tuple[int, int, int, int]) -> Optional[HeadPose]:
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = roi_xyxy
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(0, min(w, int(x2)))
        y2 = max(0, min(h, int(y2)))
        if x2 - x1 < 40 or y2 - y1 < 40:
            return None

        crop = bgr[y1:y2, x1:x2]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        res = self._mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None

        lms = res.multi_face_landmarks[0].landmark

        def _pt(i: int) -> Tuple[float, float]:
            return (float(lms[i].x) * (x2 - x1), float(lms[i].y) * (y2 - y1))

        image_pts = np.array(
            [
                _pt(self._idx_nose_tip),
                _pt(self._idx_chin),
                _pt(self._idx_left_eye_outer),
                _pt(self._idx_right_eye_outer),
                _pt(self._idx_left_mouth),
                _pt(self._idx_right_mouth),
            ],
            dtype=np.float64,
        )

        focal = (x2 - x1) * 1.2
        center = ((x2 - x1) / 2.0, (y2 - y1) / 2.0)
        cam_mtx = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1]], dtype=np.float64)
        dist = np.zeros((4, 1), dtype=np.float64)

        ok, rvec, tvec = cv2.solvePnP(self._model_3d, image_pts, cam_mtx, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None

        rmat, _ = cv2.Rodrigues(rvec)
        sy = float(np.sqrt(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0]))
        singular = sy < 1e-6

        if not singular:
            x = float(np.arctan2(rmat[2, 1], rmat[2, 2]))
            y = float(np.arctan2(-rmat[2, 0], sy))
            z = float(np.arctan2(rmat[1, 0], rmat[0, 0]))
        else:
            x = float(np.arctan2(-rmat[1, 2], rmat[1, 1]))
            y = float(np.arctan2(-rmat[2, 0], sy))
            z = 0.0

        pitch = np.degrees(x)
        yaw = np.degrees(y)
        roll = np.degrees(z)

        return HeadPose(
            yaw_deg=float(yaw),
            pitch_deg=float(pitch),
            roll_deg=float(roll),
            face_bbox_xyxy=(x1, y1, x2, y2),
        )

