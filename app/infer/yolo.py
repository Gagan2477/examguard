from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from ultralytics import YOLO


@dataclass(frozen=True)
class Det:
    cls: int
    conf: float
    xyxy: Tuple[float, float, float, float]


class YoloDetector:
    """
    YOLOv8 wrapper.
    We use it for:
    - person (class 0 in COCO)
    - cell phone (class 67 in COCO for YOLOv8 COCO models)
    """

    def __init__(
        self,
        model_name: str,
        imgsz: int = 640,
        iou: float = 0.45,
        max_det: int = 20,
        use_half: bool = False,
    ) -> None:
        self.model = YOLO(model_name)
        self.imgsz = imgsz
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.use_half = bool(use_half)

    def infer(self, bgr: np.ndarray, classes: Optional[List[int]] = None, conf: float = 0.25) -> List[Det]:
        res = self.model.predict(
            bgr,
            imgsz=self.imgsz,
            conf=conf,
            iou=self.iou,
            max_det=self.max_det,
            half=self.use_half,
            classes=classes,
            verbose=False,
        )
        if not res:
            return []
        r0 = res[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return []
        boxes = r0.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        out: List[Det] = []
        for i in range(xyxy.shape[0]):
            out.append(Det(cls=int(clss[i]), conf=float(confs[i]), xyxy=tuple(float(x) for x in xyxy[i])))
        return out

