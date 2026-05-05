from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from app.infer.yolo import Det, YoloDetector


@dataclass(frozen=True)
class PersonDet:
    conf: float
    xyxy: Tuple[float, float, float, float]


@dataclass(frozen=True)
class PhoneDet:
    conf: float
    xyxy: Tuple[float, float, float, float]


class Detector:
    PERSON_CLS = 0
    PHONE_CLS = 67

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        imgsz: int = 640,
        iou: float = 0.45,
        max_det: int = 20,
        use_half: bool = False,
    ) -> None:
        self._yolo = YoloDetector(
            model_name=model_name,
            imgsz=imgsz,
            iou=iou,
            max_det=max_det,
            use_half=use_half,
        )

    def infer(
        self,
        bgr: np.ndarray,
        person_conf: float = 0.45,
        phone_conf: float = 0.35,
    ) -> tuple[list[PersonDet], list[PhoneDet]]:
        # Run one forward pass but apply class-specific confidence cutoffs post-hoc.
        dets: List[Det] = self._yolo.infer(bgr, classes=[self.PERSON_CLS, self.PHONE_CLS], conf=min(person_conf, phone_conf, 0.25))
        persons: list[PersonDet] = []
        phones: list[PhoneDet] = []
        for d in dets:
            if d.cls == self.PERSON_CLS:
                if float(d.conf) >= float(person_conf):
                    persons.append(PersonDet(conf=d.conf, xyxy=d.xyxy))
            elif d.cls == self.PHONE_CLS:
                if float(d.conf) >= float(phone_conf):
                    phones.append(PhoneDet(conf=d.conf, xyxy=d.xyxy))
        return persons, phones

