from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


Point = Tuple[int, int]


@dataclass(frozen=True)
class Student:
    roll: str
    name: str


@dataclass(frozen=True)
class Seat:
    seat_id: str
    polygon: List[Point]
    student: Student


@dataclass(frozen=True)
class Thresholds:
    look_away_yaw_deg: float
    look_away_pitch_deg: float
    look_away_min_s: float
    phone_min_s: float
    score_decay_half_life_s: float
    event_cooldown_s: float


@dataclass(frozen=True)
class EvidenceConfig:
    enabled: bool
    pre_seconds: float
    post_seconds: float
    max_queue: int


@dataclass(frozen=True)
class RunConfig:
    camera_index: int
    target_fps: int
    inference_every_n_frames: int
    yolo_model: str
    yolo_imgsz: int
    save_annotated_video: bool


@dataclass(frozen=True)
class ClassroomConfig:
    seats: List[Seat]
    adjacency: Dict[str, List[str]]


@dataclass(frozen=True)
class AppConfig:
    run: RunConfig
    thresholds: Thresholds
    evidence: EvidenceConfig
    classroom: ClassroomConfig


def _as_point_list(poly: List[List[int]]) -> List[Point]:
    return [(int(x), int(y)) for x, y in poly]


def load_config(path: Path) -> AppConfig:
    raw: Dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))

    run = raw["run"]
    thresholds = raw["thresholds"]
    evidence = raw.get("evidence", {})
    classroom = raw["classroom"]
    adjacency = raw.get("adjacency", {})

    seats: List[Seat] = []
    for s in classroom["seats"]:
        seats.append(
            Seat(
                seat_id=str(s["seat_id"]),
                polygon=_as_point_list(s["polygon"]),
                student=Student(roll=str(s["student"]["roll"]), name=str(s["student"]["name"])),
            )
        )

    return AppConfig(
        run=RunConfig(
            camera_index=int(run.get("camera_index", 0)),
            target_fps=int(run.get("target_fps", 15)),
            inference_every_n_frames=int(run.get("inference_every_n_frames", 1)),
            yolo_model=str(run.get("yolo_model", "yolov8n.pt")),
            yolo_imgsz=int(run.get("yolo_imgsz", 640)),
            save_annotated_video=bool(run.get("save_annotated_video", False)),
        ),
        thresholds=Thresholds(
            look_away_yaw_deg=float(thresholds.get("look_away_yaw_deg", 28)),
            look_away_pitch_deg=float(thresholds.get("look_away_pitch_deg", 22)),
            look_away_min_s=float(thresholds.get("look_away_min_s", 1.5)),
            phone_min_s=float(thresholds.get("phone_min_s", 0.6)),
            score_decay_half_life_s=float(thresholds.get("score_decay_half_life_s", 10.0)),
            event_cooldown_s=float(thresholds.get("event_cooldown_s", 3.0)),
        ),
        evidence=EvidenceConfig(
            enabled=bool(evidence.get("enabled", True)),
            pre_seconds=float(evidence.get("pre_seconds", 3.0)),
            post_seconds=float(evidence.get("post_seconds", 3.0)),
            max_queue=int(evidence.get("max_queue", 20)),
        ),
        classroom=ClassroomConfig(seats=seats, adjacency={str(k): list(v) for k, v in adjacency.items()}),
    )

