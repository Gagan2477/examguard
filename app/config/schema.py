from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CameraConfig(BaseModel):
    device_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 20


class SeatRect(BaseModel):
    seat_id: str
    x1: int
    y1: int
    x2: int
    y2: int


class Student(BaseModel):
    name: str
    roll: str


class Thresholds(BaseModel):
    looking_away_yaw_deg: float = 28.0
    looking_away_min_seconds: float = 2.0
    repeated_look_window_seconds: float = 20.0
    repeated_look_min_count: int = 3
    phone_overlap_min_seconds: float = 1.0
    out_of_seat_min_seconds: float = 3.0
    seat_swap_min_seconds: float = 3.0
    lean_offset_ratio: float = 0.28
    lean_min_seconds: float = 1.2
    looking_down_min_seconds: float = 2.5
    group_sync_min_seconds: float = 1.2
    peer_response_window_seconds: float = 3.0
    occlusion_overlap_iou: float = 0.35
    occlusion_min_seconds: float = 1.0
    look_at_neighbor_min_seconds: float = 1.0
    look_response_window_seconds: float = 3.0

    # Hands/pose heuristics (wrist-based)
    hand_below_desk_min_seconds: float = 2.0
    hand_cross_seat_min_seconds: float = 1.0
    passing_window_seconds: float = 2.0
    cover_sheet_min_seconds: float = 1.2

    # Exam workflow
    seat_lock_grace_seconds: float = 10.0
    attendance_after_seconds: float = 6.0


class Scoring(BaseModel):
    decay_half_life_seconds: float = 8.0
    watch_score: float = 25.0
    high_risk_score: float = 60.0
    weights: dict[str, float] = Field(default_factory=dict)


class ClassroomConfig(BaseModel):
    version: Literal[1] = 1
    camera: CameraConfig = Field(default_factory=CameraConfig)
    seats: list[SeatRect] = Field(default_factory=list)
    roster: dict[str, Student] = Field(default_factory=dict)  # seat_id -> student
    thresholds: Thresholds = Field(default_factory=Thresholds)
    scoring: Scoring = Field(default_factory=Scoring)

    @classmethod
    def from_yaml(cls, data: dict[str, Any]) -> "ClassroomConfig":
        # Normalize older/alternate keys into this demo’s schema.
        d = dict(data or {})

        # Some configs may have thresholds named like look_away_* (from earlier iterations).
        th = dict(d.get("thresholds") or {})
        if "looking_away_yaw_deg" not in th and "look_away_yaw_deg" in th:
            th["looking_away_yaw_deg"] = th.get("look_away_yaw_deg")
        if "looking_away_min_seconds" not in th and "look_away_min_s" in th:
            th["looking_away_min_seconds"] = th.get("look_away_min_s")
        if "phone_overlap_min_seconds" not in th and "phone_min_s" in th:
            th["phone_overlap_min_seconds"] = th.get("phone_min_s")
        d["thresholds"] = th

        # If some configs store seats under classroom.seats (polygon), ignore those here.
        # The live demo uses top-level rectangular seats saved by the calibration UI.
        return cls.model_validate(d)

