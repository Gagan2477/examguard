# Cheating Detection System - Technical Design

This document explains exactly how the current system detects suspicious behavior, what each signal means, and how decisions are made in real time.

## 1) System objective and scope

The system is designed for a **single front-facing webcam** in an exam room and focuses on:
- seat-based identity tracking (not biometric face identity),
- real-time behavior monitoring,
- suspicious event generation,
- per-student risk scoring,
- evidence and reporting.

It is a practical demo architecture with production-style modularity and safeguards.

## 2) High-level processing pipeline

1. Camera frame capture (`OpenCV`)
2. Person + phone detection (`YOLOv8`)
3. Multi-person tracking (stable track IDs)
4. Seat assignment (track -> seat via rectangle centroid + lock/hysteresis)
5. Behavior signal extraction
6. Event generation (with temporal persistence + cooldown)
7. Risk scoring with decay
8. Stream overlays + WebSocket updates
9. Event persistence + evidence clip generation + final report

## 3) Student identification strategy

The app uses **seat-map identification**:
- Each seat rectangle has `seat_id`, optional `name`, `roll`.
- The tracked person is assigned to a seat if the track center falls inside that seat rectangle.
- Assignment is stabilized by lock frames so seat ID does not flicker on minor motion.

### Why this choice
- Fast and reliable for exam conditions (students mostly seated).
- Avoids face enrollment/privacy complexity.
- Maintains identity continuity per seat.

## 4) Detection models and tracking

## 4.1 YOLO object detection
- Model: profile-driven (default `balanced` profile uses `yolov8m.pt`).
- Classes used:
  - `person` (class 0)
  - `cell phone` (class 67)
- Inference is throttled (`every 2nd frame`) to improve FPS.

## 4.2 Tracker
- Lightweight IoU-based tracker with stable IDs.
- Handles detection gaps by allowing missed frames (`max_missed`) before deleting a track.

## 4.3 Head yaw estimation
- Uses MediaPipe Tasks FaceLandmarker (not `mp.solutions`, for compatibility).
- On each track, a face-region crop is processed.
- Yaw proxy computed from:
  - nose landmark x-offset relative to eye midpoint,
  - normalized by eye distance.
- Returns a degree-like value used for look-away logic.

Important: this is a proxy, not a calibrated 3D pose solver.

## 5) Behavior signals and event conditions

Each signal requires **temporal persistence** and is gated by cooldowns to reduce false alerts.

## 5.1 LookingAway
- Input: per-track yaw estimate.
- Condition:
  - `abs(yaw) >= looking_away_yaw_deg`
  - sustained for `looking_away_min_seconds`
- Event output:
  - `type = LookingAway`
  - severity scales with yaw magnitude.

## 5.2 PhoneDetected
- Input: phone detections + person bbox.
- Condition:
  - IoU overlap between phone bbox and occupant bbox above threshold
  - sustained for `phone_overlap_min_seconds`
- Event output:
  - `type = PhoneDetected`
  - severity scales with overlap strength.

## 5.3 OutOfSeat
- Input: seat occupancy map (from seat assignment).
- Condition:
  - seat has no occupant continuously for `out_of_seat_min_seconds`
- Event output:
  - `type = OutOfSeat`
  - severity fixed/moderate-high.

## 5.4 SeatSwap
- Input: track seat transition over time.
- Condition:
  - same track remains in a new seat for `seat_swap_min_seconds`
- Event output:
  - `type = SeatSwap`
  - severity high.

## 5.5 MultiplePeopleInSeat
- Input: number of tracks assigned to same seat.
- Condition:
  - >=2 tracks in one seat area for a persistence window
- Event output:
  - `type = MultiplePeopleInSeat`
  - severity high.

## 6) False-positive control

The app uses multiple anti-noise methods:
- temporal persistence (durations, not single-frame triggers),
- event cooldown (`event_cooldown`) per seat+event type,
- seat assignment hysteresis (lock frames),
- confidence gating by model outputs,
- score decay over time so risk drops when behavior normalizes.

## 7) Risk scoring

Per-seat score model:
- Every event adds `weight[event_type] * severity`.
- Score decays exponentially with half-life (`decay_half_life_seconds`).
- State mapping:
  - `Normal` if score < `watch_score`
  - `Watch` if `watch_score <= score < high_risk_score`
  - `HighRisk` if score >= `high_risk_score`

This allows cumulative suspicion while avoiding permanent escalation.

## 8) Real-time outputs

## 8.1 Annotated stream
For each frame:
- seat boxes + labels,
- person track boxes + IDs,
- seat score and active flags.

## 8.2 Dashboard websocket messages
- `status` updates:
  - run state,
  - seat list with score/state/flags,
  - runtime error field if failures occur.
- `event` updates:
  - timestamp, seat, student info, type, severity, details, post-event score.

## 9) Data persistence and reporting

For each run:
- `runs/<run_id>/events.sqlite` (structured event store),
- `runs/<run_id>/events.jsonl` (append-only stream),
- `runs/<run_id>/clips/*.mp4` (evidence clips),
- `runs/<run_id>/report.json`,
- `runs/<run_id>/report.html`.

Report includes:
- per-student event stats,
- severity summaries,
- recent timeline.

## 10) Runtime error handling

The run manager now handles failures explicitly:
- pipeline init failure,
- camera open failure,
- per-frame processing exceptions.

Errors are propagated via status (`error` field) so UI/clients can detect failures instead of silent thread exits.

## 11) Limits and practical interpretation

This app can reliably flag **suspicious patterns**, not prove intent.
Known limitations:
- single-camera geometry limits gaze precision,
- occlusions and poor lighting reduce quality,
- phone visibility depends on angle and object size,
- seat mapping accuracy depends on calibration quality.

## 12) Recommended production upgrades (next phase)

For a real production deployment:
- replace simple tracker with ByteTrack/DeepSORT with re-ID,
- use calibrated multi-view or overhead camera for robust interaction detection,
- add explicit hand/object interaction model (paper passing, desk interactions),
- add configuration profiles per room and automated calibration checks,
- add test harness with labeled validation clips and performance metrics (precision/recall/FPR by event type),
- add audit logs, auth, and role-based review workflow.

## 13) Case mapping from your scenarios

This section maps your requested real-world cases to current logic.

### 13.1 Individual behavior cases
- **Looking left/right repeatedly** -> `RepeatedLookingAround` (episode counting in a rolling window)
- **Looking back/up for communication** -> `LookingAway` + `RepeatedLookingAround`
- **Looking down too much** -> `LookingDown` (face-not-visible persistence while seated)
- **Leaning sideways/turning body** -> `Leaning` (track center shift away from seat center)
- **Mobile phone** -> `PhoneDetected` (high-confidence, overlap + persistence)
- **Frequent below-desk hand usage** -> currently approximated by `LookingDown` + posture shift; full hand keypoint model is a next upgrade

### 13.2 Multi-student interaction cases
- **Two students looking at each other repeatedly**
- **Synchronized head turns**
- **One looks, another responds**
  -> `GroupSuspiciousBehavior` (neighbor seats synchronized in looking-away state for a minimum duration)

Additional internally-derived interaction cases:
- **Look-response sequence** (one student looks, neighbor responds quickly)
  -> `GroupSuspiciousBehavior` via peer-response window logic
- **Strong physical overlap between adjacent tracked students**
  -> `OcclusionRisk` (warns reduced visibility and potential collaborative masking)

### 13.3 Environment / camera quality cases
- **Low light** -> `SceneIssue` (`LowLight`)
- **Glare** -> `SceneIssue` (`HighGlare`)
- **Motion blur / low sharpness** -> `SceneIssue` (`MotionBlur`)
- **Camera shake / instability** -> `SceneIssue` (`CameraShake`)

These do not directly accuse students; they indicate reliability risk in the stream.

### 13.6 New production-minded safeguards added
- Event logic now combines:
  - sustained behavior,
  - repetition patterns,
  - neighbor sequence coupling,
  - occlusion context.
- This reduces brittle binary decisions and improves robustness in messy classroom dynamics.

### 13.4 Identity and tracking safety
- **Seat shifts / minor movement** -> seat hysteresis lock frames
- **Seat empty** -> `OutOfSeat`
- **Seat swap** -> `SeatSwap`
- **Overlapping people in one seat** -> `MultiplePeopleInSeat`

### 13.5 False positive / false negative handling
- No single-frame decisions.
- Temporal persistence for every suspicious class.
- Cooldown per seat/event type.
- Risk accumulation via score instead of binary verdict.
- Scene quality warnings so reviewers interpret events with context.

