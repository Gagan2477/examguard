# Classroom Cheating Detection System
## Full Project Documentation

Version: Demo-hardened build  
Project type: Production-shaped AI/CV monitoring demo for offline classroom exams  
Primary stack: FastAPI + OpenCV + Ultralytics YOLOv8 + MediaPipe Tasks + Web dashboard

---

## 1) Executive Summary

This project is a real-time AI system for identifying suspicious exam behavior from a single laptop webcam feed. It combines:

- seat-based identity mapping (name/roll per seat),
- multi-person detection and tracking,
- temporal behavior analysis (not single-frame rules),
- suspicion scoring with decay,
- live dashboard visualization,
- event persistence with evidence clips,
- post-run reporting (JSON + HTML).

The system is designed as a high-quality demo with production-style modularity and runtime controls, while remaining practical to run on normal hardware.

---

## 2) Goals and Scope

### 2.1 Goals

- Monitor students in real time from a fixed front camera.
- Assign tracked persons to calibrated seats.
- Detect suspicious patterns (individual + group behavior).
- Reduce false positives via persistence and cooldown logic.
- Provide explainable output through timeline/events/scores.
- Export audit-friendly run artifacts and reports.

### 2.2 Non-goals (current version)

- Legal-grade proof of cheating intent.
- Biometric face identity enrollment/verification.
- Multi-camera 3D pose triangulation.
- Fully supervised training pipeline with custom datasets.

---

## 3) End-to-End System Architecture

### 3.1 Runtime flow

1. Camera capture (`OpenCV`).
2. Detector inference (`YOLOv8`: person + phone).
3. IoU tracker maintains stable track IDs.
4. Track-to-seat assignment with lock/hysteresis.
5. Head yaw + wrist/pose + interaction heuristics.
6. Event generation (with temporal thresholds/cooldowns).
7. Score updates with decay (`Normal`, `Watch`, `HighRisk`).
8. Annotated frame + status + events published to dashboard.
9. Events persisted (`SQLite` + `JSONL`) and clip evidence saved.
10. Final report exported after run stop.

### 3.2 Key components

- Backend app entry: `app/main.py`
- API endpoints: `app/api/routes.py`
- Run orchestrator: `app/core/run_manager.py`
- CV pipeline: `app/cv/pipeline.py`
- Detection wrapper: `app/cv/detect.py`, `app/infer/yolo.py`
- Tracking: `app/cv/track.py`
- Seat mapping: `app/cv/seatmap.py`
- Behavior engine: `app/cv/behaviors.py`
- Scoring engine: `app/cv/scoring.py`
- Face yaw: `app/cv/face_yaw.py`
- Wrist pose: `app/cv/pose_wrist.py`
- Scene quality: `app/cv/scene_quality.py`
- Persistence: `app/storage/events_db.py`
- Web UI: `web/index.html`, `web/app.js`, `web/styles.css`
- Calibration UI: `web/calibration.html`, `web/calibration.js`
- Configuration: `config/classroom.yaml`

---

## 4) Technology Stack

- **FastAPI**: API server + websocket endpoints.
- **Uvicorn**: ASGI runtime.
- **OpenCV**: camera capture, frame resize, JPEG encoding, video writing.
- **Ultralytics YOLOv8**: object detection.
- **MediaPipe Tasks**:
  - FaceLandmarker for yaw proxy,
  - PoseLandmarker for wrist positions.
- **NumPy**: frame/matrix operations.
- **PyYAML**: config load/save.
- **Pydantic v2**: config schema validation.
- **SQLite + JSONL**: event persistence and export.

---

## 5) Identity and Seat Mapping Model

Identity is seat-driven, not face-driven:

- Each seat rectangle has `seat_id`, optional `name`, `roll`.
- Track centroid inside seat rectangle => occupant for that seat.
- Lock/hysteresis avoids flickering seat assignment during minor movement.
- Seat lock grace period avoids aggressive swap/out-of-seat events immediately at run start.

This is privacy-friendlier and robust for exam seating contexts.

---

## 6) Detection and Behavior Logic

### 6.1 Detector classes

- `person` (COCO class 0)
- `cell phone` (COCO class 67)

Class-specific confidence controls:

- `yolo_person_conf`
- `yolo_phone_conf`

Additional detector tuning:

- `yolo_imgsz`
- `yolo_iou`
- `yolo_max_det`
- `yolo_half`

### 6.2 Tracked behavior/event families

Core behavior signals include:

- `LookingAway`
- `RepeatedLookingAround`
- `LookingDown`
- `Leaning`
- `PhoneDetected`
- `OutOfSeat`
- `SeatSwap`
- `MultiplePeopleInSeat`
- `LookAtNeighbor`
- `LookResponse`
- `GroupSuspiciousBehavior`
- `OcclusionRisk`
- `HandBelowDesk`
- `HandCrossingNeighbor`
- `PassingObject`
- `CoveringSheet`
- `AttendanceSnapshot`
- `SceneIssue` (quality degradation context)

### 6.3 False-positive control

- Persistence windows (duration thresholds).
- Cooldowns to prevent repeated instant re-firing.
- Seat lock grace and hysteresis.
- Context suppression when invigilator presence heuristic is active.
- Score decay over time to avoid permanent escalation.

---

## 7) Scoring and Risk State Machine

Per-seat suspicion score:

- Event contribution = `weight[event_type] * severity`.
- Exponential decay by half-life (`decay_half_life_seconds`).
- States:
  - `Normal`
  - `Watch`
  - `HighRisk`

This avoids brittle binary outputs and gives continuous, interpretable risk progression.

---

## 8) Real-time UI and Visualization

Dashboard provides:

- Live annotated stream (`/api/video`, MJPEG).
- Live seat cards (score/state/flags/name/roll).
- Timeline of events (filterable).
- Performance panel (model/profile/FPS/infer metrics).
- Profile switch controls.
- Start/stop/report controls.

Recent UI hardening includes:

- non-blocking toast feedback (instead of `alert()`),
- batched rendering (`requestAnimationFrame`),
- bounded event memory for frontend stability,
- improved focus/contrast for a professional dark theme.

Score color mapping in current UI:

- score `> 50` => red risk
- score `<= 50` => green safe

---

## 9) API Reference (Current)

### 9.1 Health and stream

- `GET /api/health`
- `GET /api/video` (MJPEG stream)
- `GET /api/ws` (websocket upgrade via `/api/ws`)

### 9.2 Run lifecycle

- `POST /api/run/start`
- `POST /api/run/stop`
- `POST /api/run/report`
- `GET /api/run/clip/{rel_path}`

### 9.3 Calibration

- `GET /api/calibration/snapshot`
- `POST /api/calibration/save`
- `GET /api/calibration/config`
- `POST /api/calibration/suggest_seats`
- `POST /api/calibration/suggest_seat`

### 9.4 Runtime profile

- `GET /api/config/profile`
- `POST /api/config/profile`

---

## 10) Configuration Guide (`config/classroom.yaml`)

### 10.1 High-level sections

- `camera`: index, width, height, fps.
- `seats`: calibrated seat rectangles.
- `roster`: identity map by seat.
- `thresholds`: behavior persistence and interaction windows.
- `scoring`: weights and state thresholds.
- `run`: model/performance knobs.
- `evidence`: clip settings.
- `active_profile`: current runtime profile.
- `profiles`: profile-specific run/threshold overrides.

### 10.2 Important run controls

- `yolo_model`
- `inference_every_n_frames`
- `yaw_every_n_frames`
- `pose_every_n_frames`
- `scene_every_n_frames`
- `jpeg_quality`
- `yolo_person_conf`
- `yolo_phone_conf`
- `yolo_imgsz`
- `yolo_iou`
- `yolo_max_det`
- `yolo_half`

### 10.3 Profiles

- `fast`: optimized for demo FPS.
- `balanced`: trade-off profile.
- `strict`: higher sensitivity / heavier runtime.

---

## 11) Data, Persistence, and Artifacts

Each run creates: `runs/<run_id>/`

- `events.sqlite`: structured event DB.
- `events.jsonl`: append-only event stream.
- `clips/*.mp4`: evidence snippets.
- `config_snapshot.yaml`: config snapshot at run start.
- `exam_meta.json`: exam metadata snapshot.
- `report.json`: machine-readable report.
- `report.html`: human-readable report.

Evidence clips are linked in report timeline where available.

---

## 12) Performance Engineering Notes

### 12.1 Backend optimizations in place

- Inference throttling (`inference_every_n_frames`).
- Separate throttles for yaw/pose/scene quality.
- Class-specific confidence filtering.
- Geometric post-filtering for person boxes.
- Stream cadence tuning.
- Capped websocket event batching.

### 12.2 Frontend optimizations in place

- Batched re-renders via RAF.
- Bounded event arrays.
- Debounced filters.
- Reduced blocking UI interactions.

### 12.3 Practical tuning strategy

For best demo smoothness:

1. Use `fast` profile.
2. Keep camera resolution moderate.
3. Ensure stable lighting and fixed camera.
4. Increase frame-skipping knobs if needed.

---

## 13) Reliability and Error Handling

### 13.1 Runtime safeguards

- Pipeline init failures reflected in `status.error`.
- Camera open failures reflected in `status.error`.
- Per-step exceptions isolated with retry loop.
- App shutdown hook calls run stop for clean resource release.

### 13.2 Operational behaviors

- Starting an already running session is idempotent.
- Stopping an already stopped session is idempotent.
- Reports return structured `ok/error` JSON.

---

## 14) Setup and Local Run

### 14.1 Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 14.2 Launch

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open:

- Dashboard: `http://127.0.0.1:8000/`
- Calibration: `http://127.0.0.1:8000/static/calibration.html`

---

## 15) Calibration Workflow (Recommended)

1. Capture snapshot.
2. Draw or auto-suggest seat boxes.
3. Refine per-seat geometry (auto-fit if needed).
4. Fill seat ID, name, roll.
5. Save seat map.
6. Start run and verify seat card population.

Seat boxes should include upper body + seat region margin for stable mapping.

---

## 16) Testing and QA Strategy

Use:

- `docs/CAMERA_CASE_TEST_PLAN.md` for manual case verification.
- `docs/DETECTION_SYSTEM.md` for signal logic validation.

Recommended smoke checks per change:

- Start/stop run lifecycle.
- Profile get/set.
- Calibration snapshot/suggest/save.
- Live stream availability.
- Report export and artifact generation.

---

## 17) Deployment Options

### 17.1 Demo deployment (quick)

- Run locally + expose via ngrok:
  - keeps webcam local,
  - easy public sharing for review.

### 17.2 Production-shape deployment

- Reverse proxy + TLS.
- Process supervision.
- Structured logs and monitoring.
- Auth for run controls (future hardening item).

---

## 18) Security and Privacy Notes

Current demo scope intentionally keeps no-auth flow for ease of operation.

For real deployments:

- add authentication/authorization to control endpoints,
- restrict report/clip access,
- enforce retention limits and secure storage,
- add audit logs for administrative actions.

---

## 19) Known Limitations

- Single-camera geometry limits precise gaze/intent inference.
- Occlusion, glare, and low light reduce reliability.
- Subtle hidden-object cheating can be missed.
- Some behaviors are heuristic approximations, not dedicated classifiers.

This system flags suspicious patterns for review, not legal proof.

---

## 20) Roadmap (Suggested Next Steps)

1. Add auth and role-based access.
2. Add automated API and pipeline tests.
3. Improve tracker with re-ID (e.g., ByteTrack/DeepSORT).
4. Add richer evidence review UI and timeline analytics.
5. Add deployment assets (container/CI/health checks).

---

## 21) Document Index

- Project quickstart and operator notes: `README.md`
- Detection logic details: `docs/DETECTION_SYSTEM.md`
- Camera test playbook: `docs/CAMERA_CASE_TEST_PLAN.md`
- This full handbook: `docs/FULL_PROJECT_DOCUMENTATION.md`

