## Classroom Cheating Detection (Webcam Demo)

Production-shaped demo for detecting suspicious behavior during offline exams using a **single front-facing laptop webcam**, with **seat-map based identity** and a **live web dashboard**.

### What it does
- **Live webcam processing** (OpenCV)
- **Detects people + phones** (YOLOv8 via `ultralytics`, configurable model, default `yolov8m`)
- **Identifies students by seat** (no face enrollment required)
- **Behavior signals** (MediaPipe FaceMesh → head yaw proxy for “looking away”)
- **Suspicion scoring** with decay + cooldowns to reduce false positives
- **Live dashboard**: annotated stream + seat status + event timeline
- **Evidence clips** saved per event (last few seconds)
- **Final report** export (JSON + HTML)

---

## Quick start (Windows)

### 1) Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2) Run

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open the dashboard: `http://127.0.0.1:8000/`

---

## Demo flow
1) Open **Calibration** (button in dashboard) or directly `http://127.0.0.1:8000/static/calibration.html`
2) Click **Capture snapshot** and draw seat rectangles
3) Fill seat ID + student name + roll number
4) Click **Save seat map** (writes `config/classroom.yaml`)
5) Go back to dashboard and click **Start run**
6) Click **Stop** then **Export report**
---

## Runtime profiles
You can switch runtime profile from the dashboard:
- `fast`: higher FPS, lighter detection, lower sensitivity
- `balanced`: recommended default
- `strict`: higher sensitivity and tighter thresholds

Profile changes are saved to `config/classroom.yaml` (`active_profile`) and apply on next run start.

---

## Configuration
All configuration lives in `config/classroom.yaml`:
- `camera`: webcam device index + resolution
- `seats`: list of rectangles (image coordinates)
- `roster`: mapping `seat_id -> {name, roll}`
- `thresholds` + `scoring`: sensitivity knobs
- `run`: performance and detector knobs (model, throttles, stream quality)
---

## Outputs
Each run creates a folder: `runs/<run_id>/`
- **Events DB (SQLite)**: `events.sqlite`
- **Event log (JSONL)**: `events.jsonl`
- **Evidence clips**: `clips/*.mp4`
- **Report**: `report.json` and `report.html`
---

## Notes & limitations (demo reality)
- A single front webcam limits gaze accuracy; “LookingAway” is a **yaw proxy**, not a medical-grade gaze estimate.
- Seat mapping assumes a mostly fixed camera view and seated students.
- YOLO weights are downloaded on first use (internet required once).

## Demo-hardened run tips
- Use `fast` profile for live demo smoothness, then switch to `strict` only for quality showcase.
- Keep room lighting stable and camera fixed (tripod/solid surface).
- Calibrate seats after changing camera angle or resolution.
- Stop and restart run after profile changes.

## Troubleshooting
- `camera_open_failed`: close apps using webcam (Zoom/Meet), confirm `camera.device_index`.
- Very slow first run: model download is in progress (`yolov8*.pt`).
- Low FPS:
  - use `fast` profile,
  - lower `camera.width/height`,
  - increase `run.inference_every_n_frames`.
- Wrong seat assignment: recalibrate seats and keep seat boxes around student body + desk edge.

## Technical documentation
- Detailed detection logic and scoring: `docs/DETECTION_SYSTEM.md`
- Case-to-detector mapping for real-world exam scenarios: `docs/DETECTION_SYSTEM.md` (Section 13)
- Camera validation checklist for all supported cases: `docs/CAMERA_CASE_TEST_PLAN.md`

