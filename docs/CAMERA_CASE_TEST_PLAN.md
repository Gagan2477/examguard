# Camera Case Test Plan (Manual QA)

This file tells you exactly how to test all currently supported detection cases using your laptop camera.

It is designed for **single-camera manual validation** and includes:
- pre-check setup,
- test procedure per case,
- expected output,
- pass/fail criteria,
- troubleshooting.

---

## 1) Preconditions

1. Install dependencies and run app:
   - `uvicorn app.main:app --reload --port 8001`
2. Open dashboard:
   - `http://127.0.0.1:8001/`
3. Open calibration:
   - `http://127.0.0.1:8001/static/calibration.html`
4. Capture snapshot, then either:
   - manually draw seat rectangles, or
   - click **Auto suggest seats** and refine boxes.
5. Ensure boxes cover full student sitting region (head + shoulders + torso) with small margin.
6. Set seat IDs and names.
7. Save seat map.
8. Choose profile:
   - `balanced` for standard testing.
9. Start run from dashboard.

---

## 2) How to read results

Check these places during each test:
- **Live overlay** (bbox + seat + flags)
- **Seats panel** (state/score/flags)
- **Timeline** (event type + description + severity)
- **Performance panel** (FPS / inference timing)

After stop:
- `runs/<run_id>/events.jsonl`
- `runs/<run_id>/report.json`
- `runs/<run_id>/report.html`

---

## 3) Individual behavior cases

## 3.1 LookingAway
- **Action**: Sit in seat, turn head strongly left/right for 2+ seconds.
- **Expected event**: `LookingAway`
- **Pass**: Event appears, seat score increases.
- **Fail**: No event after repeated clear turns.

## 3.2 RepeatedLookingAround
- **Action**: Perform 3+ distinct look-away episodes inside ~20s window.
- **Expected event**: `RepeatedLookingAround`
- **Pass**: Event appears only after repeated pattern (not single glance).
- **Fail**: Fires on one short glance or never fires after repeated episodes.

## 3.3 LookingDown
- **Action**: Keep face lowered/partly hidden from camera for 2.5+ seconds while still seated.
- **Expected event**: `LookingDown`
- **Pass**: Event appears with duration context.
- **Fail**: Never fires despite prolonged lowered face.

## 3.4 Leaning
- **Action**: Shift body significantly toward seat edge and hold.
- **Expected event**: `Leaning`
- **Pass**: Event appears when body shift is sustained.
- **Fail**: Triggers on tiny posture shifts or never triggers on clear lean.

## 3.5 PhoneDetected (high confidence)
- **Action**: Hold a phone clearly in hand/chest region within person bbox for 1+ second.
- **Expected event**: `PhoneDetected`
- **Pass**: Event appears reliably.
- **Fail**: Frequent misses despite clear visible phone.

## 3.6 OutOfSeat
- **Action**: Leave seat rectangle for >3 seconds.
- **Expected event**: `OutOfSeat`
- **Pass**: Event appears after persistence.
- **Fail**: Immediate false trigger or no trigger after clear absence.

## 3.7 SeatSwap
- **Action**: Move from one calibrated seat area to another and stay.
- **Expected event**: `SeatSwap`
- **Pass**: Event appears with from/to seat details.
- **Fail**: Seat identity changes silently with no swap event.

## 3.8 MultiplePeopleInSeat
- **Action**: Bring 2 people into same seat rectangle simultaneously.
- **Expected event**: `MultiplePeopleInSeat`
- **Pass**: Event appears after persistence.
- **Fail**: No event with visible dual occupancy.

---

## 4) Multi-student interaction cases

Requires at least 2 seats and 2 visible people.

## 4.1 GroupSuspiciousBehavior (sync pattern)
- **Action**: Both students perform sustained look-away at same time.
- **Expected**: `GroupSuspiciousBehavior` for both seats.
- **Pass**: Both seats get event and score increases.

## 4.2 GroupSuspiciousBehavior (response pattern)
- **Action**: Student A looks away, Student B responds shortly after.
- **Expected**: `GroupSuspiciousBehavior`
- **Pass**: Event appears even without perfectly simultaneous movement.

## 4.3 OcclusionRisk
- **Action**: Students overlap physically in camera view so one blocks another.
- **Expected**: `OcclusionRisk`
- **Pass**: Event appears after sustained overlap.

---

## 5) Environment quality cases

These are **system reliability flags**, not direct cheating accusation.

## 5.1 LowLight
- **Action**: Dim room significantly.
- **Expected**: `SceneIssue` with `LowLight`.

## 5.2 HighGlare
- **Action**: Shine strong light at camera/face area.
- **Expected**: `SceneIssue` with `HighGlare`.

## 5.3 MotionBlur
- **Action**: Move quickly or shake subject during frame capture.
- **Expected**: `SceneIssue` with `MotionBlur`.

## 5.4 CameraShake
- **Action**: Physically shake laptop/camera mildly.
- **Expected**: `SceneIssue` with `CameraShake`.

Pass criterion for all scene cases: event appears in timeline with scene flag details.

---

## 6) Scoring validation

For each triggered event:
1. Note seat score before event.
2. Trigger case.
3. Confirm score increment is visible.
4. Stay normal for 20-40 seconds.
5. Confirm score decays over time.

Pass:
- increments happen on event,
- state transitions (`Normal` -> `Watch` -> `HighRisk`) behave consistently,
- decay works.

---

## 7) Profile validation (fast/balanced/strict)

For each profile:
1. Apply profile from dashboard.
2. Stop and restart run.
3. Observe Performance panel and trigger same case.

Expected tendencies:
- `fast`: higher FPS, fewer/stricter triggers
- `balanced`: moderate
- `strict`: lower latency to trigger, more sensitive

Pass:
- Profile name/model/inference interval reflect expected values in Performance panel.

---

## 8) Report and evidence validation

1. Trigger 3-5 different event types.
2. Stop run and export report.
3. Verify:
   - `report.json` exists and has events/stats
   - `report.html` opens and summary is coherent
   - `clips/*.mp4` exists for event evidence

Pass:
- Artifacts generated and readable.

---

## 9) Known limitations (important)

The following are not fully explicit detectors yet:
- lip movement / speech recognition,
- hidden paper/chit specific classifier,
- books-under-desk dedicated detector,
- precise hand-gesture semantics.

Current system approximates some via posture/look/interactions.

---

## 10) Failure troubleshooting

- **No events at all**:
  - verify seat calibration is saved (`/api/calibration/config`),
  - ensure person is inside seat rectangle.
- **Phone not detected**:
  - improve lighting,
  - hold phone clearly visible in frame.
- **Too many false alerts**:
  - switch to `fast` or increase thresholds.
- **Slow performance**:
  - use `fast` profile,
  - reduce camera resolution.
- **Run error in UI**:
  - check terminal stack trace and `status.error`.

