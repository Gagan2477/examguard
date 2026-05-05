from __future__ import annotations

import asyncio
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse
import cv2
import yaml
from pathlib import Path
from app.cv.detect import Detector


router = APIRouter()

@router.get("/health")
def health() -> dict:
    return {"ok": True}


async def _mjpeg_stream(request: Request) -> AsyncGenerator[bytes, None]:
    boundary = b"frame"
    mgr = request.app.state.run_manager
    while True:
        if await request.is_disconnected():
            break
        jpeg: Optional[bytes] = mgr.latest_jpeg()
        if not jpeg:
            await asyncio.sleep(0.15)
            continue
        yield b"--" + boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        await asyncio.sleep(0.05)


@router.get("/video")
def video(request: Request) -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_stream(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.post("/run/start")
def run_start(request: Request) -> JSONResponse:
    mgr = request.app.state.run_manager
    # Optional exam metadata can be sent in JSON body; if absent, normal run start.
    return JSONResponse(mgr.start())


@router.post("/run/stop")
def run_stop(request: Request) -> JSONResponse:
    mgr = request.app.state.run_manager
    return JSONResponse(mgr.stop())


@router.post("/run/report")
def run_report(request: Request) -> JSONResponse:
    mgr = request.app.state.run_manager
    return JSONResponse(mgr.export_report())


@router.get("/run/clip/{rel_path:path}")
def run_clip(request: Request, rel_path: str) -> Response:
    mgr = request.app.state.run_manager
    run_dir = mgr.run_dir()
    if not run_dir:
        return Response(status_code=404, content=b"no_run")
    base = Path(run_dir).resolve()
    full = (base / rel_path).resolve()
    if base not in full.parents:
        return Response(status_code=400, content=b"bad_path")
    if not full.exists() or not full.is_file():
        return Response(status_code=404, content=b"not_found")
    return Response(content=full.read_bytes(), media_type="video/mp4")


@router.get("/calibration/snapshot")
def calibration_snapshot() -> Response:
    cfg_path = Path("config/classroom.yaml")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cam = (raw or {}).get("camera", {})
    idx = int(cam.get("device_index", 0))
    w = int(cam.get("width", 1280))
    h = int(cam.get("height", 720))

    cap = cv2.VideoCapture(idx)
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            return Response(status_code=500, content=b"capture_failed")
        frame = cv2.resize(frame, (w, h))
        ok2, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok2:
            return Response(status_code=500, content=b"encode_failed")
        return Response(content=buf.tobytes(), media_type="image/jpeg")
    finally:
        cap.release()


@router.post("/calibration/save")
async def calibration_save(request: Request) -> JSONResponse:
    body = await request.json()
    seats_in = body.get("seats") or []
    cfg_path = Path("config/classroom.yaml")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    raw = raw or {}

    seats_out: list[dict] = []
    roster: dict = {}
    for idx, s in enumerate(seats_in):
        seat_id = str(s.get("seat_id", "")).strip() or f"S{idx+1}"
        x1, y1, x2, y2 = int(s.get("x1", 0)), int(s.get("y1", 0)), int(s.get("x2", 0)), int(s.get("y2", 0))
        seats_out.append({"seat_id": seat_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        name = str(s.get("name", "")).strip()
        roll = str(s.get("roll", "")).strip()
        if name or roll:
            roster[seat_id] = {"name": name or seat_id, "roll": roll or seat_id}

    raw["seats"] = seats_out
    raw["roster"] = roster
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return JSONResponse({"ok": True, "n_seats": len(seats_out)})


@router.post("/calibration/suggest_seats")
def calibration_suggest_seats() -> JSONResponse:
    cfg_path = Path("config/classroom.yaml")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    raw = raw or {}
    cam = dict(raw.get("camera") or {})
    run = dict(raw.get("run") or {})
    idx = int(cam.get("device_index", 0))
    w = int(cam.get("width", 1280))
    h = int(cam.get("height", 720))
    yolo_model = str(run.get("yolo_model", "yolov8n.pt"))
    yolo_imgsz = int(run.get("yolo_imgsz", 640))

    cap = cv2.VideoCapture(idx)
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            return JSONResponse({"ok": False, "error": "capture_failed"}, status_code=500)
        frame = cv2.resize(frame, (w, h))
    finally:
        cap.release()

    try:
        det = Detector(model_name=yolo_model, imgsz=yolo_imgsz)
        run_person_conf = float(run.get("yolo_person_conf", 0.45))
        run_phone_conf = float(run.get("yolo_phone_conf", 0.35))
        persons, _ = det.infer(frame, person_conf=run_person_conf, phone_conf=run_phone_conf)
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"detection_failed:{type(e).__name__}:{e}"}, status_code=500)

    if not persons:
        return JSONResponse({"ok": True, "seats": []})

    # Convert person bboxes to seat suggestions:
    # include full seated body region and a little margin, clamp to frame.
    rects: list[dict] = []
    ordered = sorted(persons, key=lambda p: (p.xyxy[0] + p.xyxy[2]) * 0.5)  # left->right
    for i, p in enumerate(ordered, start=1):
        x1, y1, x2, y2 = [float(v) for v in p.xyxy]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        sx1 = int(max(0, x1 - bw * 0.12))
        sx2 = int(min(w - 1, x2 + bw * 0.12))
        sy1 = int(max(0, y1 - bh * 0.10))
        sy2 = int(min(h - 1, y2 + bh * 0.18))
        rects.append({"seat_id": f"S{i}", "x1": sx1, "y1": sy1, "x2": sx2, "y2": sy2})

    return JSONResponse({"ok": True, "seats": rects})


@router.post("/calibration/suggest_seat")
async def calibration_suggest_seat(request: Request) -> JSONResponse:
    body = await request.json()
    rect = body.get("rect") or {}

    try:
        rx1, ry1, rx2, ry2 = int(rect.get("x1", 0)), int(rect.get("y1", 0)), int(rect.get("x2", 0)), int(rect.get("y2", 0))
    except Exception:
        return JSONResponse({"ok": False, "error": "bad_rect"}, status_code=400)

    cfg_path = Path("config/classroom.yaml")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    raw = raw or {}
    cam = dict(raw.get("camera") or {})
    run = dict(raw.get("run") or {})
    idx = int(cam.get("device_index", 0))
    w = int(cam.get("width", 1280))
    h = int(cam.get("height", 720))
    yolo_model = str(run.get("yolo_model", "yolov8n.pt"))
    yolo_imgsz = int(run.get("yolo_imgsz", 640))

    cap = cv2.VideoCapture(idx)
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            return JSONResponse({"ok": False, "error": "capture_failed"}, status_code=500)
        frame = cv2.resize(frame, (w, h))
    finally:
        cap.release()

    try:
        det = Detector(model_name=yolo_model, imgsz=yolo_imgsz)
        run_person_conf = float(run.get("yolo_person_conf", 0.45))
        run_phone_conf = float(run.get("yolo_phone_conf", 0.35))
        persons, _ = det.infer(frame, person_conf=run_person_conf, phone_conf=run_phone_conf)
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"detection_failed:{type(e).__name__}:{e}"}, status_code=500)

    if not persons:
        return JSONResponse({"ok": True, "seat": None})

    rcx = (rx1 + rx2) * 0.5
    rcy = (ry1 + ry2) * 0.5

    def _center_xyxy(xyxy: tuple[float, float, float, float]) -> tuple[float, float]:
        x1, y1, x2, y2 = xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    best = None
    best_d2 = None
    for p in persons:
        cx, cy = _center_xyxy(p.xyxy)
        d2 = (cx - rcx) ** 2 + (cy - rcy) ** 2
        if best_d2 is None or d2 < best_d2:
            best_d2 = d2
            best = p

    if best is None:
        return JSONResponse({"ok": True, "seat": None})

    x1, y1, x2, y2 = [float(v) for v in best.xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    sx1 = int(max(0, x1 - bw * 0.12))
    sx2 = int(min(w - 1, x2 + bw * 0.12))
    sy1 = int(max(0, y1 - bh * 0.10))
    sy2 = int(min(h - 1, y2 + bh * 0.18))
    return JSONResponse({"ok": True, "seat": {"x1": sx1, "y1": sy1, "x2": sx2, "y2": sy2}})


@router.get("/calibration/config")
def calibration_config() -> JSONResponse:
    cfg_path = Path("config/classroom.yaml")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    raw = raw or {}
    return JSONResponse(
        {
            "ok": True,
            "n_seats": len(raw.get("seats") or []),
            "seats": raw.get("seats") or [],
            "roster": raw.get("roster") or {},
        }
    )


@router.get("/config/profile")
def get_profile() -> JSONResponse:
    cfg_path = Path("config/classroom.yaml")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    raw = raw or {}
    profiles = list((raw.get("profiles") or {}).keys())
    active = str(raw.get("active_profile", "balanced"))
    return JSONResponse({"ok": True, "active_profile": active, "profiles": profiles})


@router.post("/config/profile")
async def set_profile(request: Request) -> JSONResponse:
    body = await request.json()
    new_profile = str(body.get("profile", "")).strip()
    cfg_path = Path("config/classroom.yaml")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    raw = raw or {}
    profiles = dict(raw.get("profiles") or {})
    if new_profile not in profiles:
        return JSONResponse({"ok": False, "error": f"unknown_profile:{new_profile}", "profiles": list(profiles.keys())}, status_code=400)
    raw["active_profile"] = new_profile
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return JSONResponse({"ok": True, "active_profile": new_profile, "note": "Profile will apply on next run start."})


@router.websocket("/ws")
async def ws(websocket: WebSocket) -> None:
    await websocket.accept()
    mgr = websocket.app.state.run_manager
    try:
        while True:
            await websocket.send_json({"type": "status", "data": mgr.latest_status()})
            for ev in mgr.pop_events(max_items=15):
                await websocket.send_json({"type": "event", "data": ev})
            await asyncio.sleep(0.25)
    except WebSocketDisconnect:
        return
