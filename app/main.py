from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.core.run_manager import RunManager


def _ensure_dirs() -> None:
    Path("runs").mkdir(parents=True, exist_ok=True)
    Path("config").mkdir(parents=True, exist_ok=True)
    Path("web").mkdir(parents=True, exist_ok=True)


_ensure_dirs()

app = FastAPI(title="Classroom Cheating Detection Demo", version="0.1.0")

app.state.run_manager = RunManager()

app.include_router(api_router, prefix="/api")

app.mount("/static", StaticFiles(directory="web"), name="static")


@app.get("/")
def index() -> FileResponse:
    index_path = Path("web/index.html")
    return FileResponse(index_path)


@app.on_event("shutdown")
def _shutdown() -> None:
    # Ensure camera thread/db are closed on app shutdown.
    app.state.run_manager.stop()

