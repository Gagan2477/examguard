from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.core.run_context import get_or_create_run_dir
from app.web.dashboard import render_dashboard_html


APP_ROOT = Path(__file__).resolve().parent
STATIC_DIR = APP_ROOT / "app" / "web" / "static"


def create_app() -> FastAPI:
    app = FastAPI(title="Exam Proctoring Demo", version="1.0.0")

    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

    run_dir = get_or_create_run_dir(APP_ROOT / "runs")
    app.state.run_dir = run_dir

    app.include_router(api_router, prefix="/api")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return render_dashboard_html()

    return app


app = create_app()

