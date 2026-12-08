"""FastAPI application factory for DK Music Studio."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend import db
from backend.config import DB_PATH, FRONTEND_DIST_DIR, OUTPUT_DIR, UPLOAD_DIR
from backend.engine import AudioCppEngine
from backend.jobs import JobManager
from backend.routes import jobs, media, models, presets, studio, system, tracks, training


def create_app(
    db_path: Path = DB_PATH,
    outputs_dir: Path = OUTPUT_DIR,
    frontend_dist_dir: Path = FRONTEND_DIST_DIR,
    uploads_dir: Path = UPLOAD_DIR,
    start_engine: bool = True,
    engine_instance: Optional[AudioCppEngine] = None,
) -> FastAPI:
    """Create and configure the DK Music Studio FastAPI application."""
    engine = engine_instance or AudioCppEngine()
    jobs_mgr = JobManager(engine=engine, db_path=db_path)

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        db.init_db(db_path=db_path, outputs_dir=outputs_dir)
        jobs_mgr.start()
        if start_engine:
            import threading

            def _boot() -> None:
                engine.startup()
                jobs_mgr.broker.publish(
                    "engine.status",
                    {
                        "ready": engine.ready,
                        "error": engine.error,
                        "message": engine.message,
                        "engine_version": engine.engine_version,
                        "gpu": engine.get_gpu_info(),
                        "activity": engine.get_activity_snapshot(),
                    },
                )

            threading.Thread(target=_boot, daemon=True).start()
        yield
        jobs_mgr.stop()
        engine.stop()

    app_inst = FastAPI(title="DK Music Studio · audio.cpp v0.9.6", lifespan=lifespan)
    app_inst.state.db_path = db_path
    app_inst.state.outputs_dir = outputs_dir
    app_inst.state.uploads_dir = uploads_dir
    app_inst.state.engine = engine
    app_inst.state.jobs = jobs_mgr

    app_inst.mount("/outputs", StaticFiles(directory=outputs_dir), name="outputs")
    app_inst.include_router(system.router)
    app_inst.include_router(jobs.router)
    app_inst.include_router(tracks.router)
    app_inst.include_router(studio.router)
    app_inst.include_router(presets.router)
    app_inst.include_router(models.router)
    app_inst.include_router(media.router)
    app_inst.include_router(training.router)

    assets_dir = frontend_dist_dir / "assets"
    if assets_dir.is_dir():
        app_inst.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app_inst.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        if full_path.startswith(("api/", "outputs/")):
            raise HTTPException(status_code=404, detail="Not found")
        index_html = frontend_dist_dir / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
        return HTMLResponse(
            "<h1>DK Music Studio</h1><p>Frontend build missing. Run <code>npm --prefix frontend run build</code>.</p>",
            status_code=503,
        )

    return app_inst


app = create_app()
