"""System status and SSE event stream routes."""
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from backend import db

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/status")
def get_status(request: Request):
    engine = request.app.state.engine
    jobs_mgr = request.app.state.jobs
    db_path = request.app.state.db_path
    all_jobs = db.list_jobs(limit=20, db_path=db_path)
    active = next((j for j in all_jobs if j["status"] == "running"), None)
    queued_count = sum(1 for j in all_jobs if j["status"] == "queued")
    return {
        "ready": engine.ready,
        "error": engine.error,
        "message": engine.message,
        "engine_version": engine.engine_version,
        "backend": engine.backend,
        "gpu": engine.get_gpu_info(),
        "installed_packages": engine.installed_packages_status(),
        "active_job": active,
        "queued_count": queued_count,
        "generating": active is not None,
        "gen_step": active["step"] if active else "",
        "gen_progress": active["progress"] if active else 0,
        "activity": engine.get_activity_snapshot(),
    }


@router.get("/events")
async def sse_events(request: Request):
    broker = request.app.state.jobs.broker
    return StreamingResponse(
        broker.stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
