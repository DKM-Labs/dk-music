"""audio.cpp model catalog, package installation, and GPU VRAM routes."""
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend.config import MODEL_CATALOG

router = APIRouter(prefix="/api/models", tags=["models"])


class InstallRequest(BaseModel):
    package_id: str


@router.get("")
def get_models(request: Request):
    engine = request.app.state.engine
    return {
        "catalog": engine.list_catalog(),
        "installed": engine.installed_packages_status(),
        "gpu": engine.get_gpu_info(),
    }


@router.post("/install")
def install_model(req: InstallRequest, request: Request):
    allowed = {item["package_id"] for item in MODEL_CATALOG}
    if req.package_id not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported package: {req.package_id}")

    engine = request.app.state.engine
    jobs_mgr = request.app.state.jobs
    with jobs_mgr.gpu_lock:
        try:
            engine.install_package(req.package_id)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
    catalog = engine.list_catalog()
    jobs_mgr.broker.publish("package.installed", {"package_id": req.package_id, "catalog": catalog})
    return {"ok": True, "catalog": catalog, "installed": engine.installed_packages_status()}


@router.post("/unload")
def unload_models(request: Request):
    engine = request.app.state.engine
    jobs_mgr = request.app.state.jobs
    with jobs_mgr.gpu_lock:
        res = engine.unload_models()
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
    return {"ok": True, **res}
