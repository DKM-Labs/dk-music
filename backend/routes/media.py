"""Audio file upload (with auto-WAV conversion) and SDXL-Turbo cover generation routes."""
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel

from backend import db
from backend.audio_utils import save_and_convert_upload

router = APIRouter(prefix="/api", tags=["media"])


class CoverRequest(BaseModel):
    prompt: str
    seed: int = 42
    track_id: Optional[str] = None


@router.post("/upload-audio")
async def upload_audio(request: Request, file: UploadFile = File(...)):
    payload = await file.read()
    try:
        return save_and_convert_upload(
            file.filename or "audio.wav",
            payload,
            upload_dir=request.app.state.uploads_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/covers")
def generate_cover(req: CoverRequest, request: Request):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt is required.")
    engine = request.app.state.engine
    jobs_mgr = request.app.state.jobs
    with jobs_mgr.gpu_lock:
        result = engine.generate_cover(req.prompt, seed=req.seed)
    if req.track_id:
        db.update_track(req.track_id, {"cover_url": result["url"]}, db_path=request.app.state.db_path)
    return result
