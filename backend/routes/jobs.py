"""Async job queue routes."""
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend import db

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


class JobCreateRequest(BaseModel):
    engine_model: str = "ace_step"
    title: str = ""
    style: str = ""
    lyrics: str = ""
    perf_mode: str = "cuda_perf"
    mem_saver: bool = True
    seed: int = 42
    guidance: float = 1.0
    auto_guidance: bool = False
    steps: int = 8
    auto_cover: bool = True
    # YuE2
    quantization: str = "q8_0"
    vae_precision: str = "f16"
    cot: str = "off"
    abc_override: Optional[str] = None
    semantic_max_tokens: int = 0
    ar_lora: str = ""
    ar_lora_scale: float = 1.0
    nar_lora: str = ""
    nar_lora_scale: float = 1.0
    # ACE-Step
    ace_variant: str = "xl_turbo_q8dit"
    ace_route: str = "text2music"
    duration_sec: float = -1.0
    language: str = "en"
    bpm: Optional[int] = None
    keyscale: str = ""
    timesignature: str = ""
    negative_prompt: str = ""
    sampler_mode: str = "euler"
    enable_thinking: bool = True
    reference_audio: str = ""
    source_audio: str = ""
    track_name: str = ""
    repainting_start: Optional[float] = None
    repainting_end: Optional[float] = None
    repaint_mode: str = "balanced"
    repaint_strength: float = 0.5
    audio_cover_strength: float = 1.0
    ace_lora: str = ""
    ace_lora_scale: float = 1.0


class BatchJobCreateRequest(JobCreateRequest):
    count: int = 2
    seed_mode: str = "increment"


class JobRetryRequest(BaseModel):
    mem_saver: Optional[bool] = None


def _validate_job_request(req: JobCreateRequest, engine) -> None:
    if not engine.ready:
        raise HTTPException(status_code=503, detail="audio.cpp engine is still initializing.")
    allow_empty_style = req.engine_model == "ace_step" and req.ace_route == "cover-nofsq"
    if not allow_empty_style and not req.style.strip():
        raise HTTPException(status_code=400, detail="Style / prompt is required.")
    if req.engine_model == "yue2" and not req.lyrics.strip():
        raise HTTPException(status_code=400, detail="Lyrics (or [instrumental]) are required for YuE2.")
    if req.engine_model == "ace_step" and req.ace_route in (
        "lego", "extract", "cover", "cover-nofsq", "repaint"
    ) and not req.source_audio.strip():
        raise HTTPException(
            status_code=400,
            detail=f"Route '{req.ace_route}' requires a source audio file (upload MP3/WAV/FLAC/M4A or select a track).",
        )


@router.get("")
def list_jobs(request: Request, limit: int = 30):
    return db.list_jobs(limit=limit, db_path=request.app.state.db_path)


@router.post("", status_code=202)
def enqueue_job(req: JobCreateRequest, request: Request):
    engine = request.app.state.engine
    jobs_mgr = request.app.state.jobs
    _validate_job_request(req, engine)
    return jobs_mgr.enqueue(req.model_dump())


@router.post("/batch", status_code=202)
def enqueue_batch_jobs(req: BatchJobCreateRequest, request: Request):
    engine = request.app.state.engine
    jobs_mgr = request.app.state.jobs
    _validate_job_request(req, engine)
    if req.count < 1 or req.count > 8:
        raise HTTPException(status_code=400, detail="Batch count must be between 1 and 8.")
    seed_mode = req.seed_mode if req.seed_mode in ("increment", "random") else "increment"
    payload = req.model_dump(exclude={"count", "seed_mode"})
    jobs = jobs_mgr.enqueue_batch(payload, count=req.count, seed_mode=seed_mode)
    return {"count": len(jobs), "jobs": jobs}


@router.post("/cancel-queued")
def cancel_queued_jobs(request: Request):
    cancelled = request.app.state.jobs.cancel_all_queued()
    return {"cancelled": len(cancelled), "jobs": cancelled}


@router.post("/retry-failed", status_code=202)
def retry_failed_jobs(request: Request):
    if not request.app.state.engine.ready:
        raise HTTPException(status_code=503, detail="audio.cpp engine is still initializing.")
    retried = request.app.state.jobs.retry_all_failed()
    return {"retried": len(retried), "jobs": retried}


@router.post("/clear-failed")
def clear_failed_jobs(request: Request):
    ids = request.app.state.jobs.clear_failed()
    return {"cleared": len(ids), "ids": ids}


@router.post("/{job_id}/retry", status_code=202)
def retry_job(job_id: str, request: Request, body: Optional[JobRetryRequest] = None):
    if not request.app.state.engine.ready:
        raise HTTPException(status_code=503, detail="audio.cpp engine is still initializing.")
    existing = db.get_job(job_id, db_path=request.app.state.db_path)
    if not existing:
        raise HTTPException(status_code=404, detail="Job not found.")
    if existing["status"] not in ("failed", "cancelled"):
        raise HTTPException(
            status_code=409,
            detail=f"Job with status '{existing['status']}' cannot be retried.",
        )
    overrides = {}
    if body is not None and body.mem_saver is not None:
        overrides["mem_saver"] = body.mem_saver
    job = request.app.state.jobs.retry(job_id, payload_overrides=overrides or None)
    assert job is not None
    return job


@router.post("/{job_id}/dismiss")
def dismiss_job(job_id: str, request: Request):
    job = request.app.state.jobs.dismiss(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Active jobs cannot be dismissed.")
    return {"dismissed": True, "id": job_id}


@router.delete("/{job_id}")
def cancel_job(job_id: str, request: Request):
    job = request.app.state.jobs.cancel(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job
