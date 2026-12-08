"""ACE-Step 1.5 LoRA/LoKR training routes — environment, dataset builder, runs, and adapters."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend import training_service as svc

router = APIRouter(prefix="/api/training", tags=["training"])


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class SetupRequest(BaseModel):
    action: str  # "install_trainer" | "download_checkpoint"
    variant: Optional[str] = None


class DatasetCreateRequest(BaseModel):
    name: str


class DatasetMetadataPatch(BaseModel):
    custom_tag: Optional[str] = None
    tag_position: Optional[str] = None
    genre_ratio: Optional[int] = None


class ImportTracksRequest(BaseModel):
    track_ids: list[str]


class SamplePatchRequest(BaseModel):
    caption: Optional[str] = None
    lyrics: Optional[str] = None
    genre: Optional[str] = None
    bpm: Optional[int] = None
    keyscale: Optional[str] = None
    timesignature: Optional[str] = None
    language: Optional[str] = None
    custom_tag: Optional[str] = None
    is_instrumental: Optional[bool] = None


class PreprocessRequest(BaseModel):
    checkpoint: str = "acestep-v15-xl-turbo"
    max_duration: float = Field(default=240.0, gt=0.0)


class TrainRunRequest(BaseModel):
    dataset_name: str
    run_name: str = ""
    checkpoint: str = "acestep-v15-xl-turbo"
    adapter_type: str = "lora"  # "lora" | "lokr"
    rank: int = Field(default=64, ge=4, le=512)
    alpha: int = Field(default=128, ge=1, le=1024)
    dropout: float = Field(default=0.1, ge=0.0, le=0.5)
    attention_type: str = "both"  # "both" | "self" | "cross"
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])
    learning_rate: float = Field(default=1e-4, gt=0.0)
    epochs: int = Field(default=100, ge=1, le=2000)
    batch_size: int = Field(default=1, ge=1, le=16)
    gradient_accumulation: int = Field(default=4, ge=1, le=64)
    warmup_steps: int = Field(default=50, ge=0)
    save_every: int = Field(default=25, ge=1)
    optimizer_type: str = "adamw"
    scheduler_type: str = "cosine"
    shift: Optional[float] = None
    num_inference_steps: Optional[int] = None
    cfg_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    gradient_checkpointing: bool = True
    offload_encoder: bool = True
    max_duration: float = Field(default=240.0, gt=0.0)
    seed: int = 42
    force_preprocess: bool = False
    resume_from: Optional[str] = None


# ---------------------------------------------------------------------------
# Environment & Setup
# ---------------------------------------------------------------------------

@router.get("/environment")
def get_environment():
    return svc.get_environment_status()


@router.post("/setup", status_code=202)
def run_setup(req: SetupRequest):
    try:
        return svc.start_setup_task(action=req.action, variant=req.variant)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

@router.get("/datasets")
def list_datasets():
    return svc.list_datasets()


@router.post("/datasets", status_code=201)
def create_dataset(req: DatasetCreateRequest):
    try:
        return svc.create_dataset(req.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/datasets/{name}")
def get_dataset(name: str):
    detail = svc.get_dataset_detail(name)
    if not detail["exists"]:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return detail


@router.patch("/datasets/{name}")
def patch_dataset(name: str, req: DatasetMetadataPatch):
    try:
        return svc.update_dataset_metadata(name, req.model_dump(exclude_none=True))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/datasets/{name}")
def delete_dataset(name: str):
    try:
        svc.delete_dataset(name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"deleted": True, "name": name}


@router.post("/datasets/{name}/upload")
async def upload_dataset_audio(name: str, file: UploadFile = File(...)):
    payload = await file.read()
    try:
        return svc.add_uploaded_audio_to_dataset(name, file.filename or "audio.wav", payload)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/datasets/{name}/import-tracks")
def import_library_tracks(name: str, req: ImportTracksRequest, request: Request):
    outputs_dir = getattr(request.app.state, "outputs_dir", svc.OUTPUT_DIR)
    try:
        return svc.import_library_tracks_to_dataset(
            name,
            req.track_ids,
            db_path=request.app.state.db_path,
            outputs_dir=outputs_dir,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/datasets/{name}/samples/{filename}")
def patch_sample(name: str, filename: str, req: SamplePatchRequest):
    try:
        return svc.update_dataset_sample(name, filename, req.model_dump(exclude_unset=True))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/datasets/{name}/samples/{filename}")
def delete_sample(name: str, filename: str):
    try:
        return svc.delete_dataset_sample(name, filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/datasets/{name}/preprocess", status_code=202)
def preprocess_dataset(name: str, req: PreprocessRequest, request: Request):
    try:
        return svc.start_preprocess_only(
            dataset_name=name,
            checkpoint=req.checkpoint,
            max_duration=req.max_duration,
            engine=request.app.state.engine,
            jobs_mgr=request.app.state.jobs,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        detail = str(exc)
        code = 409 if "already active" in detail.lower() else 400
        raise HTTPException(status_code=code, detail=detail) from exc


# ---------------------------------------------------------------------------
# Runs & Adapters
# ---------------------------------------------------------------------------

@router.get("/runs")
def list_runs():
    return svc.list_runs()


@router.post("/runs", status_code=202)
def start_run(req: TrainRunRequest, request: Request):
    params = req.model_dump()
    variant_meta = svc.HF_VARIANTS.get(req.checkpoint)
    if variant_meta:
        if params["shift"] is None:
            params["shift"] = variant_meta["shift"]
        if params["num_inference_steps"] is None:
            params["num_inference_steps"] = variant_meta["steps"]

    try:
        return svc.start_training_run(
            params=params,
            engine=request.app.state.engine,
            jobs_mgr=request.app.state.jobs,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        detail = str(exc)
        code = 409 if "already active" in detail.lower() else 400
        raise HTTPException(status_code=code, detail=detail) from exc


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    run = svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


@router.get("/runs/{run_id}/logs")
def stream_run_logs(run_id: str):
    run = svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    log_file = Path(run["run_dir"]) / "train.log"

    def generate():
        seen = 0
        while True:
            current = svc.get_run(run_id)
            if current is None:
                yield f"data: {json.dumps({'done': True, 'status': 'deleted'})}\n\n"
                break
            status = current["status"]
            if log_file.is_file():
                lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in lines[seen:]:
                    yield f"data: {json.dumps({'line': line})}\n\n"
                seen = len(lines)
            if status in ("completed", "failed", "stopped"):
                yield f"data: {json.dumps({'done': True, 'status': status})}\n\n"
                break
            time.sleep(0.5)

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/runs/{run_id}/stop")
def stop_run(run_id: str):
    run = svc.stop_training_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


@router.delete("/runs/{run_id}")
def delete_run(run_id: str):
    try:
        deleted = svc.delete_training_run(run_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"deleted": True, "id": run_id}


@router.get("/adapters")
def list_adapters():
    return svc.list_adapters()


@router.delete("/adapters/{name:path}")
def delete_adapter(name: str):
    if not svc.delete_adapter(name):
        raise HTTPException(status_code=404, detail="Adapter not found.")
    return {"deleted": True, "name": name}
