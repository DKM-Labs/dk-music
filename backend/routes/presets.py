"""Prompt & lyrics preset management routes."""
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend import db

router = APIRouter(prefix="/api/presets", tags=["presets"])


class PresetCreateRequest(BaseModel):
    name: str
    family: str = "ace_step"
    style: str
    lyrics: str = ""
    params: dict[str, Any] = Field(default_factory=dict)


@router.get("")
def list_presets(request: Request):
    return db.list_presets(db_path=request.app.state.db_path)


@router.post("")
def save_preset(req: PresetCreateRequest, request: Request):
    if not req.name.strip() or not req.style.strip():
        raise HTTPException(status_code=400, detail="Preset name and style are required.")
    return db.upsert_preset(
        name=req.name.strip(),
        family=req.family,
        style=req.style.strip(),
        lyrics=req.lyrics,
        params=req.params,
        db_path=request.app.state.db_path,
    )


@router.delete("/{preset_id}")
def delete_preset(preset_id: str, request: Request):
    ok = db.delete_preset(preset_id, db_path=request.app.state.db_path)
    if not ok:
        raise HTTPException(status_code=404, detail="Custom preset not found.")
    return {"deleted": True, "id": preset_id}
