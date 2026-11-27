"""Track library CRUD routes."""
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from backend import db
from backend.config import OUTPUT_DIR

router = APIRouter(prefix="/api/tracks", tags=["tracks"])


class TrackPatchRequest(BaseModel):
    title: Optional[str] = None
    favorite: Optional[bool] = None
    cover_url: Optional[str] = None


@router.get("")
def list_tracks(
    request: Request,
    family: Optional[str] = None,
    favorite: bool = False,
    q: str = "",
):
    return db.list_tracks(
        db_path=request.app.state.db_path,
        family=family,
        favorite_only=favorite,
        query=q,
    )


@router.patch("/{track_id}")
def patch_track(track_id: str, req: TrackPatchRequest, request: Request):
    updates = req.model_dump(exclude_none=True)
    updated = db.update_track(track_id, updates, db_path=request.app.state.db_path)
    if not updated:
        raise HTTPException(status_code=404, detail="Track not found.")
    return updated


@router.delete("/{track_id}")
def delete_track(track_id: str, request: Request):
    deleted = db.delete_track(track_id, db_path=request.app.state.db_path)
    if not deleted:
        raise HTTPException(status_code=404, detail="Track not found.")
    wav_path = OUTPUT_DIR / deleted["filename"]
    if wav_path.is_file():
        try:
            wav_path.unlink()
        except OSError:
            pass
    return {"deleted": True, "id": track_id}
