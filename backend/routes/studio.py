"""DK Studio project, track, clip, import, mixdown, stem-split, and MIDI routes."""
import json
import math
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel

from backend import db, studio_service
from backend.midi_utils import MidiNote, parse_midi_bytes, write_midi_bytes
from backend.stem_split import EXTRACT_ACE_VARIANT, build_stem_payloads, register_stem_split

router = APIRouter(prefix="/api/projects", tags=["studio"])

MAX_TRACK_EFFECTS = 16
MAX_TRACK_NOTES = 2000
MAX_SYNTH_KEYS = 32
MAX_SYNTH_STRING = 256
MAX_SYNTH_JSON_BYTES = 16 * 1024
MAX_EFFECTS_JSON_BYTES = 512 * 1024
MAX_NOTES_JSON_BYTES = 4 * 1024 * 1024
MAX_AUTOMATION_POINTS = 500
MAX_MIDI_FILE_BYTES = 5 * 1024 * 1024
AUTOMATION_LANES = ("volume", "pan")
DEFAULT_SPLIT_STEMS = ["vocals", "drums", "bass"]


class ProjectCreateRequest(BaseModel):
    name: Optional[str] = None
    bpm: Optional[float] = None


class ProjectPatchRequest(BaseModel):
    name: Optional[str] = None
    bpm: Optional[float] = None
    master_gain: Optional[float] = None


class TrackCreateRequest(BaseModel):
    name: Optional[str] = None
    kind: Optional[str] = None
    color: Optional[str] = None


class TrackPatchRequest(BaseModel):
    name: Optional[str] = None
    volume: Optional[float] = None
    pan: Optional[float] = None
    muted: Optional[bool] = None
    soloed: Optional[bool] = None
    position: Optional[int] = None
    effects: Optional[list[dict[str, Any]]] = None
    notes: Optional[list[dict[str, Any]]] = None
    synth: Optional[dict[str, Any]] = None
    automation: Optional[dict[str, Any]] = None


class ClipCreateRequest(BaseModel):
    source: str
    start_sec: float = 0.0
    offset_sec: float = 0.0
    duration_sec: Optional[float] = None
    gain: float = 1.0
    fade_in: float = 0.0
    fade_out: float = 0.0


class ClipPatchRequest(BaseModel):
    track_id: Optional[str] = None
    start_sec: Optional[float] = None
    offset_sec: Optional[float] = None
    duration_sec: Optional[float] = None
    gain: Optional[float] = None
    fade_in: Optional[float] = None
    fade_out: Optional[float] = None
    loop: Optional[bool] = None
    reverse: Optional[bool] = None
    pitch_semitones: Optional[float] = None


class DuplicateProjectRequest(BaseModel):
    name: Optional[str] = None


class ImportTrackRequest(BaseModel):
    track_id: str
    track_name: Optional[str] = None


class SplitStemsRequest(BaseModel):
    stems: Optional[list[str]] = None
    seed: Optional[int] = 42


class ExportRequest(BaseModel):
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    mode: Optional[str] = None


def _db_path(request: Request):
    return request.app.state.db_path


def _outputs_dir(request: Request):
    return request.app.state.outputs_dir


def _uploads_dir(request: Request):
    return request.app.state.uploads_dir


def _require_project(project_id: str, request: Request) -> dict[str, Any]:
    project = db.get_project(project_id, db_path=_db_path(request))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")
    return project


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HTTPException(status_code=400, detail=f"{field} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise HTTPException(status_code=400, detail=f"{field} must be a finite number.")
    return number


def _validate_effects(effects: Any) -> None:
    if not isinstance(effects, list):
        raise HTTPException(status_code=400, detail="effects must be a list.")
    if len(effects) > MAX_TRACK_EFFECTS:
        raise HTTPException(status_code=400, detail=f"At most {MAX_TRACK_EFFECTS} effects are allowed.")
    for effect in effects:
        if not isinstance(effect, dict):
            raise HTTPException(status_code=400, detail="Each effect must be an object.")
        effect_id = effect.get("id")
        effect_type = effect.get("type")
        enabled = effect.get("enabled")
        params = effect.get("params")
        if not isinstance(effect_id, str) or not effect_id or len(effect_id) > 128:
            raise HTTPException(status_code=400, detail="Effect id must be a non-empty string.")
        if not isinstance(effect_type, str) or not effect_type or len(effect_type) > 128:
            raise HTTPException(status_code=400, detail="Effect type must be a non-empty string.")
        if not isinstance(enabled, bool):
            raise HTTPException(status_code=400, detail="Effect enabled must be a boolean.")
        if not isinstance(params, dict):
            raise HTTPException(status_code=400, detail="Effect params must be an object.")
        for key, value in params.items():
            if not isinstance(key, str) or not key or len(key) > 128:
                raise HTTPException(status_code=400, detail="Effect param names must be non-empty strings.")
            _finite(value, f"effect param '{key}'")
    if len(json.dumps(effects).encode("utf-8")) > MAX_EFFECTS_JSON_BYTES:
        raise HTTPException(status_code=400, detail="effects payload is too large.")


def _validate_notes(notes: Any) -> None:
    if not isinstance(notes, list):
        raise HTTPException(status_code=400, detail="notes must be a list.")
    if len(notes) > MAX_TRACK_NOTES:
        raise HTTPException(status_code=400, detail=f"At most {MAX_TRACK_NOTES} notes are allowed.")
    for note in notes:
        if not isinstance(note, dict):
            raise HTTPException(status_code=400, detail="Each note must be an object.")
        note_id = note.get("id")
        if not isinstance(note_id, str) or not note_id or len(note_id) > 128:
            raise HTTPException(status_code=400, detail="Note id must be a non-empty string.")
        midi = note.get("midi")
        if isinstance(midi, bool) or not isinstance(midi, int) or not 0 <= midi <= 127:
            raise HTTPException(status_code=400, detail="Note midi must be an integer between 0 and 127.")
        start = _finite(note.get("start"), "note start")
        duration = _finite(note.get("duration"), "note duration")
        velocity = _finite(note.get("velocity"), "note velocity")
        if start < 0:
            raise HTTPException(status_code=400, detail="Note start must be >= 0.")
        if start > studio_service.MAX_TIMELINE_SEC:
            raise HTTPException(status_code=400, detail="Note start is too large.")
        if duration <= 0:
            raise HTTPException(status_code=400, detail="Note duration must be > 0.")
        if duration > studio_service.MAX_CLIP_DURATION_SEC:
            raise HTTPException(status_code=400, detail="Note duration is too large.")
        if not 0 <= velocity <= 1:
            raise HTTPException(status_code=400, detail="Note velocity must be between 0 and 1.")
    if len(json.dumps(notes).encode("utf-8")) > MAX_NOTES_JSON_BYTES:
        raise HTTPException(status_code=400, detail="notes payload is too large.")


SYNTH_RANGES: dict[str, tuple[float, float]] = {
    "attack": (0.0, 10.0),
    "decay": (0.0, 10.0),
    "release": (0.0, 10.0),
    "sustain": (0.0, 1.0),
    "gain": (0.0, 2.0),
}


def _validate_synth(synth: Any) -> None:
    if not isinstance(synth, dict):
        raise HTTPException(status_code=400, detail="synth must be an object.")
    if len(synth) > MAX_SYNTH_KEYS:
        raise HTTPException(status_code=400, detail=f"At most {MAX_SYNTH_KEYS} synth keys are allowed.")
    for key, value in synth.items():
        if not isinstance(key, str) or not key or len(key) > 64:
            raise HTTPException(status_code=400, detail="Synth keys must be non-empty strings.")
        if key == "waveform":
            waveform = value.strip().lower() if isinstance(value, str) else ""
            if waveform not in studio_service.WAVEFORMS:
                raise HTTPException(
                    status_code=400,
                    detail=f"waveform must be one of: {', '.join(studio_service.WAVEFORMS)}",
                )
            continue
        if isinstance(value, str):
            if len(value) > MAX_SYNTH_STRING:
                raise HTTPException(status_code=400, detail=f"Synth string '{key}' is too long.")
            continue
        number = _finite(value, f"synth '{key}'")
        if key in SYNTH_RANGES:
            low, high = SYNTH_RANGES[key]
            if not low <= number <= high:
                raise HTTPException(
                    status_code=400,
                    detail=f"synth '{key}' must be between {low:g} and {high:g}.",
                )
    if len(json.dumps(synth).encode("utf-8")) > MAX_SYNTH_JSON_BYTES:
        raise HTTPException(status_code=400, detail="synth payload is too large.")


def _validate_automation(
    automation: Any,
    base: Optional[dict[str, Any]] = None,
) -> dict[str, list[dict[str, float]]]:
    """Validate an automation payload, merging lanes omitted from the patch.

    ``base`` holds the track's stored automation; a lane absent from
    ``automation`` keeps its stored points, while an explicit empty list clears
    it.
    """
    if not isinstance(automation, dict):
        raise HTTPException(status_code=400, detail="automation must be an object.")
    unknown = set(automation) - set(AUTOMATION_LANES)
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported automation lanes: {', '.join(sorted(unknown))}",
        )
    normalized: dict[str, list[dict[str, float]]] = {}
    for lane in AUTOMATION_LANES:
        if lane not in automation and isinstance(base, dict):
            existing = base.get(lane)
            normalized[lane] = existing if isinstance(existing, list) else []
            continue
        points = automation.get(lane)
        if points is None:
            points = []
        if not isinstance(points, list):
            raise HTTPException(status_code=400, detail=f"automation '{lane}' must be a list.")
        if len(points) > MAX_AUTOMATION_POINTS:
            raise HTTPException(
                status_code=400,
                detail=f"At most {MAX_AUTOMATION_POINTS} automation points are allowed per lane.",
            )
        last_t = -1.0
        clean: list[dict[str, float]] = []
        for point in points:
            if not isinstance(point, dict):
                raise HTTPException(status_code=400, detail="Each automation point must be an object.")
            t = _finite(point.get("t"), f"automation {lane} t")
            v = _finite(point.get("v"), f"automation {lane} v")
            if t < 0:
                raise HTTPException(status_code=400, detail="Automation time must be >= 0.")
            if t > studio_service.MAX_TIMELINE_SEC:
                raise HTTPException(status_code=400, detail="Automation time is too large.")
            if t <= last_t:
                raise HTTPException(
                    status_code=400,
                    detail="Automation points must be strictly ascending by t.",
                )
            last_t = t
            if lane == "volume" and not 0 <= v <= 2:
                raise HTTPException(status_code=400, detail="Automation volume must be between 0 and 2.")
            if lane == "pan" and not -1 <= v <= 1:
                raise HTTPException(status_code=400, detail="Automation pan must be between -1 and 1.")
            clean.append({"t": t, "v": v})
        normalized[lane] = clean
    return normalized


def _validate_clip_numbers(
    start_sec: float,
    offset_sec: float,
    duration_sec: float,
    gain: float,
    fade_in: float,
    fade_out: float,
) -> None:
    start_sec = _finite(start_sec, "start_sec")
    offset_sec = _finite(offset_sec, "offset_sec")
    duration_sec = _finite(duration_sec, "duration_sec")
    gain = _finite(gain, "gain")
    fade_in = _finite(fade_in, "fade_in")
    fade_out = _finite(fade_out, "fade_out")
    if start_sec < 0:
        raise HTTPException(status_code=400, detail="start_sec must be >= 0.")
    if start_sec > studio_service.MAX_TIMELINE_SEC:
        raise HTTPException(status_code=400, detail="start_sec is too large.")
    if offset_sec < 0:
        raise HTTPException(status_code=400, detail="offset_sec must be >= 0.")
    if offset_sec > studio_service.MAX_TIMELINE_SEC:
        raise HTTPException(status_code=400, detail="offset_sec is too large.")
    if duration_sec <= 0:
        raise HTTPException(status_code=400, detail="duration_sec must be > 0.")
    if duration_sec > studio_service.MAX_CLIP_DURATION_SEC:
        raise HTTPException(status_code=400, detail="duration_sec is too large.")
    if gain < 0:
        raise HTTPException(status_code=400, detail="gain must be >= 0.")
    if fade_in < 0 or fade_out < 0:
        raise HTTPException(status_code=400, detail="Fades must be >= 0.")
    if fade_in + fade_out > duration_sec + 1e-9:
        raise HTTPException(
            status_code=400,
            detail="fade_in + fade_out must not exceed duration_sec.",
        )


def _resolve_clip_source(source: str, project_id: str, request: Request):
    """Resolve a clip source, importing from outputs/ or uploads/ when needed.

    Sources already inside the project asset dir are used as-is. Anything that
    resolves inside UPLOAD_DIR or OUTPUT_DIR - except other projects' asset
    dirs under ``outputs/project_assets/`` - is copied into the project assets
    and the canonical relative asset path is returned. Everything else is 400.
    """
    outputs_dir = _outputs_dir(request)
    try:
        path = studio_service.resolve_source(source, outputs_dir, project_id)
    except ValueError:
        path = None

    if path is not None:
        if not path.is_file():
            raise HTTPException(status_code=400, detail="Clip source file not found.")
        return path

    importable = studio_service.resolve_importable_source(source, outputs_dir, _uploads_dir(request))
    if importable is None:
        raise HTTPException(
            status_code=400,
            detail="Clip source must resolve inside the project asset dir, outputs, or uploads.",
        )
    try:
        canonical = studio_service.import_asset(outputs_dir, project_id, importable)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return studio_service.resolve_source(canonical, outputs_dir, project_id)


@router.get("")
def list_projects(request: Request):
    return db.list_projects(db_path=_db_path(request))


@router.post("", status_code=201)
def create_project(req: ProjectCreateRequest, request: Request):
    name = (req.name or "").strip() or "Untitled Project"
    bpm = 120.0 if req.bpm is None else _finite(req.bpm, "bpm")
    if bpm <= 0:
        raise HTTPException(status_code=400, detail="bpm must be greater than 0.")
    return db.insert_project(name=name, bpm=bpm, db_path=_db_path(request))


@router.get("/{project_id}")
def get_project(project_id: str, request: Request):
    return _require_project(project_id, request)


@router.patch("/{project_id}")
def patch_project(project_id: str, req: ProjectPatchRequest, request: Request):
    _require_project(project_id, request)
    updates = req.model_dump(exclude_none=True)
    if "name" in updates:
        updates["name"] = str(updates["name"]).strip()
        if not updates["name"]:
            raise HTTPException(status_code=400, detail="Project name cannot be empty.")
    if "bpm" in updates:
        bpm = _finite(updates["bpm"], "bpm")
        if bpm <= 0:
            raise HTTPException(status_code=400, detail="bpm must be greater than 0.")
        updates["bpm"] = bpm
    if "master_gain" in updates:
        master_gain = _finite(updates["master_gain"], "master_gain")
        if master_gain < 0:
            raise HTTPException(status_code=400, detail="master_gain must be >= 0.")
        updates["master_gain"] = master_gain
    return db.update_project(project_id, updates, db_path=_db_path(request))


@router.delete("/{project_id}")
def delete_project(project_id: str, request: Request):
    _require_project(project_id, request)
    try:
        studio_service.delete_project_assets(_outputs_dir(request), project_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    db.delete_project(project_id, db_path=_db_path(request))
    return {"deleted": True, "id": project_id}


@router.post("/{project_id}/duplicate", status_code=201)
def duplicate_project(
    project_id: str,
    request: Request,
    req: Optional[DuplicateProjectRequest] = None,
):
    project = _require_project(project_id, request)
    name = f"{project['name']} (Copy)"
    if req is not None and req.name is not None:
        name = req.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Project name cannot be empty.")

    outputs_dir = _outputs_dir(request)
    # Validate every clip source before creating anything.
    for track in project["tracks"]:
        for clip in track["clips"]:
            try:
                path = studio_service.resolve_source(str(clip["source"]), outputs_dir, project_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
            if not path.is_file():
                raise HTTPException(
                    status_code=400,
                    detail=f"Clip source not found: {clip['source']}",
                )

    created = db.insert_project(name=name, bpm=project["bpm"], db_path=_db_path(request))
    new_id = created["id"]
    try:
        db.update_project(new_id, {"master_gain": project["master_gain"]}, db_path=_db_path(request))
        source_map = studio_service.copy_project_assets(outputs_dir, project_id, new_id)
        cloned = db.clone_project_content(
            project_id, new_id, source_map, db_path=_db_path(request)
        )
    except Exception:
        try:
            studio_service.delete_project_assets(outputs_dir, new_id)
        finally:
            db.delete_project(new_id, db_path=_db_path(request))
        raise
    if not cloned:
        raise HTTPException(status_code=404, detail="Project not found.")
    return cloned


@router.post("/{project_id}/tracks")
def create_track(project_id: str, req: TrackCreateRequest, request: Request):
    _require_project(project_id, request)
    name = (req.name or "").strip() or "New Track"
    track = db.insert_project_track(
        project_id,
        name=name,
        kind=(req.kind or "audio").strip() or "audio",
        color=req.color or "",
        db_path=_db_path(request),
    )
    if not track:
        raise HTTPException(status_code=404, detail="Project not found.")
    return track


@router.patch("/{project_id}/tracks/{track_id}")
def patch_track(project_id: str, track_id: str, req: TrackPatchRequest, request: Request):
    _require_project(project_id, request)
    track = db.get_project_track(project_id, track_id, db_path=_db_path(request))
    if not track:
        raise HTTPException(status_code=404, detail="Track not found.")
    updates = req.model_dump(exclude_none=True)
    if "name" in updates:
        updates["name"] = str(updates["name"]).strip()
        if not updates["name"]:
            raise HTTPException(status_code=400, detail="Track name cannot be empty.")
    if "volume" in updates:
        volume = _finite(updates["volume"], "volume")
        if not 0 <= volume <= 2:
            raise HTTPException(status_code=400, detail="volume must be between 0 and 2.")
        updates["volume"] = volume
    if "pan" in updates:
        pan = _finite(updates["pan"], "pan")
        if not -1 <= pan <= 1:
            raise HTTPException(status_code=400, detail="pan must be between -1 and 1.")
        updates["pan"] = pan
    if "position" in updates and int(updates["position"]) < 0:
        raise HTTPException(status_code=400, detail="position must be >= 0.")
    if "effects" in updates:
        _validate_effects(updates["effects"])
    if "notes" in updates:
        _validate_notes(updates["notes"])
    if "synth" in updates:
        _validate_synth(updates["synth"])
    if "automation" in updates:
        updates["automation"] = _validate_automation(
            updates["automation"], base=track.get("automation")
        )
    return db.update_project_track(project_id, track_id, updates, db_path=_db_path(request))


@router.delete("/{project_id}/tracks/{track_id}")
def delete_track(project_id: str, track_id: str, request: Request):
    _require_project(project_id, request)
    if not db.delete_project_track(project_id, track_id, db_path=_db_path(request)):
        raise HTTPException(status_code=404, detail="Track not found.")
    return {"deleted": True, "id": track_id}


@router.post("/{project_id}/tracks/{track_id}/split-stems", status_code=202)
def split_stems(project_id: str, track_id: str, req: SplitStemsRequest, request: Request):
    """Queue one ACE-Step extract job per requested stem for a track's first clip.

    ``stems`` defaults to ``["vocals", "drums", "bass"]`` (12 supported stems
    would mean 12 expensive GPU runs). Extract is a base-checkpoint-only route.
    """
    project = _require_project(project_id, request)
    track = db.get_project_track(project_id, track_id, db_path=_db_path(request))
    if not track:
        raise HTTPException(status_code=404, detail="Track not found.")
    clips = track.get("clips") or []
    if not clips:
        raise HTTPException(status_code=400, detail="Track has no clips to split.")
    try:
        source_path = studio_service.resolve_source(
            str(clips[0]["source"]), _outputs_dir(request), project_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if not source_path.is_file():
        raise HTTPException(status_code=400, detail="Clip source file not found.")

    seed = 42 if req.seed is None else int(req.seed)
    if not 0 <= seed <= 2_147_483_647:
        raise HTTPException(status_code=400, detail="seed must be between 0 and 2147483647.")
    stems = list(DEFAULT_SPLIT_STEMS) if req.stems is None else list(req.stems)

    base_payload = {
        "engine_model": "ace_step",
        "style": "",
        "lyrics": "",
        "seed": seed,
        "steps": 8,
        "guidance": 7.0,
        "auto_guidance": True,
        "mem_saver": True,
        "ace_variant": EXTRACT_ACE_VARIANT,
    }
    try:
        payloads = build_stem_payloads(
            base_payload,
            str(source_path),
            stems,
            f"{project['name']} · {track['name']}",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    jobs = register_stem_split(payloads, request.app.state.jobs)
    return {"stems": [p["track_name"] for p in payloads], "jobs": jobs}


@router.post("/{project_id}/tracks/{track_id}/clips")
def create_clip(project_id: str, track_id: str, req: ClipCreateRequest, request: Request):
    _require_project(project_id, request)
    track = db.get_project_track(project_id, track_id, db_path=_db_path(request))
    if not track:
        raise HTTPException(status_code=404, detail="Track not found.")
    if str(track.get("kind") or "audio") == "midi":
        raise HTTPException(status_code=400, detail="Clips cannot be attached to a MIDI track.")

    path = _resolve_clip_source(req.source, project_id, request)
    source = studio_service.source_for_path(_outputs_dir(request), path)
    try:
        info = studio_service.probe_audio(path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported or corrupt audio file: {exc}") from None
    duration = (
        float(req.duration_sec)
        if req.duration_sec is not None
        else max(0.0, info["duration"] - float(req.offset_sec))
    )
    _validate_clip_numbers(
        float(req.start_sec),
        float(req.offset_sec),
        duration,
        float(req.gain),
        float(req.fade_in),
        float(req.fade_out),
    )
    clip = db.insert_project_clip(
        project_id,
        track_id,
        source=source,
        start_sec=req.start_sec,
        offset_sec=req.offset_sec,
        duration_sec=duration,
        gain=req.gain,
        fade_in=req.fade_in,
        fade_out=req.fade_out,
        db_path=_db_path(request),
    )
    if not clip:
        raise HTTPException(status_code=404, detail="Track not found.")
    return clip


@router.patch("/{project_id}/clips/{clip_id}")
def patch_clip(project_id: str, clip_id: str, req: ClipPatchRequest, request: Request):
    _require_project(project_id, request)
    clip = db.get_project_clip(project_id, clip_id, db_path=_db_path(request))
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found.")
    updates = req.model_dump(exclude_none=True)
    if "track_id" in updates:
        target = db.get_project_track(project_id, str(updates["track_id"]), db_path=_db_path(request))
        if not target:
            raise HTTPException(status_code=404, detail="Track not found.")
        if str(target.get("kind") or "audio") == "midi":
            raise HTTPException(status_code=400, detail="Clips cannot be attached to a MIDI track.")
    if "pitch_semitones" in updates:
        pitch = _finite(updates["pitch_semitones"], "pitch_semitones")
        if not -24 <= pitch <= 24:
            raise HTTPException(status_code=400, detail="pitch_semitones must be between -24 and 24.")
        updates["pitch_semitones"] = pitch
    merged = {**clip, **updates}
    _validate_clip_numbers(
        float(merged["start_sec"]),
        float(merged["offset_sec"]),
        float(merged["duration_sec"]),
        float(merged["gain"]),
        float(merged["fade_in"]),
        float(merged["fade_out"]),
    )
    return db.update_project_clip(project_id, clip_id, updates, db_path=_db_path(request))


@router.delete("/{project_id}/clips/{clip_id}")
def delete_clip(project_id: str, clip_id: str, request: Request):
    _require_project(project_id, request)
    if not db.delete_project_clip(project_id, clip_id, db_path=_db_path(request)):
        raise HTTPException(status_code=404, detail="Clip not found.")
    return {"deleted": True, "id": clip_id}


@router.post("/{project_id}/tracks/{track_id}/import-midi")
async def import_midi(
    project_id: str,
    track_id: str,
    request: Request,
    file: UploadFile = File(...),
):
    _require_project(project_id, request)
    track = db.get_project_track(project_id, track_id, db_path=_db_path(request))
    if not track:
        raise HTTPException(status_code=404, detail="Track not found.")
    if str(track.get("kind") or "audio") != "midi":
        raise HTTPException(status_code=400, detail="MIDI files can only be imported into a MIDI track.")
    if Path(file.filename or "").suffix.lower() not in (".mid", ".midi"):
        raise HTTPException(status_code=400, detail="Only .mid or .midi files are supported.")

    payload = await file.read(MAX_MIDI_FILE_BYTES + 1)
    if len(payload) > MAX_MIDI_FILE_BYTES:
        raise HTTPException(status_code=400, detail="MIDI file is too large (max 5 MB).")
    try:
        parsed = parse_midi_bytes(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    imported: list[dict[str, Any]] = []
    for midi_track in parsed.tracks:
        for note in midi_track:
            imported.append(
                {
                    "id": f"midi-{uuid.uuid4().hex[:10]}",
                    "midi": int(note.midi),
                    "start": round(float(note.start_sec), 6),
                    "duration": round(float(note.duration_sec), 6),
                    "velocity": round(float(note.velocity), 6),
                }
            )
    combined = list(track.get("notes") or []) + imported
    _validate_notes(combined)
    return db.update_project_track(
        project_id, track_id, {"notes": combined}, db_path=_db_path(request)
    )


@router.get("/{project_id}/tracks/{track_id}/export-midi")
def export_midi(project_id: str, track_id: str, request: Request):
    project = _require_project(project_id, request)
    track = db.get_project_track(project_id, track_id, db_path=_db_path(request))
    if not track:
        raise HTTPException(status_code=404, detail="Track not found.")
    if str(track.get("kind") or "audio") != "midi":
        raise HTTPException(status_code=400, detail="Only MIDI tracks can be exported as MIDI.")

    notes: list[MidiNote] = []
    for note in track.get("notes") or []:
        if not isinstance(note, dict):
            continue
        try:
            notes.append(
                MidiNote(
                    midi=max(0, min(127, int(note.get("midi", 60)))),
                    start_sec=max(0.0, float(note.get("start", 0.0))),
                    duration_sec=max(0.0, float(note.get("duration", 0.0))),
                    velocity=max(0.0, min(1.0, float(note.get("velocity", 0.8)))),
                )
            )
        except (TypeError, ValueError):
            continue

    content = write_midi_bytes([notes], bpm=float(project.get("bpm") or 120.0))
    stem = "".join(
        c if c.isascii() and (c.isalnum() or c in "._-") else "_"
        for c in str(track.get("name") or "track")
    ).strip("._") or "track"
    return Response(
        content=content,
        media_type="audio/midi",
        headers={"Content-Disposition": f'attachment; filename="{stem}.mid"'},
    )


@router.post("/{project_id}/import-track")
def import_track(project_id: str, req: ImportTrackRequest, request: Request):
    _require_project(project_id, request)
    library_track = db.get_track(req.track_id, db_path=_db_path(request))
    if not library_track:
        raise HTTPException(status_code=404, detail="Library track not found.")
    src = _outputs_dir(request) / library_track["filename"]
    if not src.is_file():
        raise HTTPException(status_code=404, detail="Track audio file not found.")
    try:
        source = studio_service.import_asset(_outputs_dir(request), project_id, src)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    try:
        info = studio_service.probe_audio(src)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported or corrupt audio file: {exc}") from None
    track_name = (req.track_name or "").strip() or library_track.get("title") or "Imported Track"
    track = db.insert_project_track(
        project_id,
        name=track_name,
        kind="audio",
        db_path=_db_path(request),
    )
    if not track:
        raise HTTPException(status_code=404, detail="Project not found.")
    db.insert_project_clip(
        project_id,
        track["id"],
        source=source,
        start_sec=0.0,
        offset_sec=0.0,
        duration_sec=max(0.01, info["duration"]),
        db_path=_db_path(request),
    )
    return _require_project(project_id, request)


@router.post("/{project_id}/export")
def export_project(project_id: str, request: Request, req: Optional[ExportRequest] = None):
    project = _require_project(project_id, request)
    start = None if req is None or req.start_sec is None else _finite(req.start_sec, "start_sec")
    end = None if req is None or req.end_sec is None else _finite(req.end_sec, "end_sec")
    mode = "mix" if req is None or req.mode is None else req.mode.strip().lower()
    if mode not in ("mix", "stems"):
        raise HTTPException(status_code=400, detail="mode must be 'mix' or 'stems'.")
    if start is not None and not 0 <= start <= studio_service.MAX_TIMELINE_SEC:
        raise HTTPException(status_code=400, detail="start_sec is out of range.")
    if end is not None and not 0 < end <= studio_service.MAX_TIMELINE_SEC:
        raise HTTPException(status_code=400, detail="end_sec is out of range.")
    if end is not None and end - (start or 0.0) > studio_service.MAX_EXPORT_SECONDS:
        raise HTTPException(
            status_code=400,
            detail=f"Export range must be at most {studio_service.MAX_EXPORT_SECONDS:.0f} seconds.",
        )
    try:
        if mode == "stems":
            return studio_service.render_stems(
                project,
                _outputs_dir(request),
                start_sec=start,
                end_sec=end,
            )
        return studio_service.mixdown(
            project,
            _outputs_dir(request),
            start_sec=start,
            end_sec=end,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
