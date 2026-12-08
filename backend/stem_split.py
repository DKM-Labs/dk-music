"""Stem separation helpers on top of the ACE-Step ``extract`` route.

The extract route isolates one instrument track from a mixed source audio file.
Supported stem names mirror ACE-Step's ``TRACK_NAMES`` (see
``training/ACE-Step-1.5/acestep/constants.py``), and the route is only
implemented by base checkpoints (``training/ACE-Step-1.5/docs/en/INFERENCE.md``
"Extract (Base Model Only)"), so payloads are pinned to ``base_q8_0``, the base
DiT this repo ships (``backend/config.py`` MODEL_CATALOG).
"""
import copy
from pathlib import Path
from typing import Any

from backend import db

# ACE-Step TRACK_NAMES, in upstream order. These are the only values the
# extract route understands as ``track_name`` (audio_cpp/model_specs/ace_step.json).
SUPPORTED_STEMS: tuple[str, ...] = (
    "woodwinds",
    "brass",
    "fx",
    "synth",
    "strings",
    "percussion",
    "keyboard",
    "guitar",
    "bass",
    "drums",
    "backing_vocals",
    "vocals",
)

# Human-readable names for UI display.
STEM_LABELS: dict[str, str] = {
    "woodwinds": "Woodwinds",
    "brass": "Brass",
    "fx": "FX",
    "synth": "Synth",
    "strings": "Strings",
    "percussion": "Percussion",
    "keyboard": "Keys",
    "guitar": "Guitar",
    "bass": "Bass",
    "drums": "Drums",
    "backing_vocals": "Backing Vocals",
    "vocals": "Lead Vocals",
}

# Extract is a base-model-only route: turbo checkpoints cap steps at 8 and
# ignore CFG guidance, while the base DiT supports extract with CFG (the
# extract defaults in ace_step.json are guidance 7.0 and shift 3.0).
EXTRACT_ACE_VARIANT = "base_q8_0"


def build_stem_payloads(
    base_payload: dict[str, Any],
    source_audio: str,
    stems: list[str],
    title_prefix: str,
) -> list[dict[str, Any]]:
    """Build one ACE-Step extract payload per requested stem.

    Args:
        base_payload: Shared job parameters to copy (style, seed, steps, ...).
        source_audio: Path to the mixed audio file to separate.
        stems: Stem names to extract; must be in :data:`SUPPORTED_STEMS`.
        title_prefix: Prefix for each job title (``"<prefix> · <stem>"``).

    Returns:
        A list of independent payload dicts, one per unique stem in input order.

    Raises:
        ValueError: If ``source_audio`` is empty, ``stems`` is empty, or a stem
            is not supported.
    """
    source = (source_audio or "").strip()
    if not source:
        raise ValueError("Stem separation requires a source audio file.")
    if not stems:
        raise ValueError("At least one stem must be requested.")

    requested: list[str] = []
    for raw in stems:
        stem = (raw or "").strip().lower()
        if stem not in SUPPORTED_STEMS:
            raise ValueError(
                f"Unsupported stem '{raw}'. Supported stems: {', '.join(SUPPORTED_STEMS)}"
            )
        if stem not in requested:
            requested.append(stem)

    prefix = (title_prefix or "").strip()
    payloads: list[dict[str, Any]] = []
    for stem in requested:
        payload = copy.deepcopy(base_payload)
        payload.update(
            {
                "engine_model": "ace_step",
                "ace_route": "extract",
                "ace_variant": EXTRACT_ACE_VARIANT,
                "track_name": stem,
                "source_audio": source,
                "title": f"{prefix} · {stem}",
            }
        )
        payloads.append(payload)
    return payloads


def register_stem_split(payloads: list[dict[str, Any]], jobs_mgr: Any) -> list[dict[str, Any]]:
    """Enqueue every stem payload through ``jobs_mgr.enqueue``.

    Args:
        payloads: Extract payloads, typically from :func:`build_stem_payloads`.
        jobs_mgr: Job manager exposing ``enqueue(payload) -> job dict``.

    Returns:
        The created job dicts, in enqueue order.
    """
    return [jobs_mgr.enqueue(payload) for payload in payloads]


def collect_split_tracks(job_ids: list[str], db_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Group stem-split jobs by outcome using their persisted payloads.

    Args:
        job_ids: Job ids returned by :func:`register_stem_split`.
        db_path: SQLite database containing the jobs (and optionally tracks).

    Returns:
        ``{"completed": [...], "pending": [...], "failed": [...]}`` where
        completed entries are job dicts annotated with ``stem`` (from
        ``payload["track_name"]``) and, when available, the persisted
        ``track``; pending entries are queued/running jobs; failed entries are
        failed, cancelled, missing, or otherwise terminal jobs.
    """
    completed: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for job_id in job_ids:
        job = db.get_job(job_id, db_path=db_path)
        if job is None:
            failed.append({"id": job_id, "status": "missing", "error": "Job not found"})
            continue

        status = job.get("status")
        if status == "completed":
            payload = job.get("payload") or {}
            stem = str(payload.get("track_name") or "unknown")
            entry: dict[str, Any] = {**job, "stem": stem}
            track_id = job.get("track_id")
            if track_id:
                track = db.get_track(track_id, db_path=db_path)
                if track:
                    entry["track"] = track
            completed.append(entry)
        elif status in ("queued", "running"):
            pending.append(job)
        else:
            failed.append(job)

    return {"completed": completed, "pending": pending, "failed": failed}
