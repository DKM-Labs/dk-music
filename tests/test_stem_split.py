"""Tests for ACE-Step stem separation helpers."""
from pathlib import Path
from typing import Any

import pytest

from backend import db
from backend.stem_split import (
    EXTRACT_ACE_VARIANT,
    STEM_LABELS,
    SUPPORTED_STEMS,
    build_stem_payloads,
    collect_split_tracks,
    register_stem_split,
)


def _base_payload() -> dict[str, Any]:
    return {
        "engine_model": "ace_step",
        "ace_route": "text2music",
        "ace_variant": "xl_turbo_q8dit",
        "style": "warm indie pop",
        "seed": 123,
        "steps": 8,
        "title": "Original",
        "nested": {"keep": ["me"]},
    }


def test_supported_stems_are_unique_and_labelled() -> None:
    assert len(SUPPORTED_STEMS) == 12
    assert len(set(SUPPORTED_STEMS)) == len(SUPPORTED_STEMS)
    assert {"vocals", "backing_vocals", "drums", "bass", "guitar"} <= set(SUPPORTED_STEMS)
    assert set(STEM_LABELS) == set(SUPPORTED_STEMS)
    assert all(STEM_LABELS[stem] for stem in SUPPORTED_STEMS)


def test_build_stem_payloads_sets_extract_fields_and_copies_base() -> None:
    base = _base_payload()

    payloads = build_stem_payloads(base, " C:/audio/mix.wav ", ["vocals", "drums"], "My Song")

    assert len(payloads) == 2
    assert base == _base_payload()  # base is never mutated
    assert payloads[0] is not base

    first = payloads[0]
    assert first["ace_route"] == "extract"
    assert first["track_name"] == "vocals"
    assert first["source_audio"] == "C:/audio/mix.wav"
    assert first["engine_model"] == "ace_step"
    assert first["ace_variant"] == EXTRACT_ACE_VARIANT == "base_q8_0"
    assert first["title"] == "My Song · vocals"
    assert first["style"] == "warm indie pop"
    assert first["seed"] == 123
    assert payloads[1]["track_name"] == "drums"
    assert payloads[1]["title"] == "My Song · drums"

    # Deep copy: nested values are not shared with the base payload.
    first["nested"]["keep"].append("changed")
    assert base["nested"] == {"keep": ["me"]}


def test_build_stem_payloads_normalizes_and_dedupes() -> None:
    payloads = build_stem_payloads({}, "mix.wav", [" Vocals ", "vocals", "DRUMS"], "T")
    assert [p["track_name"] for p in payloads] == ["vocals", "drums"]


def test_build_stem_payloads_rejects_invalid_input() -> None:
    with pytest.raises(ValueError, match="source audio"):
        build_stem_payloads({}, "   ", ["vocals"], "T")
    with pytest.raises(ValueError, match="At least one stem"):
        build_stem_payloads({}, "mix.wav", [], "T")
    with pytest.raises(ValueError, match="Unsupported stem"):
        build_stem_payloads({}, "mix.wav", ["vocals", "kazoo"], "T")


class StubJobsManager:
    """Records enqueued payloads and returns synthetic job dicts."""

    def __init__(self) -> None:
        self.enqueued: list[dict[str, Any]] = []

    def enqueue(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.enqueued.append(payload)
        return {"id": f"job-{len(self.enqueued)}", "payload": payload}


def test_register_stem_split_enqueues_every_payload() -> None:
    stub = StubJobsManager()
    payloads = [{"track_name": "vocals"}, {"track_name": "drums"}]

    jobs = register_stem_split(payloads, stub)

    assert [p["track_name"] for p in stub.enqueued] == ["vocals", "drums"]
    assert [j["id"] for j in jobs] == ["job-1", "job-2"]
    assert register_stem_split([], stub) == []


def _init_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "stem_split.db"
    db.init_db(db_path=db_path, outputs_dir=tmp_path / "outputs")
    return db_path


def _insert_job(
    db_path: Path,
    status: str,
    stem: str,
    job_id: str,
) -> dict[str, Any]:
    return db.insert_job(
        {
            "id": job_id,
            "family": "ace_step",
            "title": f"Split · {stem}",
            "status": status,
            "payload": {
                "engine_model": "ace_step",
                "ace_route": "extract",
                "track_name": stem,
            },
        },
        db_path=db_path,
    )


def test_collect_split_tracks_groups_completed_pending_and_failed(tmp_path: Path) -> None:
    db_path = _init_db(tmp_path)
    done = _insert_job(db_path, "completed", "vocals", "job-done")
    failed = _insert_job(db_path, "failed", "drums", "job-failed")
    queued = _insert_job(db_path, "queued", "bass", "job-queued")
    running = _insert_job(db_path, "running", "guitar", "job-running")
    cancelled = _insert_job(db_path, "cancelled", "synth", "job-cancelled")

    result = collect_split_tracks(
        [done["id"], failed["id"], queued["id"], running["id"], cancelled["id"], "job-missing"],
        db_path,
    )

    assert [job["id"] for job in result["completed"]] == ["job-done"]
    assert result["completed"][0]["stem"] == "vocals"
    assert {job["id"] for job in result["pending"]} == {"job-queued", "job-running"}
    assert {job["id"] for job in result["failed"]} == {
        "job-failed",
        "job-cancelled",
        "job-missing",
    }
    assert collect_split_tracks([], db_path) == {"completed": [], "pending": [], "failed": []}


def test_collect_split_tracks_attaches_persisted_track(tmp_path: Path) -> None:
    db_path = _init_db(tmp_path)
    track = db.insert_track(
        {
            "filename": "ace_stem_vocals.wav",
            "title": "Split · vocals",
            "family": "ace_step",
            "route": "extract",
        },
        db_path=db_path,
    )
    job = _insert_job(db_path, "completed", "vocals", "job-with-track")
    db.update_job(job["id"], {"track_id": track["id"]}, db_path=db_path)

    result = collect_split_tracks([job["id"]], db_path)

    assert len(result["completed"]) == 1
    assert result["completed"][0]["track"]["id"] == track["id"]
    assert result["completed"][0]["track"]["filename"] == "ace_stem_vocals.wav"
