"""Cross-feature integration tests for the DK Studio API.

Every test drives the real FastAPI app through ``TestClient`` with tmp_path
backed storage, so the studio routes, service layer and SQLite schema are
exercised together:

* project lifecycle from creation through MIDI editing, mix/stem export and
  deletion (including asset cleanup and post-delete 404s),
* upload ingest into a project's canonical asset directory,
* looped/reversed clip rendering,
* MIDI file export -> re-import round trips,
* stem-split job registration,
* the documented 404/400 error contract.

The helpers mirror the pattern established in ``tests/test_backend.py``: a
``FakeEngine`` subclass (so no audiocpp_server.exe is spawned), ``create_app``
pointed at tmp directories, and short generated WAV assets.
"""
import io
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.engine import AudioCppEngine

SAMPLE_RATE = 48000


class FakeEngine(AudioCppEngine):
    """Test double that avoids spawning audiocpp_server.exe."""

    def __init__(self, outputs_dir: Path) -> None:
        super().__init__()
        self.outputs_dir = outputs_dir
        self.ready = True
        self.message = "Fake engine ready"
        self.engine_version = "0.9.6-test"

    def get_gpu_info(self, refresh: bool = False) -> dict[str, Any]:
        return {"name": "Test RTX 5080", "vram_total_mb": 16275, "vram_free_mb": 14000}

    def generate_cover(self, prompt: str, seed: int = 42) -> dict[str, str]:
        return {"filename": f"cover_test_{seed}.png", "url": f"/outputs/cover_test_{seed}.png"}

    def run_generation(self, params: dict[str, Any], on_progress=None) -> dict[str, Any]:
        if on_progress:
            on_progress("Rendering fake clip...", 50, "fake log line")
        filename = f"ace_test_{uuid.uuid4().hex[:8]}.wav"
        sr = SAMPLE_RATE
        sf.write(str(self.outputs_dir / filename), np.zeros((sr // 2, 2), dtype=np.float32), sr)
        return {
            "filename": filename,
            "family": params.get("engine_model", "ace_step"),
            "variant": params.get("ace_variant", "base_q8_0"),
            "route": params.get("ace_route", "extract"),
            "style": params.get("style", ""),
            "lyrics": params.get("lyrics", ""),
            "seed": int(params.get("seed") or 42),
            "steps": int(params.get("steps") or 8),
            "guidance": float(params.get("guidance") or 7.0),
            "duration": 0.5,
            "sample_rate": sr,
            "channels": 2,
            "size_mb": 0.1,
            "rtf": 0.2,
            "elapsed": 0.1,
            "abc_or_info": "Test metadata",
            "params": params,
        }


def _make_studio_app(tmp_path: Path):
    """Build the app with every storage location rooted in tmp_path."""
    out_dir = tmp_path / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<html><body>DK Test</body></html>", encoding="utf-8")
    app = create_app(
        db_path=tmp_path / "studio.db",
        outputs_dir=out_dir,
        frontend_dist_dir=dist_dir,
        uploads_dir=tmp_path / "uploads",
        start_engine=False,
        engine_instance=FakeEngine(out_dir),
    )
    return app, out_dir


def _constant(seconds: float, amplitude: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    return np.full((int(round(seconds * sr)), 2), amplitude, dtype=np.float32)


def _write_asset(
    out_dir: Path,
    project_id: str,
    name: str,
    data: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> str:
    assets = out_dir / "project_assets" / project_id
    assets.mkdir(parents=True, exist_ok=True)
    sf.write(str(assets / name), data, sr, subtype="FLOAT")
    return f"outputs/project_assets/{project_id}/{name}"


def _create_project(client: TestClient, name: str = "Integration", bpm: float = 120.0) -> str:
    res = client.post("/api/projects", json={"name": name, "bpm": bpm})
    assert res.status_code == 201, res.text
    return res.json()["id"]


def _wait_for_jobs(client: TestClient, job_ids: list[str], timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        jobs = {job["id"]: job for job in client.get("/api/jobs").json()}
        if all(
            jobs.get(job_id, {}).get("status") in ("completed", "failed", "cancelled")
            for job_id in job_ids
        ):
            return
        time.sleep(0.02)
    raise AssertionError(f"background jobs did not settle within {timeout}s: {job_ids}")


def test_project_lifecycle_import_midi_export_delete(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    library_wav = out_dir / "ace_library_source.wav"
    sf.write(str(library_wav), _constant(0.5, 0.3), SAMPLE_RATE)

    with TestClient(app) as client:
        pid = _create_project(client, "Lifecycle", bpm=100)

        # Import a library track into the project.
        library = next(
            track for track in client.get("/api/tracks").json()
            if track["filename"] == library_wav.name
        )
        imported = client.post(
            f"/api/projects/{pid}/import-track",
            json={"track_id": library["id"], "track_name": "Imported"},
        )
        assert imported.status_code == 200, imported.text
        imported_track = imported.json()["tracks"][0]
        clip = imported_track["clips"][0]
        assert clip["source"] == f"outputs/project_assets/{pid}/{library_wav.name}"
        assert (out_dir / "project_assets" / pid / library_wav.name).is_file()

        # Add a MIDI track and patch every per-track JSON field in one go.
        midi_id = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "Keys", "kind": "midi"}
        ).json()["id"]
        notes = [
            {"id": "n1", "midi": 60, "start": 0.0, "duration": 0.5, "velocity": 0.8},
            {"id": "n2", "midi": 67, "start": 0.5, "duration": 0.5, "velocity": 0.7},
        ]
        effects = [
            {"id": "fx-1", "type": "reverb", "enabled": True, "params": {"mix": 0.3}},
            {"id": "fx-2", "type": "delay", "enabled": False, "params": {"time": 0.25}},
        ]
        synth = {"waveform": "triangle", "attack": 0.01, "sustain": 0.5, "preset": "keys"}
        automation = {
            "volume": [{"t": 0.0, "v": 1.0}, {"t": 1.0, "v": 0.8}],
            "pan": [{"t": 0.0, "v": -0.2}, {"t": 1.0, "v": 0.2}],
        }
        patched = client.patch(
            f"/api/projects/{pid}/tracks/{midi_id}",
            json={"notes": notes, "effects": effects, "synth": synth, "automation": automation},
        )
        assert patched.status_code == 200, patched.text
        body = patched.json()
        assert body["notes"] == notes
        assert body["effects"] == effects
        assert body["synth"] == synth
        assert body["automation"] == automation

        detail = client.get(f"/api/projects/{pid}").json()
        assert abs(detail["duration"] - 1.0) < 1e-6  # MIDI notes end at 1.0 s

        # Mix export covers the whole project timeline and is audible.
        mix = client.post(f"/api/projects/{pid}/export", json={})
        assert mix.status_code == 200, mix.text
        mix_body = mix.json()
        assert abs(mix_body["duration"] - 1.0) < 1e-6
        assert mix_body["sample_rate"] == SAMPLE_RATE
        mix_data, mix_sr = sf.read(str(out_dir / mix_body["filename"]), always_2d=True)
        assert mix_sr == SAMPLE_RATE
        assert mix_data.shape == (SAMPLE_RATE, 2)
        assert float(np.max(np.abs(mix_data))) > 0.1

        # Stems export zips one WAV per track.
        stems = client.post(f"/api/projects/{pid}/export", json={"mode": "stems"})
        assert stems.status_code == 200, stems.text
        stems_body = stems.json()
        assert stems_body["mode"] == "stems"
        assert stems_body["files"] == ["01_Imported.wav", "02_Keys.wav"]
        with zipfile.ZipFile(out_dir / stems_body["filename"]) as archive:
            assert archive.namelist() == stems_body["files"]
            stem_audio, stem_sr = sf.read(
                io.BytesIO(archive.read("01_Imported.wav")), always_2d=True
            )
        assert stem_sr == SAMPLE_RATE
        assert abs(float(stem_audio[1000, 0]) - 0.3) < 1e-3

        assets = out_dir / "project_assets" / pid
        assert assets.is_dir()

        # Deleting the project removes its assets and closes every route.
        deleted = client.delete(f"/api/projects/{pid}")
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": True, "id": pid}
        assert not assets.exists()
        assert client.get("/api/projects").json() == []

        after_delete = [
            ("get", f"/api/projects/{pid}", {}),
            ("patch", f"/api/projects/{pid}", {"json": {"name": "Gone"}}),
            ("delete", f"/api/projects/{pid}", {}),
            ("post", f"/api/projects/{pid}/tracks", {"json": {}}),
            ("patch", f"/api/projects/{pid}/tracks/{midi_id}", {"json": {"volume": 1.0}}),
            ("delete", f"/api/projects/{pid}/tracks/{midi_id}", {}),
            ("patch", f"/api/projects/{pid}/clips/{clip['id']}", {"json": {"gain": 0.5}}),
            ("delete", f"/api/projects/{pid}/clips/{clip['id']}", {}),
            ("post", f"/api/projects/{pid}/export", {"json": {}}),
            ("post", f"/api/projects/{pid}/import-track", {"json": {"track_id": library["id"]}}),
            ("post", f"/api/projects/{pid}/tracks/{midi_id}/split-stems", {"json": {}}),
            (
                "post",
                f"/api/projects/{pid}/tracks/{midi_id}/import-midi",
                {"files": {"file": ("x.mid", b"", "audio/midi")}},
            ),
            ("get", f"/api/projects/{pid}/tracks/{midi_id}/export-midi", {}),
        ]
        for method, url, kwargs in after_delete:
            res = getattr(client, method)(url, **kwargs)
            assert res.status_code == 404, (method, url, res.status_code, res.text)


def test_upload_audio_becomes_canonical_clip_and_mix(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        wav = tmp_path / "take.wav"
        sf.write(str(wav), _constant(0.5, 0.6), SAMPLE_RATE)
        up = client.post(
            "/api/upload-audio",
            files={"file": ("take.wav", wav.read_bytes(), "audio/wav")},
        )
        assert up.status_code == 200, up.text
        uploaded = up.json()
        uploaded_path = Path(uploaded["path"])
        assert uploaded_path.is_file()
        assert uploaded_path.resolve().is_relative_to((tmp_path / "uploads").resolve())

        pid = _create_project(client, "Upload Ingest")
        tid = client.post(f"/api/projects/{pid}/tracks", json={"name": "Take"}).json()["id"]
        clip_res = client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": uploaded["path"]},
        )
        assert clip_res.status_code == 200, clip_res.text
        clip = clip_res.json()
        assert clip["source"] == f"outputs/project_assets/{pid}/{uploaded_path.name}"
        assert (out_dir / "project_assets" / pid / uploaded_path.name).is_file()
        assert abs(clip["duration_sec"] - 0.5) < 1e-6

        mix = client.post(f"/api/projects/{pid}/export", json={})
        assert mix.status_code == 200, mix.text
        data, sr = sf.read(str(out_dir / mix.json()["filename"]), always_2d=True)
        assert sr == SAMPLE_RATE
        assert data.shape == (SAMPLE_RATE // 2, 2)
        assert abs(float(data[1000, 0]) - 0.6) < 1e-3
        assert abs(float(data[1000, 1]) - 0.6) < 1e-3


def test_looped_reversed_clip_export_duration_and_content(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = _create_project(client, "Transforms")
        tid = client.post(f"/api/projects/{pid}/tracks", json={"name": "Loop"}).json()["id"]

        ramp = np.linspace(0.1, 0.9, 12000, dtype=np.float32)
        source = _write_asset(out_dir, pid, "ramp.wav", np.column_stack([ramp, ramp]))
        clip = client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": source, "duration_sec": 1.0},
        ).json()

        patched = client.patch(
            f"/api/projects/{pid}/clips/{clip['id']}", json={"loop": True, "reverse": True}
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["loop"] is True
        assert patched.json()["reverse"] is True
        stored = client.get(f"/api/projects/{pid}").json()["tracks"][0]["clips"][0]
        assert stored["loop"] is True and stored["reverse"] is True

        res = client.post(f"/api/projects/{pid}/export", json={})
        assert res.status_code == 200, res.text
        assert abs(res.json()["duration"] - 1.0) < 1e-6
        data, _ = sf.read(str(out_dir / res.json()["filename"]), always_2d=True)
        assert data.shape == (SAMPLE_RATE, 2)

        mono = data[:, 0]
        assert float(mono[0]) > 0.85  # reversed ramp starts at its loudest
        assert float(mono[11900]) < 0.15  # first tile ends at its quietest
        assert float(mono[12000]) > 0.85  # the looped tile restarts loud
        for start in range(0, SAMPLE_RATE, 6000):
            assert float(np.max(np.abs(mono[start:start + 6000]))) > 0.1


def test_midi_export_reimport_doubles_notes_and_keeps_timing(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = _create_project(client, "MIDI IO", bpm=120)
        tid = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "Keys", "kind": "midi"}
        ).json()["id"]

        notes = [
            {"id": "n1", "midi": 60, "start": 0.0, "duration": 0.5, "velocity": 0.8},
            {"id": "n2", "midi": 64, "start": 0.5, "duration": 0.25, "velocity": 0.6},
            {"id": "n3", "midi": 67, "start": 1.0, "duration": 0.125, "velocity": 1.0},
        ]
        assert client.patch(
            f"/api/projects/{pid}/tracks/{tid}", json={"notes": notes}
        ).status_code == 200

        exported = client.get(f"/api/projects/{pid}/tracks/{tid}/export-midi")
        assert exported.status_code == 200
        assert exported.headers["content-type"].startswith("audio/midi")
        assert "Keys.mid" in exported.headers["content-disposition"]

        imported = client.post(
            f"/api/projects/{pid}/tracks/{tid}/import-midi",
            files={"file": ("Keys.mid", exported.content, "audio/midi")},
        )
        assert imported.status_code == 200, imported.text
        merged = imported.json()["notes"]
        assert len(merged) == 2 * len(notes)

        for original, roundtripped in zip(notes, merged[len(notes):]):
            assert roundtripped["midi"] == original["midi"]
            assert abs(roundtripped["start"] - original["start"]) < 2e-3
            assert abs(roundtripped["duration"] - original["duration"]) < 2e-3
            assert abs(roundtripped["velocity"] - original["velocity"]) < 0.01


def test_split_stems_queues_extract_jobs_and_leaves_project_unchanged(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = _create_project(client, "Split Me")
        tid = client.post(f"/api/projects/{pid}/tracks", json={"name": "Full Mix"}).json()["id"]
        source = _write_asset(out_dir, pid, "mix.wav", _constant(0.5, 0.2))
        clip = client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": source, "duration_sec": 0.5},
        ).json()

        before = client.get(f"/api/projects/{pid}").json()
        res = client.post(
            f"/api/projects/{pid}/tracks/{tid}/split-stems",
            json={"stems": ["vocals", "drums"], "seed": 7},
        )
        assert res.status_code == 202, res.text
        body = res.json()
        assert body["stems"] == ["vocals", "drums"]
        assert len(body["jobs"]) == 2

        by_stem = {job["payload"]["track_name"]: job for job in body["jobs"]}
        assert set(by_stem) == {"vocals", "drums"}
        asset_path = (out_dir / "project_assets" / pid / Path(clip["source"]).name).resolve()
        for stem, job in by_stem.items():
            payload = job["payload"]
            assert payload["ace_route"] == "extract"
            assert payload["source_audio"] == str(asset_path)
            assert payload["seed"] == 7
            assert payload["title"].endswith(f"· {stem}")

        # Splitting only queues jobs; the project document must not change.
        after = client.get(f"/api/projects/{pid}").json()
        assert after == before

        persisted = {job["id"]: job for job in client.get("/api/jobs").json()}
        for stem, job in by_stem.items():
            assert persisted[job["id"]]["payload"]["track_name"] == stem

        _wait_for_jobs(client, [job["id"] for job in body["jobs"]])


def test_error_contract_sweep(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = _create_project(client, "Errors")
        audio_id = client.post(f"/api/projects/{pid}/tracks", json={"name": "Audio"}).json()["id"]
        midi_id = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "MIDI", "kind": "midi"}
        ).json()["id"]
        source = _write_asset(out_dir, pid, "src.wav", _constant(0.5, 0.5))
        clip = client.post(
            f"/api/projects/{pid}/tracks/{audio_id}/clips",
            json={"source": source, "duration_sec": 0.5},
        ).json()

        missing = "does-not-exist"

        # 404: unknown project, for reads, mutations and nested resources.
        assert client.get(f"/api/projects/{missing}").status_code == 404
        assert client.patch(f"/api/projects/{missing}", json={"name": "x"}).status_code == 404
        assert client.delete(f"/api/projects/{missing}").status_code == 404
        assert client.post(f"/api/projects/{missing}/tracks", json={}).status_code == 404
        assert client.post(f"/api/projects/{missing}/export", json={}).status_code == 404
        assert client.post(
            f"/api/projects/{missing}/import-track", json={"track_id": "x"}
        ).status_code == 404

        # 404: unknown track/clip inside an existing project.
        assert client.patch(
            f"/api/projects/{pid}/tracks/{missing}", json={"volume": 1.0}
        ).status_code == 404
        assert client.delete(f"/api/projects/{pid}/tracks/{missing}").status_code == 404
        assert client.post(
            f"/api/projects/{pid}/tracks/{missing}/clips",
            json={"source": source, "duration_sec": 0.1},
        ).status_code == 404
        assert client.post(
            f"/api/projects/{pid}/tracks/{missing}/split-stems", json={}
        ).status_code == 404
        assert client.get(
            f"/api/projects/{pid}/tracks/{missing}/export-midi"
        ).status_code == 404
        assert client.patch(
            f"/api/projects/{pid}/clips/{missing}", json={"gain": 0.5}
        ).status_code == 404
        assert client.delete(f"/api/projects/{pid}/clips/{missing}").status_code == 404
        assert client.post(
            f"/api/projects/{pid}/import-track", json={"track_id": missing}
        ).status_code == 404

        # 400: invalid export ranges (end before start, negative, zero, past end).
        assert client.post(
            f"/api/projects/{pid}/export", json={"start_sec": 0.4, "end_sec": 0.1}
        ).status_code == 400
        assert client.post(
            f"/api/projects/{pid}/export", json={"start_sec": -1.0}
        ).status_code == 400
        assert client.post(
            f"/api/projects/{pid}/export", json={"end_sec": 0.0}
        ).status_code == 400
        assert client.post(
            f"/api/projects/{pid}/export", json={"start_sec": 5.0}
        ).status_code == 400

        # 400: clips cannot live on MIDI tracks, on create or on move.
        assert client.post(
            f"/api/projects/{pid}/tracks/{midi_id}/clips",
            json={"source": source, "duration_sec": 0.1},
        ).status_code == 400
        assert client.patch(
            f"/api/projects/{pid}/clips/{clip['id']}", json={"track_id": midi_id}
        ).status_code == 400

        # 400: unsupported stem name.
        assert client.post(
            f"/api/projects/{pid}/tracks/{audio_id}/split-stems",
            json={"stems": ["kazoo"]},
        ).status_code == 400
