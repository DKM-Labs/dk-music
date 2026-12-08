"""Automated backend database, job queue, and API tests."""
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image

from backend import db
from backend.app import create_app
from backend.audio_utils import ensure_model_wav_path, save_and_convert_upload
from backend.cover_gen import generate_seeded_cover
from backend.engine import AudioCppEngine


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
            on_progress("Testing generation...", 50, "fake log line")
        fname = f"ace_test_{int(time.time() * 1000)}_{int(params.get('seed', 42))}.wav"
        wav_path = self.outputs_dir / fname
        sr = 48000
        samples = np.zeros((sr // 2, 2), dtype=np.float32)
        sf.write(str(wav_path), samples, sr)
        return {
            "filename": fname,
            "family": params.get("engine_model", "ace_step"),
            "variant": params.get("ace_variant", "xl_turbo_q8dit"),
            "route": params.get("ace_route", "text2music"),
            "style": params.get("style", ""),
            "lyrics": params.get("lyrics", ""),
            "seed": int(params.get("seed", 42)),
            "steps": int(params.get("steps", 8)),
            "guidance": float(params.get("guidance", 1.0)),
            "duration": 0.5,
            "sample_rate": sr,
            "channels": 2,
            "size_mb": 0.1,
            "rtf": 0.2,
            "elapsed": 0.1,
            "abc_or_info": "Test metadata",
            "params": params,
        }


def test_db_auto_imports_wavs_and_presets(tmp_path: Path):
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    wav_file = out_dir / "ace_20261127_000001_seed42.wav"
    sf.write(str(wav_file), np.zeros((24000, 2), dtype=np.float32), 48000)

    db_path = tmp_path / "test.db"
    db.init_db(db_path=db_path, outputs_dir=out_dir)

    tracks = db.list_tracks(db_path=db_path)
    assert len(tracks) == 1
    assert tracks[0]["family"] == "ace_step"
    assert tracks[0]["sample_rate"] == 48000

    presets = db.list_presets(db_path=db_path)
    assert len(presets) >= 4
    assert any(p["name"] == "Indie Acoustic" and p["is_builtin"] for p in presets)


def test_api_tracks_presets_and_jobs(tmp_path: Path, monkeypatch):
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>DK Test</body></html>", encoding="utf-8")

    # Point track deletion cleanup at tmp outputs dir
    import backend.routes.tracks as tracks_route
    monkeypatch.setattr(tracks_route, "OUTPUT_DIR", out_dir)

    db_path = tmp_path / "test.db"
    engine = FakeEngine(out_dir)
    app = create_app(
        db_path=db_path,
        outputs_dir=out_dir,
        frontend_dist_dir=dist_dir,
        start_engine=False,
        engine_instance=engine,
    )

    with TestClient(app) as client:
        # Status & SPA
        assert client.get("/").status_code == 200
        st = client.get("/api/status").json()
        assert st["ready"] is True
        assert st["gpu"]["name"] == "Test RTX 5080"
        assert "activity" in st and "phase" in st["activity"]

        # Presets CRUD
        created_p = client.post(
            "/api/presets",
            json={"name": "My Synth", "family": "ace_step", "style": "synthwave", "lyrics": "[verse]"},
        ).json()
        assert created_p["name"] == "My Synth"
        assert client.delete(f"/api/presets/{created_p['id']}").status_code == 200
        assert client.delete("/api/presets/builtin-indie-acoustic").status_code == 404

        # Enqueue job & wait for completion
        job = client.post(
            "/api/jobs",
            json={
                "engine_model": "ace_step",
                "title": "Test Song",
                "style": "indie pop",
                "lyrics": "[verse]\nHello",
            },
        ).json()
        assert job["status"] in ("queued", "running", "completed")

        for _ in range(30):
            jobs = client.get("/api/jobs").json()
            cur = next(j for j in jobs if j["id"] == job["id"])
            if cur["status"] == "completed":
                break
            time.sleep(0.05)
        assert cur["status"] == "completed"
        assert cur["track_id"] is not None

        # Track patch & delete
        tracks = client.get("/api/tracks").json()
        assert len(tracks) == 1
        assert tracks[0]["cover_url"] == "/outputs/cover_test_42.png"
        tid = tracks[0]["id"]
        patched = client.patch(f"/api/tracks/{tid}", json={"title": "Renamed", "favorite": True}).json()
        assert patched["title"] == "Renamed"
        assert patched["favorite"] is True

        assert client.delete(f"/api/tracks/{tid}").status_code == 200
        assert client.get("/api/tracks").json() == []


def test_audio_conversion_mp3_to_wav(tmp_path: Path):
    mp3_path = tmp_path / "sample.mp3"
    sr = 44100
    t = np.linspace(0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    wave = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
    sf.write(str(mp3_path), wave, sr, format="MP3")

    upload_dir = tmp_path / "uploads"
    conv_res = save_and_convert_upload("sample.mp3", mp3_path.read_bytes(), upload_dir=upload_dir)
    assert conv_res["converted"] is True
    assert conv_res["original_format"] == "mp3"
    out_wav = Path(conv_res["path"])
    assert out_wav.is_file()
    assert out_wav.suffix == ".wav"
    assert sf.info(str(out_wav)).format == "WAV"

    cached_wav = Path(ensure_model_wav_path(str(mp3_path), cache_dir=upload_dir))
    assert cached_wav.is_file()
    assert sf.info(str(cached_wav)).format == "WAV"


def test_seeded_gradient_cover_and_backfill(tmp_path: Path):
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()

    # Deterministic output for same prompt + seed
    c1 = generate_seeded_cover("midnight synthwave", seed=1234, output_dir=out_dir)
    c2 = generate_seeded_cover("midnight synthwave", seed=1234, output_dir=out_dir)
    c3 = generate_seeded_cover("midnight synthwave", seed=5678, output_dir=out_dir)

    p1 = out_dir / c1["filename"]
    p2 = out_dir / c2["filename"]
    p3 = out_dir / c3["filename"]
    assert p1.is_file() and p2.is_file() and p3.is_file()
    assert c1["url"].startswith("/outputs/")

    with Image.open(p1) as img1, Image.open(p2) as img2, Image.open(p3) as img3:
        assert img1.size == (512, 512)
        assert np.array_equal(np.asarray(img1), np.asarray(img2))
        assert not np.array_equal(np.asarray(img1), np.asarray(img3))

    # Backfill existing track without cover_url during db.init_db
    db_path = tmp_path / "backfill.db"
    db.init_db(db_path=db_path, outputs_dir=out_dir)
    created = db.insert_track(
        {
            "filename": "legacy_track.wav",
            "title": "Legacy Song",
            "family": "ace_step",
            "style": "warm ambient drone",
            "seed": 77,
            "cover_url": "",
        },
        db_path=db_path,
    )
    assert created["cover_url"] == ""

    db.init_db(db_path=db_path, outputs_dir=out_dir)
    tracks = db.list_tracks(db_path=db_path)
    assert len(tracks) == 1
    assert tracks[0]["cover_url"].startswith("/outputs/cover_")
    backfilled_file = out_dir / Path(tracks[0]["cover_url"]).name
    assert backfilled_file.is_file()


def test_batch_generation_same_prompt(tmp_path: Path):
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>DK Test</body></html>", encoding="utf-8")

    db_path = tmp_path / "batch.db"
    engine = FakeEngine(out_dir)
    app = create_app(
        db_path=db_path,
        outputs_dir=out_dir,
        frontend_dist_dir=dist_dir,
        start_engine=False,
        engine_instance=engine,
    )

    with TestClient(app) as client:
        res = client.post(
            "/api/jobs/batch",
            json={
                "engine_model": "ace_step",
                "title": "Neon Drive",
                "style": "synthwave, analog bass, 118 bpm",
                "lyrics": "[verse]\nNight highway",
                "seed": 100,
                "count": 3,
                "seed_mode": "increment",
            },
        )
        assert res.status_code == 202
        data = res.json()
        assert data["count"] == 3
        assert len(data["jobs"]) == 3
        assert [j["payload"]["seed"] for j in data["jobs"]] == [100, 101, 102]
        assert [j["title"] for j in data["jobs"]] == [
            "Neon Drive · Take 1/3",
            "Neon Drive · Take 2/3",
            "Neon Drive · Take 3/3",
        ]

        job_ids = {j["id"] for j in data["jobs"]}
        for _ in range(40):
            jobs = client.get("/api/jobs").json()
            batch_jobs = [j for j in jobs if j["id"] in job_ids]
            if len(batch_jobs) == 3 and all(j["status"] == "completed" for j in batch_jobs):
                break
            time.sleep(0.05)

        tracks = client.get("/api/tracks").json()
        assert len(tracks) == 3
        assert {t["seed"] for t in tracks} == {100, 101, 102}
        assert all(t["style"] == "synthwave, analog bass, 118 bpm" for t in tracks)

        # Bad batch counts are rejected
        bad = client.post(
            "/api/jobs/batch",
            json={"engine_model": "ace_step", "style": "ambient", "count": 12},
        )
        assert bad.status_code == 400


def test_direct_cover_allows_empty_style(tmp_path: Path):
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>DK Test</body></html>", encoding="utf-8")

    src_wav = tmp_path / "source_song.wav"
    sf.write(str(src_wav), np.zeros((24000, 2), dtype=np.float32), 48000)

    db_path = tmp_path / "cover_nofsq.db"
    engine = FakeEngine(out_dir)
    app = create_app(
        db_path=db_path,
        outputs_dir=out_dir,
        frontend_dist_dir=dist_dir,
        start_engine=False,
        engine_instance=engine,
    )

    with TestClient(app) as client:
        # Empty style is still rejected for text2music
        rej = client.post(
            "/api/jobs",
            json={"engine_model": "ace_step", "ace_route": "text2music", "style": ""},
        )
        assert rej.status_code == 400

        # Empty style is allowed for Direct cover (cover-nofsq)
        ok = client.post(
            "/api/jobs",
            json={
                "engine_model": "ace_step",
                "ace_route": "cover-nofsq",
                "style": "",
                "source_audio": str(src_wav),
            },
        )
        assert ok.status_code == 202
        job = ok.json()
        assert job["title"] == "Direct cover · source_song"

        for _ in range(30):
            cur = next(j for j in client.get("/api/jobs").json() if j["id"] == job["id"])
            if cur["status"] == "completed":
                break
            time.sleep(0.05)
        assert cur["status"] == "completed"


def test_failed_runs_and_retry(tmp_path: Path):
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>DK Test</body></html>", encoding="utf-8")

    class FlakyEngine(FakeEngine):
        def __init__(self, outputs_dir: Path) -> None:
            super().__init__(outputs_dir)
            self.fail_next = True

        def run_generation(self, params: dict[str, Any], on_progress=None) -> dict[str, Any]:
            if on_progress:
                on_progress("Decoding 48 kHz stereo waveform...", 92, "ace_step.vae.decode.total_ms 120")
                # An out-of-order lower progress log must not clobber the 92% step
                on_progress("Earlier step...", 89, "ace_step.vae.decode.chunk_frames 64")
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("CUDA OOM during VAE decode")
            return super().run_generation(params, on_progress=on_progress)

    db_path = tmp_path / "retry.db"
    engine = FlakyEngine(out_dir)
    app = create_app(
        db_path=db_path,
        outputs_dir=out_dir,
        frontend_dist_dir=dist_dir,
        start_engine=False,
        engine_instance=engine,
    )

    with TestClient(app) as client:
        job = client.post(
            "/api/jobs",
            json={
                "engine_model": "ace_step",
                "title": "Retryable Song",
                "style": "synthwave",
                "lyrics": "[verse]\nTest",
                "mem_saver": False,
            },
        ).json()

        for _ in range(40):
            cur = next(j for j in client.get("/api/jobs").json() if j["id"] == job["id"])
            if cur["status"] == "failed":
                break
            time.sleep(0.05)

        assert cur["status"] == "failed"
        assert cur["progress"] == 92
        assert cur["step"] == "Failed"
        assert "CUDA OOM" in (cur["error"] or "")

        # Retry with mem_saver override
        retried = client.post(f"/api/jobs/{job['id']}/retry", json={"mem_saver": True})
        assert retried.status_code == 202
        rjob = retried.json()
        assert rjob["status"] in ("queued", "running", "completed")
        assert rjob["payload"]["mem_saver"] is True
        assert rjob["error"] is None

        for _ in range(40):
            cur = next(j for j in client.get("/api/jobs").json() if j["id"] == job["id"])
            if cur["status"] == "completed":
                break
            time.sleep(0.05)
        assert cur["status"] == "completed"
        assert cur["track_id"] is not None

        # Completed jobs cannot be retried
        assert client.post(f"/api/jobs/{job['id']}/retry").status_code == 409
        assert client.post("/api/jobs/nonexistent/retry").status_code == 404

        # Batch retry-failed and clear-failed
        engine.fail_next = True
        j2 = client.post(
            "/api/jobs",
            json={"engine_model": "ace_step", "style": "ambient", "lyrics": "[instrumental]"},
        ).json()
        for _ in range(40):
            cur2 = next(j for j in client.get("/api/jobs").json() if j["id"] == j2["id"])
            if cur2["status"] == "failed":
                break
            time.sleep(0.05)
        assert cur2["status"] == "failed"

        # Dismiss / clear-failed works cleanly on failed jobs
        cleared = client.post("/api/jobs/clear-failed").json()
        assert j2["id"] in cleared["ids"]
        assert all(j["id"] != j2["id"] for j in client.get("/api/jobs").json())


def test_cancel_running_and_queued_jobs(tmp_path: Path):
    import threading

    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>DK Test</body></html>", encoding="utf-8")

    started = threading.Event()
    aborted = threading.Event()

    class BlockingEngine(FakeEngine):
        def __init__(self, outputs_dir: Path) -> None:
            super().__init__(outputs_dir)
            self.cancel_called = False

        def cancel_active(self) -> None:
            self.cancel_called = True
            aborted.set()

        def run_generation(self, params: dict[str, Any], on_progress=None) -> dict[str, Any]:
            started.set()
            aborted.wait(timeout=5.0)
            raise RuntimeError("audio.cpp server exited unexpectedly")

    db_path = tmp_path / "cancel.db"
    engine = BlockingEngine(out_dir)
    app = create_app(
        db_path=db_path,
        outputs_dir=out_dir,
        frontend_dist_dir=dist_dir,
        start_engine=False,
        engine_instance=engine,
    )

    with TestClient(app) as client:
        j1 = client.post(
            "/api/jobs",
            json={"engine_model": "ace_step", "style": "rock", "lyrics": "[verse]\nGo"},
        ).json()
        j2 = client.post(
            "/api/jobs",
            json={"engine_model": "ace_step", "style": "jazz", "lyrics": "[verse]\nStay"},
        ).json()

        assert started.wait(timeout=3.0)

        # Cancel queued job first, then running job
        c2 = client.delete(f"/api/jobs/{j2['id']}")
        assert c2.status_code == 200
        assert c2.json()["status"] == "cancelled"

        c1 = client.delete(f"/api/jobs/{j1['id']}")
        assert c1.status_code == 200
        assert c1.json()["status"] == "cancelled"
        assert engine.cancel_called is True

        # Wait briefly for worker loop to unwind and verify status stays cancelled (not failed)
        time.sleep(0.15)
        jobs = client.get("/api/jobs").json()
        got1 = next(j for j in jobs if j["id"] == j1["id"])
        got2 = next(j for j in jobs if j["id"] == j2["id"])
        assert got1["status"] == "cancelled"
        assert got1["error"] is None
        assert got2["status"] == "cancelled"

        # Cancelled jobs can be retried
        aborted.clear()
        engine.run_generation = FakeEngine.run_generation.__get__(engine, BlockingEngine)
        retried = client.post(f"/api/jobs/{j1['id']}/retry")
        assert retried.status_code == 202
        for _ in range(40):
            cur = next(j for j in client.get("/api/jobs").json() if j["id"] == j1["id"])
            if cur["status"] == "completed":
                break
            time.sleep(0.05)
        assert cur["status"] == "completed"


def test_auto_guidance_resolution(tmp_path: Path):
    # ACE-Step Turbo -> 1.0
    p_turbo, sum_turbo = AudioCppEngine.build_acestep_payload({
        "engine_model": "ace_step",
        "ace_variant": "xl_turbo_q8dit",
        "ace_route": "text2music",
        "style": "synthwave",
        "guidance": 9.5,
        "auto_guidance": True,
    })
    assert p_turbo["request"]["options"]["guidance_scale"] == 1.0
    assert "Guidance: 1.0 (auto)" in sum_turbo

    # ACE-Step SFT/Base -> 5.0
    p_sft, _ = AudioCppEngine.build_acestep_payload({
        "engine_model": "ace_step",
        "ace_variant": "xl_sft_q8dit",
        "ace_route": "text2music",
        "style": "orchestral",
        "guidance": 1.0,
        "auto_guidance": True,
    })
    assert p_sft["request"]["options"]["guidance_scale"] == 5.0

    # ACE-Step extract -> 7.0
    src_wav = tmp_path / "src.wav"
    sf.write(str(src_wav), np.zeros((24000, 2), dtype=np.float32), 48000)
    p_ext, _ = AudioCppEngine.build_acestep_payload({
        "engine_model": "ace_step",
        "ace_variant": "base_q8_0",
        "ace_route": "extract",
        "style": "vocals",
        "source_audio": str(src_wav),
        "auto_guidance": True,
    })
    assert p_ext["request"]["options"]["guidance_scale"] == 7.0

    # YuE2 cot=off -> 1.01, cot=full -> 1.0
    p_y_off, _ = AudioCppEngine.build_yue2_payload({
        "engine_model": "yue2",
        "style": "pop",
        "lyrics": "[verse]\nHi",
        "cot": "off",
        "guidance": 4.0,
        "auto_guidance": True,
    })
    assert p_y_off["request"]["options"]["guidance_scale"] == 1.01

    p_y_full, _ = AudioCppEngine.build_yue2_payload({
        "engine_model": "yue2",
        "style": "pop",
        "lyrics": "[verse]\nHi",
        "cot": "full",
        "guidance": 4.0,
        "auto_guidance": True,
    })
    assert p_y_full["request"]["options"]["guidance_scale"] == 1.0

    # Manual guidance is preserved when auto_guidance is False
    p_man, _ = AudioCppEngine.build_acestep_payload({
        "engine_model": "ace_step",
        "ace_variant": "xl_sft_q8dit",
        "ace_route": "text2music",
        "style": "ambient",
        "guidance": 6.5,
        "auto_guidance": False,
    })
    assert p_man["request"]["options"]["guidance_scale"] == 6.5


def test_training_dataset_builder_adapters_and_validation(tmp_path: Path, monkeypatch):
    import json
    import backend.training_service as tsvc

    train_dir = tmp_path / "training"
    datasets_dir = train_dir / "datasets"
    runs_dir = train_dir / "runs"
    adapters_dir = tmp_path / "adapters"
    hf_dir = tmp_path / "hf_checkpoints"
    repo_dir = train_dir / "ACE-Step-1.5"
    out_dir = tmp_path / "outputs"
    dist_dir = tmp_path / "dist"
    out_dir.mkdir()
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>DK Test</body></html>", encoding="utf-8")

    monkeypatch.setattr(tsvc, "TRAINING_DIR", train_dir)
    monkeypatch.setattr(tsvc, "DATASETS_DIR", datasets_dir)
    monkeypatch.setattr(tsvc, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(tsvc, "ADAPTERS_DIR", adapters_dir)
    monkeypatch.setattr(tsvc, "HF_CHECKPOINTS_DIR", hf_dir)
    monkeypatch.setattr(tsvc, "ACESTEP_TRAIN_REPO", repo_dir)
    monkeypatch.setattr(tsvc, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(tsvc, "_reconciled_stale", True)
    monkeypatch.setattr(tsvc, "_runs", {})

    db_path = tmp_path / "train_test.db"
    db.init_db(db_path=db_path, outputs_dir=out_dir)
    wav_path = out_dir / "ace_20261129_120000_seed42.wav"
    sf.write(str(wav_path), np.zeros((48000, 2), dtype=np.float32), 48000)
    lib_track = db.insert_track(
        {
            "filename": "ace_20261129_120000_seed42.wav",
            "title": "Test Library Song",
            "family": "ace_step",
            "style": "cinematic dark synth, 100 bpm",
            "lyrics": "[verse]\nNeon rain",
            "params": {"bpm": 100, "language": "en", "keyscale": "A minor"},
            "duration": 1.0,
        },
        db_path=db_path,
    )

    engine = FakeEngine(out_dir)
    app = create_app(
        db_path=db_path,
        outputs_dir=out_dir,
        frontend_dist_dir=dist_dir,
        start_engine=False,
        engine_instance=engine,
    )

    with TestClient(app) as client:
        # Environment reflects uninstalled trainer & missing weights
        env = client.get("/api/training/environment").json()
        assert env["repo_installed"] is False
        assert env["core_ready"] is False

        # Dataset create + metadata patch
        created = client.post("/api/training/datasets", json={"name": "my_style_ds"})
        assert created.status_code == 201
        assert created.json()["name"] == "my_style_ds"

        patched_ds = client.patch(
            "/api/training/datasets/my_style_ds",
            json={"custom_tag": "dkstyle", "tag_position": "prepend"},
        ).json()
        assert patched_ds["metadata"]["custom_tag"] == "dkstyle"

        # Import track from DK Studio Library
        imp = client.post(
            "/api/training/datasets/my_style_ds/import-tracks",
            json={"track_ids": [lib_track["id"]]},
        )
        assert imp.status_code == 200
        ds_data = imp.json()
        assert ds_data["tracks"] == 1
        sample_name = ds_data["samples"][0]["filename"]
        assert "cinematic dark synth" in ds_data["samples"][0]["caption"]
        assert "Neon rain" in ds_data["samples"][0]["lyrics"]

        # Upload an audio file directly
        upload_wav = tmp_path / "upload_clip.wav"
        sf.write(str(upload_wav), np.zeros((24000, 2), dtype=np.float32), 48000)
        up = client.post(
            "/api/training/datasets/my_style_ds/upload",
            files={"file": ("upload_clip.wav", upload_wav.read_bytes(), "audio/wav")},
        )
        assert up.status_code == 200
        assert up.json()["tracks"] == 2

        # Edit sample metadata & confirm dataset.json persisted
        edited = client.patch(
            f"/api/training/datasets/my_style_ds/samples/{sample_name}",
            json={"caption": "edited dark electronic", "bpm": 124, "is_instrumental": False},
        )
        assert edited.status_code == 200
        edited_sample = next(s for s in edited.json()["samples"] if s["filename"] == sample_name)
        assert edited_sample["caption"] == "edited dark electronic"
        assert edited_sample["bpm"] == 124

        ds_json = json.loads((datasets_dir / "my_style_ds" / "dataset.json").read_text(encoding="utf-8"))
        assert ds_json["metadata"]["custom_tag"] == "dkstyle"
        assert len(ds_json["samples"]) == 2

        # Starting run before trainer/weights exist returns actionable 400
        run_err = client.post(
            "/api/training/runs",
            json={"dataset_name": "my_style_ds", "run_name": "test_lora", "checkpoint": "acestep-v15-xl-turbo"},
        )
        assert run_err.status_code == 400
        assert "not installed" in run_err.json()["detail"].lower()

        # Adapter discovery finds valid PEFT directory
        final_dir = adapters_dir / "demo_lora" / "final"
        final_dir.mkdir(parents=True)
        (final_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 32, "lora_alpha": 64}),
            encoding="utf-8",
        )
        (final_dir / "adapter_model.safetensors").write_bytes(b"fake-safetensors-bytes")

        adapters = client.get("/api/training/adapters").json()
        assert len(adapters) == 1
        assert adapters[0]["name"] == "demo_lora"
        assert adapters[0]["kind"] == "lora"
        assert adapters[0]["rank"] == 32
        assert adapters[0]["alpha"] == 64

        # Delete sample & dataset
        del_s = client.delete(f"/api/training/datasets/my_style_ds/samples/{sample_name}")
        assert del_s.status_code == 200
        assert del_s.json()["tracks"] == 1
        assert client.delete("/api/training/datasets/my_style_ds").status_code == 200


def test_training_run_execution_and_log_parsing(tmp_path: Path, monkeypatch):
    import json
    import sys
    import backend.training_service as tsvc

    train_dir = tmp_path / "training"
    datasets_dir = train_dir / "datasets"
    runs_dir = train_dir / "runs"
    adapters_dir = tmp_path / "adapters"
    hf_dir = tmp_path / "hf_checkpoints"
    repo_dir = train_dir / "ACE-Step-1.5"
    out_dir = tmp_path / "outputs"
    dist_dir = tmp_path / "dist"
    out_dir.mkdir()
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>DK Test</body></html>", encoding="utf-8")

    # Create mock ACE-Step 1.5 repo + venv python + HF checkpoints
    repo_dir.mkdir(parents=True)
    (repo_dir / ".dk_trainer_ready").write_text("ok", encoding="utf-8")
    (repo_dir / "train.py").write_text(
        """
import argparse, json, sys
from pathlib import Path
args = sys.argv[1:]
if "--preprocess" in args:
    out_idx = args.index("--tensor-output") + 1
    out_dir = Path(args[out_idx])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clip.pt").write_bytes(b"pt")
    print("[Pass 1] Done")
    print("[Pass 2] Done")
else:
    out_idx = args.index("--output-dir") + 1
    out_dir = Path(args[out_idx]) / "final"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Epoch 1/2, Step 1, Loss: 0.4200")
    print("Epoch 2/2, Step 2, Loss: 0.1800")
    (out_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 32}))
    (out_dir / "adapter_model.safetensors").write_bytes(b"weights")
""",
        encoding="utf-8",
    )
    for sub in ("vae", "Qwen3-Embedding-0.6B", "acestep-v15-xl-turbo"):
        (hf_dir / sub).mkdir(parents=True)
        (hf_dir / sub / "model.safetensors").write_bytes(b"w")

    monkeypatch.setattr(tsvc, "TRAINING_DIR", train_dir)
    monkeypatch.setattr(tsvc, "DATASETS_DIR", datasets_dir)
    monkeypatch.setattr(tsvc, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(tsvc, "ADAPTERS_DIR", adapters_dir)
    monkeypatch.setattr(tsvc, "HF_CHECKPOINTS_DIR", hf_dir)
    monkeypatch.setattr(tsvc, "ACESTEP_TRAIN_REPO", repo_dir)
    monkeypatch.setattr(tsvc, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(tsvc, "find_trainer_python", lambda _r=None: Path(sys.executable))
    monkeypatch.setattr(tsvc, "_reconciled_stale", True)
    monkeypatch.setattr(tsvc, "_runs", {})

    class UnloadTrackingEngine(FakeEngine):
        def __init__(self, d: Path) -> None:
            super().__init__(d)
            self.unloaded = False

        def unload_models(self) -> dict[str, Any]:
            self.unloaded = True
            return {"unloaded": ["ace_step"]}

    db_path = tmp_path / "run_test.db"
    engine = UnloadTrackingEngine(out_dir)
    app = create_app(
        db_path=db_path,
        outputs_dir=out_dir,
        frontend_dist_dir=dist_dir,
        start_engine=False,
        engine_instance=engine,
    )

    with TestClient(app) as client:
        client.post("/api/training/datasets", json={"name": "smoke_ds"})
        clip = tmp_path / "clip.wav"
        sf.write(str(clip), np.zeros((24000, 2), dtype=np.float32), 48000)
        client.post(
            "/api/training/datasets/smoke_ds/upload",
            files={"file": ("clip.wav", clip.read_bytes(), "audio/wav")},
        )

        res = client.post(
            "/api/training/runs",
            json={
                "dataset_name": "smoke_ds",
                "run_name": "smoke_lora",
                "checkpoint": "acestep-v15-xl-turbo",
                "epochs": 2,
                "rank": 16,
                "alpha": 32,
            },
        )
        assert res.status_code == 202
        run_id = res.json()["id"]

        final_run = None
        for _ in range(60):
            cur = client.get(f"/api/training/runs/{run_id}").json()
            if cur["status"] in ("completed", "failed"):
                final_run = cur
                break
            time.sleep(0.05)

        assert final_run is not None
        assert final_run["status"] == "completed", final_run.get("error")
        assert engine.unloaded is True
        assert final_run["epoch"] == 2
        assert final_run["step"] == 2
        assert final_run["loss"] == 0.18
        assert len(final_run["loss_history"]) == 2

        adapters = client.get("/api/training/adapters").json()
        assert len(adapters) == 1
        assert adapters[0]["name"] == "smoke_lora"
        assert adapters[0]["rank"] == 16


def test_training_sanitize_names_and_path_safety():
    import backend.training_service as tsvc

    assert tsvc.sanitize_name("..\\..\\evil") == "evil"
    assert tsvc.sanitize_name("a/b c") == "a_b_c"
    assert tsvc.sanitize_name("...") == ""
    assert tsvc.sanitize_name("CON") == "_CON"
    assert tsvc.sanitize_name("con.wav") == "_con.wav"
    assert tsvc.sanitize_name("song .") == "song"

    try:
        tsvc._safe_child(Path("safe_root"), "..")
    except ValueError:
        pass
    else:
        raise AssertionError("_safe_child accepted a traversal segment")


def test_training_dataset_companions_and_tensor_cache(tmp_path: Path, monkeypatch):
    import backend.training_service as tsvc

    train_dir = tmp_path / "training"
    monkeypatch.setattr(tsvc, "TRAINING_DIR", train_dir)
    monkeypatch.setattr(tsvc, "DATASETS_DIR", train_dir / "datasets")
    monkeypatch.setattr(tsvc, "RUNS_DIR", train_dir / "runs")
    monkeypatch.setattr(tsvc, "ADAPTERS_DIR", tmp_path / "adapters")
    monkeypatch.setattr(tsvc, "HF_CHECKPOINTS_DIR", tmp_path / "hf_checkpoints")
    monkeypatch.setattr(tsvc, "_reconciled_stale", True)
    monkeypatch.setattr(tsvc, "_runs", {})

    tsvc.create_dataset("companions")
    ds_dir = train_dir / "datasets" / "companions"
    sf.write(str(ds_dir / "clip.wav"), np.zeros((4800, 2), dtype=np.float32), 48000)
    doc = tsvc._read_dataset_doc(ds_dir)
    doc["samples"].append({
        "filename": "clip.wav",
        "audio_path": "clip.wav",
        "caption": "first caption",
        "lyrics": "la la",
        "is_instrumental": False,
    })
    tsvc._write_dataset_doc(ds_dir, doc)
    tensors_dir = ds_dir / "tensors"
    tensors_dir.mkdir()
    (tensors_dir / "clip.pt").write_bytes(b"tensor")

    assert (ds_dir / "clip.caption.txt").is_file()
    assert (ds_dir / "clip.lyrics.txt").is_file()

    updated = tsvc.update_dataset_sample("companions", "clip.wav", {"caption": "", "lyrics": ""})
    assert updated["tracks"] == 1
    assert not (ds_dir / "clip.caption.txt").exists()
    assert not (ds_dir / "clip.lyrics.txt").exists()
    assert not (tensors_dir / "clip.pt").exists()

    # Malformed entries in dataset.json are ignored instead of crashing reads.
    (ds_dir / "dataset.json").write_text(
        '{"samples": ["not-a-sample", {"filename": "clip.wav"}]}',
        encoding="utf-8",
    )
    detail = tsvc.get_dataset_detail("companions")
    assert detail["exists"] is True
    assert detail["tracks"] == 1

    # Removing the audio prunes the sample and its stale tensor cache.
    (tensors_dir / "clip.pt").write_bytes(b"tensor")
    (ds_dir / "clip.wav").unlink()
    detail = tsvc.get_dataset_detail("companions")
    assert detail["tracks"] == 0
    assert not (tensors_dir / "clip.pt").exists()


def test_training_stop_keeps_terminal_state_and_does_not_deadlock(tmp_path: Path, monkeypatch):
    import json
    import threading
    import backend.training_service as tsvc

    train_dir = tmp_path / "training"
    monkeypatch.setattr(tsvc, "TRAINING_DIR", train_dir)
    monkeypatch.setattr(tsvc, "DATASETS_DIR", train_dir / "datasets")
    monkeypatch.setattr(tsvc, "RUNS_DIR", train_dir / "runs")
    monkeypatch.setattr(tsvc, "ADAPTERS_DIR", tmp_path / "adapters")
    monkeypatch.setattr(tsvc, "HF_CHECKPOINTS_DIR", tmp_path / "hf_checkpoints")
    monkeypatch.setattr(tsvc, "_reconciled_stale", True)
    monkeypatch.setattr(tsvc, "_runs", {})

    # Stopping an already finished run must not rewrite it as stopped.
    done_dir = train_dir / "runs" / "aaaaaaaa"
    done_dir.mkdir(parents=True)
    done = {
        "id": "aaaaaaaa",
        "name": "done_run",
        "status": "completed",
        "phase": "done",
        "run_dir": str(done_dir),
        "created_at": time.time(),
        "finished_at": time.time(),
    }
    tsvc._save_run_meta(done)
    tsvc._runs["aaaaaaaa"] = {**done, "_cancelled": False, "_proc": None}
    assert tsvc.stop_training_run("aaaaaaaa")["status"] == "completed"
    assert tsvc.get_run("aaaaaaaa")["status"] == "completed"

    # Stopping a run that only exists on disk used to deadlock on _runs_lock.
    meta_dir = train_dir / "runs" / "bbbbbbbb"
    meta_dir.mkdir(parents=True)
    (meta_dir / "meta.json").write_text(
        json.dumps({"id": "bbbbbbbb", "status": "stopped", "phase": "stopped", "run_dir": str(meta_dir)}),
        encoding="utf-8",
    )
    result: dict[str, Any] = {}

    def _stop_meta_only() -> None:
        result["run"] = tsvc.stop_training_run("bbbbbbbb")

    thread = threading.Thread(target=_stop_meta_only, daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive(), "stop_training_run deadlocked"
    assert result["run"]["status"] == "stopped"

    # An active run that only exists on disk is marked stopped too.
    running_dir = train_dir / "runs" / "dddddddd"
    running_dir.mkdir(parents=True)
    (running_dir / "meta.json").write_text(
        json.dumps({"id": "dddddddd", "status": "running", "phase": "training", "run_dir": str(running_dir)}),
        encoding="utf-8",
    )
    stopped_meta = tsvc.stop_training_run("dddddddd")
    assert stopped_meta["status"] == "stopped"
    assert stopped_meta["phase"] == "stopped"

    # An active in-memory run is stopped and persisted.
    active_dir = train_dir / "runs" / "cccccccc"
    active_dir.mkdir(parents=True)
    active = {
        "id": "cccccccc",
        "name": "active_run",
        "status": "running",
        "phase": "training",
        "run_dir": str(active_dir),
        "created_at": time.time(),
    }
    tsvc._save_run_meta(active)
    tsvc._runs["cccccccc"] = {**active, "_cancelled": False, "_proc": None}
    assert tsvc.stop_training_run("cccccccc")["status"] == "stopped"
    meta = json.loads((active_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "stopped"
    assert meta["phase"] == "stopped"


def test_training_preprocess_stop_is_not_overwritten(tmp_path: Path, monkeypatch):
    import sys
    import backend.training_service as tsvc

    train_dir = tmp_path / "training"
    repo_dir = train_dir / "ACE-Step-1.5"
    repo_dir.mkdir(parents=True)
    (repo_dir / "train.py").write_text("# mock trainer\n", encoding="utf-8")
    (repo_dir / ".dk_trainer_ready").write_text("ok", encoding="utf-8")
    hf_dir = tmp_path / "hf_checkpoints"
    for sub in ("vae", "Qwen3-Embedding-0.6B", "acestep-v15-xl-turbo"):
        (hf_dir / sub).mkdir(parents=True)
        (hf_dir / sub / "model.safetensors").write_bytes(b"w")

    monkeypatch.setattr(tsvc, "TRAINING_DIR", train_dir)
    monkeypatch.setattr(tsvc, "DATASETS_DIR", train_dir / "datasets")
    monkeypatch.setattr(tsvc, "RUNS_DIR", train_dir / "runs")
    monkeypatch.setattr(tsvc, "ADAPTERS_DIR", tmp_path / "adapters")
    monkeypatch.setattr(tsvc, "HF_CHECKPOINTS_DIR", hf_dir)
    monkeypatch.setattr(tsvc, "ACESTEP_TRAIN_REPO", repo_dir)
    monkeypatch.setattr(tsvc, "find_trainer_python", lambda _r=None: Path(sys.executable))
    monkeypatch.setattr(tsvc, "_reconciled_stale", True)
    monkeypatch.setattr(tsvc, "_runs", {})

    tsvc.create_dataset("prep_ds")
    ds_dir = train_dir / "datasets" / "prep_ds"
    sf.write(str(ds_dir / "clip.wav"), np.zeros((4800, 2), dtype=np.float32), 48000)
    doc = tsvc._read_dataset_doc(ds_dir)
    doc["samples"].append({
        "filename": "clip.wav",
        "audio_path": "clip.wav",
        "caption": "cap",
        "lyrics": "[Instrumental]",
        "is_instrumental": True,
    })
    tsvc._write_dataset_doc(ds_dir, doc)

    terminated: list[Any] = []
    monkeypatch.setattr(tsvc, "_terminate_process_tree", lambda proc: terminated.append(proc))

    class FakeProc:
        pid = 12345

        def poll(self) -> None:
            return None

    def fake_stream(cmd, cwd, on_line, on_spawn=None):
        on_line("[Pass 1] fake")
        tsvc.stop_training_run(next(iter(tsvc._runs)))
        if on_spawn:
            on_spawn(FakeProc())  # spawn lands after the stop request
        return 0  # the process "succeeds" after the stop request

    monkeypatch.setattr(tsvc, "_stream_process", fake_stream)

    run = tsvc.start_preprocess_only("prep_ds", "acestep-v15-xl-turbo", 60.0, None, None)
    final = None
    for _ in range(200):
        cur = tsvc.get_run(run["id"])
        if cur["status"] in ("completed", "failed", "stopped"):
            final = cur
            break
        time.sleep(0.01)
    assert final is not None
    assert final["status"] == "stopped"
    assert terminated, "a process spawned after stop should have been terminated"


def test_training_adapter_discovery_and_deletion(tmp_path: Path, monkeypatch):
    import backend.training_service as tsvc

    adapters_dir = tmp_path / "adapters"
    monkeypatch.setattr(tsvc, "TRAINING_DIR", tmp_path / "training")
    monkeypatch.setattr(tsvc, "DATASETS_DIR", tmp_path / "training" / "datasets")
    monkeypatch.setattr(tsvc, "RUNS_DIR", tmp_path / "training" / "runs")
    monkeypatch.setattr(tsvc, "ADAPTERS_DIR", adapters_dir)
    monkeypatch.setattr(tsvc, "HF_CHECKPOINTS_DIR", tmp_path / "hf_checkpoints")

    checkpoint = adapters_dir / "run_a" / "checkpoints" / "checkpoint-10"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_model.safetensors").write_bytes(b"w")
    flat = adapters_dir / "flat_lora.safetensors"
    flat.write_bytes(b"w")

    names = {a["name"] for a in tsvc.list_adapters()}
    assert "run_a/checkpoint-10" in names
    assert "flat_lora" in names

    assert tsvc.delete_adapter("run_a/checkpoint-10") is True
    assert not checkpoint.exists()
    assert tsvc.delete_adapter("flat_lora") is True
    assert not flat.exists()
    assert tsvc.delete_adapter("missing/adapter") is False


def test_training_adapter_delete_api_and_preprocess_validation(tmp_path: Path, monkeypatch):
    import backend.training_service as tsvc

    train_dir = tmp_path / "training"
    adapters_dir = tmp_path / "adapters"
    out_dir = tmp_path / "outputs"
    dist_dir = tmp_path / "dist"
    out_dir.mkdir()
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html><body>DK Test</body></html>", encoding="utf-8")

    monkeypatch.setattr(tsvc, "TRAINING_DIR", train_dir)
    monkeypatch.setattr(tsvc, "DATASETS_DIR", train_dir / "datasets")
    monkeypatch.setattr(tsvc, "RUNS_DIR", train_dir / "runs")
    monkeypatch.setattr(tsvc, "ADAPTERS_DIR", adapters_dir)
    monkeypatch.setattr(tsvc, "HF_CHECKPOINTS_DIR", tmp_path / "hf_checkpoints")
    monkeypatch.setattr(tsvc, "_reconciled_stale", True)
    monkeypatch.setattr(tsvc, "_runs", {})

    nested = adapters_dir / "run_b" / "checkpoints" / "checkpoint-5"
    nested.mkdir(parents=True)
    (nested / "adapter_model.safetensors").write_bytes(b"w")

    engine = FakeEngine(out_dir)
    app = create_app(
        db_path=tmp_path / "adapter_api.db",
        outputs_dir=out_dir,
        frontend_dist_dir=dist_dir,
        start_engine=False,
        engine_instance=engine,
    )
    with TestClient(app) as client:
        adapters = client.get("/api/training/adapters").json()
        assert any(a["name"] == "run_b/checkpoint-5" for a in adapters)
        res = client.delete("/api/training/adapters/run_b%2Fcheckpoint-5")
        assert res.status_code == 200, res.text
        assert not nested.exists()
        assert client.delete("/api/training/adapters/does-not-exist").status_code == 404

        # Invalid durations are rejected before touching the dataset.
        bad = client.post(
            "/api/training/datasets/whatever/preprocess",
            json={"max_duration": -5},
        )
        assert bad.status_code == 422

        # Names that sanitize to nothing are treated as not found, not 500.
        assert client.delete("/api/training/datasets/%2E%2E%2E").status_code == 404


def test_training_reconcile_stale_runs_marks_phase(tmp_path: Path, monkeypatch):
    import json
    import backend.training_service as tsvc

    runs_dir = tmp_path / "runs"
    monkeypatch.setattr(tsvc, "TRAINING_DIR", tmp_path)
    monkeypatch.setattr(tsvc, "DATASETS_DIR", tmp_path / "datasets")
    monkeypatch.setattr(tsvc, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(tsvc, "ADAPTERS_DIR", tmp_path / "adapters")
    monkeypatch.setattr(tsvc, "HF_CHECKPOINTS_DIR", tmp_path / "hf_checkpoints")
    monkeypatch.setattr(tsvc, "_reconciled_stale", False)
    monkeypatch.setattr(tsvc, "_runs", {})

    run_dir = runs_dir / "deadbeef"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text(
        json.dumps({"id": "deadbeef", "status": "running", "phase": "training", "created_at": 1}),
        encoding="utf-8",
    )

    runs = tsvc.list_runs()
    assert runs[0]["status"] == "stopped"
    assert runs[0]["phase"] == "stopped"
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "stopped"
    assert meta["phase"] == "stopped"


def test_training_cli_argv_matches_real_parser(tmp_path: Path):
    import subprocess
    import backend.training_service as tsvc

    repo_dir = tsvc.ACESTEP_TRAIN_REPO
    trainer_py = tsvc.find_trainer_python()
    pre_cmd = tsvc._build_preprocess_cmd(
        trainer_py=Path("python.exe"),
        train_py=repo_dir / "train.py",
        checkpoint_dir=tmp_path / "checkpoints",
        checkpoint="acestep-v15-xl-turbo",
        dataset_json=tmp_path / "dataset.json",
        tensors_dir=tmp_path / "tensors",
        max_duration=60.0,
    )
    train_cmd = tsvc._build_train_cmd(
        trainer_py=Path("python.exe"),
        train_py=repo_dir / "train.py",
        checkpoint_dir=tmp_path / "checkpoints",
        checkpoint="acestep-v15-xl-turbo",
        tensors_dir=tmp_path / "tensors",
        adapters_out=tmp_path / "adapters",
        params={"epochs": 1},
    )

    # Root flags must precede the subcommand, and the fixed subparser's
    # required path flags must be present on both paths.
    for cmd in (pre_cmd, train_cmd):
        fixed_idx = cmd.index("fixed")
        assert "--plain" in cmd[:fixed_idx]
        assert "--dataset-dir" in cmd[fixed_idx:]
        assert "--output-dir" in cmd[fixed_idx:]
    assert "--yes" in train_cmd[:train_cmd.index("fixed")]

    if trainer_py is None or not (repo_dir / "train.py").is_file():
        import pytest
        pytest.skip("ACE-Step 1.5 trainer repo/venv is not installed")

    script = (
        "import sys\n"
        "sys.argv = ['train.py'] + sys.argv[1:]\n"
        "from acestep.training_v2.cli.args import build_root_parser\n"
        "build_root_parser().parse_args()\n"
    )
    for cmd in (pre_cmd, train_cmd):
        res = subprocess.run(
            [str(trainer_py), "-c", script, *cmd[2:]],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert res.returncode == 0, res.stderr


def test_training_rejects_existing_adapter_output(tmp_path: Path, monkeypatch):
    import backend.training_service as tsvc

    train_dir = tmp_path / "training"
    adapters_dir = tmp_path / "adapters"
    monkeypatch.setattr(tsvc, "TRAINING_DIR", train_dir)
    monkeypatch.setattr(tsvc, "DATASETS_DIR", train_dir / "datasets")
    monkeypatch.setattr(tsvc, "RUNS_DIR", train_dir / "runs")
    monkeypatch.setattr(tsvc, "ADAPTERS_DIR", adapters_dir)
    monkeypatch.setattr(tsvc, "HF_CHECKPOINTS_DIR", tmp_path / "hf_checkpoints")
    monkeypatch.setattr(tsvc, "_reconciled_stale", True)
    monkeypatch.setattr(tsvc, "_runs", {})
    monkeypatch.setattr(
        tsvc,
        "validate_run_prerequisites",
        lambda dataset_name, checkpoint: {"name": dataset_name, "path": str(tmp_path), "tracks": 1, "preprocessed": True},
    )

    existing = adapters_dir / "taken_name" / "final"
    existing.mkdir(parents=True)
    (existing / "adapter_model.safetensors").write_bytes(b"old weights")

    try:
        tsvc.start_training_run(
            {"dataset_name": "any_ds", "run_name": "taken_name", "checkpoint": "acestep-v15-xl-turbo"},
            None,
            None,
        )
    except ValueError as exc:
        assert "already exists" in str(exc)
    else:
        raise AssertionError("existing adapter output was silently reused")


def test_training_reconcile_terminates_orphaned_trainer(tmp_path: Path, monkeypatch):
    import json
    import backend.training_service as tsvc

    runs_dir = tmp_path / "runs"
    monkeypatch.setattr(tsvc, "TRAINING_DIR", tmp_path)
    monkeypatch.setattr(tsvc, "DATASETS_DIR", tmp_path / "datasets")
    monkeypatch.setattr(tsvc, "RUNS_DIR", runs_dir)
    monkeypatch.setattr(tsvc, "ADAPTERS_DIR", tmp_path / "adapters")
    monkeypatch.setattr(tsvc, "HF_CHECKPOINTS_DIR", tmp_path / "hf_checkpoints")
    monkeypatch.setattr(tsvc, "_reconciled_stale", False)
    monkeypatch.setattr(tsvc, "_runs", {})

    killed: list[int] = []
    monkeypatch.setattr(tsvc, "_pid_looks_like_trainer", lambda pid: pid == 424242)
    monkeypatch.setattr(tsvc, "_terminate_pid_tree", lambda pid: killed.append(pid))

    for run_id, pid in (("aaaaaaaa", 424242), ("bbbbbbbb", 111111)):
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "meta.json").write_text(
            json.dumps({
                "id": run_id,
                "status": "running",
                "phase": "training",
                "trainer_pid": pid,
                "run_dir": str(run_dir),
            }),
            encoding="utf-8",
        )

    runs = tsvc.list_runs()
    assert killed == [424242]
    assert all(r["status"] == "stopped" for r in runs)
    assert all(r["trainer_pid"] is None for r in runs)


def test_training_log_stream_stops_when_run_deleted(tmp_path: Path, monkeypatch):
    import asyncio
    import backend.routes.training as training_route

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "train.log").write_text("line one\n", encoding="utf-8")

    calls = {"count": 0}

    def fake_get_run(run_id: str):
        calls["count"] += 1
        if calls["count"] <= 2:
            return {"id": run_id, "status": "running", "run_dir": str(run_dir)}
        return None

    monkeypatch.setattr(training_route.svc, "get_run", fake_get_run)
    response = training_route.stream_run_logs("abcdef")

    async def _collect() -> list[str]:
        chunks: list[str] = []
        async for chunk in response.body_iterator:
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(asyncio.wait_for(_collect(), timeout=5))
    assert any('"done": true' in chunk for chunk in chunks)




