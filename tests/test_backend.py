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


# ---------------------------------------------------------------------------
# DK Studio projects / mixdown
# ---------------------------------------------------------------------------

def _make_studio_app(tmp_path: Path):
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


def _write_asset(out_dir: Path, project_id: str, name: str, data: np.ndarray, sr: int = 48000) -> str:
    assets = out_dir / "project_assets" / project_id
    assets.mkdir(parents=True, exist_ok=True)
    sf.write(str(assets / name), data, sr, subtype="FLOAT")
    return f"outputs/project_assets/{project_id}/{name}"


def test_studio_project_track_clip_crud(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        res = client.post("/api/projects", json={"name": "My Song", "bpm": 128})
        assert res.status_code == 201
        project = res.json()
        pid = project["id"]
        assert project["name"] == "My Song"
        assert project["bpm"] == 128.0
        assert project["sample_rate"] == 48000
        assert project["master_gain"] == 1.0
        assert project["duration"] == 0.0
        assert project["tracks"] == []

        track = client.post(
            f"/api/projects/{pid}/tracks",
            json={"name": "Drums", "kind": "audio", "color": "#ff5500"},
        ).json()
        tid = track["id"]
        assert track["project_id"] == pid
        assert track["name"] == "Drums"
        assert track["color"] == "#ff5500"
        assert track["volume"] == 1.0
        assert track["pan"] == 0.0
        assert track["muted"] is False
        assert track["soloed"] is False
        assert track["position"] == 0
        assert track["clips"] == []

        source = _write_asset(out_dir, pid, "clip_1.wav", np.full((96000, 2), 0.25, dtype=np.float32))
        clip_res = client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={
                "source": source,
                "start_sec": 1.0,
                "duration_sec": 2.0,
                "gain": 0.8,
                "fade_in": 0.1,
                "fade_out": 0.2,
            },
        )
        assert clip_res.status_code == 200, clip_res.text
        clip = clip_res.json()
        assert clip["track_id"] == tid
        assert clip["source"] == source
        assert clip["start_sec"] == 1.0
        assert clip["offset_sec"] == 0.0
        assert clip["duration_sec"] == 2.0
        assert clip["gain"] == 0.8
        assert clip["fade_in"] == 0.1
        assert clip["fade_out"] == 0.2

        detail = client.get(f"/api/projects/{pid}").json()
        assert abs(detail["duration"] - 3.0) < 1e-6
        assert len(detail["tracks"]) == 1
        assert detail["tracks"][0]["id"] == tid
        assert len(detail["tracks"][0]["clips"]) == 1
        assert detail["tracks"][0]["clips"][0]["id"] == clip["id"]

        summary = client.get("/api/projects").json()
        assert len(summary) == 1
        assert summary[0]["id"] == pid
        assert summary[0]["track_count"] == 1
        assert summary[0]["clip_count"] == 1
        assert abs(summary[0]["duration"] - 3.0) < 1e-6

        patched = client.patch(
            f"/api/projects/{pid}",
            json={"name": "Renamed", "bpm": 90, "master_gain": 0.8},
        ).json()
        assert patched["name"] == "Renamed"
        assert patched["bpm"] == 90.0
        assert patched["master_gain"] == 0.8

        patched_track = client.patch(
            f"/api/projects/{pid}/tracks/{tid}",
            json={"volume": 0.5, "pan": -0.5, "muted": True, "position": 2},
        ).json()
        assert patched_track["volume"] == 0.5
        assert patched_track["pan"] == -0.5
        assert patched_track["muted"] is True
        assert patched_track["position"] == 2

        patched_clip = client.patch(
            f"/api/projects/{pid}/clips/{clip['id']}",
            json={"start_sec": 0.5, "gain": 0.5},
        ).json()
        assert patched_clip["start_sec"] == 0.5
        assert patched_clip["gain"] == 0.5

        # Validation
        assert client.post("/api/projects", json={"bpm": 0}).status_code == 400
        assert client.patch(f"/api/projects/{pid}", json={"bpm": -1}).status_code == 400
        assert client.patch(f"/api/projects/{pid}/tracks/{tid}", json={"volume": 3}).status_code == 400
        assert client.patch(f"/api/projects/{pid}/tracks/{tid}", json={"pan": 2}).status_code == 400
        assert client.patch(f"/api/projects/{pid}/clips/{clip['id']}", json={"duration_sec": 0}).status_code == 400
        assert client.patch(f"/api/projects/{pid}/clips/{clip['id']}", json={"fade_in": 5}).status_code == 400

        # Cross-project ids are rejected
        other = client.post("/api/projects", json={"name": "Other"}).json()
        assert client.patch(f"/api/projects/{other['id']}/tracks/{tid}", json={"volume": 1}).status_code == 404
        assert client.delete(f"/api/projects/{other['id']}/clips/{clip['id']}").status_code == 404

        assert client.delete(f"/api/projects/{pid}/clips/{clip['id']}").json() == {"deleted": True, "id": clip["id"]}
        assert client.get(f"/api/projects/{pid}").json()["tracks"][0]["clips"] == []
        assert client.delete(f"/api/projects/{pid}/tracks/{tid}").json() == {"deleted": True, "id": tid}
        assert client.delete(f"/api/projects/{pid}").json() == {"deleted": True, "id": pid}
        assert client.get(f"/api/projects/{pid}").status_code == 404


def test_studio_import_track_copies_asset(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    src = out_dir / "ace_studio_source.wav"
    sf.write(str(src), np.full((96000, 2), 0.3, dtype=np.float32), 48000)
    with TestClient(app) as client:
        library = next(t for t in client.get("/api/tracks").json() if t["filename"] == src.name)
        pid = client.post("/api/projects", json={"name": "Import Test"}).json()["id"]

        res = client.post(
            f"/api/projects/{pid}/import-track",
            json={"track_id": library["id"], "track_name": "Imported"},
        )
        assert res.status_code == 200, res.text
        detail = res.json()
        assert len(detail["tracks"]) == 1
        track = detail["tracks"][0]
        assert track["name"] == "Imported"
        assert len(track["clips"]) == 1
        clip = track["clips"][0]
        assert clip["source"] == f"outputs/project_assets/{pid}/{src.name}"
        assert clip["start_sec"] == 0.0
        assert clip["offset_sec"] == 0.0
        assert abs(clip["duration_sec"] - 2.0) < 1e-6

        copied = out_dir / "project_assets" / pid / src.name
        assert copied.is_file()
        original, sr_a = sf.read(str(src))
        duplicate, sr_b = sf.read(str(copied))
        assert sr_a == sr_b == 48000
        assert np.array_equal(original, duplicate)

        # A second import gets a unique filename instead of overwriting.
        client.post(f"/api/projects/{pid}/import-track", json={"track_id": library["id"]})
        names = sorted(p.name for p in (out_dir / "project_assets" / pid).iterdir())
        assert names == [src.name, f"{src.stem}_1{src.suffix}"]

        # Asset reservation is atomic: concurrent callers never share a path.
        from concurrent.futures import ThreadPoolExecutor

        from backend import studio_service

        race_dir = tmp_path / "race_assets"
        with ThreadPoolExecutor(max_workers=8) as pool:
            reserved = list(pool.map(lambda _: studio_service.unique_asset_path(race_dir, "same.wav"), range(8)))
        assert len(set(reserved)) == 8
        assert all(p.is_file() for p in reserved)

        assert client.post("/api/projects/nope/import-track", json={"track_id": library["id"]}).status_code == 404
        assert client.post(f"/api/projects/{pid}/import-track", json={"track_id": "missing"}).status_code == 404


def test_studio_mixdown_samples_gains_fades(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Mix"}).json()["id"]
        tid = client.post(f"/api/projects/{pid}/tracks", json={"name": "Audio"}).json()["id"]

        for name, data in (
            ("a.wav", np.full((24000, 2), 1.0, dtype=np.float32)),
            ("b.wav", np.full((12000, 2), 0.4, dtype=np.float32)),
            ("c.wav", np.full((48000, 2), 1.0, dtype=np.float32)),
        ):
            _write_asset(out_dir, pid, name, data)

        for name, start, gain, fade_in, fade_out, duration in (
            ("a.wav", 1.0, 0.5, 0.0, 0.0, 0.5),
            ("b.wav", 0.0, 1.0, 0.0, 0.0, 0.25),
            ("c.wav", 2.0, 1.0, 0.5, 0.5, 1.0),
        ):
            res = client.post(
                f"/api/projects/{pid}/tracks/{tid}/clips",
                json={
                    "source": f"outputs/project_assets/{pid}/{name}",
                    "start_sec": start,
                    "duration_sec": duration,
                    "gain": gain,
                    "fade_in": fade_in,
                    "fade_out": fade_out,
                },
            )
            assert res.status_code == 200, res.text

        res = client.post(f"/api/projects/{pid}/export", json={})
        assert res.status_code == 200, res.text
        exported = res.json()
        assert exported["sample_rate"] == 48000
        assert exported["channels"] == 2
        assert abs(exported["duration"] - 3.0) < 1e-6
        assert exported["url"] == f"/outputs/{exported['filename']}"
        assert exported["size_mb"] >= 0

        data, sr = sf.read(str(out_dir / exported["filename"]), always_2d=True)
        assert sr == 48000
        assert data.shape == (144000, 2)

        def at(sec: float) -> float:
            return float(np.mean(data[int(round(sec * 48000))]))

        assert abs(at(0.1) - 0.4) < 1e-3       # clip B window
        assert abs(at(0.5)) < 1e-3              # silence between B and A
        assert abs(at(1.25) - 0.5) < 1e-3       # clip A with gain 0.5
        assert abs(at(1.75)) < 1e-3             # after clip A
        assert abs(at(2.05) - 0.1) < 5e-3       # fade-in ramp
        assert abs(at(2.25) - 0.5) < 5e-3       # fade-in complete
        assert abs(at(2.5) - 1.0) < 5e-3        # between fades
        assert abs(at(2.75) - 0.5) < 5e-3       # fade-out ramp
        assert abs(at(2.95) - 0.1) < 5e-3       # fade-out tail
        assert abs(at(2.999)) < 5e-3            # end of clip


def test_studio_mute_solo_and_pan(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={}).json()["id"]
        track_a = client.post(f"/api/projects/{pid}/tracks", json={"name": "A"}).json()["id"]
        track_b = client.post(f"/api/projects/{pid}/tracks", json={"name": "B"}).json()["id"]

        _write_asset(out_dir, pid, "a.wav", np.full((24000, 2), 0.5, dtype=np.float32))
        _write_asset(out_dir, pid, "b.wav", np.full((24000, 2), 0.25, dtype=np.float32))
        client.post(
            f"/api/projects/{pid}/tracks/{track_a}/clips",
            json={"source": f"outputs/project_assets/{pid}/a.wav", "duration_sec": 0.5},
        )
        client.post(
            f"/api/projects/{pid}/tracks/{track_b}/clips",
            json={"source": f"outputs/project_assets/{pid}/b.wav", "duration_sec": 0.5},
        )

        def export() -> np.ndarray:
            res = client.post(f"/api/projects/{pid}/export", json={})
            assert res.status_code == 200, res.text
            data, _ = sf.read(str(out_dir / res.json()["filename"]), always_2d=True)
            return data

        both = export()
        assert abs(float(both[1000, 0]) - 0.75) < 1e-3
        assert abs(float(both[1000, 1]) - 0.75) < 1e-3

        client.patch(f"/api/projects/{pid}/tracks/{track_b}", json={"muted": True})
        muted = export()
        assert abs(float(muted[1000, 0]) - 0.5) < 1e-3

        client.patch(f"/api/projects/{pid}/tracks/{track_b}", json={"muted": False, "soloed": True})
        soloed = export()
        assert abs(float(soloed[1000, 0]) - 0.25) < 1e-3

        client.patch(f"/api/projects/{pid}/tracks/{track_b}", json={"soloed": False})
        client.patch(f"/api/projects/{pid}/tracks/{track_a}", json={"pan": -0.8})
        panned = export()
        left = float(np.mean(np.abs(panned[:, 0])))
        right = float(np.mean(np.abs(panned[:, 1])))
        assert left > right * 1.5

        client.patch(f"/api/projects/{pid}/tracks/{track_a}", json={"pan": 0.9})
        panned_right = export()
        assert float(np.mean(np.abs(panned_right[:, 1]))) > float(np.mean(np.abs(panned_right[:, 0])))

        # Mute wins over solo: soloing a muted track must not silence the mix.
        client.patch(f"/api/projects/{pid}/tracks/{track_a}", json={"pan": 0.0})
        client.patch(f"/api/projects/{pid}/tracks/{track_b}", json={"soloed": True, "muted": True})
        mute_wins = export()
        assert abs(float(mute_wins[1000, 0]) - 0.5) < 1e-3
        assert abs(float(mute_wins[1000, 1]) - 0.5) < 1e-3


def test_studio_export_range_and_errors(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Range"}).json()["id"]

        # Empty project cannot be exported
        assert client.post(f"/api/projects/{pid}/export", json={}).status_code == 400

        tid = client.post(f"/api/projects/{pid}/tracks", json={}).json()["id"]
        _write_asset(out_dir, pid, "r.wav", np.full((96000, 2), 0.5, dtype=np.float32))
        client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": f"outputs/project_assets/{pid}/r.wav", "duration_sec": 2.0},
        )

        res = client.post(
            f"/api/projects/{pid}/export",
            json={"start_sec": 0.5, "end_sec": 1.5},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert abs(body["duration"] - 1.0) < 1e-6
        data, sr = sf.read(str(out_dir / body["filename"]), always_2d=True)
        assert sr == 48000
        assert data.shape == (48000, 2)
        assert abs(float(data.mean()) - 0.5) < 1e-3

        # The requested range is intersected with the project timeline.
        clamped = client.post(
            f"/api/projects/{pid}/export",
            json={"start_sec": 0.5, "end_sec": 100.0},
        )
        assert clamped.status_code == 200, clamped.text
        assert abs(clamped.json()["duration"] - 1.5) < 1e-6
        clamped_data, _ = sf.read(str(out_dir / clamped.json()["filename"]), always_2d=True)
        assert clamped_data.shape == (72000, 2)

        # Invalid ranges
        assert client.post(f"/api/projects/{pid}/export", json={"start_sec": 2.0, "end_sec": 1.0}).status_code == 400
        assert client.post(f"/api/projects/{pid}/export", json={"start_sec": -1.0}).status_code == 400
        assert client.post(f"/api/projects/{pid}/export", json={"end_sec": 0.0}).status_code == 400
        assert client.post(f"/api/projects/{pid}/export", json={"start_sec": 5.0}).status_code == 400

        # Requested span is capped to bound mixdown memory.
        assert client.post(
            f"/api/projects/{pid}/export", json={"start_sec": 0.0, "end_sec": 1800.5}
        ).status_code == 400

        # The body is optional and behaves like {}.
        no_body = client.post(f"/api/projects/{pid}/export")
        assert no_body.status_code == 200, no_body.text
        assert abs(no_body.json()["duration"] - 2.0) < 1e-6


def test_studio_clip_source_traversal_rejected(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={}).json()["id"]
        tid = client.post(f"/api/projects/{pid}/tracks", json={}).json()["id"]

        # Outside both OUTPUT_DIR and UPLOAD_DIR.
        outside = tmp_path / "outside.wav"
        sf.write(str(outside), np.zeros((1000, 2), dtype=np.float32), 48000)

        for source in (
            "../outside.wav",
            "outputs/../outside.wav",
            str(outside),
            "../../outside.wav",
        ):
            res = client.post(
                f"/api/projects/{pid}/tracks/{tid}/clips",
                json={"source": source, "duration_sec": 0.1},
            )
            assert res.status_code == 400, (source, res.text)

        # Another project's assets are isolated even though they live under outputs/.
        other = client.post("/api/projects", json={"name": "Other"}).json()["id"]
        other_asset = out_dir / "project_assets" / other / "theirs.wav"
        _write_asset(out_dir, other, "theirs.wav", np.zeros((1000, 2), dtype=np.float32))
        for source in (
            f"outputs/project_assets/{other}/theirs.wav",
            str(other_asset),
        ):
            res = client.post(
                f"/api/projects/{pid}/tracks/{tid}/clips",
                json={"source": source, "duration_sec": 0.1},
            )
            assert res.status_code == 400, (source, res.text)

        # Nothing escaped into the project.
        assert not (out_dir / "project_assets" / pid).exists()


def test_studio_delete_project_removes_assets(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    src = out_dir / "to_import.wav"
    sf.write(str(src), np.zeros((24000, 2), dtype=np.float32), 48000)
    with TestClient(app) as client:
        library = next(t for t in client.get("/api/tracks").json() if t["filename"] == src.name)
        pid = client.post("/api/projects", json={"name": "Delete Me"}).json()["id"]
        client.post(f"/api/projects/{pid}/import-track", json={"track_id": library["id"]})

        assets = out_dir / "project_assets" / pid
        assert assets.is_dir()
        assert any(assets.iterdir())

        res = client.delete(f"/api/projects/{pid}")
        assert res.status_code == 200
        assert res.json() == {"deleted": True, "id": pid}
        assert not assets.exists()
        assert client.get(f"/api/projects/{pid}").status_code == 404
        assert client.delete(f"/api/projects/{pid}").status_code == 404


def test_studio_uploaded_audio_becomes_clip(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        wav = tmp_path / "upload_me.wav"
        sf.write(str(wav), np.full((24000, 2), 0.6, dtype=np.float32), 48000, subtype="FLOAT")
        up = client.post(
            "/api/upload-audio",
            files={"file": ("upload_me.wav", wav.read_bytes(), "audio/wav")},
        )
        assert up.status_code == 200, up.text
        uploaded = up.json()
        uploaded_path = Path(uploaded["path"])
        assert uploaded_path.is_file()
        assert uploaded_path.resolve().is_relative_to((tmp_path / "uploads").resolve())

        pid = client.post("/api/projects", json={"name": "Upload"}).json()["id"]
        tid = client.post(f"/api/projects/{pid}/tracks", json={}).json()["id"]

        res = client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": uploaded["path"]},
        )
        assert res.status_code == 200, res.text
        clip = res.json()
        assert clip["source"].startswith(f"outputs/project_assets/{pid}/")
        asset = out_dir / "project_assets" / pid / Path(clip["source"]).name
        assert asset.is_file()
        assert abs(clip["duration_sec"] - 0.5) < 1e-6

        mix = client.post(f"/api/projects/{pid}/export", json={})
        assert mix.status_code == 200, mix.text
        data, sr = sf.read(str(out_dir / mix.json()["filename"]), always_2d=True)
        assert sr == 48000
        assert abs(float(data[1000, 0]) - 0.6) < 1e-3

        # A file sitting in the outputs root is importable too.
        loose = out_dir / "loose.wav"
        sf.write(str(loose), np.full((4800, 2), 0.2, dtype=np.float32), 48000, subtype="FLOAT")
        res2 = client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": str(loose), "start_sec": 1.0},
        )
        assert res2.status_code == 200, res2.text
        assert res2.json()["source"].startswith(f"outputs/project_assets/{pid}/")


def test_studio_rejects_non_finite_and_oversized_numbers(tmp_path: Path):
    import json

    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={}).json()["id"]
        tid = client.post(f"/api/projects/{pid}/tracks", json={}).json()["id"]
        source = _write_asset(out_dir, pid, "x.wav", np.zeros((1000, 2), dtype=np.float32))

        def raw(method: str, url: str, payload: dict):
            return client.request(
                method,
                url,
                content=json.dumps(payload, allow_nan=True),
                headers={"Content-Type": "application/json"},
            )

        for bad in (float("nan"), float("inf"), float("-inf")):
            cases = (
                ("post", "/api/projects", {"bpm": bad}),
                ("patch", f"/api/projects/{pid}", {"master_gain": bad}),
                ("patch", f"/api/projects/{pid}/tracks/{tid}", {"volume": bad}),
                ("patch", f"/api/projects/{pid}/tracks/{tid}", {"pan": bad}),
                ("post", f"/api/projects/{pid}/tracks/{tid}/clips",
                 {"source": source, "start_sec": bad, "duration_sec": 0.1}),
                ("post", f"/api/projects/{pid}/tracks/{tid}/clips",
                 {"source": source, "duration_sec": bad}),
                ("post", f"/api/projects/{pid}/tracks/{tid}/clips",
                 {"source": source, "duration_sec": 0.1, "gain": bad}),
                ("post", f"/api/projects/{pid}/tracks/{tid}/clips",
                 {"source": source, "duration_sec": 0.1, "fade_in": bad}),
                ("post", f"/api/projects/{pid}/export", {"start_sec": bad}),
                ("post", f"/api/projects/{pid}/export", {"end_sec": bad}),
            )
            for method, url, payload in cases:
                res = raw(method, url, payload)
                assert res.status_code in (400, 422), (bad, url, res.status_code, res.text)

        # Oversized timeline values are rejected before any big allocation.
        assert raw("post", f"/api/projects/{pid}/tracks/{tid}/clips",
                   {"source": source, "start_sec": 3600.5, "duration_sec": 0.1}).status_code == 400
        assert raw("post", f"/api/projects/{pid}/tracks/{tid}/clips",
                   {"source": source, "offset_sec": 3600.5, "duration_sec": 0.1}).status_code == 400
        assert raw("post", f"/api/projects/{pid}/tracks/{tid}/clips",
                   {"source": source, "duration_sec": 1800.5}).status_code == 400
        assert raw("post", f"/api/projects/{pid}/export", {"end_sec": 3600.5}).status_code == 400
        assert raw("post", f"/api/projects/{pid}/export", {"start_sec": -3600.0}).status_code == 400


def test_studio_track_columns_migration(tmp_path: Path):
    import sqlite3

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE project_tracks (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            name TEXT NOT NULL,
            kind TEXT DEFAULT 'audio',
            color TEXT DEFAULT '',
            volume REAL DEFAULT 1.0,
            pan REAL DEFAULT 0.0,
            muted INTEGER DEFAULT 0,
            soloed INTEGER DEFAULT 0,
            position INTEGER DEFAULT 0,
            created_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE project_clips (
            id TEXT PRIMARY KEY,
            track_id TEXT NOT NULL,
            source TEXT NOT NULL,
            start_sec REAL NOT NULL DEFAULT 0,
            offset_sec REAL NOT NULL DEFAULT 0,
            duration_sec REAL NOT NULL,
            gain REAL DEFAULT 1.0,
            fade_in REAL DEFAULT 0,
            fade_out REAL DEFAULT 0,
            created_at REAL NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()

    out_dir = tmp_path / "outputs"
    out_dir.mkdir()
    db.init_db(db_path=db_path, outputs_dir=out_dir)
    # Idempotent: a second init must not fail on existing columns.
    db.init_db(db_path=db_path, outputs_dir=out_dir)

    with db.get_conn(db_path) as migrated:
        track_columns = {row["name"] for row in migrated.execute("PRAGMA table_info(project_tracks)")}
        clip_columns = {row["name"] for row in migrated.execute("PRAGMA table_info(project_clips)")}
    assert {"effects_json", "notes_json", "synth_json", "automation_json"} <= track_columns
    assert {"loop", "reverse", "pitch_semitones"} <= clip_columns


def test_studio_track_midi_effects_roundtrip_and_validation(tmp_path: Path):
    import json

    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "MIDI"}).json()["id"]
        tid = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "Keys", "kind": "midi"}
        ).json()["id"]

        # New tracks expose parsed defaults.
        track = client.get(f"/api/projects/{pid}").json()["tracks"][0]
        assert track["effects"] == []
        assert track["notes"] == []
        assert track["synth"] == {}

        effects = [
            {"id": "fx-1", "type": "reverb", "enabled": True, "params": {"mix": 0.4, "decay": 1.5}},
            {"id": "fx-2", "type": "delay", "enabled": False, "params": {"time": 0.25}},
        ]
        notes = [
            {"id": "n-1", "midi": 60, "start": 0.0, "duration": 0.5, "velocity": 0.8},
            {"id": "n-2", "midi": 64, "start": 0.25, "duration": 0.5, "velocity": 0.6},
        ]
        synth = {"waveform": "triangle", "attack": 0.01, "sustain": 0.6, "preset": "keys"}
        res = client.patch(
            f"/api/projects/{pid}/tracks/{tid}",
            json={"effects": effects, "notes": notes, "synth": synth},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["effects"] == effects
        assert body["notes"] == notes
        assert body["synth"] == synth

        detail = client.get(f"/api/projects/{pid}").json()
        track = detail["tracks"][0]
        assert track["effects"] == effects
        assert track["notes"] == notes
        assert track["synth"] == synth
        assert abs(detail["duration"] - 0.75) < 1e-6  # second note ends at 0.75s

        def raw(payload: dict):
            return client.request(
                "patch",
                f"/api/projects/{pid}/tracks/{tid}",
                content=json.dumps(payload, allow_nan=True),
                headers={"Content-Type": "application/json"},
            )

        good_note = {"id": "n", "midi": 60, "start": 0.0, "duration": 1.0, "velocity": 0.5}
        bad_notes = [
            [{**good_note, "midi": 128}],
            [{**good_note, "midi": -1}],
            [{**good_note, "start": -1}],
            [{**good_note, "start": 3601}],
            [{**good_note, "duration": 0}],
            [{**good_note, "duration": 1801}],
            [{**good_note, "velocity": 1.5}],
            [{**good_note, "id": ""}],
            [{**good_note, "start": float("nan")}],
            [{**good_note, "velocity": float("inf")}],
            [good_note] * 2001,
        ]
        for bad in bad_notes:
            assert raw({"notes": bad}).status_code == 400, bad[:1]

        good_effect = {"id": "e", "type": "eq", "enabled": True, "params": {"low": 0.5}}
        bad_effects = [
            [{**good_effect, "enabled": "yes"}],
            [{**good_effect, "id": ""}],
            [{**good_effect, "type": ""}],
            [{**good_effect, "params": []}],
            [{**good_effect, "params": {"low": "loud"}}],
            [{**good_effect, "params": {"low": float("nan")}}],
            [good_effect] * 17,
        ]
        for bad in bad_effects:
            assert raw({"effects": bad}).status_code == 400, bad[:1]

        bad_synths = [
            {"waveform": ["sine"]},
            {"waveform": "noise"},
            {"attack": True},
            {"attack": float("nan")},
            {"attack": -1},
            {"release": 11},
            {"sustain": 2},
            {"gain": 1e9},
            {"k" * 200: 1},
            {"preset": "x" * 300},
            {f"k{i}": i for i in range(40)},
        ]
        for bad in bad_synths:
            assert raw({"synth": bad}).status_code == 400, bad


def test_studio_midi_export_renders_notes(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Synth"}).json()["id"]
        tid = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "Lead", "kind": "midi"}
        ).json()["id"]
        note = {"id": "n1", "midi": 69, "start": 0.5, "duration": 0.5, "velocity": 1.0}
        synth = {
            "waveform": "sine",
            "attack": 0.01,
            "decay": 0.05,
            "sustain": 0.8,
            "release": 0.1,
            "gain": 0.5,
        }
        res = client.patch(f"/api/projects/{pid}/tracks/{tid}", json={"notes": [note], "synth": synth})
        assert res.status_code == 200, res.text

        export = client.post(f"/api/projects/{pid}/export", json={})
        assert export.status_code == 200, export.text
        assert abs(export.json()["duration"] - 1.0) < 1e-6
        data, sr = sf.read(str(out_dir / export.json()["filename"]), always_2d=True)
        assert sr == 48000
        assert data.shape == (48000, 2)

        # Silent before the note, audible while it plays.
        assert float(np.max(np.abs(data[: int(0.49 * 48000)]))) < 1e-3
        window = data[int(0.6 * 48000): int(0.9 * 48000), 0]
        assert float(np.max(np.abs(window))) > 0.1

        # Dominant frequency is the A4 pitch (440 Hz).
        spectrum = np.abs(np.fft.rfft(window * np.hanning(window.shape[0])))
        freqs = np.fft.rfftfreq(window.shape[0], 1 / 48000)
        peak = float(freqs[int(np.argmax(spectrum))])
        assert abs(peak - 440.0) < 5.0

        # Muting the MIDI track silences the export.
        client.patch(f"/api/projects/{pid}/tracks/{tid}", json={"muted": True})
        muted = client.post(f"/api/projects/{pid}/export", json={}).json()
        muted_data, _ = sf.read(str(out_dir / muted["filename"]), always_2d=True)
        assert float(np.max(np.abs(muted_data))) < 1e-3

        # An empty MIDI track that is soloed yields silence, not a crash.
        client.patch(f"/api/projects/{pid}/tracks/{tid}", json={"muted": False})
        empty_id = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "Empty", "kind": "midi"}
        ).json()["id"]
        client.patch(f"/api/projects/{pid}/tracks/{empty_id}", json={"soloed": True})
        empty = client.post(f"/api/projects/{pid}/export", json={}).json()
        empty_data, _ = sf.read(str(out_dir / empty["filename"]), always_2d=True)
        assert empty_data.shape[0] == 48000
        assert float(np.max(np.abs(empty_data))) < 1e-3


def test_studio_clips_rejected_on_midi_tracks(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Kinds"}).json()["id"]
        midi_id = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "MIDI", "kind": "midi"}
        ).json()["id"]
        audio_id = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "Audio", "kind": "audio"}
        ).json()["id"]
        source = _write_asset(out_dir, pid, "k.wav", np.zeros((1000, 2), dtype=np.float32))

        # POST a clip directly onto a MIDI track.
        res = client.post(
            f"/api/projects/{pid}/tracks/{midi_id}/clips",
            json={"source": source, "duration_sec": 0.1},
        )
        assert res.status_code == 400

        # PATCH an existing audio clip onto a MIDI track.
        clip = client.post(
            f"/api/projects/{pid}/tracks/{audio_id}/clips",
            json={"source": source, "duration_sec": 0.1},
        ).json()
        moved = client.patch(f"/api/projects/{pid}/clips/{clip['id']}", json={"track_id": midi_id})
        assert moved.status_code == 400

        detail = client.get(f"/api/projects/{pid}").json()
        by_name = {track["name"]: track for track in detail["tracks"]}
        assert by_name["MIDI"]["clips"] == []
        assert len(by_name["Audio"]["clips"]) == 1


def test_studio_split_stems_endpoint(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Split Me"}).json()["id"]
        tid = client.post(f"/api/projects/{pid}/tracks", json={"name": "Full Mix"}).json()["id"]

        # No clip yet.
        assert client.post(f"/api/projects/{pid}/tracks/{tid}/split-stems", json={}).status_code == 400

        source = _write_asset(out_dir, pid, "mix.wav", np.full((24000, 2), 0.2, dtype=np.float32))
        clip = client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": source, "duration_sec": 0.5},
        ).json()
        asset_path = (out_dir / "project_assets" / pid / Path(clip["source"]).name).resolve()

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
        for stem, job in by_stem.items():
            payload = job["payload"]
            assert payload["ace_route"] == "extract"
            assert payload["ace_variant"] == "base_q8_0"
            assert payload["source_audio"] == str(asset_path)
            assert payload["seed"] == 7
            assert payload["engine_model"] == "ace_step"
            assert payload["steps"] == 8
            assert payload["guidance"] == 7.0
            assert payload["auto_guidance"] is True
            assert payload["mem_saver"] is True
            assert payload["title"] == f"Split Me · Full Mix · {stem}"

        default_res = client.post(f"/api/projects/{pid}/tracks/{tid}/split-stems", json={})
        assert default_res.status_code == 202
        assert default_res.json()["stems"] == ["vocals", "drums", "bass"]

        assert client.post(
            f"/api/projects/{pid}/tracks/{tid}/split-stems", json={"stems": ["kazoo"]}
        ).status_code == 400

        # Let the background extract jobs settle before the app shuts down.
        job_ids = {j["id"] for j in body["jobs"]} | {j["id"] for j in default_res.json()["jobs"]}
        for _ in range(200):
            current = {j["id"]: j for j in client.get("/api/jobs").json()}
            if all(
                current.get(jid, {}).get("status") in ("completed", "failed", "cancelled")
                for jid in job_ids
            ):
                break
            time.sleep(0.05)


def test_studio_automation_roundtrip_validation_and_mixdown(tmp_path: Path):
    import json

    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Automation"}).json()["id"]
        tid = client.post(f"/api/projects/{pid}/tracks", json={"name": "Auto"}).json()["id"]

        track = client.get(f"/api/projects/{pid}").json()["tracks"][0]
        assert track["automation"] == {"volume": [], "pan": []}

        automation = {
            "volume": [{"t": 0.0, "v": 0.5}, {"t": 2.0, "v": 1.5}],
            "pan": [{"t": 0.0, "v": -1.0}, {"t": 1.0, "v": 1.0}],
        }
        res = client.patch(f"/api/projects/{pid}/tracks/{tid}", json={"automation": automation})
        assert res.status_code == 200, res.text
        assert res.json()["automation"] == automation
        detail = client.get(f"/api/projects/{pid}").json()
        assert detail["tracks"][0]["automation"] == automation
        # Automation never extends project duration.
        assert detail["duration"] == 0.0
        late = {"volume": [{"t": 100.0, "v": 1.0}]}
        client.patch(f"/api/projects/{pid}/tracks/{tid}", json={"automation": late})
        assert client.get(f"/api/projects/{pid}").json()["duration"] == 0.0

        def raw(payload: dict):
            return client.request(
                "patch",
                f"/api/projects/{pid}/tracks/{tid}",
                content=json.dumps(payload, allow_nan=True),
                headers={"Content-Type": "application/json"},
            )

        bad_automation = [
            {"volume": [{"t": 1.0, "v": 1.0}, {"t": 0.5, "v": 1.0}]},
            {"volume": [{"t": -1.0, "v": 1.0}]},
            {"volume": [{"t": 0.0, "v": 3.0}]},
            {"pan": [{"t": 0.0, "v": 2.0}]},
            {"volume": [{"t": float("nan"), "v": 1.0}]},
            {"volume": [{"t": 0.0, "v": float("inf")}]},
            {"volume": [{"t": float(i), "v": 1.0} for i in range(501)]},
            {"tempo": [{"t": 0.0, "v": 1.0}]},
            {"volume": "loud"},
            {"volume": [1, 2]},
        ]
        for payload in bad_automation:
            res = raw({"automation": payload})
            assert res.status_code == 400, (payload, res.status_code, res.text)

        # The envelope is applied per sample during mixdown.
        source = _write_asset(out_dir, pid, "auto.wav", np.full((96000, 2), 1.0, dtype=np.float32))
        client.patch(
            f"/api/projects/{pid}/tracks/{tid}",
            json={"automation": {"volume": [{"t": 0.0, "v": 0.0}, {"t": 2.0, "v": 1.0}], "pan": []}},
        )
        client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": source, "duration_sec": 2.0},
        )
        exported = client.post(f"/api/projects/{pid}/export", json={}).json()
        data, _ = sf.read(str(out_dir / exported["filename"]), always_2d=True)
        assert abs(float(data[24000, 0]) - 0.25) < 0.01
        assert abs(float(data[72000, 0]) - 0.75) < 0.01

        # Mute still wins over automation.
        client.patch(f"/api/projects/{pid}/tracks/{tid}", json={"muted": True})
        muted = client.post(f"/api/projects/{pid}/export", json={}).json()
        muted_data, _ = sf.read(str(out_dir / muted["filename"]), always_2d=True)
        assert float(np.max(np.abs(muted_data))) < 1e-3


def test_studio_clip_loop_and_reverse(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Transforms"}).json()["id"]
        tid = client.post(f"/api/projects/{pid}/tracks", json={"name": "T"}).json()["id"]
        ramp = np.linspace(0.1, 0.9, 12000, dtype=np.float32)
        source = _write_asset(out_dir, pid, "ramp.wav", np.column_stack([ramp, ramp]))
        clip = client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": source, "duration_sec": 0.5},
        ).json()
        assert clip["loop"] is False
        assert clip["reverse"] is False

        def export() -> np.ndarray:
            res = client.post(f"/api/projects/{pid}/export", json={})
            assert res.status_code == 200, res.text
            data, _ = sf.read(str(out_dir / res.json()["filename"]), always_2d=True)
            return data[:, 0]

        plain = export()
        assert abs(float(plain[2400]) - 0.26) < 0.02
        assert abs(float(plain[14400])) < 1e-3  # 0.25s source, 0.5s clip: second half silent

        patched = client.patch(f"/api/projects/{pid}/clips/{clip['id']}", json={"loop": True}).json()
        assert patched["loop"] is True
        looped = export()
        assert abs(float(looped[2400]) - 0.26) < 0.02
        assert abs(float(looped[14400]) - 0.26) < 0.02  # second tile repeats the slice

        client.patch(f"/api/projects/{pid}/clips/{clip['id']}", json={"reverse": True})
        reversed_data = export()
        assert float(reversed_data[0]) > 0.85  # reversed ramp starts at its loudest
        assert float(reversed_data[11900]) < 0.15  # first tile ends at its quietest
        assert float(reversed_data[12000]) > 0.85  # looped tile restarts loud

        detail_clip = client.get(f"/api/projects/{pid}").json()["tracks"][0]["clips"][0]
        assert detail_clip["loop"] is True
        assert detail_clip["reverse"] is True


def test_studio_export_stems_mode(tmp_path: Path):
    import io
    import zipfile

    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Stems"}).json()["id"]
        audio_id = client.post(f"/api/projects/{pid}/tracks", json={"name": "One"}).json()["id"]
        midi_id = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "Two", "kind": "midi"}
        ).json()["id"]
        source = _write_asset(out_dir, pid, "one.wav", np.full((24000, 2), 0.5, dtype=np.float32))
        client.post(
            f"/api/projects/{pid}/tracks/{audio_id}/clips",
            json={"source": source, "duration_sec": 0.5},
        )
        client.patch(
            f"/api/projects/{pid}/tracks/{midi_id}",
            json={"notes": [{"id": "n", "midi": 69, "start": 0.0, "duration": 0.25, "velocity": 1.0}]},
        )
        # Master gain must not be baked into stems.
        client.patch(f"/api/projects/{pid}", json={"master_gain": 0.5})

        res = client.post(f"/api/projects/{pid}/export", json={"mode": "stems"})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["mode"] == "stems"
        assert body["filename"].endswith("_stems.zip")
        assert body["url"] == f"/outputs/{body['filename']}"
        assert body["files"] == ["01_One.wav", "02_Two.wav"]
        assert abs(body["duration"] - 0.5) < 1e-6

        with zipfile.ZipFile(out_dir / body["filename"]) as archive:
            assert archive.namelist() == body["files"]
            stem_one, sr = sf.read(io.BytesIO(archive.read("01_One.wav")), always_2d=True)
            stem_two, _ = sf.read(io.BytesIO(archive.read("02_Two.wav")), always_2d=True)
        assert sr == 48000
        assert abs(float(stem_one[1000, 0]) - 0.5) < 1e-3  # unmastered (master is 0.5)
        assert float(np.max(np.abs(stem_two))) > 0.05

        # Muted tracks become silent stems but stay in the archive.
        client.patch(f"/api/projects/{pid}/tracks/{midi_id}", json={"muted": True})
        muted = client.post(f"/api/projects/{pid}/export", json={"mode": "stems"}).json()
        with zipfile.ZipFile(out_dir / muted["filename"]) as archive:
            muted_two, _ = sf.read(io.BytesIO(archive.read("02_Two.wav")), always_2d=True)
        assert float(np.max(np.abs(muted_two))) < 1e-3

        # Ranges apply to stems too.
        ranged = client.post(
            f"/api/projects/{pid}/export",
            json={"mode": "stems", "start_sec": 0.25, "end_sec": 0.5},
        ).json()
        assert abs(ranged["duration"] - 0.25) < 1e-6
        with zipfile.ZipFile(out_dir / ranged["filename"]) as archive:
            ranged_one, _ = sf.read(io.BytesIO(archive.read("01_One.wav")), always_2d=True)
        assert ranged_one.shape[0] == 12000

        assert client.post(f"/api/projects/{pid}/export", json={"mode": "album"}).status_code == 400


def test_studio_midi_file_import_export(tmp_path: Path):
    from backend.midi_utils import MidiNote, parse_midi_bytes, write_midi_bytes

    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "MIDI IO", "bpm": 120}).json()["id"]
        midi_id = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "Keys", "kind": "midi"}
        ).json()["id"]
        audio_id = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "Audio", "kind": "audio"}
        ).json()["id"]

        midi_bytes = write_midi_bytes(
            [
                [
                    MidiNote(midi=60, start_sec=0.0, duration_sec=0.5, velocity=0.8),
                    MidiNote(midi=64, start_sec=0.5, duration_sec=0.25, velocity=0.6),
                ]
            ],
            bpm=120.0,
        )
        up = client.post(
            f"/api/projects/{pid}/tracks/{midi_id}/import-midi",
            files={"file": ("notes.mid", midi_bytes, "audio/midi")},
        )
        assert up.status_code == 200, up.text
        notes = up.json()["notes"]
        assert len(notes) == 2
        assert notes[0]["midi"] == 60
        assert abs(notes[0]["start"] - 0.0) < 1e-6
        assert abs(notes[0]["duration"] - 0.5) < 1e-3
        assert abs(notes[0]["velocity"] - 0.8) < 0.01
        assert notes[1]["midi"] == 64
        assert abs(notes[1]["start"] - 0.5) < 1e-3
        assert all(n["id"] for n in notes)

        # Importing appends to the existing notes.
        again = client.post(
            f"/api/projects/{pid}/tracks/{midi_id}/import-midi",
            files={"file": ("notes.midi", midi_bytes, "audio/midi")},
        )
        assert len(again.json()["notes"]) == 4

        exp = client.get(f"/api/projects/{pid}/tracks/{midi_id}/export-midi")
        assert exp.status_code == 200
        assert exp.headers["content-type"].startswith("audio/midi")
        assert "attachment" in exp.headers["content-disposition"]
        assert "Keys.mid" in exp.headers["content-disposition"]
        parsed = parse_midi_bytes(exp.content)
        assert abs(parsed.bpm - 120.0) < 1e-6
        exported = parsed.tracks[0]
        assert len(exported) == 4
        assert {note.midi for note in exported} == {60, 64}

        # Rejections: audio tracks, wrong extension, corrupt payload.
        assert client.post(
            f"/api/projects/{pid}/tracks/{audio_id}/import-midi",
            files={"file": ("x.mid", midi_bytes, "audio/midi")},
        ).status_code == 400
        assert client.get(f"/api/projects/{pid}/tracks/{audio_id}/export-midi").status_code == 400
        assert client.post(
            f"/api/projects/{pid}/tracks/{midi_id}/import-midi",
            files={"file": ("x.txt", midi_bytes, "text/plain")},
        ).status_code == 400
        assert client.post(
            f"/api/projects/{pid}/tracks/{midi_id}/import-midi",
            files={"file": ("x.mid", b"definitely not midi", "audio/midi")},
        ).status_code == 400


def test_studio_clip_pitch_semitones(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Pitch"}).json()["id"]
        tid = client.post(f"/api/projects/{pid}/tracks", json={"name": "Tone"}).json()["id"]
        sr = 48000
        t = np.arange(sr, dtype=np.float32) / sr
        tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
        source = _write_asset(out_dir, pid, "tone.wav", np.column_stack([tone, tone]))
        clip = client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": source, "duration_sec": 1.0},
        ).json()
        assert clip["pitch_semitones"] == 0.0

        def export() -> tuple[np.ndarray, int]:
            res = client.post(f"/api/projects/{pid}/export", json={})
            assert res.status_code == 200, res.text
            data, _ = sf.read(str(out_dir / res.json()["filename"]), always_2d=True)
            return data[:, 0], data.shape[0]

        def peak(data: np.ndarray) -> float:
            window = data[:24000]
            spectrum = np.abs(np.fft.rfft(window * np.hanning(window.shape[0])))
            freqs = np.fft.rfftfreq(window.shape[0], 1 / sr)
            return float(freqs[int(np.argmax(spectrum))])

        base, length = export()
        assert abs(peak(base) - 440.0) < 5.0
        assert length == sr

        patched = client.patch(
            f"/api/projects/{pid}/clips/{clip['id']}", json={"pitch_semitones": 12}
        ).json()
        assert patched["pitch_semitones"] == 12.0
        octave, length = export()
        assert abs(peak(octave) - 880.0) < 10.0
        assert length == sr  # duration preserved

        assert client.patch(
            f"/api/projects/{pid}/clips/{clip['id']}", json={"pitch_semitones": 25}
        ).status_code == 400
        assert client.patch(
            f"/api/projects/{pid}/clips/{clip['id']}", json={"pitch_semitones": -25}
        ).status_code == 400

        # Reverse composes with the pitch resample.
        client.patch(f"/api/projects/{pid}/clips/{clip['id']}", json={"reverse": True})
        reversed_data, _ = export()
        assert abs(peak(reversed_data) - 880.0) < 10.0

        # Loop fills the clip when the pitched slice runs out of source.
        client.patch(f"/api/projects/{pid}/tracks/{tid}", json={"muted": True})
        short_tone = tone[:12000]
        short = _write_asset(out_dir, pid, "short.wav", np.column_stack([short_tone, short_tone]))
        tid2 = client.post(f"/api/projects/{pid}/tracks", json={"name": "Short"}).json()["id"]
        clip2 = client.post(
            f"/api/projects/{pid}/tracks/{tid2}/clips",
            json={"source": short, "duration_sec": 0.5},
        ).json()
        client.patch(f"/api/projects/{pid}/clips/{clip2['id']}", json={"pitch_semitones": 12})
        unlooped, _ = export()
        assert float(np.max(np.abs(unlooped[14400:24000]))) < 1e-3
        client.patch(f"/api/projects/{pid}/clips/{clip2['id']}", json={"loop": True})
        looped, _ = export()
        assert float(np.max(np.abs(looped[14400:24000]))) > 0.05


def test_studio_duplicate_project(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Original", "bpm": 96}).json()["id"]
        tid = client.post(f"/api/projects/{pid}/tracks", json={"name": "Audio"}).json()["id"]
        midi_tid = client.post(
            f"/api/projects/{pid}/tracks", json={"name": "Keys", "kind": "midi"}
        ).json()["id"]

        source = _write_asset(out_dir, pid, "dup.wav", np.full((24000, 2), 0.4, dtype=np.float32))
        clip = client.post(
            f"/api/projects/{pid}/tracks/{tid}/clips",
            json={"source": source, "duration_sec": 0.5},
        ).json()
        client.patch(
            f"/api/projects/{pid}/clips/{clip['id']}",
            json={"loop": True, "reverse": True, "pitch_semitones": 7},
        )
        effects = [{"id": "fx", "type": "delay", "enabled": True, "params": {"time": 0.2}}]
        automation = {"volume": [{"t": 0.0, "v": 0.5}], "pan": [{"t": 0.0, "v": 0.25}]}
        notes = [{"id": "n1", "midi": 62, "start": 0.0, "duration": 0.5, "velocity": 0.9}]
        synth = {"waveform": "square", "gain": 0.4}
        client.patch(
            f"/api/projects/{pid}/tracks/{tid}",
            json={"effects": effects, "automation": automation},
        )
        client.patch(
            f"/api/projects/{pid}/tracks/{midi_tid}",
            json={"notes": notes, "synth": synth},
        )

        res = client.post(f"/api/projects/{pid}/duplicate", json={"name": "Copy"})
        assert res.status_code == 201, res.text
        dup = res.json()
        new_id = dup["id"]
        assert new_id != pid
        assert dup["name"] == "Copy"
        assert dup["bpm"] == 96.0
        assert len(dup["tracks"]) == 2
        by_name = {track["name"]: track for track in dup["tracks"]}
        assert by_name["Audio"]["effects"] == effects
        assert by_name["Audio"]["automation"] == automation
        assert by_name["Keys"]["notes"] == notes
        assert by_name["Keys"]["synth"] == synth
        dup_clip = by_name["Audio"]["clips"][0]
        assert dup_clip["loop"] is True
        assert dup_clip["reverse"] is True
        assert dup_clip["pitch_semitones"] == 7.0
        assert dup_clip["source"].startswith(f"outputs/project_assets/{new_id}/")
        assert (out_dir / "project_assets" / new_id / Path(dup_clip["source"]).name).is_file()

        # Independence: editing/deleting the copy leaves the original intact.
        client.patch(
            f"/api/projects/{new_id}/tracks/{by_name['Keys']['id']}", json={"notes": []}
        )
        assert client.delete(f"/api/projects/{new_id}").status_code == 200
        original = client.get(f"/api/projects/{pid}").json()
        original_by_name = {track["name"]: track for track in original["tracks"]}
        assert original_by_name["Keys"]["notes"] == notes
        assert original_by_name["Audio"]["clips"][0]["source"] == source
        assert (out_dir / "project_assets" / pid / Path(source).name).is_file()
        assert not (out_dir / "project_assets" / new_id).exists()


def test_studio_automation_lane_merge(tmp_path: Path):
    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "Merge"}).json()["id"]
        tid = client.post(f"/api/projects/{pid}/tracks", json={"name": "T"}).json()["id"]
        client.patch(
            f"/api/projects/{pid}/tracks/{tid}",
            json={"automation": {"volume": [{"t": 0.0, "v": 1.2}], "pan": [{"t": 0.0, "v": -0.5}]}},
        )

        merged = client.patch(
            f"/api/projects/{pid}/tracks/{tid}",
            json={"automation": {"volume": [{"t": 1.0, "v": 0.8}]}},
        ).json()
        assert merged["automation"]["volume"] == [{"t": 1.0, "v": 0.8}]
        assert merged["automation"]["pan"] == [{"t": 0.0, "v": -0.5}]

        merged2 = client.patch(
            f"/api/projects/{pid}/tracks/{tid}",
            json={"automation": {"pan": [{"t": 0.0, "v": 0.5}]}},
        ).json()
        assert merged2["automation"]["volume"] == [{"t": 1.0, "v": 0.8}]
        assert merged2["automation"]["pan"] == [{"t": 0.0, "v": 0.5}]

        # An explicit empty list still clears that lane.
        cleared = client.patch(
            f"/api/projects/{pid}/tracks/{tid}",
            json={"automation": {"volume": []}},
        ).json()
        assert cleared["automation"]["volume"] == []
        assert cleared["automation"]["pan"] == [{"t": 0.0, "v": 0.5}]


def test_studio_midi_upload_cap(tmp_path: Path, monkeypatch):
    import backend.routes.studio as studio_route

    app, out_dir = _make_studio_app(tmp_path)
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={}).json()["id"]
        tid = client.post(
            f"/api/projects/{pid}/tracks", json={"kind": "midi"}
        ).json()["id"]
        monkeypatch.setattr(studio_route, "MAX_MIDI_FILE_BYTES", 16)
        res = client.post(
            f"/api/projects/{pid}/tracks/{tid}/import-midi",
            files={"file": ("big.mid", b"MThd" + b"\x00" * 32, "audio/midi")},
        )
        assert res.status_code == 400
        assert "too large" in res.json()["detail"].lower()




