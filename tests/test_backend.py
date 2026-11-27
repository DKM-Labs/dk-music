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


