"""ACE-Step 1.5 LoRA/LoKR training environment, dataset builder, and runner."""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import soundfile as sf

from backend import db
from backend.audio_utils import SUPPORTED_UPLOAD_EXTENSIONS, convert_to_wav
from backend.config import DB_PATH, MODELS_DIR, OUTPUT_DIR, ROOT_DIR

TRAINING_DIR = ROOT_DIR / "training"
DATASETS_DIR = TRAINING_DIR / "datasets"
RUNS_DIR = TRAINING_DIR / "runs"
ADAPTERS_DIR = MODELS_DIR / "adapters"
ACESTEP_TRAIN_REPO = TRAINING_DIR / "ACE-Step-1.5"
HF_CHECKPOINTS_DIR = MODELS_DIR / "ACE-Step1.5-HF"

ACESTEP_REPO_URL = "https://github.com/ace-step/ACE-Step-1.5.git"
HF_MAIN_REPO = "ACE-Step/Ace-Step1.5"

HF_VARIANTS: dict[str, dict[str, Any]] = {
    "acestep-v15-xl-turbo": {
        "label": "XL Turbo (4B DiT)",
        "repo": "ACE-Step/acestep-v15-xl-turbo",
        "matches_gguf": "xl_turbo_q8dit",
        "shift": 3.0,
        "steps": 8,
    },
    "acestep-v15-xl-sft": {
        "label": "XL SFT (4B DiT)",
        "repo": "ACE-Step/acestep-v15-xl-sft",
        "matches_gguf": "xl_sft_q8dit",
        "shift": 1.0,
        "steps": 50,
    },
    "acestep-v15-xl-base": {
        "label": "XL Base (4B DiT)",
        "repo": "ACE-Step/acestep-v15-xl-base",
        "matches_gguf": None,
        "shift": 1.0,
        "steps": 50,
    },
    "acestep-v15-turbo": {
        "label": "Turbo (2B DiT)",
        "repo": HF_MAIN_REPO,
        "matches_gguf": "turbo_q8_0",
        "shift": 3.0,
        "steps": 8,
    },
    "acestep-v15-sft": {
        "label": "SFT (2B DiT)",
        "repo": "ACE-Step/acestep-v15-sft",
        "matches_gguf": None,
        "shift": 1.0,
        "steps": 50,
    },
    "acestep-v15-base": {
        "label": "Base (2B DiT)",
        "repo": "ACE-Step/acestep-v15-base",
        "matches_gguf": "base_q8_0",
        "shift": 1.0,
        "steps": 50,
    },
}

_WEIGHT_FILENAMES = (
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "diffusion_pytorch_model.safetensors",
    "diffusion_pytorch_model.safetensors.index.json",
)

_ADAPTER_WEIGHT_FILENAMES = (
    "adapter_model.safetensors",
    "adapter_model.bin",
    "lokr_weights.safetensors",
)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)
_EPOCH_STEP_LOSS_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+).*?Step\s+(\d+).*?Loss:\s*([0-9.eE+-]+)",
    re.IGNORECASE,
)
_EPOCH_DONE_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s+in\s+[0-9.]+s,\s*Loss:\s*([0-9.eE+-]+)",
    re.IGNORECASE,
)
_PASS_PROGRESS_RE = re.compile(r"\[Pass\s+([12])(?:/2)?\]\s*(.*)")

_runs_lock = threading.Lock()
_start_lock = threading.Lock()
_reconcile_lock = threading.Lock()
_runs: dict[str, dict[str, Any]] = {}
_reconciled_stale = False

_setup_lock = threading.Lock()
_setup_state: dict[str, Any] = {
    "status": "idle",
    "action": None,
    "variant": None,
    "step": "",
    "log_lines": [],
    "error": None,
    "started_at": None,
    "finished_at": None,
}


def ensure_training_dirs() -> None:
    """Create training, datasets, runs, adapters, and HF checkpoint directories."""
    for d in (DATASETS_DIR, RUNS_DIR, ADAPTERS_DIR, HF_CHECKPOINTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def sanitize_name(raw: str, fallback: str = "") -> str:
    """Sanitize a dataset or run identifier to safe single-segment characters."""
    cleaned = _SAFE_NAME_RE.sub("_", raw.strip()).strip("._ ")
    if cleaned.split(".")[0].upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned or fallback


def _safe_child(root: Path, name: str) -> Path:
    resolved_root = root.resolve()
    target = (resolved_root / name).resolve()
    if not target.is_relative_to(resolved_root) or target == resolved_root:
        raise ValueError(f"Unsafe path segment: {name}")
    return target


def _require_dataset_dir(name: str) -> tuple[str, Path]:
    clean = sanitize_name(name)
    if not clean:
        raise FileNotFoundError(f"Dataset '{name}' not found.")
    return clean, _safe_child(DATASETS_DIR, clean)


def _contains_weights(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    return any((model_dir / fname).is_file() for fname in _WEIGHT_FILENAMES)


def find_trainer_python(repo_dir: Path = ACESTEP_TRAIN_REPO) -> Optional[Path]:
    """Locate the Python executable inside the ACE-Step 1.5 training venv."""
    candidates = [
        repo_dir / ".venv" / "Scripts" / "python.exe",
        repo_dir / ".venv" / "bin" / "python",
        TRAINING_DIR / ".venv" / "Scripts" / "python.exe",
        TRAINING_DIR / ".venv" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _trainer_venv_ready(repo_dir: Path = ACESTEP_TRAIN_REPO) -> bool:
    py = find_trainer_python(repo_dir)
    if py is None:
        return False
    if (repo_dir / ".dk_trainer_ready").is_file():
        return True
    venv_root = py.parent.parent
    site_packages = [
        venv_root / "Lib" / "site-packages",
        *venv_root.glob("lib/python*/site-packages"),
    ]
    for sp in site_packages:
        if (sp / "peft").is_dir() and (sp / "lightning").is_dir():
            return True
    return False


def get_environment_status() -> dict[str, Any]:
    """Inspect local trainer repo, isolated Python venv, and downloaded HF checkpoints."""
    ensure_training_dirs()
    repo_installed = (ACESTEP_TRAIN_REPO / "train.py").is_file()
    trainer_py = find_trainer_python(ACESTEP_TRAIN_REPO)
    venv_ready = repo_installed and _trainer_venv_ready(ACESTEP_TRAIN_REPO)

    installed_variants = {
        vid: _contains_weights(HF_CHECKPOINTS_DIR / vid)
        for vid in HF_VARIANTS
    }
    has_vae = _contains_weights(HF_CHECKPOINTS_DIR / "vae")
    has_text_encoder = _contains_weights(HF_CHECKPOINTS_DIR / "Qwen3-Embedding-0.6B")

    with _setup_lock:
        setup_snap = {
            **{k: v for k, v in _setup_state.items() if k != "log_lines"},
            "log_lines": list(_setup_state["log_lines"][-120:]),
        }

    return {
        "repo_dir": str(ACESTEP_TRAIN_REPO),
        "repo_installed": repo_installed,
        "venv_ready": venv_ready,
        "python_path": str(trainer_py) if trainer_py else None,
        "git_available": shutil.which("git") is not None,
        "uv_available": shutil.which("uv") is not None,
        "checkpoints_dir": str(HF_CHECKPOINTS_DIR),
        "has_vae": has_vae,
        "has_text_encoder": has_text_encoder,
        "core_ready": has_vae and has_text_encoder,
        "installed_variants": installed_variants,
        "variants": [
            {
                "id": vid,
                "label": meta["label"],
                "matches_gguf": meta["matches_gguf"],
                "shift": meta["shift"],
                "steps": meta["steps"],
                "installed": installed_variants[vid],
            }
            for vid, meta in HF_VARIANTS.items()
        ],
        "setup_task": setup_snap,
    }


# ---------------------------------------------------------------------------
# Environment setup (clone + uv sync / HF checkpoint download)
# ---------------------------------------------------------------------------

def _append_setup_log(line: str) -> None:
    with _setup_lock:
        _setup_state["log_lines"].append(line)
        if len(_setup_state["log_lines"]) > 400:
            _setup_state["log_lines"] = _setup_state["log_lines"][-300:]


def _run_logged_cmd(cmd: list[str], cwd: Optional[Path] = None, env: Optional[dict[str, str]] = None) -> int:
    _append_setup_log(f"$ {' '.join(cmd)}")
    merged_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip()
        if line:
            _append_setup_log(line)
    return proc.wait()


def start_setup_task(action: str, variant: Optional[str] = None) -> dict[str, Any]:
    """Launch trainer installation or HF checkpoint download in background."""
    if action not in ("install_trainer", "download_checkpoint"):
        raise ValueError(f"Unsupported setup action: {action}")
    if action == "download_checkpoint":
        variant = variant or "acestep-v15-xl-turbo"
        if variant not in (*HF_VARIANTS.keys(), "core"):
            raise ValueError(f"Unsupported checkpoint variant: {variant}")

    with _setup_lock:
        if _setup_state["status"] == "running":
            raise RuntimeError("A setup or download task is already running.")
        _setup_state.update({
            "status": "running",
            "action": action,
            "variant": variant,
            "step": "Starting...",
            "log_lines": [],
            "error": None,
            "started_at": time.time(),
            "finished_at": None,
        })

    def _worker() -> None:
        try:
            if action == "install_trainer":
                _install_trainer_worker()
            else:
                assert variant is not None
                _download_checkpoint_worker(variant)
            with _setup_lock:
                _setup_state["status"] = "completed"
                _setup_state["step"] = "Complete"
                _setup_state["finished_at"] = time.time()
        except Exception as exc:
            _append_setup_log(f"[error] {exc}")
            with _setup_lock:
                _setup_state["status"] = "failed"
                _setup_state["step"] = "Failed"
                _setup_state["error"] = str(exc)
                _setup_state["finished_at"] = time.time()

    threading.Thread(target=_worker, daemon=True, name=f"setup-{action}").start()
    return get_environment_status()["setup_task"]


def _install_trainer_worker() -> None:
    ensure_training_dirs()
    git_exe = shutil.which("git")
    uv_exe = shutil.which("uv")
    if not git_exe:
        raise RuntimeError("git executable not found on PATH.")
    if not uv_exe:
        raise RuntimeError("uv executable not found on PATH (needed to create isolated ACE-Step 1.5 environment).")

    if not (ACESTEP_TRAIN_REPO / "train.py").is_file():
        with _setup_lock:
            _setup_state["step"] = "Cloning ACE-Step 1.5..."
        if ACESTEP_TRAIN_REPO.exists():
            shutil.rmtree(ACESTEP_TRAIN_REPO, ignore_errors=True)
        rc = _run_logged_cmd(
            [git_exe, "clone", "--depth", "1", ACESTEP_REPO_URL, str(ACESTEP_TRAIN_REPO)],
        )
        if rc != 0:
            raise RuntimeError(f"git clone failed with exit code {rc}")
    else:
        _append_setup_log(f"[setup] Repository already present at {ACESTEP_TRAIN_REPO}")

    with _setup_lock:
        _setup_state["step"] = "Installing ACE-Step 1.5 dependencies (uv sync)..."
    rc = _run_logged_cmd([uv_exe, "sync", "--no-dev"], cwd=ACESTEP_TRAIN_REPO)
    if rc != 0:
        raise RuntimeError(f"uv sync failed with exit code {rc}")

    py = find_trainer_python(ACESTEP_TRAIN_REPO)
    if py is None:
        raise RuntimeError("Trainer virtualenv Python was not created.")

    with _setup_lock:
        _setup_state["step"] = "Verifying peft / lightning / torch..."
    rc = _run_logged_cmd(
        [
            str(py),
            "-c",
            "import torch, transformers, diffusers, peft, lightning; "
            "print('verified torch=', torch.__version__, 'cuda=', torch.cuda.is_available())",
        ],
        cwd=ACESTEP_TRAIN_REPO,
    )
    if rc != 0:
        raise RuntimeError("Trainer dependency verification failed.")

    (ACESTEP_TRAIN_REPO / ".dk_trainer_ready").write_text("ok\n", encoding="utf-8")
    _append_setup_log("[setup] ACE-Step 1.5 trainer is ready.")


def _download_checkpoint_worker(variant: str) -> None:
    ensure_training_dirs()
    py = find_trainer_python(ACESTEP_TRAIN_REPO) or Path(sys.executable)

    has_vae = _contains_weights(HF_CHECKPOINTS_DIR / "vae")
    has_text = _contains_weights(HF_CHECKPOINTS_DIR / "Qwen3-Embedding-0.6B")

    def _hf_snapshot(repo_id: str, local_dir: Path, patterns: Optional[list[str]] = None) -> None:
        pat_code = repr(patterns) if patterns else "None"
        script = (
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id={repo_id!r}, local_dir={str(local_dir)!r}, "
            f"allow_patterns={pat_code}); print('done', {repo_id!r})"
        )
        rc = _run_logged_cmd([str(py), "-c", script])
        if rc != 0:
            raise RuntimeError(f"HuggingFace download of {repo_id} failed (exit {rc})")

    # Always ensure VAE + Qwen3-Embedding-0.6B exist first (from ACE-Step/Ace-Step1.5)
    core_patterns: list[str] = []
    if not has_vae:
        core_patterns.append("vae/*")
    if not has_text:
        core_patterns.append("Qwen3-Embedding-0.6B/*")
    if variant == "acestep-v15-turbo" and not _contains_weights(HF_CHECKPOINTS_DIR / "acestep-v15-turbo"):
        core_patterns.append("acestep-v15-turbo/*")

    if core_patterns:
        with _setup_lock:
            _setup_state["step"] = f"Downloading {', '.join(p.rstrip('/*') for p in core_patterns)}..."
        _hf_snapshot(HF_MAIN_REPO, HF_CHECKPOINTS_DIR, core_patterns)

    if variant not in ("core", "acestep-v15-turbo"):
        repo_id = HF_VARIANTS[variant]["repo"]
        target_dir = HF_CHECKPOINTS_DIR / variant
        with _setup_lock:
            _setup_state["step"] = f"Downloading {variant}..."
        _hf_snapshot(repo_id, target_dir)

    _append_setup_log(f"[setup] Checkpoint '{variant}' is ready under {HF_CHECKPOINTS_DIR}")


# ---------------------------------------------------------------------------
# Dataset builder (dataset.json + audio/ + tensors/)
# ---------------------------------------------------------------------------

def _dataset_json_path(ds_dir: Path) -> Path:
    return ds_dir / "dataset.json"


def _tensors_dir(ds_dir: Path) -> Path:
    return ds_dir / "tensors"


def _default_dataset_doc() -> dict[str, Any]:
    return {
        "metadata": {
            "custom_tag": "",
            "tag_position": "prepend",
            "genre_ratio": 0,
        },
        "samples": [],
    }


def _read_dataset_doc(ds_dir: Path) -> dict[str, Any]:
    path = _dataset_json_path(ds_dir)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return {**_default_dataset_doc(), "samples": [s for s in raw if isinstance(s, dict)]}
            if isinstance(raw, dict):
                raw_meta = raw.get("metadata")
                meta = {
                    **_default_dataset_doc()["metadata"],
                    **(raw_meta if isinstance(raw_meta, dict) else {}),
                }
                samples = raw.get("samples") if isinstance(raw.get("samples"), list) else []
                return {"metadata": meta, "samples": [s for s in samples if isinstance(s, dict)]}
        except Exception:
            pass
    return _default_dataset_doc()


def _write_companion_files(ds_dir: Path, sample: dict[str, Any]) -> None:
    stem = Path(sample["filename"]).stem
    caption = (sample.get("caption") or "").strip()
    lyrics = (sample.get("lyrics") or "").strip()
    caption_file = ds_dir / f"{stem}.caption.txt"
    lyrics_file = ds_dir / f"{stem}.lyrics.txt"
    if caption:
        caption_file.write_text(caption + "\n", encoding="utf-8")
    else:
        caption_file.unlink(missing_ok=True)
    if lyrics:
        lyrics_file.write_text(lyrics + "\n", encoding="utf-8")
    else:
        lyrics_file.unlink(missing_ok=True)


def _write_dataset_doc(ds_dir: Path, doc: dict[str, Any]) -> None:
    path = _dataset_json_path(ds_dir)
    tmp_path = ds_dir / "dataset.json.tmp"
    tmp_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)
    for sample in doc.get("samples", []):
        if sample.get("filename"):
            _write_companion_files(ds_dir, sample)


def _sync_loose_audio_into_doc(ds_dir: Path, doc: dict[str, Any]) -> bool:
    """Ensure any audio files dropped directly into ds_dir are indexed in dataset.json."""
    by_name = {s.get("filename"): s for s in doc["samples"] if s.get("filename")}
    changed = False
    for p in sorted(ds_dir.iterdir()):
        if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in SUPPORTED_UPLOAD_EXTENSIONS:
            continue
        if p.name in by_name:
            continue
        duration = 0.0
        try:
            duration = round(float(sf.info(str(p)).duration), 2)
        except Exception:
            pass
        stem = p.stem
        cap_file = ds_dir / f"{stem}.caption.txt"
        alt_cap = ds_dir / f"{stem}_prompt.txt"
        lyr_file = ds_dir / f"{stem}.lyrics.txt"
        alt_lyr = ds_dir / f"{stem}_lyrics.txt"
        caption = (
            cap_file.read_text(encoding="utf-8").strip()
            if cap_file.is_file()
            else alt_cap.read_text(encoding="utf-8").strip()
            if alt_cap.is_file()
            else stem.replace("_", " ").replace("-", " ")
        )
        lyrics = (
            lyr_file.read_text(encoding="utf-8").strip()
            if lyr_file.is_file()
            else alt_lyr.read_text(encoding="utf-8").strip()
            if alt_lyr.is_file()
            else "[Instrumental]"
        )
        doc["samples"].append({
            "filename": p.name,
            "audio_path": p.name,
            "caption": caption,
            "lyrics": lyrics,
            "genre": "",
            "bpm": None,
            "keyscale": "",
            "timesignature": "",
            "language": "en",
            "duration": duration,
            "is_instrumental": lyrics.strip().lower() == "[instrumental]",
        })
        changed = True
    return changed


def get_dataset_detail(name: str) -> dict[str, Any]:
    """Return full dataset metadata, sample list, and tensor cache count."""
    ensure_training_dirs()
    clean = sanitize_name(name)
    if not clean:
        return {"name": name, "exists": False, "tracks": 0, "samples": []}
    ds_dir = _safe_child(DATASETS_DIR, clean)
    if not ds_dir.is_dir():
        return {"name": clean, "exists": False, "tracks": 0, "samples": []}

    doc = _read_dataset_doc(ds_dir)
    if _sync_loose_audio_into_doc(ds_dir, doc):
        _write_dataset_doc(ds_dir, doc)

    t_dir = _tensors_dir(ds_dir)
    pt_stems = {p.stem for p in t_dir.glob("*.pt") if not p.name.endswith(".tmp.pt")} if t_dir.is_dir() else set()

    samples: list[dict[str, Any]] = []
    valid_samples: list[dict[str, Any]] = []
    for sample in doc["samples"]:
        fname = sample.get("filename", "")
        audio_path = ds_dir / (sample.get("audio_path") or fname)
        if not fname or not audio_path.is_file():
            continue
        stem = Path(fname).stem
        preprocessed = stem in pt_stems
        enriched = {
            **sample,
            "stem": stem,
            "preprocessed": preprocessed,
            "ready": bool((sample.get("caption") or "").strip() or sample.get("is_instrumental")),
        }
        samples.append(enriched)
        valid_samples.append(sample)

    if len(valid_samples) != len(doc["samples"]):
        remaining_stems = {Path(s.get("filename", "")).stem for s in valid_samples}
        for sample in doc["samples"]:
            fname = sample.get("filename", "")
            stem = Path(fname).stem if fname else ""
            if stem and stem not in remaining_stems:
                try:
                    (t_dir / f"{stem}.pt").unlink(missing_ok=True)
                except OSError:
                    pass
        doc["samples"] = valid_samples
        _write_dataset_doc(ds_dir, doc)

    preprocessed_count = sum(1 for s in samples if s["preprocessed"])
    return {
        "name": clean,
        "exists": True,
        "path": str(ds_dir),
        "tracks": len(samples),
        "preprocessed_count": preprocessed_count,
        "preprocessed": len(samples) > 0 and preprocessed_count == len(samples),
        "ready": len(samples) > 0 and all(s["ready"] for s in samples),
        "metadata": doc["metadata"],
        "samples": samples,
    }


def list_datasets() -> list[dict[str, Any]]:
    ensure_training_dirs()
    return [
        get_dataset_detail(d.name)
        for d in sorted(DATASETS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        if d.is_dir()
    ]


def create_dataset(name: str) -> dict[str, Any]:
    ensure_training_dirs()
    clean = sanitize_name(name)
    if not clean:
        raise ValueError("Dataset name is required.")
    ds_dir = _safe_child(DATASETS_DIR, clean)
    if ds_dir.exists():
        raise FileExistsError(f"Dataset '{clean}' already exists.")
    ds_dir.mkdir(parents=True)
    _write_dataset_doc(ds_dir, _default_dataset_doc())
    return get_dataset_detail(clean)


def update_dataset_metadata(name: str, patch: dict[str, Any]) -> dict[str, Any]:
    clean, ds_dir = _require_dataset_dir(name)
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Dataset '{clean}' not found.")
    doc = _read_dataset_doc(ds_dir)
    meta = doc["metadata"]
    if "custom_tag" in patch and patch["custom_tag"] is not None:
        meta["custom_tag"] = str(patch["custom_tag"]).strip()
    if "tag_position" in patch and patch["tag_position"] in ("prepend", "append", "replace"):
        meta["tag_position"] = patch["tag_position"]
    if "genre_ratio" in patch and patch["genre_ratio"] is not None:
        meta["genre_ratio"] = max(0, min(100, int(patch["genre_ratio"])))
    _write_dataset_doc(ds_dir, doc)
    return get_dataset_detail(clean)


def delete_dataset(name: str) -> None:
    clean, ds_dir = _require_dataset_dir(name)
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Dataset '{clean}' not found.")
    if any(r["status"] in ("queued", "preprocessing", "running") and r["dataset"] == clean for r in list_runs()):
        raise RuntimeError(f"Dataset '{clean}' is currently used by an active training run.")
    shutil.rmtree(ds_dir)


def _unique_wav_name(ds_dir: Path, raw_stem: str) -> str:
    stem = sanitize_name(raw_stem, "track")
    candidate = f"{stem}.wav"
    idx = 2
    while (ds_dir / candidate).exists():
        candidate = f"{stem}_{idx}.wav"
        idx += 1
    return candidate


def add_uploaded_audio_to_dataset(name: str, filename: str, payload: bytes) -> dict[str, Any]:
    """Normalize an uploaded audio file to WAV and append it to dataset.json."""
    clean, ds_dir = _require_dataset_dir(name)
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Dataset '{clean}' not found.")
    if not payload:
        raise ValueError("Uploaded file is empty.")

    orig = Path(filename or "audio.wav")
    ext = orig.suffix.lower()
    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise ValueError(f"Unsupported audio format '{ext or 'unknown'}'.")

    tmp_src = ds_dir / f".upload_{uuid.uuid4().hex[:8]}{ext}"
    target_name = _unique_wav_name(ds_dir, orig.stem)
    target_wav = ds_dir / target_name
    try:
        tmp_src.write_bytes(payload)
        meta = convert_to_wav(tmp_src, target_wav)
    finally:
        tmp_src.unlink(missing_ok=True)

    doc = _read_dataset_doc(ds_dir)
    caption = orig.stem.replace("_", " ").replace("-", " ").strip()
    doc["samples"].append({
        "filename": target_name,
        "audio_path": target_name,
        "caption": caption,
        "lyrics": "[Instrumental]",
        "genre": "",
        "bpm": None,
        "keyscale": "",
        "timesignature": "",
        "language": "en",
        "duration": meta.get("duration", 0),
        "is_instrumental": True,
    })
    _write_dataset_doc(ds_dir, doc)
    return get_dataset_detail(clean)


def import_library_tracks_to_dataset(
    name: str,
    track_ids: list[str],
    db_path: Path = DB_PATH,
    outputs_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Copy existing DK Studio library tracks (WAV + style + lyrics + metadata) into a dataset."""
    clean, ds_dir = _require_dataset_dir(name)
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Dataset '{clean}' not found.")
    if not track_ids:
        raise ValueError("Select at least one track to import.")

    doc = _read_dataset_doc(ds_dir)
    imported = 0
    for tid in track_ids:
        track = db.get_track(tid, db_path=db_path)
        if not track:
            continue
        src_wav = outputs_dir / track["filename"]
        if not src_wav.is_file():
            continue
        raw_stem = sanitize_name(track.get("title") or Path(track["filename"]).stem, "track")
        target_name = _unique_wav_name(ds_dir, raw_stem)
        shutil.copy2(src_wav, ds_dir / target_name)

        params = track.get("params") or {}
        lyrics = (track.get("lyrics") or "").strip() or "[Instrumental]"
        is_inst = lyrics.lower() == "[instrumental]"
        caption = (track.get("style") or track.get("title") or raw_stem).strip()
        doc["samples"].append({
            "filename": target_name,
            "audio_path": target_name,
            "caption": caption,
            "lyrics": lyrics,
            "genre": "",
            "bpm": params.get("bpm"),
            "keyscale": params.get("keyscale") or "",
            "timesignature": params.get("timesignature") or "",
            "language": params.get("language") or "en",
            "duration": round(float(track.get("duration") or 0), 2),
            "is_instrumental": is_inst,
        })
        imported += 1

    if imported == 0:
        raise ValueError("No valid tracks found to import.")
    _write_dataset_doc(ds_dir, doc)
    return get_dataset_detail(clean)


def update_dataset_sample(name: str, filename: str, patch: dict[str, Any]) -> dict[str, Any]:
    clean, ds_dir = _require_dataset_dir(name)
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Dataset '{clean}' not found.")

    doc = _read_dataset_doc(ds_dir)
    sample = next((s for s in doc["samples"] if s.get("filename") == filename), None)
    if sample is None:
        raise FileNotFoundError(f"Sample '{filename}' not found in dataset '{clean}'.")

    for field in ("caption", "lyrics", "genre", "keyscale", "timesignature", "language", "custom_tag"):
        if field in patch and patch[field] is not None:
            sample[field] = str(patch[field])
    if "bpm" in patch:
        sample["bpm"] = int(patch["bpm"]) if patch["bpm"] not in (None, "", 0) else None
    if "is_instrumental" in patch and patch["is_instrumental"] is not None:
        sample["is_instrumental"] = bool(patch["is_instrumental"])
        if sample["is_instrumental"] and not (sample.get("lyrics") or "").strip():
            sample["lyrics"] = "[Instrumental]"

    _write_dataset_doc(ds_dir, doc)
    # Invalidate cached .pt tensor for this sample since prompt/lyrics/meta changed
    pt_file = _tensors_dir(ds_dir) / f"{Path(filename).stem}.pt"
    pt_file.unlink(missing_ok=True)
    return get_dataset_detail(clean)


def delete_dataset_sample(name: str, filename: str) -> dict[str, Any]:
    clean, ds_dir = _require_dataset_dir(name)
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Dataset '{clean}' not found.")
    doc = _read_dataset_doc(ds_dir)
    before = len(doc["samples"])
    doc["samples"] = [s for s in doc["samples"] if s.get("filename") != filename]
    if len(doc["samples"]) == before:
        raise FileNotFoundError(f"Sample '{filename}' not found.")

    stem = Path(filename).stem
    for p in (
        ds_dir / filename,
        ds_dir / f"{stem}.caption.txt",
        ds_dir / f"{stem}.lyrics.txt",
        _tensors_dir(ds_dir) / f"{stem}.pt",
    ):
        try:
            if p.resolve().is_relative_to(ds_dir.resolve()):
                p.unlink(missing_ok=True)
        except Exception:
            pass
    _write_dataset_doc(ds_dir, doc)
    return get_dataset_detail(clean)


# ---------------------------------------------------------------------------
# Run persistence & adapter discovery
# ---------------------------------------------------------------------------

def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _save_run_meta(run: dict[str, Any]) -> None:
    run_dir = Path(run["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in run.items() if not k.startswith("_")}
    _write_json_atomic(run_dir / "meta.json", clean)


def _reconcile_stale_runs() -> None:
    global _reconciled_stale
    with _reconcile_lock:
        if _reconciled_stale:
            return
        _reconciled_stale = True
        ensure_training_dirs()
        for meta_file in RUNS_DIR.glob("*/meta.json"):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if meta.get("status") in ("queued", "preprocessing", "running"):
                    pid = meta.get("trainer_pid")
                    if isinstance(pid, int):
                        _terminate_orphaned_trainer(pid)
                    meta["status"] = "stopped"
                    meta["phase"] = "stopped"
                    meta["trainer_pid"] = None
                    meta["error"] = "Server restarted before training finished"
                    meta["finished_at"] = meta.get("finished_at") or time.time()
                    _write_json_atomic(meta_file, meta)
            except Exception:
                pass


def list_runs() -> list[dict[str, Any]]:
    _reconcile_stale_runs()
    ensure_training_dirs()
    by_id: dict[str, dict[str, Any]] = {}
    for meta_file in sorted(RUNS_DIR.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            by_id[meta["id"]] = meta
        except Exception:
            pass
    with _runs_lock:
        for rid, run in _runs.items():
            by_id[rid] = {k: v for k, v in run.items() if not k.startswith("_")}
    return sorted(by_id.values(), key=lambda r: float(r.get("created_at") or 0), reverse=True)


def get_run(run_id: str) -> Optional[dict[str, Any]]:
    _reconcile_stale_runs()
    with _runs_lock:
        if run_id in _runs:
            return {k: v for k, v in _runs[run_id].items() if not k.startswith("_")}
    meta_file = RUNS_DIR / sanitize_name(run_id) / "meta.json"
    if meta_file.is_file():
        try:
            return json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def is_training_active() -> bool:
    return any(r.get("status") in ("queued", "preprocessing", "running") for r in list_runs())


def _inspect_adapter_dir(adapter_dir: Path, label: str) -> Optional[dict[str, Any]]:
    weight_file = next((adapter_dir / fn for fn in _ADAPTER_WEIGHT_FILENAMES if (adapter_dir / fn).is_file()), None)
    if weight_file is None:
        return None
    kind = "lokr" if weight_file.name == "lokr_weights.safetensors" else "lora"
    rank = None
    alpha = None
    cfg_file = adapter_dir / "adapter_config.json"
    if cfg_file.is_file():
        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            rank = cfg.get("r")
            alpha = cfg.get("lora_alpha")
        except Exception:
            pass
    size_mb = round(weight_file.stat().st_size / (1024 * 1024), 2)
    return {
        "name": label,
        "path": str(adapter_dir),
        "weight_file": weight_file.name,
        "kind": kind,
        "rank": rank,
        "alpha": alpha,
        "size_mb": size_mb,
        "created_at": weight_file.stat().st_mtime,
        "ready": True,
    }


def list_adapters() -> list[dict[str, Any]]:
    """Discover all valid PEFT/LoKR/GGUF adapters under models/adapters/."""
    ensure_training_dirs()
    adapters: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    for entry in sorted(ADAPTERS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if entry.is_file() and entry.suffix.lower() in (".safetensors", ".gguf"):
            resolved = str(entry.resolve())
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                adapters.append({
                    "name": entry.stem,
                    "path": str(entry),
                    "weight_file": entry.name,
                    "kind": "gguf" if entry.suffix.lower() == ".gguf" else "lora",
                    "rank": None,
                    "alpha": None,
                    "size_mb": round(entry.stat().st_size / (1024 * 1024), 2),
                    "created_at": entry.stat().st_mtime,
                    "ready": True,
                })
        elif entry.is_dir():
            candidates = [
                (entry / "final", entry.name),
                (entry, entry.name),
            ]
            ckpt_dir = entry / "checkpoints"
            if ckpt_dir.is_dir():
                for ckpt in sorted(ckpt_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                    if ckpt.is_dir():
                        candidates.append((ckpt, f"{entry.name}/{ckpt.name}"))
            for cand_dir, label in candidates:
                if not cand_dir.is_dir():
                    continue
                resolved = str(cand_dir.resolve())
                if resolved in seen_paths:
                    continue
                info = _inspect_adapter_dir(cand_dir, label)
                if info is not None:
                    seen_paths.add(resolved)
                    adapters.append(info)
    return adapters


def delete_adapter(name: str) -> bool:
    label = (name or "").strip().strip("/")
    if not label:
        return False
    root = ADAPTERS_DIR.resolve()
    for adapter in list_adapters():
        if adapter["name"] != label:
            continue
        try:
            target = Path(adapter["path"]).resolve()
        except OSError:
            return False
        if not target.is_relative_to(root) or target == root:
            return False
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
        else:
            return False
        return True

    clean = sanitize_name(label)
    if not clean:
        return False
    target = _safe_child(ADAPTERS_DIR, clean)
    if target.is_dir():
        shutil.rmtree(target)
        return True
    if target.is_file():
        target.unlink()
        return True
    if len(Path(label).parts) == 1:
        for ext in (".safetensors", ".gguf"):
            candidate = ADAPTERS_DIR / f"{clean}{ext}"
            if candidate.is_file():
                candidate.unlink()
                return True
    return False


# ---------------------------------------------------------------------------
# Official ACE-Step 1.5 execution (preprocess + fixed LoRA/LoKR training)
# ---------------------------------------------------------------------------

def validate_run_prerequisites(dataset_name: str, checkpoint: str) -> dict[str, Any]:
    """Validate dataset, trainer environment, and HF checkpoint before starting training."""
    ds = get_dataset_detail(dataset_name)
    if not ds["exists"]:
        raise FileNotFoundError(f"Dataset '{dataset_name}' not found.")
    if ds["tracks"] == 0:
        raise ValueError("Dataset has no audio tracks. Upload audio or import from Library first.")
    if checkpoint not in HF_VARIANTS:
        raise ValueError(f"Unsupported checkpoint variant: {checkpoint}")

    env = get_environment_status()
    if not env["repo_installed"] or not env["venv_ready"]:
        raise RuntimeError(
            "ACE-Step 1.5 trainer is not installed yet. Click 'Install Trainer' in the Setup card first."
        )
    if not env["has_vae"] or not env["has_text_encoder"]:
        raise RuntimeError(
            "Core training weights (VAE + Qwen3-Embedding-0.6B) are missing. Click 'Download' in Setup first."
        )
    if not env["installed_variants"].get(checkpoint):
        raise RuntimeError(
            f"PyTorch checkpoint '{checkpoint}' is not downloaded yet. Download it in the Setup card first."
        )
    return ds


def _terminate_pid_tree(pid: int) -> None:
    """Terminate a process and its children by PID."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    _terminate_pid_tree(proc.pid)


def _pid_looks_like_trainer(pid: int) -> bool:
    """Return True when PID is alive and appears to be a Python process."""
    if pid <= 0 or pid == os.getpid():
        return False
    if os.name == "nt":
        try:
            res = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return False
        out = (res.stdout or "").strip().lower()
        if not out or "no tasks" in out:
            return False
        return out.split(",")[0].strip('"').startswith("python")
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    proc_cmdline = Path(f"/proc/{pid}/cmdline")
    if proc_cmdline.is_file():
        try:
            return "python" in proc_cmdline.read_bytes().decode("utf-8", "replace")
        except OSError:
            return True
    return True


def _terminate_orphaned_trainer(pid: int) -> None:
    """Kill a trainer orphaned by a previous server process, if the PID still looks like it."""
    if _pid_looks_like_trainer(pid):
        _terminate_pid_tree(pid)


def _stream_process(
    cmd: list[str],
    cwd: Path,
    on_line: Callable[[str], None],
    on_spawn: Optional[Callable[[subprocess.Popen[str]], None]] = None,
) -> int:
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
        "FORCE_COLOR": "0",
        "NO_COLOR": "1",
    }
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if on_spawn:
        on_spawn(proc)
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip()
        if line:
            on_line(line)
    return proc.wait()


def _build_preprocess_cmd(
    trainer_py: Path,
    train_py: Path,
    checkpoint_dir: Path,
    checkpoint: str,
    dataset_json: Path,
    tensors_dir: Path,
    max_duration: float,
) -> list[str]:
    """Build the ACE-Step preprocess argv; root flags must precede the subcommand."""
    return [
        str(trainer_py),
        str(train_py),
        "--plain",
        "fixed",
        "--preprocess",
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--model-variant",
        checkpoint,
        # The fixed subparser marks these required even on the preprocess path,
        # where train.py never reads them; point both at the tensor cache.
        "--dataset-dir",
        str(tensors_dir),
        "--output-dir",
        str(tensors_dir),
        "--dataset-json",
        str(dataset_json),
        "--tensor-output",
        str(tensors_dir),
        "--max-duration",
        str(float(max_duration)),
    ]


def _build_train_cmd(
    trainer_py: Path,
    train_py: Path,
    checkpoint_dir: Path,
    checkpoint: str,
    tensors_dir: Path,
    adapters_out: Path,
    params: dict[str, Any],
) -> list[str]:
    """Build the ACE-Step fixed-training argv; root flags must precede the subcommand."""
    adapter_type = params.get("adapter_type", "lora")
    target_modules = params.get("target_modules") or ["q_proj", "k_proj", "v_proj", "o_proj"]
    variant_meta = HF_VARIANTS[checkpoint]
    cmd = [
        str(trainer_py),
        str(train_py),
        "--yes",
        "--plain",
        "fixed",
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--model-variant",
        checkpoint,
        "--dataset-dir",
        str(tensors_dir),
        "--output-dir",
        str(adapters_out),
        "--adapter-type",
        adapter_type,
        "--lr",
        str(float(params.get("learning_rate", 1e-4))),
        "--batch-size",
        str(int(params.get("batch_size", 1))),
        "--gradient-accumulation",
        str(int(params.get("gradient_accumulation", 4))),
        "--epochs",
        str(int(params.get("epochs", 100))),
        "--warmup-steps",
        str(int(params.get("warmup_steps", 50))),
        "--save-every",
        str(int(params.get("save_every", 25))),
        "--optimizer-type",
        str(params.get("optimizer_type", "adamw")),
        "--scheduler-type",
        str(params.get("scheduler_type", "cosine")),
        "--shift",
        str(float(params.get("shift", variant_meta["shift"]))),
        "--num-inference-steps",
        str(int(params.get("num_inference_steps", variant_meta["steps"]))),
        "--cfg-ratio",
        str(float(params.get("cfg_ratio", 0.15))),
        "--seed",
        str(int(params.get("seed", 42))),
    ]

    if adapter_type == "lokr":
        cmd.extend([
            "--lokr-linear-dim", str(int(params.get("rank", 64))),
            "--lokr-linear-alpha", str(int(params.get("alpha", 128))),
            "--attention-type", str(params.get("attention_type", "both")),
            "--target-modules", *target_modules,
        ])
    else:
        cmd.extend([
            "--rank", str(int(params.get("rank", 64))),
            "--alpha", str(int(params.get("alpha", 128))),
            "--dropout", str(float(params.get("dropout", 0.1))),
            "--attention-type", str(params.get("attention_type", "both")),
            "--target-modules", *target_modules,
        ])

    if params.get("gradient_checkpointing", True):
        cmd.append("--gradient-checkpointing")
    else:
        cmd.append("--no-gradient-checkpointing")
    if params.get("offload_encoder", True):
        cmd.append("--offload-encoder")
    if params.get("resume_from"):
        cmd.extend(["--resume-from", str(params["resume_from"])])
    return cmd


def start_training_run(
    params: dict[str, Any],
    engine: Any,
    jobs_mgr: Any,
) -> dict[str, Any]:
    """Create and launch a real ACE-Step 1.5 LoRA/LoKR training run."""
    ensure_training_dirs()
    dataset_name = sanitize_name(params["dataset_name"])
    checkpoint = params["checkpoint"]
    ds = validate_run_prerequisites(dataset_name, checkpoint)

    with _start_lock:
        if is_training_active():
            raise RuntimeError("Another training run is already active.")

        run_id = uuid.uuid4().hex[:8]
        run_name = sanitize_name(params.get("run_name") or f"lora_{run_id}", f"lora_{run_id}")
        adapters_out = ADAPTERS_DIR / run_name
        if adapters_out.exists() and (not adapters_out.is_dir() or any(adapters_out.iterdir())):
            raise ValueError(
                f"Adapter output '{run_name}' already exists. Choose a different run name or delete it first."
            )
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        adapters_out.mkdir(parents=True, exist_ok=True)
        final_dir = adapters_out / "final"

        run: dict[str, Any] = {
            "id": run_id,
            "name": run_name,
            "status": "queued",
            "phase": "queued",
            "dataset": dataset_name,
            "checkpoint": checkpoint,
            "params": params,
            "output_dir": str(adapters_out),
            "output_adapter": str(final_dir),
            "run_dir": str(run_dir),
            "created_at": time.time(),
            "started_at": None,
            "finished_at": None,
            "epoch": 0,
            "max_epochs": int(params.get("epochs", 100)),
            "step": 0,
            "loss": None,
            "loss_history": [],
            "log_lines": [],
            "error": None,
            "_cancelled": False,
            "_proc": None,
        }
        with _runs_lock:
            _runs[run_id] = run
        _save_run_meta(run)

    thread = threading.Thread(
        target=_training_worker,
        args=(run_id, ds, params, run_dir, adapters_out, engine, jobs_mgr),
        daemon=True,
        name=f"train-{run_id}",
    )
    thread.start()
    return {k: v for k, v in run.items() if not k.startswith("_")}


def stop_training_run(run_id: str) -> Optional[dict[str, Any]]:
    proc: Optional[subprocess.Popen[str]] = None
    snapshot: Optional[dict[str, Any]] = None
    with _runs_lock:
        run = _runs.get(run_id)
        if run is not None:
            if run.get("status") not in ("queued", "preprocessing", "running"):
                return {k: v for k, v in run.items() if not k.startswith("_")}
            run["_cancelled"] = True
            proc = run.get("_proc")
            run["status"] = "stopped"
            run["phase"] = "stopped"
            run["finished_at"] = time.time()
            _save_run_meta(run)
            snapshot = {k: v for k, v in run.items() if not k.startswith("_")}
    if snapshot is None:
        run = get_run(run_id)
        if run and run.get("status") in ("queued", "preprocessing", "running"):
            run["status"] = "stopped"
            run["phase"] = "stopped"
            run["finished_at"] = time.time()
            meta_file = RUNS_DIR / sanitize_name(run_id) / "meta.json"
            _write_json_atomic(meta_file, run)
        return run
    if proc is not None:
        _terminate_process_tree(proc)
    return snapshot


def delete_training_run(run_id: str) -> bool:
    run = get_run(run_id)
    if not run:
        return False
    if run["status"] in ("queued", "preprocessing", "running"):
        raise RuntimeError("Stop the active training run before deleting it.")
    with _runs_lock:
        _runs.pop(run_id, None)
    runs_root = RUNS_DIR.resolve()
    try:
        run_dir = Path(run.get("run_dir") or "").resolve()
    except OSError:
        return False
    if not run_dir.is_relative_to(runs_root) or run_dir == runs_root:
        raise RuntimeError("Run directory is outside the training runs directory.")
    if run_dir.is_dir():
        shutil.rmtree(run_dir, ignore_errors=True)
    return True


def _training_worker(
    run_id: str,
    ds: dict[str, Any],
    params: dict[str, Any],
    run_dir: Path,
    adapters_out: Path,
    engine: Any,
    jobs_mgr: Any,
) -> None:
    log_file = run_dir / "train.log"
    ds_dir = Path(ds["path"])
    tensors_dir = _tensors_dir(ds_dir)
    dataset_json = _dataset_json_path(ds_dir)
    trainer_py = find_trainer_python(ACESTEP_TRAIN_REPO)
    train_py = ACESTEP_TRAIN_REPO / "train.py"

    def _log(msg: str) -> None:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        with _runs_lock:
            run = _runs.get(run_id)
            if run is not None:
                run["log_lines"].append(msg)
                if len(run["log_lines"]) > 500:
                    run["log_lines"] = run["log_lines"][-400:]

    def _update(patch: dict[str, Any]) -> None:
        with _runs_lock:
            run = _runs.get(run_id)
            if run is None or run.get("_cancelled"):
                return
            run.update(patch)
            _save_run_meta(run)

    def _is_cancelled() -> bool:
        with _runs_lock:
            run = _runs.get(run_id)
            return bool(run and run.get("_cancelled"))

    def _set_proc(proc: Optional[subprocess.Popen[str]]) -> None:
        cancelled = False
        with _runs_lock:
            run = _runs.get(run_id)
            if run is not None:
                run["_proc"] = proc
                run["trainer_pid"] = proc.pid if proc is not None else None
                cancelled = bool(run.get("_cancelled"))
                _save_run_meta(run)
        if proc is not None and cancelled:
            _terminate_process_tree(proc)

    def _publish_engine_phase(phase: str, detail: str) -> None:
        if engine is None or jobs_mgr is None:
            return
        engine.activity_phase = phase
        engine.activity_detail = detail
        jobs_mgr.broker.publish(
            "engine.status",
            {
                "ready": engine.ready,
                "error": engine.error,
                "message": engine.message,
                "engine_version": engine.engine_version,
                "gpu": engine.get_gpu_info(),
                "activity": engine.get_activity_snapshot(),
            },
        )

    gpu_lock = jobs_mgr.gpu_lock if jobs_mgr is not None else threading.Lock()
    variant = params["checkpoint"]

    try:
        _update({"started_at": time.time()})
        _log(f"[train] Acquiring GPU for ACE-Step 1.5 training ({variant})...")
        if trainer_py is None:
            raise RuntimeError("Trainer virtualenv Python was not found.")
        with gpu_lock:
            if _is_cancelled():
                return

            if engine is not None and hasattr(engine, "unload_models"):
                _log("[train] Unloading audio.cpp resident models from VRAM...")
                try:
                    engine.unload_models()
                except Exception as exc:
                    _log(f"[train] Note during unload: {exc}")

            _publish_engine_phase("training", f"Training LoRA ({params.get('run_name', run_id)})...")

            # Phase 1: Preprocessing (two-pass VAE + Qwen3 + DiT encoder -> .pt tensors)
            need_preprocess = bool(params.get("force_preprocess", False)) or not ds.get("preprocessed", False)
            if need_preprocess:
                _update({"status": "preprocessing", "phase": "preprocessing"})
                tensors_dir.mkdir(parents=True, exist_ok=True)
                _log(f"[preprocess] Encoding {ds['tracks']} audio file(s) -> {tensors_dir}")
                pre_cmd = _build_preprocess_cmd(
                    trainer_py=trainer_py,
                    train_py=train_py,
                    checkpoint_dir=HF_CHECKPOINTS_DIR,
                    checkpoint=variant,
                    dataset_json=dataset_json,
                    tensors_dir=tensors_dir,
                    max_duration=float(params.get("max_duration", 240.0)),
                )

                def _on_pre_line(line: str) -> None:
                    _log(line)
                    m = _PASS_PROGRESS_RE.search(line)
                    if m:
                        _update({"phase": f"preprocess pass {m.group(1)}/2"})

                rc = _stream_process(pre_cmd, ACESTEP_TRAIN_REPO, _on_pre_line, _set_proc)
                _set_proc(None)
                if _is_cancelled():
                    return
                if rc != 0:
                    raise RuntimeError(f"Preprocessing exited with code {rc}")
            else:
                _log(f"[preprocess] Reusing cached .pt tensors in {tensors_dir}")

            # Phase 2: Training (python train.py --yes --plain fixed ...)
            _update({"status": "running", "phase": "training"})
            final_dir = adapters_out / "final"
            if final_dir.exists():
                # Only weights written by this run may satisfy the completion check.
                shutil.rmtree(final_dir, ignore_errors=True)
            train_cmd = _build_train_cmd(
                trainer_py=trainer_py,
                train_py=train_py,
                checkpoint_dir=HF_CHECKPOINTS_DIR,
                checkpoint=variant,
                tensors_dir=tensors_dir,
                adapters_out=adapters_out,
                params=params,
            )

            _log(f"[train] Launching ACE-Step 1.5 fixed trainer...")

            def _on_train_line(line: str) -> None:
                _log(line)
                m = _EPOCH_STEP_LOSS_RE.search(line)
                if m:
                    ep, max_ep, step_n, loss_v = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
                    with _runs_lock:
                        run = _runs.get(run_id)
                        if run is not None and not run.get("_cancelled"):
                            run["epoch"] = ep
                            run["max_epochs"] = max_ep
                            run["step"] = step_n
                            run["loss"] = round(loss_v, 5)
                            hist = run.setdefault("loss_history", [])
                            hist.append({"step": step_n, "loss": round(loss_v, 5)})
                            if len(hist) > 200:
                                run["loss_history"] = hist[-200:]
                            _save_run_meta(run)
                    return

                me = _EPOCH_DONE_RE.search(line)
                if me:
                    ep, max_ep, loss_v = int(me.group(1)), int(me.group(2)), float(me.group(3))
                    _update({"epoch": ep, "max_epochs": max_ep, "loss": round(loss_v, 5)})

            rc = _stream_process(train_cmd, ACESTEP_TRAIN_REPO, _on_train_line, _set_proc)
            _set_proc(None)
            if _is_cancelled():
                return
            if rc != 0:
                raise RuntimeError(f"Training exited with code {rc}")

            final_dir = adapters_out / "final"
            if not any((final_dir / fn).is_file() for fn in _ADAPTER_WEIGHT_FILENAMES):
                raise RuntimeError(f"Training finished but no adapter weights were found in {final_dir}")

            _log(f"[train] Adapter saved and verified at {final_dir}")
            _update({
                "status": "completed",
                "phase": "done",
                "output_adapter": str(final_dir),
                "finished_at": time.time(),
            })
    except Exception as exc:
        if not _is_cancelled():
            _log(f"[train] ERROR: {exc}")
            _update({
                "status": "failed",
                "phase": "failed",
                "error": str(exc),
                "finished_at": time.time(),
            })
    finally:
        _set_proc(None)
        _publish_engine_phase("ready" if engine and engine.ready else "error", "Idle · Ready")


def start_preprocess_only(dataset_name: str, checkpoint: str, max_duration: float, engine: Any, jobs_mgr: Any) -> dict[str, Any]:
    """Run only Pass 1 + Pass 2 tensor preprocessing for a dataset."""
    ds = validate_run_prerequisites(sanitize_name(dataset_name), checkpoint)

    with _start_lock:
        if is_training_active():
            raise RuntimeError("A training or preprocessing task is already active.")

        run_id = f"prep_{uuid.uuid4().hex[:6]}"
        run_dir = RUNS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        ds_dir = Path(ds["path"])
        tensors_dir = _tensors_dir(ds_dir)
        tensors_dir.mkdir(parents=True, exist_ok=True)

        run: dict[str, Any] = {
            "id": run_id,
            "name": f"preprocess/{ds['name']}",
            "status": "preprocessing",
            "phase": "preprocessing",
            "dataset": ds["name"],
            "checkpoint": checkpoint,
            "params": {"checkpoint": checkpoint, "max_duration": max_duration, "preprocess_only": True},
            "output_dir": str(tensors_dir),
            "output_adapter": "",
            "run_dir": str(run_dir),
            "created_at": time.time(),
            "started_at": time.time(),
            "finished_at": None,
            "epoch": 0,
            "max_epochs": 1,
            "step": 0,
            "loss": None,
            "loss_history": [],
            "log_lines": [],
            "error": None,
            "_cancelled": False,
            "_proc": None,
        }
        with _runs_lock:
            _runs[run_id] = run
        _save_run_meta(run)

    def _worker() -> None:
        log_file = run_dir / "train.log"
        trainer_py = find_trainer_python(ACESTEP_TRAIN_REPO)
        train_py = ACESTEP_TRAIN_REPO / "train.py"

        def _log(msg: str) -> None:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(msg + "\n")
            with _runs_lock:
                run = _runs.get(run_id)
                if run is not None:
                    run["log_lines"].append(msg)
                    if len(run["log_lines"]) > 500:
                        run["log_lines"] = run["log_lines"][-400:]

        def _set_proc(proc: Optional[subprocess.Popen[str]]) -> None:
            cancelled = False
            with _runs_lock:
                run = _runs.get(run_id)
                if run is not None:
                    run["_proc"] = proc
                    run["trainer_pid"] = proc.pid if proc is not None else None
                    cancelled = bool(run.get("_cancelled"))
                    _save_run_meta(run)
            if proc is not None and cancelled:
                _terminate_process_tree(proc)

        def _is_cancelled() -> bool:
            with _runs_lock:
                run = _runs.get(run_id)
                return bool(run and run.get("_cancelled"))

        gpu_lock = jobs_mgr.gpu_lock if jobs_mgr is not None else threading.Lock()
        try:
            with gpu_lock:
                if _is_cancelled():
                    return
                if trainer_py is None or not train_py.is_file():
                    raise RuntimeError("ACE-Step 1.5 trainer is not installed.")
                if engine is not None and hasattr(engine, "unload_models"):
                    engine.unload_models()
                cmd = _build_preprocess_cmd(
                    trainer_py=trainer_py,
                    train_py=train_py,
                    checkpoint_dir=HF_CHECKPOINTS_DIR,
                    checkpoint=checkpoint,
                    dataset_json=_dataset_json_path(ds_dir),
                    tensors_dir=tensors_dir,
                    max_duration=float(max_duration),
                )
                rc = _stream_process(cmd, ACESTEP_TRAIN_REPO, _log, _set_proc)
                _set_proc(None)
                if _is_cancelled():
                    return
                if rc != 0:
                    raise RuntimeError(f"Preprocessing exited with code {rc}")
                with _runs_lock:
                    run = _runs.get(run_id)
                    if run is not None and not run.get("_cancelled"):
                        run.update({"status": "completed", "phase": "done", "epoch": 1, "finished_at": time.time()})
                        _save_run_meta(run)
        except Exception as exc:
            _log(f"[preprocess] ERROR: {exc}")
            with _runs_lock:
                run = _runs.get(run_id)
                if run is not None and not run.get("_cancelled"):
                    run.update({"status": "failed", "phase": "failed", "error": str(exc), "finished_at": time.time()})
                    _save_run_meta(run)
        finally:
            _set_proc(None)

    threading.Thread(target=_worker, daemon=True, name=f"prep-{run_id}").start()
    return {k: v for k, v in run.items() if not k.startswith("_")}
