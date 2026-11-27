"""Universal audio format conversion to model-supported PCM16 WAV."""
import hashlib
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import soundfile as sf

from backend.config import UPLOAD_DIR

SUPPORTED_UPLOAD_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac",
    ".wma", ".aiff", ".aif", ".webm", ".mp4", ".mka", ".caf",
}


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _is_standard_pcm_wav(path: Path) -> bool:
    if path.suffix.lower() != ".wav":
        return False
    try:
        info = sf.info(str(path))
        return info.format == "WAV" and info.subtype in ("PCM_16", "PCM_24", "PCM_32", "FLOAT")
    except Exception:
        return False


def convert_to_wav(src_path: Path, dest_wav: Path, target_sr: int = 48000) -> dict[str, Any]:
    """Convert any supported audio file into a PCM_16 WAV file at dest_wav."""
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    orig_ext = src_path.suffix.lower().lstrip(".") or "unknown"

    if _is_standard_pcm_wav(src_path):
        if src_path.resolve() != dest_wav.resolve():
            shutil.copy2(src_path, dest_wav)
        info = sf.info(str(dest_wav))
        return {
            "path": str(dest_wav),
            "filename": dest_wav.name,
            "original_format": orig_ext,
            "converted": False,
            "duration": round(float(info.duration), 2),
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
        }

    # Try libsndfile first (handles MP3, FLAC, OGG, AIFF, AU, non-PCM WAV, etc.)
    try:
        data, sr = sf.read(str(src_path), dtype="float32", always_2d=True)
        sf.write(str(dest_wav), data, sr, subtype="PCM_16", format="WAV")
        info = sf.info(str(dest_wav))
        return {
            "path": str(dest_wav),
            "filename": dest_wav.name,
            "original_format": orig_ext,
            "converted": True,
            "duration": round(float(info.duration), 2),
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
        }
    except Exception:
        pass

    # Fallback to ffmpeg (M4A, AAC, Opus, WebM, WMA, MP4, etc.)
    ffmpeg_exe = _find_ffmpeg()
    if not ffmpeg_exe:
        raise RuntimeError(
            f"Cannot decode '{src_path.name}'. Install ffmpeg or imageio-ffmpeg for .{orig_ext} support."
        )

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(target_sr),
        "-ac",
        "2",
        str(dest_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not dest_wav.is_file():
        err = (res.stderr or res.stdout or "ffmpeg conversion failed").strip()
        raise RuntimeError(f"Audio conversion failed for '{src_path.name}': {err}")

    info = sf.info(str(dest_wav))
    return {
        "path": str(dest_wav),
        "filename": dest_wav.name,
        "original_format": orig_ext,
        "converted": True,
        "duration": round(float(info.duration), 2),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
    }


def ensure_model_wav_path(raw_path: str, cache_dir: Path = UPLOAD_DIR) -> str:
    """Resolve a user-provided audio path and convert non-WAV inputs into cached PCM_16 WAVs."""
    cleaned = raw_path.strip()
    if not cleaned:
        return ""
    src = Path(cleaned)
    if not src.is_file():
        raise ValueError(f"Audio file not found: {cleaned}")
    if _is_standard_pcm_wav(src):
        return str(src.resolve())

    stat = src.stat()
    key = hashlib.sha256(f"{src.resolve()}:{stat.st_mtime_ns}:{stat.st_size}".encode()).hexdigest()[:12]
    dest = cache_dir / f"conv_{key}_{src.stem}.wav"
    if not dest.is_file():
        convert_to_wav(src, dest)
    return str(dest)


def save_and_convert_upload(original_name: str, payload: bytes, upload_dir: Path = UPLOAD_DIR) -> dict[str, Any]:
    """Save an uploaded audio file and normalize it to a model-ready WAV."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_orig = Path(original_name or "audio.wav").name
    ext = Path(safe_orig).suffix.lower() or ".wav"
    if ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise ValueError(f"Unsupported audio format '{ext}'. Supported: MP3, WAV, FLAC, OGG, M4A, AAC, Opus, WebM.")

    stamp = int(time.time() * 1000)
    safe_stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(safe_orig).stem) or "audio"
    raw_dest = upload_dir / f"{stamp}_{safe_stem}{ext}"
    wav_dest = upload_dir / f"{stamp}_{safe_stem}.wav"

    raw_dest.write_bytes(payload)
    try:
        result = convert_to_wav(raw_dest, wav_dest)
    finally:
        if raw_dest != wav_dest and raw_dest.is_file():
            try:
                raw_dest.unlink()
            except OSError:
                pass
    return result
