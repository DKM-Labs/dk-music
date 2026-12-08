"""DK Studio project assets and mixdown engine.

Clips reference audio through repo-style POSIX paths such as
``outputs/project_assets/<project_id>/clip.wav``. Every source is resolved
against the project's own asset directory so a clip can never read (or an
export write) outside it.

MIDI tracks (``kind == "midi"``) are rendered with a small NumPy subtractive
synth (oscillator + ADSR + velocity, polyphonic sum). Track effects stored in
``effects_json`` are playback-only and are NOT applied to the exported mixdown.
"""
import math
import os
import shutil
import tempfile
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Optional

import numpy as np
import soundfile as sf

from backend.db import project_duration

TARGET_SAMPLE_RATE = 48000
TARGET_CHANNELS = 2
ASSETS_DIRNAME = "project_assets"
SOURCE_PREFIX = "outputs"
MAX_TIMELINE_SEC = 3600.0
MAX_CLIP_DURATION_SEC = 1800.0
MAX_EXPORT_SECONDS = 1800.0


# ---------------------------------------------------------------------------
# Asset paths
# ---------------------------------------------------------------------------

def assets_root(outputs_dir: Path) -> Path:
    return Path(outputs_dir) / ASSETS_DIRNAME


def project_assets_dir(outputs_dir: Path, project_id: str) -> Path:
    return assets_root(outputs_dir) / project_id


def sanitize_filename(name: str) -> str:
    path = Path(str(name or "clip.wav"))
    stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in path.stem).strip("._")
    if not stem:
        stem = "clip"
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if stem.upper() in reserved:
        stem = f"_{stem}"
    suffix = "".join(c for c in path.suffix if c.isalnum() or c == ".")
    if not suffix:
        suffix = ".wav"
    return f"{stem}{suffix}"


def unique_asset_path(assets_dir: Path, filename: str) -> Path:
    """Reserve a unique asset path atomically (O_EXCL), safe against concurrent imports."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    base = assets_dir / sanitize_filename(filename)
    counter = 0
    while True:
        candidate = base if counter == 0 else base.with_name(f"{base.stem}_{counter}{base.suffix}")
        try:
            fd = os.open(str(candidate), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            counter += 1
            continue
        os.close(fd)
        return candidate


def source_for_path(outputs_dir: Path, path: Path) -> str:
    """Return the repo-style POSIX source string for a file under outputs/."""
    rel = Path(path).resolve().relative_to(Path(outputs_dir).resolve())
    return (PurePosixPath(SOURCE_PREFIX) / PurePosixPath(rel.as_posix())).as_posix()


def resolve_source(source: str, outputs_dir: Path, project_id: str) -> Path:
    """Resolve a clip source, guaranteeing it lives inside the project's asset dir."""
    cleaned = str(source or "").strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("Clip source is required.")
    parts = PurePosixPath(cleaned).parts
    if parts and parts[0] == SOURCE_PREFIX:
        parts = parts[1:]
    rel = Path(*parts) if parts else Path()
    candidate = (Path(outputs_dir).resolve() / rel).resolve()
    assets = project_assets_dir(outputs_dir, project_id).resolve()
    try:
        candidate.relative_to(assets)
    except ValueError:
        raise ValueError("Clip source must resolve inside the project's asset directory.") from None
    return candidate


def _source_candidates(source: str, outputs_dir: Path, uploads_dir: Path) -> list[Path]:
    cleaned = str(source or "").strip().replace("\\", "/")
    if not cleaned:
        return []
    raw = Path(cleaned)
    if raw.is_absolute() or raw.drive:
        return [raw]
    parts = PurePosixPath(cleaned).parts
    candidates: list[Path] = []
    if parts and parts[0] == SOURCE_PREFIX:
        candidates.append(Path(outputs_dir) / Path(*parts[1:]))
    if parts and parts[0] == "uploads":
        candidates.append(Path(uploads_dir) / Path(*parts[1:]))
    candidates.append(Path(outputs_dir) / raw)
    candidates.append(Path(uploads_dir) / raw)
    return candidates


def _is_within(path: Path, root: Path) -> bool:
    try:
        Path(path).relative_to(root)
    except ValueError:
        return False
    return True


def resolve_importable_source(source: str, outputs_dir: Path, uploads_dir: Path) -> Optional[Path]:
    """Find an existing file under outputs/ or uploads/ that may be imported into a project.

    Allowed roots are ``UPLOAD_DIR`` and ``OUTPUT_DIR``, with one exception:
    files inside ``outputs/project_assets/`` are excluded. A project's assets may
    only be referenced by that project itself (through :func:`resolve_source`),
    so project A can never copy project B's clips. Returns None when the source
    does not resolve inside an allowed root.
    """
    outputs_root = Path(outputs_dir).resolve()
    uploads_root = Path(uploads_dir).resolve()
    protected_assets = assets_root(outputs_dir).resolve()
    for candidate in _source_candidates(source, outputs_dir, uploads_dir):
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if not resolved.is_file():
            continue
        if not (_is_within(resolved, outputs_root) or _is_within(resolved, uploads_root)):
            continue
        if _is_within(resolved, protected_assets):
            continue
        return resolved
    return None


def import_asset(outputs_dir: Path, project_id: str, src_path: Path) -> str:
    """Copy an audio file into the project's asset dir and return its source string."""
    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Audio file not found: {src}")
    dest = unique_asset_path(project_assets_dir(outputs_dir, project_id), src.name)
    try:
        shutil.copy2(src, dest)
    except Exception:
        try:
            dest.unlink()
        except OSError:
            pass
        raise
    return source_for_path(outputs_dir, dest)


def delete_project_assets(outputs_dir: Path, project_id: str) -> bool:
    """Remove a project's asset directory, refusing to escape the assets root."""
    root = assets_root(outputs_dir).resolve()
    target = (root / project_id).resolve()
    if target == root or root not in target.parents:
        raise ValueError("Refusing to delete outside the project assets directory.")
    if target.is_dir():
        shutil.rmtree(target)
        return True
    return False


def copy_project_assets(
    outputs_dir: Path,
    source_project_id: str,
    target_project_id: str,
) -> dict[str, str]:
    """Copy one project's asset files into another project's asset dir.

    Returns a mapping of old clip source -> new clip source. Both directories
    are containment-checked against the assets root.
    """
    root = assets_root(outputs_dir).resolve()
    src_dir = project_assets_dir(outputs_dir, source_project_id).resolve()
    dst_dir = project_assets_dir(outputs_dir, target_project_id).resolve()
    for candidate in (src_dir, dst_dir):
        if candidate == root or root not in candidate.parents:
            raise ValueError("Refusing to access outside the project assets directory.")
    mapping: dict[str, str] = {}
    if not src_dir.is_dir():
        return mapping
    dst_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        target = dst_dir / path.relative_to(src_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        mapping[source_for_path(outputs_dir, path)] = source_for_path(outputs_dir, target)
    return mapping


def probe_audio(path: Path) -> dict[str, Any]:
    info = sf.info(str(path))
    return {
        "duration": float(info.duration),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
    }


# ---------------------------------------------------------------------------
# Mixdown
# ---------------------------------------------------------------------------

def _read_stereo(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return data, int(sr)


def _resample(data: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or data.shape[0] == 0:
        return data
    n_out = max(1, int(round(data.shape[0] * dst_sr / src_sr)))
    x_old = np.arange(data.shape[0], dtype=np.float64)
    x_new = np.arange(n_out, dtype=np.float64) * (src_sr / dst_sr)
    out = np.empty((n_out, data.shape[1]), dtype=np.float64)
    for ch in range(data.shape[1]):
        out[:, ch] = np.interp(x_new, x_old, data[:, ch])
    return out


def _resample_to(data: np.ndarray, n_out: int) -> np.ndarray:
    """Linear resample to exactly ``n_out`` samples (used for pitch playback)."""
    if n_out <= 0 or data.shape[0] == 0:
        return data[:0]
    if data.shape[0] == n_out:
        return data
    x_old = np.arange(data.shape[0], dtype=np.float64)
    x_new = np.linspace(0.0, data.shape[0] - 1, n_out) if n_out > 1 else np.zeros(1)
    out = np.empty((n_out, data.shape[1]), dtype=np.float64)
    for ch in range(data.shape[1]):
        out[:, ch] = np.interp(x_new, x_old, data[:, ch])
    return out


def _apply_gain_and_fades(
    segment: np.ndarray,
    gain: float,
    fade_in: float,
    fade_out: float,
    sample_rate: int,
) -> np.ndarray:
    out = segment * float(gain)
    n = out.shape[0]
    if n == 0:
        return out
    envelope = np.ones(n, dtype=np.float64)
    if fade_in > 0:
        length = min(n, int(round(fade_in * sample_rate)))
        if length > 0:
            envelope[:length] *= np.linspace(0.0, 1.0, length, endpoint=True)
    if fade_out > 0:
        length = min(n, int(round(fade_out * sample_rate)))
        if length > 0:
            envelope[n - length:] *= np.linspace(1.0, 0.0, length, endpoint=True)
    return out * envelope[:, None]


def _pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power pan, normalized so a centered track is unity in both channels."""
    angle = (max(-1.0, min(1.0, float(pan))) + 1.0) * math.pi / 4.0
    scale = math.sqrt(2.0)
    return math.cos(angle) * scale, math.sin(angle) * scale


# ---------------------------------------------------------------------------
# MIDI synthesis
# ---------------------------------------------------------------------------

DEFAULT_SYNTH: dict[str, Any] = {
    "waveform": "sine",
    "attack": 0.01,
    "decay": 0.1,
    "sustain": 0.7,
    "release": 0.2,
    "gain": 0.25,
}
WAVEFORMS = ("sine", "triangle", "sawtooth", "square")


def _synth_number(synth: dict[str, Any], key: str, default: float) -> float:
    try:
        value = float(synth.get(key, default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _oscillator(waveform: str, phase: np.ndarray) -> np.ndarray:
    phase = np.mod(phase, 1.0)
    if waveform == "triangle":
        return 4.0 * np.abs(phase - 0.5) - 1.0
    if waveform == "sawtooth":
        return 2.0 * phase - 1.0
    if waveform == "square":
        return np.where(phase < 0.5, 1.0, -1.0)
    return np.sin(2.0 * np.pi * phase)


def _adsr_at(
    idx: np.ndarray,
    note_len: int,
    sample_rate: int,
    attack: float,
    decay: float,
    sustain: float,
    release: float,
) -> np.ndarray:
    """ADSR envelope evaluated at the given note-relative sample indices."""
    a = min(note_len, max(0, int(round(attack * sample_rate))))
    d = min(note_len - a, max(0, int(round(decay * sample_rate))))
    r = min(note_len - a - d, max(0, int(round(release * sample_rate))))
    sustain_level = max(0.0, min(1.0, sustain))

    env = np.full(idx.shape, sustain_level, dtype=np.float64)
    if a > 0:
        env = np.where(idx < a, idx / a, env)
    if d > 0:
        mask = (idx >= a) & (idx < a + d)
        env = np.where(mask, 1.0 + (sustain_level - 1.0) * (idx - a) / d, env)
    if r > 0:
        mask = idx >= note_len - r
        env = np.where(mask, sustain_level * (1.0 - (idx - (note_len - r)) / r), env)
    return env


def _automation_lane(automation: Any, lane: str) -> list[dict[str, Any]]:
    if not isinstance(automation, dict):
        return []
    points = automation.get(lane)
    return points if isinstance(points, list) else []


def _lane_envelope(points: list[dict[str, Any]], times: np.ndarray, default: float) -> np.ndarray:
    """Piecewise-linear automation evaluated at ``times``; flat default when empty."""
    pairs: list[tuple[float, float]] = []
    for point in points:
        if not isinstance(point, dict):
            continue
        try:
            t = float(point.get("t"))
            v = float(point.get("v"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(t) and math.isfinite(v):
            pairs.append((t, v))
    if not pairs:
        return np.full(times.shape, default, dtype=np.float64)
    merged: list[tuple[float, float]] = []
    for t, v in sorted(pairs, key=lambda item: item[0]):
        if merged and merged[-1][0] == t:
            merged[-1] = (t, v)
        else:
            merged.append((t, v))
    return np.interp(times, [p[0] for p in merged], [p[1] for p in merged])


def _segment_gains(
    automation: Any,
    times: np.ndarray,
    volume: float,
    pan: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample (left, right) gains from static volume/pan plus automation lanes."""
    volumes = _lane_envelope(_automation_lane(automation, "volume"), times, volume)
    pans = _lane_envelope(_automation_lane(automation, "pan"), times, pan)
    angle = (np.clip(pans, -1.0, 1.0) + 1.0) * math.pi / 4.0
    scale = math.sqrt(2.0)
    return volumes * np.cos(angle) * scale, volumes * np.sin(angle) * scale


def _render_midi_track(
    notes: list[dict[str, Any]],
    synth: dict[str, Any],
    buffer: np.ndarray,
    window_start: int,
    sample_rate: int,
    automation: Any,
    volume: float,
    pan: float,
) -> None:
    """Mix polyphonic MIDI notes into ``buffer`` (which begins at window_start)."""
    waveform = str(synth.get("waveform", DEFAULT_SYNTH["waveform"])).strip().lower()
    if waveform not in WAVEFORMS:
        waveform = "sine"
    attack = max(0.0, _synth_number(synth, "attack", DEFAULT_SYNTH["attack"]))
    decay = max(0.0, _synth_number(synth, "decay", DEFAULT_SYNTH["decay"]))
    sustain = max(0.0, min(1.0, _synth_number(synth, "sustain", DEFAULT_SYNTH["sustain"])))
    release = max(0.0, _synth_number(synth, "release", DEFAULT_SYNTH["release"]))
    synth_gain = max(0.0, _synth_number(synth, "gain", DEFAULT_SYNTH["gain"]))

    window_len = buffer.shape[0]
    window_end = window_start + window_len
    for note in notes:
        if not isinstance(note, dict):
            continue
        try:
            midi = int(note.get("midi", 60))
            note_start = float(note.get("start", 0.0))
            note_duration = float(note.get("duration", 0.0))
            velocity = float(note.get("velocity", 0.8))
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (note_start, note_duration, velocity)):
            continue
        if note_duration <= 0:
            continue
        midi = max(0, min(127, midi))
        velocity = max(0.0, min(1.0, velocity))

        note_start_sample = int(round(note_start * sample_rate))
        note_len = max(1, int(round(note_duration * sample_rate)))
        lo = max(note_start_sample, window_start)
        hi = min(note_start_sample + note_len, window_end)
        if hi <= lo:
            continue

        idx = (np.arange(lo, hi, dtype=np.float64) - note_start_sample)
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        phase = freq * (idx / sample_rate)
        envelope = _adsr_at(
            idx,
            note_len,
            sample_rate,
            attack,
            decay,
            sustain,
            release,
        )
        segment = _oscillator(waveform, phase) * envelope * velocity * synth_gain
        offset = lo - window_start
        times = np.arange(lo, hi, dtype=np.float64) / sample_rate
        left, right = _segment_gains(automation, times, volume, pan)
        buffer[offset:offset + segment.shape[0], 0] += segment * left
        buffer[offset:offset + segment.shape[0], 1] += segment * right


def _finite(name: str, value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    return number


def mixdown(
    project: dict[str, Any],
    outputs_dir: Path,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> dict[str, Any]:
    """Render a project (or a time range of it) to a 48 kHz stereo PCM_16 WAV."""
    sr = TARGET_SAMPLE_RATE
    tracks = project.get("tracks") or []
    if not _has_content(tracks):
        raise ValueError("Project has no clips or MIDI notes to export.")
    start_sample, end_sample = _export_window(project, start_sec, end_sec)
    window_len = end_sample - start_sample
    # float32 keeps the worst-case window (~1800 s stereo) around 0.7 GB.
    buffer = np.zeros((window_len, TARGET_CHANNELS), dtype=np.float32)

    # Mute wins over solo: a soloed-but-muted track must not silence the mix.
    any_soloed = any(bool(t.get("soloed")) and not bool(t.get("muted")) for t in tracks)
    for track in tracks:
        if not _track_audible(track, any_soloed):
            continue
        _render_track(track, buffer, outputs_dir, project["id"], start_sample, sr)

    master_gain = max(0.0, _finite("master_gain", project.get("master_gain", 1.0)))
    buffer *= master_gain
    np.clip(buffer, -1.0, 1.0, out=buffer)

    window = buffer
    if window.shape[0] == 0:
        raise ValueError("Invalid export range.")

    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time() * 1000)
    filename = f"studio_mix_{project['id'][:8]}_{stamp}_{uuid.uuid4().hex[:6]}.wav"
    out_path = outputs_dir / filename
    sf.write(str(out_path), window.astype(np.float32), sr, subtype="PCM_16", format="WAV")

    return {
        "filename": filename,
        "url": f"/outputs/{filename}",
        "duration": round(window.shape[0] / sr, 3),
        "sample_rate": sr,
        "channels": TARGET_CHANNELS,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
    }


def _track_audible(track: dict[str, Any], any_soloed: bool) -> bool:
    """Mute wins over solo; solo gates everything only when an unmuted track is soloed."""
    if bool(track.get("muted")):
        return False
    if any_soloed and not bool(track.get("soloed")):
        return False
    return True


def _has_content(tracks: list[dict[str, Any]]) -> bool:
    for track in tracks:
        if track.get("clips"):
            return True
        if str(track.get("kind") or "audio") == "midi" and track.get("notes"):
            return True
    return False


def _export_window(
    project: dict[str, Any],
    start_sec: Optional[float],
    end_sec: Optional[float],
) -> tuple[int, int]:
    """Resolve the requested range to a sample window, clamped to the project."""
    tracks = project.get("tracks") or []
    duration = _finite("Project duration", project_duration(tracks))
    start = 0.0 if start_sec is None else _finite("start_sec", start_sec)
    end = duration if end_sec is None else _finite("end_sec", end_sec)
    # Intersect the requested range with the project timeline.
    start = max(0.0, start)
    end = min(end, duration)
    if start >= end:
        raise ValueError("Invalid export range.")
    if end - start > MAX_EXPORT_SECONDS:
        raise ValueError(f"Export range must be at most {MAX_EXPORT_SECONDS:.0f} seconds.")
    start_sample = int(round(start * TARGET_SAMPLE_RATE))
    end_sample = max(start_sample + 1, int(round(end * TARGET_SAMPLE_RATE)))
    return start_sample, end_sample


def _render_track(
    track: dict[str, Any],
    buffer: np.ndarray,
    outputs_dir: Path,
    project_id: str,
    start_sample: int,
    sample_rate: int,
) -> None:
    """Render one track (audio clips or MIDI notes) into the export window."""
    automation = track.get("automation") or {}
    volume = max(0.0, _finite("volume", track.get("volume", 1.0)))
    pan = _finite("pan", track.get("pan") or 0.0)

    if str(track.get("kind") or "audio") == "midi":
        _render_midi_track(
            track.get("notes") or [],
            track.get("synth") or {},
            buffer,
            start_sample,
            sample_rate,
            automation,
            volume,
            pan,
        )
        return

    window_len = buffer.shape[0]
    for clip in track.get("clips") or []:
        path = resolve_source(str(clip["source"]), outputs_dir, project_id)
        if not path.is_file():
            raise ValueError(f"Clip source not found: {clip['source']}")
        data, src_sr = _read_stereo(path)
        offset = max(0.0, _finite("offset_sec", clip.get("offset_sec") or 0.0))
        clip_duration = max(0.0, _finite("duration_sec", clip.get("duration_sec") or 0.0))
        pitch = max(
            -24.0,
            min(24.0, _finite("pitch_semitones", clip.get("pitch_semitones") or 0.0)),
        )
        rate = 2.0 ** (pitch / 12.0)
        off_i = int(round(offset * src_sr))
        dur_i = int(round(clip_duration * src_sr))
        # The clip consumes the source `rate` times faster, then is played back
        # at 1/rate so it still spans duration_sec. Clamp to available source.
        consume = max(1, int(round(dur_i * rate)))
        segment = data[off_i:off_i + consume]
        if segment.shape[0] == 0:
            continue
        target_len = min(dur_i, max(1, int(round(segment.shape[0] / rate))))
        segment = _resample_to(segment, target_len)
        # Transform order: pitch playback, then reverse, then loop tiling.
        if bool(clip.get("reverse")):
            segment = segment[::-1]
        if bool(clip.get("loop")) and segment.shape[0] < dur_i:
            repeats = int(math.ceil(dur_i / segment.shape[0]))
            segment = np.tile(segment, (repeats, 1))[:dur_i]
        segment = _resample(segment, src_sr, sample_rate)
        segment = _apply_gain_and_fades(
            segment,
            max(0.0, _finite("gain", clip.get("gain", 1.0))),
            max(0.0, _finite("fade_in", clip.get("fade_in") or 0.0)),
            max(0.0, _finite("fade_out", clip.get("fade_out") or 0.0)),
            sample_rate,
        )
        pos = int(round(_finite("start_sec", clip.get("start_sec") or 0.0) * sample_rate)) - start_sample
        if pos >= window_len:
            continue
        if pos < 0:
            segment = segment[-pos:]
            pos = 0
        take = min(segment.shape[0], window_len - pos)
        if take <= 0:
            continue
        segment = segment[:take]
        times = np.arange(start_sample + pos, start_sample + pos + take, dtype=np.float64) / sample_rate
        left, right = _segment_gains(automation, times, volume, pan)
        segment[:, 0] *= left
        segment[:, 1] *= right
        buffer[pos:pos + take] += segment


def render_stems(
    project: dict[str, Any],
    outputs_dir: Path,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> dict[str, Any]:
    """Render every track to its own unmastered WAV and zip them into outputs/.

    Mute/solo gates apply per track (a gated track becomes a silent stem) and
    automation/volume/pan are baked in. Master gain is intentionally NOT applied.
    """
    tracks = project.get("tracks") or []
    if not tracks:
        raise ValueError("Project has no tracks to export.")
    if not _has_content(tracks):
        raise ValueError("Project has no clips or MIDI notes to export.")
    sr = TARGET_SAMPLE_RATE
    start_sample, end_sample = _export_window(project, start_sec, end_sec)
    window_len = end_sample - start_sample
    any_soloed = any(bool(t.get("soloed")) and not bool(t.get("muted")) for t in tracks)

    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time() * 1000)
    filename = f"project_{project['id']}_{stamp}_{uuid.uuid4().hex[:8]}_stems.zip"
    zip_path = outputs_dir / filename
    files: list[str] = []
    temp_dir = Path(tempfile.mkdtemp(prefix="dk_stems_"))
    try:
        for index, track in enumerate(tracks, start=1):
            buffer = np.zeros((window_len, TARGET_CHANNELS), dtype=np.float32)
            if _track_audible(track, any_soloed):
                _render_track(track, buffer, outputs_dir, project["id"], start_sample, sr)
            np.clip(buffer, -1.0, 1.0, out=buffer)
            safe = Path(sanitize_filename(track.get("name") or f"Track {index}")).stem or "track"
            name = f"{index:02d}_{safe}.wav"
            sf.write(str(temp_dir / name), buffer, sr, subtype="PCM_16", format="WAV")
            files.append(name)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in files:
                archive.write(temp_dir / name, arcname=name)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return {
        "filename": filename,
        "url": f"/outputs/{filename}",
        "files": files,
        "duration": round(window_len / sr, 3),
        "mode": "stems",
    }
