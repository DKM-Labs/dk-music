"""SQLite persistence for tracks, jobs, and presets."""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import soundfile as sf

from backend.config import BUILTIN_PRESETS, DB_PATH, OUTPUT_DIR
from backend.cover_gen import generate_seeded_cover


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def get_conn(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_columns(
    conn: sqlite3.Connection,
    table: str,
    columns: dict[str, str],
) -> None:
    """Add missing columns to an existing table (idempotent SQLite migration)."""
    existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    for name, ddl in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def _infer_title(filename: str) -> str:
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) >= 3 and parts[0] in ("ace", "yue2"):
        return f"{parts[0].upper()} · {parts[1]}"
    return stem


def init_db(db_path: Path = DB_PATH, outputs_dir: Path = OUTPUT_DIR) -> None:
    """Create schema, seed built-in presets, recover stale jobs, and import existing WAVs."""
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tracks (
                id TEXT PRIMARY KEY,
                filename TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                family TEXT NOT NULL,
                variant TEXT DEFAULT '',
                route TEXT DEFAULT 'text2music',
                style TEXT DEFAULT '',
                lyrics TEXT DEFAULT '',
                seed INTEGER DEFAULT 42,
                steps INTEGER DEFAULT 8,
                guidance REAL DEFAULT 1.0,
                duration REAL DEFAULT 0.0,
                sample_rate INTEGER DEFAULT 48000,
                channels INTEGER DEFAULT 2,
                size_mb REAL DEFAULT 0.0,
                rtf REAL,
                elapsed REAL,
                abc_or_info TEXT DEFAULT '',
                cover_url TEXT DEFAULT '',
                params_json TEXT DEFAULT '{}',
                favorite INTEGER DEFAULT 0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                family TEXT NOT NULL,
                title TEXT DEFAULT '',
                payload_json TEXT NOT NULL,
                progress INTEGER DEFAULT 0,
                step TEXT DEFAULT '',
                error TEXT,
                track_id TEXT,
                created_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL
            );

            CREATE TABLE IF NOT EXISTS presets (
                id TEXT PRIMARY KEY,
                name TEXT UNIQUE NOT NULL,
                family TEXT DEFAULT 'ace_step',
                style TEXT NOT NULL,
                lyrics TEXT NOT NULL,
                params_json TEXT DEFAULT '{}',
                is_builtin INTEGER DEFAULT 0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                bpm REAL DEFAULT 120,
                sample_rate INTEGER DEFAULT 48000,
                master_gain REAL DEFAULT 1.0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS project_tracks (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                kind TEXT DEFAULT 'audio',
                color TEXT DEFAULT '',
                volume REAL DEFAULT 1.0,
                pan REAL DEFAULT 0.0,
                muted INTEGER DEFAULT 0,
                soloed INTEGER DEFAULT 0,
                position INTEGER DEFAULT 0,
                effects_json TEXT DEFAULT '[]',
                notes_json TEXT DEFAULT '[]',
                synth_json TEXT DEFAULT '{}',
                automation_json TEXT DEFAULT '{}',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS project_clips (
                id TEXT PRIMARY KEY,
                track_id TEXT NOT NULL REFERENCES project_tracks(id) ON DELETE CASCADE,
                source TEXT NOT NULL,
                start_sec REAL NOT NULL DEFAULT 0,
                offset_sec REAL NOT NULL DEFAULT 0,
                duration_sec REAL NOT NULL,
                gain REAL DEFAULT 1.0,
                fade_in REAL DEFAULT 0,
                fade_out REAL DEFAULT 0,
                loop INTEGER DEFAULT 0,
                reverse INTEGER DEFAULT 0,
                pitch_semitones REAL DEFAULT 0,
                created_at REAL NOT NULL
            );
            """
        )

        # Idempotent migrations for databases created before newer columns existed.
        _ensure_columns(
            conn,
            "project_tracks",
            {
                "effects_json": "TEXT DEFAULT '[]'",
                "notes_json": "TEXT DEFAULT '[]'",
                "synth_json": "TEXT DEFAULT '{}'",
                "automation_json": "TEXT DEFAULT '{}'",
            },
        )
        _ensure_columns(
            conn,
            "project_clips",
            {
                "loop": "INTEGER DEFAULT 0",
                "reverse": "INTEGER DEFAULT 0",
                "pitch_semitones": "REAL DEFAULT 0",
            },
        )

        # Recover any jobs interrupted by an unclean shutdown
        conn.execute(
            """
            UPDATE jobs
               SET status = 'failed',
                   error = 'Server restarted before job completed',
                   finished_at = ?
             WHERE status IN ('queued', 'running')
            """,
            (time.time(),),
        )

        # Seed built-in presets
        now = time.time()
        for preset in BUILTIN_PRESETS:
            conn.execute(
                """
                INSERT OR IGNORE INTO presets (id, name, family, style, lyrics, params_json, is_builtin, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    preset["id"],
                    preset["name"],
                    preset["family"],
                    preset["style"],
                    preset["lyrics"],
                    json.dumps(preset.get("params", {})),
                    now,
                ),
            )

        # Import existing outputs/*.wav not yet indexed
        if outputs_dir.is_dir():
            existing = {
                row["filename"]
                for row in conn.execute("SELECT filename FROM tracks").fetchall()
            }
            for wav in sorted(outputs_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime):
                if wav.name in existing:
                    continue
                duration = 0.0
                sample_rate = 48000
                channels = 2
                try:
                    info = sf.info(str(wav))
                    duration = round(float(info.duration), 2)
                    sample_rate = int(info.samplerate)
                    channels = int(info.channels)
                except Exception:
                    pass
                family = "ace_step" if wav.name.startswith("ace_") else "yue2"
                size_mb = round(wav.stat().st_size / (1024 * 1024), 2)
                cover = generate_seeded_cover(wav.stem, seed=42, output_dir=outputs_dir)
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, filename, title, family, variant, route,
                        duration, sample_rate, channels, size_mb,
                        abc_or_info, cover_url, params_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        wav.name,
                        _infer_title(wav.name),
                        family,
                        "xl_turbo_q8dit" if family == "ace_step" else "q8_0",
                        "text2music" if family == "ace_step" else "gen",
                        duration,
                        sample_rate,
                        channels,
                        size_mb,
                        "Imported from outputs/",
                        cover["url"],
                        "{}",
                        float(wav.stat().st_mtime),
                    ),
                )

        # Backfill seeded gradient covers for any existing tracks missing artwork
        missing = conn.execute(
            "SELECT id, filename, title, style, seed FROM tracks WHERE cover_url IS NULL OR cover_url = ''"
        ).fetchall()
        for row in missing:
            prompt = row["style"] or row["title"] or row["filename"]
            cover = generate_seeded_cover(
                prompt,
                seed=int(row["seed"] or 42),
                output_dir=outputs_dir,
            )
            conn.execute(
                "UPDATE tracks SET cover_url = ? WHERE id = ?",
                (cover["url"], row["id"]),
            )


def _row_to_track(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["url"] = f"/outputs/{d['filename']}"
    d["favorite"] = bool(d.get("favorite", 0))
    try:
        d["params"] = json.loads(d.pop("params_json", "{}") or "{}")
    except Exception:
        d["params"] = {}
    return d


def list_tracks(
    db_path: Path = DB_PATH,
    family: Optional[str] = None,
    favorite_only: bool = False,
    query: str = "",
) -> list[dict[str, Any]]:
    clauses = []
    args: list[Any] = []
    if family and family != "all":
        clauses.append("family = ?")
        args.append(family)
    if favorite_only:
        clauses.append("favorite = 1")
    if query.strip():
        q = f"%{query.strip()}%"
        clauses.append("(title LIKE ? OR style LIKE ? OR lyrics LIKE ? OR filename LIKE ?)")
        args.extend([q, q, q, q])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM tracks {where} ORDER BY created_at DESC"
    with get_conn(db_path) as conn:
        rows = conn.execute(sql, args).fetchall()
    return [_row_to_track(r) for r in rows]


def get_track(track_id: str, db_path: Path = DB_PATH) -> Optional[dict[str, Any]]:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM tracks WHERE id = ?", (track_id,)).fetchone()
    return _row_to_track(row) if row else None


def insert_track(track: dict[str, Any], db_path: Path = DB_PATH) -> dict[str, Any]:
    track_id = track.get("id") or str(uuid.uuid4())
    params_json = json.dumps(track.get("params") or {})
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO tracks (
                id, filename, title, family, variant, route, style, lyrics,
                seed, steps, guidance, duration, sample_rate, channels, size_mb,
                rtf, elapsed, abc_or_info, cover_url, params_json, favorite, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                track_id,
                track["filename"],
                track.get("title") or _infer_title(track["filename"]),
                track["family"],
                track.get("variant", ""),
                track.get("route", "text2music"),
                track.get("style", ""),
                track.get("lyrics", ""),
                int(track.get("seed", 42)),
                int(track.get("steps", 8)),
                float(track.get("guidance", 1.0)),
                float(track.get("duration", 0.0)),
                int(track.get("sample_rate", 48000)),
                int(track.get("channels", 2)),
                float(track.get("size_mb", 0.0)),
                track.get("rtf"),
                track.get("elapsed"),
                track.get("abc_or_info", ""),
                track.get("cover_url", ""),
                params_json,
                1 if track.get("favorite") else 0,
                float(track.get("created_at") or time.time()),
            ),
        )
    created = get_track(track_id, db_path)
    assert created is not None
    return created


def update_track(
    track_id: str,
    updates: dict[str, Any],
    db_path: Path = DB_PATH,
) -> Optional[dict[str, Any]]:
    allowed = {"title", "favorite", "cover_url"}
    sets = []
    args: list[Any] = []
    for k, v in updates.items():
        if k not in allowed:
            continue
        if k == "favorite":
            v = 1 if v else 0
        sets.append(f"{k} = ?")
        args.append(v)
    if not sets:
        return get_track(track_id, db_path)
    args.append(track_id)
    with get_conn(db_path) as conn:
        conn.execute(f"UPDATE tracks SET {', '.join(sets)} WHERE id = ?", args)
    return get_track(track_id, db_path)


def delete_track(track_id: str, db_path: Path = DB_PATH) -> Optional[dict[str, Any]]:
    track = get_track(track_id, db_path)
    if not track:
        return None
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM tracks WHERE id = ?", (track_id,))
    return track


def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    try:
        d["payload"] = json.loads(d.pop("payload_json", "{}") or "{}")
    except Exception:
        d["payload"] = {}
    return d


def insert_job(job: dict[str, Any], db_path: Path = DB_PATH) -> dict[str, Any]:
    job_id = job.get("id") or str(uuid.uuid4())
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO jobs (id, status, family, title, payload_json, progress, step, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                job.get("status", "queued"),
                job["family"],
                job.get("title", ""),
                json.dumps(job.get("payload", {})),
                int(job.get("progress", 0)),
                job.get("step", "Queued"),
                float(job.get("created_at") or time.time()),
            ),
        )
    created = get_job(job_id, db_path)
    assert created is not None
    return created


def get_job(job_id: str, db_path: Path = DB_PATH) -> Optional[dict[str, Any]]:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return _row_to_job(row) if row else None


def update_job(job_id: str, updates: dict[str, Any], db_path: Path = DB_PATH) -> Optional[dict[str, Any]]:
    allowed = {"status", "progress", "step", "error", "track_id", "started_at", "finished_at"}
    sets = []
    args: list[Any] = []
    for k, v in updates.items():
        if k == "payload":
            sets.append("payload_json = ?")
            args.append(json.dumps(v or {}))
            continue
        if k not in allowed:
            continue
        sets.append(f"{k} = ?")
        args.append(v)
    if not sets:
        return get_job(job_id, db_path)
    args.append(job_id)
    with get_conn(db_path) as conn:
        conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", args)
    return get_job(job_id, db_path)


def delete_job(job_id: str, db_path: Path = DB_PATH) -> bool:
    with get_conn(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM jobs WHERE id = ? AND status IN ('failed', 'cancelled', 'completed')",
            (job_id,),
        )
        return cur.rowcount > 0


def clear_failed_jobs(db_path: Path = DB_PATH) -> list[str]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT id FROM jobs WHERE status IN ('failed', 'cancelled')"
        ).fetchall()
        ids = [r["id"] for r in rows]
        if ids:
            conn.execute("DELETE FROM jobs WHERE status IN ('failed', 'cancelled')")
        return ids


def list_jobs(limit: int = 30, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_job(r) for r in rows]


def _row_to_preset(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["is_builtin"] = bool(d.get("is_builtin", 0))
    try:
        d["params"] = json.loads(d.pop("params_json", "{}") or "{}")
    except Exception:
        d["params"] = {}
    return d


def list_presets(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM presets ORDER BY is_builtin DESC, created_at ASC"
        ).fetchall()
    return [_row_to_preset(r) for r in rows]


def upsert_preset(
    name: str,
    family: str,
    style: str,
    lyrics: str,
    params: Optional[dict[str, Any]] = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    preset_id = f"custom-{uuid.uuid4().hex[:8]}"
    now = time.time()
    p_json = json.dumps(params or {})
    with get_conn(db_path) as conn:
        existing = conn.execute("SELECT id FROM presets WHERE name = ?", (name,)).fetchone()
        if existing:
            preset_id = existing["id"]
            conn.execute(
                """
                UPDATE presets SET family = ?, style = ?, lyrics = ?, params_json = ?
                WHERE id = ?
                """,
                (family, style, lyrics, p_json, preset_id),
            )
        else:
            conn.execute(
                """
                INSERT INTO presets (id, name, family, style, lyrics, params_json, is_builtin, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (preset_id, name, family, style, lyrics, p_json, now),
            )
        row = conn.execute("SELECT * FROM presets WHERE id = ?", (preset_id,)).fetchone()
    assert row is not None
    return _row_to_preset(row)


def delete_preset(preset_id: str, db_path: Path = DB_PATH) -> bool:
    with get_conn(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM presets WHERE id = ? AND is_builtin = 0", (preset_id,)
        )
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# DK Studio projects (tracks + clips)
# ---------------------------------------------------------------------------

def _row_to_project(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["bpm"] = float(d["bpm"]) if d.get("bpm") is not None else 120.0
    d["sample_rate"] = int(d["sample_rate"]) if d.get("sample_rate") is not None else 48000
    d["master_gain"] = float(d["master_gain"]) if d.get("master_gain") is not None else 1.0
    return d


def _json_or(raw: Any, fallback: Any) -> Any:
    try:
        value = json.loads(raw) if raw else fallback
    except (TypeError, ValueError):
        return fallback
    return value if isinstance(value, type(fallback)) else fallback


def _row_to_project_track(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["volume"] = float(d["volume"]) if d.get("volume") is not None else 1.0
    d["pan"] = float(d["pan"]) if d.get("pan") is not None else 0.0
    d["muted"] = bool(d.get("muted"))
    d["soloed"] = bool(d.get("soloed"))
    d["position"] = int(d.get("position") or 0)
    d["effects"] = _json_or(d.pop("effects_json", None), [])
    d["notes"] = _json_or(d.pop("notes_json", None), [])
    d["synth"] = _json_or(d.pop("synth_json", None), {})
    automation = _json_or(d.pop("automation_json", None), {})
    if not isinstance(automation, dict):
        automation = {}
    d["automation"] = {
        "volume": automation.get("volume") if isinstance(automation.get("volume"), list) else [],
        "pan": automation.get("pan") if isinstance(automation.get("pan"), list) else [],
    }
    return d


def _row_to_project_clip(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    defaults = {
        "start_sec": 0.0,
        "offset_sec": 0.0,
        "duration_sec": 0.0,
        "gain": 1.0,
        "fade_in": 0.0,
        "fade_out": 0.0,
        "pitch_semitones": 0.0,
    }
    for key, default in defaults.items():
        d[key] = float(d[key]) if d.get(key) is not None else default
    d["loop"] = bool(d.get("loop"))
    d["reverse"] = bool(d.get("reverse"))
    return d


def _notes_end(notes: Any) -> float:
    end = 0.0
    if not isinstance(notes, list):
        return end
    for note in notes:
        if not isinstance(note, dict):
            continue
        try:
            start = float(note.get("start", 0.0))
            duration = float(note.get("duration", 0.0))
        except (TypeError, ValueError):
            continue
        if start + duration > end:
            end = start + duration
    return end


def project_duration(tracks: list[dict[str, Any]]) -> float:
    end = 0.0
    for track in tracks:
        for clip in track.get("clips") or []:
            end = max(end, float(clip["start_sec"]) + float(clip["duration_sec"]))
        if str(track.get("kind") or "audio") == "midi":
            end = max(end, _notes_end(track.get("notes")))
    return round(end, 6)


def _touch_project(conn: sqlite3.Connection, project_id: str, now: Optional[float] = None) -> None:
    conn.execute(
        "UPDATE projects SET updated_at = ? WHERE id = ?",
        (now if now is not None else time.time(), project_id),
    )


def get_project(project_id: str, db_path: Path = DB_PATH) -> Optional[dict[str, Any]]:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            return None
        track_rows = conn.execute(
            "SELECT * FROM project_tracks WHERE project_id = ? ORDER BY position ASC, created_at ASC",
            (project_id,),
        ).fetchall()
        tracks = []
        for track_row in track_rows:
            clip_rows = conn.execute(
                "SELECT * FROM project_clips WHERE track_id = ? ORDER BY start_sec ASC, created_at ASC",
                (track_row["id"],),
            ).fetchall()
            track = _row_to_project_track(track_row)
            track["clips"] = [_row_to_project_clip(c) for c in clip_rows]
            tracks.append(track)
    project = _row_to_project(row)
    project["tracks"] = tracks
    project["duration"] = project_duration(tracks)
    return project


def list_projects(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        summaries = []
        for row in rows:
            stats = conn.execute(
                """
                SELECT COUNT(DISTINCT t.id) AS track_count,
                       COUNT(c.id) AS clip_count,
                       COALESCE(MAX(c.start_sec + c.duration_sec), 0) AS duration
                  FROM project_tracks t
                  LEFT JOIN project_clips c ON c.track_id = t.id
                 WHERE t.project_id = ?
                """,
                (row["id"],),
            ).fetchone()
            note_end = 0.0
            for track_row in conn.execute(
                "SELECT notes_json FROM project_tracks WHERE project_id = ? AND kind = 'midi'",
                (row["id"],),
            ).fetchall():
                note_end = max(note_end, _notes_end(_json_or(track_row["notes_json"], [])))
            summaries.append(
                {
                    "id": row["id"],
                    "name": row["name"],
                    "bpm": float(row["bpm"]) if row["bpm"] is not None else 120.0,
                    "track_count": int(stats["track_count"] or 0),
                    "clip_count": int(stats["clip_count"] or 0),
                    "duration": round(max(float(stats["duration"] or 0.0), note_end), 6),
                    "updated_at": row["updated_at"],
                }
            )
    return summaries


def insert_project(
    name: str = "Untitled Project",
    bpm: float = 120.0,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    project_id = str(uuid.uuid4())
    now = time.time()
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO projects (id, name, bpm, sample_rate, master_gain, created_at, updated_at)
            VALUES (?, ?, ?, 48000, 1.0, ?, ?)
            """,
            (project_id, name, float(bpm), now, now),
        )
    created = get_project(project_id, db_path)
    assert created is not None
    return created


def update_project(
    project_id: str,
    updates: dict[str, Any],
    db_path: Path = DB_PATH,
) -> Optional[dict[str, Any]]:
    allowed = {"name", "bpm", "master_gain"}
    sets = []
    args: list[Any] = []
    for key, value in updates.items():
        if key not in allowed:
            continue
        sets.append(f"{key} = ?")
        args.append(value)
    if sets:
        sets.append("updated_at = ?")
        args.extend([time.time(), project_id])
        with get_conn(db_path) as conn:
            conn.execute(f"UPDATE projects SET {', '.join(sets)} WHERE id = ?", args)
    return get_project(project_id, db_path)


def delete_project(project_id: str, db_path: Path = DB_PATH) -> Optional[dict[str, Any]]:
    project = get_project(project_id, db_path)
    if not project:
        return None
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
    return project


def clone_project_content(
    source_project_id: str,
    target_project_id: str,
    clip_source_map: Optional[dict[str, str]] = None,
    db_path: Path = DB_PATH,
) -> Optional[dict[str, Any]]:
    """Copy every track and clip of one project into an existing project.

    ``clip_source_map`` rewrites clip sources, typically after the asset files
    were copied into the target project's asset directory.
    """
    project = get_project(source_project_id, db_path)
    if not project:
        return None
    source_map = clip_source_map or {}
    now = time.time()
    with get_conn(db_path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM projects WHERE id = ?", (target_project_id,)
        ).fetchone()
        if not exists:
            return None
        for track in project["tracks"]:
            new_track_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO project_tracks (
                    id, project_id, name, kind, color, volume, pan, muted, soloed, position,
                    effects_json, notes_json, synth_json, automation_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_track_id,
                    target_project_id,
                    track["name"],
                    track["kind"],
                    track["color"],
                    track["volume"],
                    track["pan"],
                    1 if track["muted"] else 0,
                    1 if track["soloed"] else 0,
                    track["position"],
                    json.dumps(track["effects"]),
                    json.dumps(track["notes"]),
                    json.dumps(track["synth"]),
                    json.dumps(track["automation"]),
                    now,
                ),
            )
            for clip in track["clips"]:
                if clip["source"] not in source_map:
                    raise ValueError(f"Missing asset for clip source: {clip['source']}")
                conn.execute(
                    """
                    INSERT INTO project_clips (
                        id, track_id, source, start_sec, offset_sec, duration_sec,
                        gain, fade_in, fade_out, loop, reverse, pitch_semitones, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        new_track_id,
                        source_map[clip["source"]],
                        clip["start_sec"],
                        clip["offset_sec"],
                        clip["duration_sec"],
                        clip["gain"],
                        clip["fade_in"],
                        clip["fade_out"],
                        1 if clip["loop"] else 0,
                        1 if clip["reverse"] else 0,
                        clip["pitch_semitones"],
                        now,
                    ),
                )
        _touch_project(conn, target_project_id, now)
    return get_project(target_project_id, db_path)


def get_project_track(
    project_id: str,
    track_id: str,
    db_path: Path = DB_PATH,
) -> Optional[dict[str, Any]]:
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM project_tracks WHERE id = ? AND project_id = ?",
            (track_id, project_id),
        ).fetchone()
        if not row:
            return None
        clip_rows = conn.execute(
            "SELECT * FROM project_clips WHERE track_id = ? ORDER BY start_sec ASC, created_at ASC",
            (track_id,),
        ).fetchall()
    track = _row_to_project_track(row)
    track["clips"] = [_row_to_project_clip(c) for c in clip_rows]
    return track


def insert_project_track(
    project_id: str,
    name: str,
    kind: str = "audio",
    color: str = "",
    db_path: Path = DB_PATH,
) -> Optional[dict[str, Any]]:
    track_id = str(uuid.uuid4())
    now = time.time()
    with get_conn(db_path) as conn:
        exists = conn.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not exists:
            return None
        pos_row = conn.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 AS pos FROM project_tracks WHERE project_id = ?",
            (project_id,),
        ).fetchone()
        conn.execute(
            """
            INSERT INTO project_tracks (
                id, project_id, name, kind, color, volume, pan, muted, soloed, position, created_at
            ) VALUES (?, ?, ?, ?, ?, 1.0, 0.0, 0, 0, ?, ?)
            """,
            (track_id, project_id, name, kind, color, int(pos_row["pos"]), now),
        )
        _touch_project(conn, project_id, now)
    return get_project_track(project_id, track_id, db_path)


def update_project_track(
    project_id: str,
    track_id: str,
    updates: dict[str, Any],
    db_path: Path = DB_PATH,
) -> Optional[dict[str, Any]]:
    allowed = {"name", "volume", "pan", "muted", "soloed", "position"}
    json_fields = {
        "effects": "effects_json",
        "notes": "notes_json",
        "synth": "synth_json",
        "automation": "automation_json",
    }
    sets = []
    args: list[Any] = []
    for key, value in updates.items():
        if key in json_fields:
            sets.append(f"{json_fields[key]} = ?")
            args.append(json.dumps(value))
            continue
        if key not in allowed:
            continue
        if key in ("muted", "soloed"):
            value = 1 if value else 0
        sets.append(f"{key} = ?")
        args.append(value)
    if sets:
        args.extend([track_id, project_id])
        with get_conn(db_path) as conn:
            conn.execute(
                f"UPDATE project_tracks SET {', '.join(sets)} WHERE id = ? AND project_id = ?",
                args,
            )
            _touch_project(conn, project_id)
    return get_project_track(project_id, track_id, db_path)


def delete_project_track(project_id: str, track_id: str, db_path: Path = DB_PATH) -> bool:
    with get_conn(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM project_tracks WHERE id = ? AND project_id = ?",
            (track_id, project_id),
        )
        if cur.rowcount:
            _touch_project(conn, project_id)
        return cur.rowcount > 0


def get_project_clip(
    project_id: str,
    clip_id: str,
    db_path: Path = DB_PATH,
) -> Optional[dict[str, Any]]:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT c.* FROM project_clips c
              JOIN project_tracks t ON t.id = c.track_id
             WHERE c.id = ? AND t.project_id = ?
            """,
            (clip_id, project_id),
        ).fetchone()
    return _row_to_project_clip(row) if row else None


def insert_project_clip(
    project_id: str,
    track_id: str,
    source: str,
    start_sec: float,
    offset_sec: float,
    duration_sec: float,
    gain: float = 1.0,
    fade_in: float = 0.0,
    fade_out: float = 0.0,
    db_path: Path = DB_PATH,
) -> Optional[dict[str, Any]]:
    clip_id = str(uuid.uuid4())
    now = time.time()
    with get_conn(db_path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM project_tracks WHERE id = ? AND project_id = ?",
            (track_id, project_id),
        ).fetchone()
        if not exists:
            return None
        conn.execute(
            """
            INSERT INTO project_clips (
                id, track_id, source, start_sec, offset_sec, duration_sec,
                gain, fade_in, fade_out, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clip_id,
                track_id,
                source,
                float(start_sec),
                float(offset_sec),
                float(duration_sec),
                float(gain),
                float(fade_in),
                float(fade_out),
                now,
            ),
        )
        _touch_project(conn, project_id, now)
    return get_project_clip(project_id, clip_id, db_path)


def update_project_clip(
    project_id: str,
    clip_id: str,
    updates: dict[str, Any],
    db_path: Path = DB_PATH,
) -> Optional[dict[str, Any]]:
    allowed = {
        "track_id", "start_sec", "offset_sec", "duration_sec",
        "gain", "fade_in", "fade_out", "loop", "reverse", "pitch_semitones",
    }
    sets = []
    args: list[Any] = []
    for key, value in updates.items():
        if key not in allowed:
            continue
        if key in ("loop", "reverse"):
            value = 1 if value else 0
        sets.append(f"{key} = ?")
        args.append(value)
    if sets:
        args.append(clip_id)
        with get_conn(db_path) as conn:
            conn.execute(f"UPDATE project_clips SET {', '.join(sets)} WHERE id = ?", args)
            _touch_project(conn, project_id)
    return get_project_clip(project_id, clip_id, db_path)


def delete_project_clip(project_id: str, clip_id: str, db_path: Path = DB_PATH) -> bool:
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT c.id FROM project_clips c
              JOIN project_tracks t ON t.id = c.track_id
             WHERE c.id = ? AND t.project_id = ?
            """,
            (clip_id, project_id),
        ).fetchone()
        if not row:
            return False
        conn.execute("DELETE FROM project_clips WHERE id = ?", (clip_id,))
        _touch_project(conn, project_id)
        return True
