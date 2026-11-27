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
            """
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
