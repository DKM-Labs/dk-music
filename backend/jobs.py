"""Async background job queue and SSE event broadcaster."""
import asyncio
import json
import queue
import random
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from backend import db
from backend.config import DB_PATH
from backend.engine import AudioCppEngine


class EventBroker:
    """Thread-safe SSE event fan-out across connected async clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]] = set()

    def subscribe(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=256)
        entry = (loop, q)
        with self._lock:
            self._subscribers.add(entry)
        return entry

    def unsubscribe(self, entry: tuple[asyncio.AbstractEventLoop, asyncio.Queue[str]]) -> None:
        with self._lock:
            self._subscribers.discard(entry)

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        payload = f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
        with self._lock:
            subs = list(self._subscribers)
        for loop, q in subs:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(self._offer, q, payload)
            except RuntimeError:
                pass

    @staticmethod
    def _offer(q: asyncio.Queue[str], payload: str) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    async def stream(self) -> AsyncIterator[str]:
        entry = self.subscribe()
        _, q = entry
        try:
            yield f"event: connected\ndata: {json.dumps({'ok': True})}\n\n"
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield msg
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            self.unsubscribe(entry)


class JobManager:
    """Single-GPU FIFO job runner backed by SQLite and SSE notifications."""

    def __init__(self, engine: AudioCppEngine, db_path: Path = DB_PATH) -> None:
        self.engine = engine
        self.db_path = db_path
        self.broker = EventBroker()
        self.gpu_lock = threading.Lock()
        self._cancel_lock = threading.Lock()
        self._cancelled_ids: set[str] = set()
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._worker_started = False
        self._worker_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._worker_started:
            return
        self._worker_started = True
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def stop(self) -> None:
        if self._worker_started:
            self._queue.put(None)
            self._worker_started = False

    @staticmethod
    def _default_title(params: dict[str, Any], max_len: int = 48) -> str:
        explicit = (params.get("title") or "").strip()
        if explicit:
            return explicit
        style_snippet = (params.get("style") or "").strip()[:max_len]
        if style_snippet:
            return style_snippet
        src = (params.get("source_audio") or "").strip()
        if src:
            return f"Direct cover · {Path(src).stem[:32]}"
        return "Untitled Track"

    def enqueue(self, params: dict[str, Any]) -> dict[str, Any]:
        family = params.get("engine_model", "ace_step")
        if family not in ("ace_step", "yue2"):
            family = "ace_step"
        title = self._default_title(params)
        job = db.insert_job(
            {
                "family": family,
                "title": title,
                "payload": params,
                "status": "queued",
                "progress": 0,
                "step": "Queued for GPU...",
            },
            db_path=self.db_path,
        )
        self.broker.publish("job.queued", job)
        self._queue.put(job["id"])
        return job

    def enqueue_batch(
        self,
        params: dict[str, Any],
        count: int = 2,
        seed_mode: str = "increment",
    ) -> list[dict[str, Any]]:
        """Queue multiple variations sharing the same prompt with distinct seeds."""
        total = max(1, min(8, int(count)))
        if total == 1:
            return [self.enqueue(params)]

        base_title = self._default_title(params, max_len=42)
        base_seed = max(0, int(params.get("seed", 42)))

        jobs: list[dict[str, Any]] = []
        for idx in range(total):
            if seed_mode == "random":
                take_seed = base_seed if idx == 0 else random.randint(1, 2_147_483_647)
            else:
                take_seed = base_seed + idx
            take_params = {
                **params,
                "seed": take_seed,
                "title": f"{base_title} · Take {idx + 1}/{total}",
            }
            jobs.append(self.enqueue(take_params))
        return jobs

    def _is_cancelled(self, job_id: str) -> bool:
        with self._cancel_lock:
            return job_id in self._cancelled_ids

    def _clear_cancelled(self, job_id: str) -> None:
        with self._cancel_lock:
            self._cancelled_ids.discard(job_id)

    def cancel(self, job_id: str) -> Optional[dict[str, Any]]:
        job = db.get_job(job_id, db_path=self.db_path)
        if not job:
            return None
        if job["status"] == "queued":
            with self._cancel_lock:
                self._cancelled_ids.add(job_id)
            updated = db.update_job(
                job_id,
                {"status": "cancelled", "step": "Cancelled", "finished_at": time.time()},
                db_path=self.db_path,
            )
            if updated:
                self.broker.publish("job.cancelled", updated)
            return updated
        if job["status"] == "running":
            with self._cancel_lock:
                self._cancelled_ids.add(job_id)
            updated = db.update_job(
                job_id,
                {"status": "cancelled", "step": "Cancelled", "error": None, "finished_at": time.time()},
                db_path=self.db_path,
            )
            self.engine.cancel_active()
            if updated:
                self.broker.publish("job.cancelled", updated)
            return updated
        return job

    def cancel_all_queued(self) -> list[dict[str, Any]]:
        """Cancel all pending queued jobs without disturbing an active running job."""
        cancelled: list[dict[str, Any]] = []
        for job in db.list_jobs(limit=100, db_path=self.db_path):
            if job["status"] == "queued":
                res = self.cancel(job["id"])
                if res and res["status"] == "cancelled":
                    cancelled.append(res)
        return cancelled

    def retry(
        self,
        job_id: str,
        payload_overrides: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Re-queue a failed or cancelled job with its original (or updated) payload."""
        job = db.get_job(job_id, db_path=self.db_path)
        if not job:
            return None
        if job["status"] not in ("failed", "cancelled"):
            return job
        payload = dict(job.get("payload") or {})
        if payload_overrides:
            payload.update(payload_overrides)
        updated = db.update_job(
            job_id,
            {
                "payload": payload,
                "status": "queued",
                "progress": 0,
                "step": "Queued for GPU (retry)...",
                "error": None,
                "track_id": None,
                "started_at": None,
                "finished_at": None,
            },
            db_path=self.db_path,
        )
        if updated:
            self.broker.publish("job.queued", updated)
            self._queue.put(updated["id"])
        return updated

    def retry_all_failed(self) -> list[dict[str, Any]]:
        """Re-queue all failed jobs in chronological order."""
        failed = [
            j for j in reversed(db.list_jobs(limit=100, db_path=self.db_path))
            if j["status"] == "failed"
        ]
        retried: list[dict[str, Any]] = []
        for job in failed:
            res = self.retry(job["id"])
            if res and res["status"] == "queued":
                retried.append(res)
        return retried

    def dismiss(self, job_id: str) -> Optional[dict[str, Any]]:
        """Remove a finished/failed/cancelled job from history."""
        job = db.get_job(job_id, db_path=self.db_path)
        if not job:
            return None
        if job["status"] in ("queued", "running"):
            return job
        if db.delete_job(job_id, db_path=self.db_path):
            self.broker.publish("job.dismissed", {"id": job_id})
        return job

    def clear_failed(self) -> list[str]:
        """Remove all failed and cancelled jobs from history."""
        ids = db.clear_failed_jobs(db_path=self.db_path)
        if ids:
            self.broker.publish("jobs.cleared", {"ids": ids})
        return ids

    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                break
            try:
                self._process_job(job_id)
            except Exception as exc:
                print(f"[JobManager] Unhandled worker error: {exc}", flush=True)
            finally:
                self._queue.task_done()

    def _process_job(self, job_id: str) -> None:
        self._clear_cancelled(job_id)
        job = db.get_job(job_id, db_path=self.db_path)
        if not job or job["status"] != "queued":
            return

        current_progress = 5
        current_step = "Starting..."
        last_db_sync = 0.0

        def on_progress(step: str, progress: Optional[int], log_line: str) -> None:
            nonlocal current_progress, current_step, last_db_sync
            if self._is_cancelled(job_id):
                return
            if progress is not None:
                if progress > current_progress:
                    current_progress = progress
                    if step:
                        current_step = step
                elif progress == current_progress and step:
                    current_step = step
            elif step:
                current_step = step
            if log_line:
                self.broker.publish(
                    "job.log",
                    {"job_id": job_id, "line": log_line, "ts": time.time()},
                )
            now = time.monotonic()
            if step or (progress is not None) or (now - last_db_sync > 1.0):
                last_db_sync = now
                db.update_job(
                    job_id,
                    {"progress": current_progress, "step": current_step},
                    db_path=self.db_path,
                )
                self.broker.publish(
                    "job.progress",
                    {
                        "id": job_id,
                        "status": "running",
                        "progress": current_progress,
                        "step": current_step,
                    },
                )

        started = db.update_job(
            job_id,
            {
                "status": "running",
                "progress": 5,
                "step": "Acquiring GPU...",
                "started_at": time.time(),
            },
            db_path=self.db_path,
        )
        if started:
            self.broker.publish("job.progress", started)

        try:
            self.engine.activity_phase = "generating"
            self.engine.activity_detail = "Acquiring GPU..."
            self.broker.publish(
                "engine.status",
                {
                    "ready": self.engine.ready,
                    "error": self.engine.error,
                    "message": self.engine.message,
                    "engine_version": self.engine.engine_version,
                    "activity": self.engine.get_activity_snapshot(),
                },
            )
            with self.gpu_lock:
                if self._is_cancelled(job_id):
                    raise InterruptedError("Job cancelled")
                result = self.engine.run_generation(job["payload"], on_progress=on_progress)
            if self._is_cancelled(job_id):
                raise InterruptedError("Job cancelled")
            cover_url = ""
            try:
                title_part = (job["payload"].get("title") or "").strip()
                style_part = (job["payload"].get("style") or "").strip()
                cover_prompt = f"{title_part}, {style_part}".strip(", ") or result["filename"]
                cover = self.engine.generate_cover(
                    cover_prompt,
                    seed=int(job["payload"].get("seed", 42)),
                )
                cover_url = cover.get("url", "")
            except Exception as cover_exc:
                on_progress("", None, f"[cover] Skipped gradient cover: {cover_exc}")

            track_payload = {
                **result,
                "title": job["title"] or result["filename"],
                "cover_url": cover_url,
            }
            track = db.insert_track(track_payload, db_path=self.db_path)
            self.engine.activity_phase = "ready"
            self.engine.activity_detail = (
                f"Idle · Last track ({result.get('duration', 0)}s) rendered in {result.get('elapsed', '?')}s"
            )
            try:
                gpu = self.engine.get_gpu_info(refresh=True)
            except TypeError:
                gpu = self.engine.get_gpu_info()
            done = db.update_job(
                job_id,
                {
                    "status": "completed",
                    "progress": 100,
                    "step": "Done",
                    "track_id": track["id"],
                    "finished_at": time.time(),
                },
                db_path=self.db_path,
            )
            self.broker.publish("job.completed", {"job": done, "track": track})
            self.broker.publish(
                "engine.status",
                {
                    "ready": self.engine.ready,
                    "error": self.engine.error,
                    "message": self.engine.message,
                    "engine_version": self.engine.engine_version,
                    "gpu": gpu,
                    "activity": self.engine.get_activity_snapshot(),
                },
            )
        except Exception as exc:
            if self._is_cancelled(job_id) or isinstance(exc, InterruptedError):
                self.engine.activity_phase = "ready" if self.engine.ready else "error"
                self.engine.activity_detail = "Idle · Cancelled"
                cancelled = db.update_job(
                    job_id,
                    {
                        "status": "cancelled",
                        "step": "Cancelled",
                        "error": None,
                        "finished_at": time.time(),
                    },
                    db_path=self.db_path,
                )
                self.broker.publish("job.cancelled", cancelled or {"id": job_id, "status": "cancelled"})
                self.broker.publish(
                    "engine.status",
                    {
                        "ready": self.engine.ready,
                        "error": self.engine.error,
                        "message": self.engine.message,
                        "engine_version": self.engine.engine_version,
                        "activity": self.engine.get_activity_snapshot(),
                    },
                )
                return
            self.engine.activity_phase = "ready" if self.engine.ready else "error"
            self.engine.activity_detail = f"Failed: {exc}"
            failed = db.update_job(
                job_id,
                {
                    "status": "failed",
                    "step": "Failed",
                    "error": str(exc),
                    "finished_at": time.time(),
                },
                db_path=self.db_path,
            )
            self.broker.publish("job.failed", failed or {"id": job_id, "error": str(exc)})
            self.broker.publish(
                "engine.status",
                {
                    "ready": self.engine.ready,
                    "error": self.engine.error,
                    "message": self.engine.message,
                    "engine_version": self.engine.engine_version,
                    "activity": self.engine.get_activity_snapshot(),
                },
            )
