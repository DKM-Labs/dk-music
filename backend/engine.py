"""audio.cpp v0.9.6 process lifecycle, payload builders, and SDXL-Turbo cover service."""
import base64
import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import soundfile as sf

from backend.audio_utils import ensure_model_wav_path
from backend.cover_gen import generate_seeded_cover
from backend.config import (
    ACESTEP_MODEL_DIR,
    ACESTEP_VARIANT_MAP,
    AUDIOCPP_BASE_URL,
    AUDIOCPP_CLI_EXE,
    AUDIOCPP_CONFIG_PATH,
    AUDIOCPP_HOST,
    AUDIOCPP_MANAGER_PY,
    AUDIOCPP_PORT,
    AUDIOCPP_SERVER_EXE,
    AUDIOCPP_SPECS_DIR,
    MODEL_CATALOG,
    MODELS_DIR,
    OUTPUT_DIR,
    ROOT_DIR,
    YUE2_MAIN_MAP,
    YUE2_MODEL_DIR,
    YUE2_VAE_MAP,
)


class AudioCppEngine:
    """Manages audiocpp_server.exe, package installs, generation, and SDXL cover art."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._active_client: Optional[httpx.Client] = None
        self._session_sig: Optional[tuple] = None
        self._gpu_info: Optional[dict[str, Any]] = None
        self._log_callback: Optional[Callable[[str, Optional[int], str], None]] = None

        self.ready: bool = False
        self.error: Optional[str] = None
        self.message: str = "Starting local inference engine..."
        self.engine_version: str = "0.9.6"
        self.backend: str = "cuda"
        self.activity_phase: str = "booting"
        self.activity_detail: str = "Starting local inference engine..."
        self.loaded_in_vram: bool = False
        self.last_log_line: str = ""
        self.last_elapsed: Optional[float] = None
        self._vae_decode_chunks: int = 0

    def get_activity_snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.activity_phase,
            "detail": self.activity_detail,
            "loaded_in_vram": self.loaded_in_vram,
            "last_log": self.last_log_line,
            "last_elapsed": self.last_elapsed,
        }

    def set_log_callback(self, cb: Optional[Callable[[str, Optional[int], str], None]]) -> None:
        self._log_callback = cb

    def installed_packages_status(self) -> dict[str, dict[str, bool]]:
        return {
            "yue2": {
                k: (YUE2_MODEL_DIR / fname).is_file()
                for k, (fname, _) in YUE2_MAIN_MAP.items()
            }
            | {
                "vae_f16": (YUE2_MODEL_DIR / "yue2-vae-f16.gguf").is_file(),
                "vae_f32": (YUE2_MODEL_DIR / "yue2-vae-f32.gguf").is_file(),
            },
            "ace_step": {
                k: (ACESTEP_MODEL_DIR / rel).is_file()
                for k, (rel, _) in ACESTEP_VARIANT_MAP.items()
            },
        }

    def list_catalog(self) -> list[dict[str, Any]]:
        status = self.installed_packages_status()
        items = []
        for item in MODEL_CATALOG:
            fam_status = status.get(item["family"], {})
            items.append({
                **item,
                "installed": bool(fam_status.get(item["variant"], False)),
            })
        return items

    def get_gpu_info(self, refresh: bool = False) -> dict[str, Any]:
        if self._gpu_info is not None and not refresh:
            return self._gpu_info
        info: dict[str, Any] = dict(self._gpu_info) if self._gpu_info else {
            "name": "NVIDIA RTX 5080",
            "vram_total_mb": 16275,
            "vram_free_mb": None,
        }
        if refresh:
            try:
                res = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,memory.total,memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                first = (res.stdout or "").strip().splitlines()[0] if res.stdout else ""
                parts = [p.strip() for p in first.split(",")]
                if len(parts) >= 3:
                    info = {
                        "name": parts[0] or info["name"],
                        "vram_total_mb": int(float(parts[1])),
                        "vram_free_mb": int(float(parts[2])),
                    }
                    self._gpu_info = info
                    return info
            except Exception:
                pass
        if AUDIOCPP_CLI_EXE.is_file():
            try:
                res = subprocess.run(
                    [str(AUDIOCPP_CLI_EXE), "--list-devices", "--backend", "cuda", "--json"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                for line in res.stdout.splitlines():
                    line = line.strip()
                    if line.startswith("{"):
                        parsed = json.loads(line)
                        for dev in parsed.get("devices", []):
                            if dev.get("backend") == "cuda":
                                mem = dev.get("memory") or {}
                                total_b = mem.get("total_bytes")
                                free_b = mem.get("free_bytes")
                                info = {
                                    "name": dev.get("description") or info["name"],
                                    "vram_total_mb": round(total_b / (1024 * 1024)) if total_b else info["vram_total_mb"],
                                    "vram_free_mb": round(free_b / (1024 * 1024)) if free_b else None,
                                }
                                break
                        break
            except Exception:
                pass
        self._gpu_info = info
        return info

    def install_package(self, package_id: str) -> None:
        if not AUDIOCPP_MANAGER_PY.is_file():
            raise RuntimeError(f"Missing model manager script: {AUDIOCPP_MANAGER_PY}")
        cmd = [
            sys.executable,
            str(AUDIOCPP_MANAGER_PY),
            "--specs-dir",
            str(AUDIOCPP_SPECS_DIR),
            "install",
            package_id,
            "--models-root",
            str(MODELS_DIR),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            err = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"Failed to install {package_id}: {err}")

    def _ensure_yue2_files(self, quantization: str, vae_precision: str = "f16") -> tuple[str, str]:
        main_file, main_pkg = YUE2_MAIN_MAP.get(quantization, YUE2_MAIN_MAP["q8_0"])
        vae_file, vae_pkg = YUE2_VAE_MAP.get(vae_precision, YUE2_VAE_MAP["f16"])
        if not (YUE2_MODEL_DIR / main_file).is_file():
            self._emit_log(f"Downloading {main_pkg}...", 10, f"Installing {main_pkg}")
            self.install_package(main_pkg)
        if not (YUE2_MODEL_DIR / vae_file).is_file():
            self._emit_log(f"Downloading {vae_pkg}...", 14, f"Installing {vae_pkg}")
            self.install_package(vae_pkg)
        return main_file, vae_file

    def _ensure_acestep_file(self, variant: str) -> Path:
        rel_path, pkg_id = ACESTEP_VARIANT_MAP.get(variant, ACESTEP_VARIANT_MAP["xl_turbo_q8dit"])
        gguf_path = ACESTEP_MODEL_DIR / rel_path
        if not gguf_path.is_file():
            self._emit_log(f"Downloading {pkg_id}...", 10, f"Installing {pkg_id}")
            self.install_package(pkg_id)
        return gguf_path

    def _emit_log(self, line: str, progress: Optional[int] = None, step: str = "") -> None:
        cb = self._log_callback
        if cb is not None:
            cb(step, progress, line)

    def _log_reader(self, proc: subprocess.Popen) -> None:
        if proc.stdout is None:
            return
        for raw_line in iter(proc.stdout.readline, ""):
            line = raw_line.strip()
            if not line:
                continue
            print(f"[audio.cpp] {line}", flush=True)
            if "path=/health" in line:
                continue

            step = ""
            prog: Optional[int] = None
            if "runtime.load.phase inspect" in line or "runtime.load.phase load" in line:
                step, prog = "Loading model weights...", 16
                self.activity_phase = "loading"
            elif "runtime.load.phase loaded" in line:
                step, prog = "Model loaded on GPU", 20
                self.loaded_in_vram = True
                self.activity_phase = "generating"
            elif "yue2.ar.init_ms" in line or "weights.upload_progress" in line:
                step, prog = "Uploading model weights to GPU...", 22
            elif "yue2.plan_ms" in line:
                step, prog = "Planning symbolic score...", 28
            elif "yue2.semantic.abc_generate_ms" in line:
                step, prog = "Generating semantic audio tokens...", 42
            elif "yue2.ar.generate.prefill_ms" in line:
                step, prog = "Decoding semantic tokens...", 54
            elif "yue2.ar.generate.total_ms" in line:
                step, prog = "Synthesizing acoustic flow...", 74
            elif "yue2.nar." in line:
                step, prog = "Rendering acoustic flow latents...", 84
            elif "yue2.vae." in line:
                step, prog = "Decoding audio waveform...", 93
            elif "ace_step.planner.weights" in line:
                step, prog = "Loading planner weights to GPU...", 22
            elif "ace_step.vae.decoder.weights" in line:
                step, prog = "Loading audio decoder to GPU...", 27
            elif "ace_step.dit.weights" in line:
                step, prog = "Loading diffusion backbone to GPU...", 32
            elif "ace_step.text_encoder.weights" in line:
                step, prog = "Loading text encoder to GPU...", 37
                self.loaded_in_vram = True
            elif "ace_step.planner.cot." in line:
                step, prog = "Planning musical structure & tempo...", 45
            elif "ace_step.planner.code." in line:
                step, prog = "Generating musical semantic codes...", 53
            elif (
                "ace_step.condition_encoder." in line
                or "ace_step.text_encoder.encode" in line
                or "ace_step.pre_dit." in line
            ):
                step, prog = "Encoding prompt, lyrics & audio...", 61
            elif "ace_step.diffusion.schedule_steps" in line:
                step, prog = "Running diffusion sampling...", 70
            elif "ace_step.diffusion.sampling_loop_ms" in line:
                step, prog = "Diffusion complete, preparing decode...", 84
            elif (
                "ace_step.vae.decode.chunk_frames" in line
                or "ace_step.vae.decode.graph.ensure_ms" in line
                or "ace_step.vae.decode.input_upload_ms" in line
                or "ace_step.vae.decode.chunk_decode_ms" in line
            ):
                if "ace_step.vae.decode.chunk_frames" in line:
                    self._vae_decode_chunks = 0
                next_chunk = self._vae_decode_chunks + 1
                step = (
                    f"Decoding 48 kHz stereo waveform (chunk {next_chunk})..."
                    if self._vae_decode_chunks > 0
                    else "Decoding 48 kHz stereo waveform..."
                )
                prog = min(94, 89 + self._vae_decode_chunks)
            elif "ace_step.vae.decode.total_ms" in line:
                self._vae_decode_chunks += 1
                prog = min(94, 89 + self._vae_decode_chunks)
                step = f"Decoded VAE chunk {self._vae_decode_chunks}..."
            elif (
                "ace_step.vae.decode.runtime_total_ms" in line
                or "ace_step.session.vae_decode_ms" in line
            ):
                step, prog = "Finalizing audio output...", 95
            elif "session.wall_ms" in line:
                step, prog = "Audio synthesized, saving track...", 97

            self.last_log_line = line
            if step:
                self.activity_detail = step
            self._emit_log(line, prog, step)

    def _stop_locked(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._proc = None
        self._session_sig = None

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def cancel_active(self) -> None:
        """Abort any in-flight inference request and terminate audiocpp_server.exe."""
        client = self._active_client
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
        self.stop()
        self.loaded_in_vram = False

    def unload_models(self) -> dict[str, Any]:
        try:
            r = httpx.post(f"{AUDIOCPP_BASE_URL}/v1/tasks/unload_all_models", timeout=15.0)
            if r.status_code == 200:
                self.loaded_in_vram = False
                self.activity_phase = "ready"
                self.activity_detail = "Idle · VRAM released"
                self.get_gpu_info(refresh=True)
                return r.json()
        except Exception:
            pass
        return {"unloaded": []}

    def ensure_engine(
        self,
        active_family: str = "ace_step",
        quantization: str = "q8_0",
        vae_precision: str = "f16",
        ar_lora: str = "",
        ar_lora_scale: float = 1.0,
        nar_lora: str = "",
        nar_lora_scale: float = 1.0,
        ace_variant: str = "xl_turbo_q8dit",
        ace_lora: str = "",
        ace_lora_scale: float = 1.0,
        perf_mode: str = "cuda_perf",
        mem_saver: bool = True,
    ) -> None:
        if not AUDIOCPP_SERVER_EXE.is_file():
            raise RuntimeError(f"audiocpp_server.exe not found at {AUDIOCPP_SERVER_EXE}")

        if active_family == "yue2":
            yue2_main, yue2_vae = self._ensure_yue2_files(quantization, vae_precision)
        else:
            yue2_main, _ = YUE2_MAIN_MAP.get(quantization, YUE2_MAIN_MAP["q8_0"])
            yue2_vae, _ = YUE2_VAE_MAP.get(vae_precision, YUE2_VAE_MAP["f16"])

        if active_family == "ace_step":
            ace_gguf_path = self._ensure_acestep_file(ace_variant)
        else:
            rel_path, _ = ACESTEP_VARIANT_MAP.get(ace_variant, ACESTEP_VARIANT_MAP["xl_turbo_q8dit"])
            ace_gguf_path = ACESTEP_MODEL_DIR / rel_path

        perf = perf_mode if perf_mode in ("off", "cuda_perf") else "cuda_perf"
        ar_lora_c = ar_lora.strip()
        nar_lora_c = nar_lora.strip()
        ace_lora_c = ace_lora.strip()
        gpu_vram_mb = int((self.get_gpu_info() or {}).get("vram_total_mb") or 0)
        ace_mem_saver = bool(mem_saver) or (0 < gpu_vram_mb <= 18432)

        sig = (
            yue2_main,
            yue2_vae,
            str(ace_gguf_path) if ace_gguf_path.is_file() else "",
            perf,
            bool(mem_saver),
            ace_mem_saver,
            ar_lora_c,
            round(float(ar_lora_scale), 4),
            nar_lora_c,
            round(float(nar_lora_scale), 4),
            ace_lora_c,
            round(float(ace_lora_scale), 4),
        )

        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._session_sig == sig:
                return

            self._stop_locked()

            models_cfg = []
            if (YUE2_MODEL_DIR / yue2_main).is_file() and (YUE2_MODEL_DIR / yue2_vae).is_file():
                yue_sess: dict[str, Any] = {
                    "yue2.model_gguf": yue2_main,
                    "yue2.vae_gguf": yue2_vae,
                    "yue2.perf_mode": perf,
                    "yue2.mem_saver": bool(mem_saver),
                }
                if ar_lora_c:
                    yue_sess["yue2.ar_lora"] = ar_lora_c
                    yue_sess["yue2.ar_lora_scale"] = float(ar_lora_scale)
                if nar_lora_c:
                    yue_sess["yue2.nar_lora"] = nar_lora_c
                    yue_sess["yue2.nar_lora_scale"] = float(nar_lora_scale)
                models_cfg.append({
                    "id": "yue2",
                    "family": "yue2",
                    "path": str(YUE2_MODEL_DIR),
                    "task": "gen",
                    "mode": "offline",
                    "session_options": yue_sess,
                })

            if ace_gguf_path.is_file():
                ace_sess: dict[str, Any] = {
                    "ace_step.perf_mode": perf,
                    "ace_step.mem_saver": ace_mem_saver,
                }
                if not ace_mem_saver and perf == "cuda_perf":
                    ace_sess["ace_step.vae_tile_frames"] = 512
                    ace_sess["ace_step.vae_tile_overlap_frames"] = 64
                if ace_lora_c:
                    ace_sess["ace_step.lora"] = ace_lora_c
                    ace_sess["ace_step.lora_scale"] = float(ace_lora_scale)
                models_cfg.append({
                    "id": "ace_step",
                    "family": "ace_step",
                    "path": str(ace_gguf_path),
                    "task": "gen",
                    "mode": "offline",
                    "session_options": ace_sess,
                })

            config = {
                "host": AUDIOCPP_HOST,
                "port": AUDIOCPP_PORT,
                "backend": "cuda",
                "device": 0,
                "threads": 8,
                "lazy_load": True,
                "max_loaded_models": 1,
                "busy_timeout_ms": 900000,
                "ui": False,
                "ui_management": False,
                "models": models_cfg,
            }
            AUDIOCPP_CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")

            self._proc = subprocess.Popen(
                [
                    str(AUDIOCPP_SERVER_EXE),
                    "--config",
                    str(AUDIOCPP_CONFIG_PATH),
                    "--no-ui",
                    "--log",
                    "--load-progress",
                    "1",
                ],
                cwd=str(ROOT_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            threading.Thread(target=self._log_reader, args=(self._proc,), daemon=True).start()

            deadline = time.monotonic() + 25.0
            last_err = None
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    raise RuntimeError(f"audiocpp_server exited unexpectedly (code {self._proc.returncode})")
                try:
                    resp = httpx.get(f"{AUDIOCPP_BASE_URL}/health", timeout=1.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        self.engine_version = data.get("version", "0.9.6")
                        self.backend = data.get("backend", "cuda")
                        self._session_sig = sig
                        return
                except Exception as exc:
                    last_err = exc
                time.sleep(0.25)

            raise RuntimeError(f"Timed out waiting for audiocpp_server health check: {last_err}")

    def startup(self) -> None:
        try:
            self.activity_phase = "booting"
            self.activity_detail = "Booting local inference server..."
            self.message = "Booting audio.cpp v0.9.6 (CUDA 13.3)..."
            pkgs = self.installed_packages_status()
            default_fam = "ace_step" if pkgs["ace_step"].get("xl_turbo_q8dit") else "yue2"
            self.ensure_engine(active_family=default_fam)
            self.get_gpu_info(refresh=True)
            self.message = f"audio.cpp v{self.engine_version} ready (RTX 5080 · CUDA 13.3)."
            self.activity_phase = "ready"
            self.activity_detail = "Idle · Ready"
            self.ready = True
        except Exception as exc:
            self.error = str(exc)
            self.activity_phase = "error"
            self.activity_detail = f"Engine error: {exc}"
            self.message = f"Failed to initialize audio.cpp: {exc}"

    @staticmethod
    def resolve_auto_guidance(params: dict[str, Any]) -> float:
        """Choose the recommended guidance scale for the active engine, checkpoint, and route."""
        family = params.get("engine_model", "ace_step")
        if family == "yue2":
            cot = params.get("cot", "off")
            if params.get("abc_override") and cot == "off":
                cot = "melody"
            return 1.01 if cot == "off" else 1.0

        route = params.get("ace_route", "text2music")
        if route == "extract":
            return 7.0
        variant = params.get("ace_variant", "xl_turbo_q8dit")
        if variant in ("xl_sft_q8dit", "base_q8_0"):
            return 5.0
        return 1.0

    @staticmethod
    def build_yue2_payload(params: dict[str, Any]) -> tuple[dict[str, Any], str]:
        lyrics = (params.get("lyrics") or "").strip()
        if not lyrics:
            raise ValueError("Lyrics (or [instrumental]) are required for YuE2.")
        cot_val = params.get("cot", "off")
        if cot_val not in ("off", "melody", "full"):
            cot_val = "off"
        abc_override = (params.get("abc_override") or "").strip()
        if abc_override and cot_val == "off":
            cot_val = "melody"

        auto_guidance = bool(params.get("auto_guidance", False))
        guidance_val = (
            AudioCppEngine.resolve_auto_guidance(params)
            if auto_guidance
            else float(params.get("guidance", 1.01))
        )

        options: dict[str, Any] = {
            "style": (params.get("style") or "").strip(),
            "cot": cot_val,
            "guidance_scale": guidance_val,
        }
        if abc_override:
            options["abc"] = abc_override
        max_tok_raw = int(params.get("semantic_max_tokens") or 0)
        if max_tok_raw > 0:
            max_tok = max(200, max_tok_raw)
            options["semantic_max_tokens"] = max_tok
            options["semantic_min_tokens"] = min(200, max_tok)

        payload = {
            "model": "yue2",
            "request": {
                "text": lyrics,
                "seed": max(0, int(params.get("seed", 42))),
                "num_inference_steps": max(1, int(params.get("steps", 8))),
                "options": options,
            },
        }
        default_info = abc_override if abc_override else (
            "(Chain-of-Thought disabled)" if cot_val == "off" else "(No ABC score returned)"
        )
        return payload, default_info

    @staticmethod
    def build_acestep_payload(params: dict[str, Any]) -> tuple[dict[str, Any], str]:
        route = params.get("ace_route", "text2music")
        if route not in ("text2music", "complete", "lego", "extract", "cover", "cover-nofsq", "repaint"):
            route = "text2music"

        source_audio = (params.get("source_audio") or "").strip()
        if route in ("lego", "extract", "cover", "cover-nofsq", "repaint") and not source_audio:
            raise ValueError(f"Route '{route}' requires a source audio file.")
        if source_audio and route != "text2music":
            source_audio = ensure_model_wav_path(source_audio)

        options: dict[str, Any] = {
            "route": route,
            "language": (params.get("language") or "en").strip() or "en",
            "sampler_mode": params.get("sampler_mode") if params.get("sampler_mode") in ("euler", "heun") else "euler",
            "enable_thinking": bool(params.get("enable_thinking", True)),
        }
        lyrics = (params.get("lyrics") or "").strip()
        if lyrics:
            options["lyrics"] = lyrics
        dur = float(params.get("duration_sec") or -1)
        if dur > 0:
            options["duration_sec"] = dur
        neg = (params.get("negative_prompt") or "").strip()
        if neg:
            options["negative_prompt"] = neg
        bpm = params.get("bpm")
        if bpm is not None and int(bpm) > 0:
            options["bpm"] = int(bpm)
        keyscale = (params.get("keyscale") or "").strip()
        if keyscale:
            options["keyscale"] = keyscale
        timesig = (params.get("timesignature") or "").strip()
        if timesig:
            options["timesignature"] = timesig
        ref_audio = (params.get("reference_audio") or "").strip()
        if ref_audio:
            options["reference_audio"] = ensure_model_wav_path(ref_audio)
        auto_guidance = bool(params.get("auto_guidance", False))
        if auto_guidance:
            options["guidance_scale"] = AudioCppEngine.resolve_auto_guidance(params)
        elif params.get("guidance") is not None:
            options["guidance_scale"] = float(params.get("guidance", 1.0))
        track_name = (params.get("track_name") or "").strip()
        if route in ("lego", "extract") and track_name:
            options["track_name"] = track_name
        if route in ("cover", "cover-nofsq"):
            options["audio_cover_strength"] = float(params.get("audio_cover_strength", 1.0))
        if route == "repaint":
            r_start = params.get("repainting_start")
            r_end = params.get("repainting_end")
            if r_start is None or r_end is None or float(r_end) <= float(r_start):
                raise ValueError("Repaint route requires valid start < end seconds.")
            options["repainting_start"] = float(r_start)
            options["repainting_end"] = float(r_end)
            options["repaint_mode"] = params.get("repaint_mode", "balanced")
            options["repaint_strength"] = float(params.get("repaint_strength", 0.5))

        req_obj: dict[str, Any] = {
            "text": (params.get("style") or "").strip(),
            "seed": max(0, int(params.get("seed", 42))),
            "num_inference_steps": max(1, int(params.get("steps", 8))),
            "options": options,
        }
        if source_audio and route != "text2music":
            req_obj["audio"] = source_audio

        variant = params.get("ace_variant", "xl_turbo_q8dit")
        g_display = options.get("guidance_scale", 1.0)
        g_tag = f"{g_display} (auto)" if auto_guidance else f"{g_display}"
        summary = (
            f"Engine: ACE-Step 1.5 ({variant})\n"
            f"Route: {route} | Language: {options['language']} | Sampler: {options['sampler_mode']}\n"
            f"Steps: {req_obj['num_inference_steps']} | Guidance: {g_tag} | Thinking: {options['enable_thinking']}"
        )
        return {"model": "ace_step", "request": req_obj}, summary

    def run_generation(
        self,
        params: dict[str, Any],
        on_progress: Optional[Callable[[str, Optional[int], str], None]] = None,
    ) -> dict[str, Any]:
        family = params.get("engine_model", "ace_step")
        if family not in ("ace_step", "yue2"):
            family = "ace_step"

        self.set_log_callback(on_progress)
        self._vae_decode_chunks = 0
        self.activity_phase = "generating"
        self.activity_detail = "Preparing generation session..."
        t0 = time.perf_counter()
        try:
            self._emit_log("Configuring engine session...", 6, "Preparing generation session...")
            self.ensure_engine(
                active_family=family,
                quantization=params.get("quantization", "q8_0"),
                vae_precision=params.get("vae_precision", "f16"),
                ar_lora=params.get("ar_lora", ""),
                ar_lora_scale=float(params.get("ar_lora_scale", 1.0)),
                nar_lora=params.get("nar_lora", ""),
                nar_lora_scale=float(params.get("nar_lora_scale", 1.0)),
                ace_variant=params.get("ace_variant", "xl_turbo_q8dit"),
                ace_lora=params.get("ace_lora", ""),
                ace_lora_scale=float(params.get("ace_lora_scale", 1.0)),
                perf_mode=params.get("perf_mode", "cuda_perf"),
                mem_saver=bool(params.get("mem_saver", True)),
            )

            if family == "yue2":
                payload, info_text = self.build_yue2_payload(params)
                prefix = "yue2"
                variant = params.get("quantization", "q8_0")
                route = "gen"
            else:
                payload, info_text = self.build_acestep_payload(params)
                prefix = "ace"
                variant = params.get("ace_variant", "xl_turbo_q8dit")
                route = params.get("ace_route", "text2music")

            gpu_vram_mb = int((self.get_gpu_info() or {}).get("vram_total_mb") or 0)
            if family == "ace_step" and not bool(params.get("mem_saver", True)) and 0 < gpu_vram_mb <= 18432:
                self._emit_log(
                    "[engine] 16 GB VRAM detected — enabling phase buffer release (mem_saver) to prevent VRAM paging stall.",
                    None,
                    "",
                )

            self._emit_log("Running model inference on GPU...", 12, "Running model inference on GPU...")
            try:
                with httpx.Client(timeout=900.0) as client:
                    self._active_client = client
                    resp = client.post(
                        f"{AUDIOCPP_BASE_URL}/v1/tasks/run",
                        json=payload,
                    )
            except httpx.TimeoutException as exc:
                raise RuntimeError(
                    "audio.cpp inference timed out after 900s. For long tracks, enable 'Release VRAM after generation' and retry."
                ) from exc
            except httpx.RequestError as exc:
                if self._proc is not None and self._proc.poll() is not None:
                    raise RuntimeError(
                        f"audio.cpp server exited unexpectedly (code {self._proc.returncode}) during inference."
                    ) from exc
                raise RuntimeError(f"audio.cpp server connection error: {exc}") from exc
            finally:
                self._active_client = None
            if resp.status_code != 200:
                detail = resp.text
                try:
                    detail = resp.json().get("error", {}).get("message", detail)
                except Exception:
                    pass
                raise RuntimeError(detail)

            result = resp.json()
            audio_b64 = result.get("audio")
            if not audio_b64:
                raise RuntimeError("audio.cpp returned no audio payload.")

            wav_bytes = base64.b64decode(audio_b64)
            seed = int(params.get("seed", 42))
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            ms = int((time.time() % 1) * 1000)
            out_name = f"{prefix}_{timestamp}_{ms:03d}_seed{seed}.wav"
            out_path = OUTPUT_DIR / out_name
            out_path.write_bytes(wav_bytes)

            info = sf.info(io.BytesIO(wav_bytes))
            for art in result.get("artifacts", []):
                if art.get("id") == "score" and art.get("payload"):
                    info_text = base64.b64decode(art["payload"]).decode("utf-8", errors="replace").strip()
                    break

            timing = result.get("timing") or {}
            rtf = timing.get("rtf")
            elapsed = round(time.perf_counter() - t0, 1)
            self.last_elapsed = elapsed
            self.loaded_in_vram = True

            effective_guidance = (
                self.resolve_auto_guidance(params)
                if bool(params.get("auto_guidance", False))
                else float(params.get("guidance", 1.0))
            )

            return {
                "filename": out_name,
                "family": family,
                "variant": variant,
                "route": route,
                "style": (params.get("style") or "").strip(),
                "lyrics": (params.get("lyrics") or "").strip(),
                "seed": seed,
                "steps": int(params.get("steps", 8)),
                "guidance": effective_guidance,
                "duration": round(float(info.duration), 2),
                "sample_rate": int(info.samplerate),
                "channels": int(info.channels),
                "size_mb": round(len(wav_bytes) / (1024 * 1024), 2),
                "rtf": round(float(rtf), 3) if rtf is not None else None,
                "elapsed": elapsed,
                "abc_or_info": info_text,
                "params": params,
            }
        finally:
            self.set_log_callback(None)

    def generate_cover(self, prompt: str, seed: int = 42) -> dict[str, str]:
        return generate_seeded_cover(prompt=prompt, seed=seed)
