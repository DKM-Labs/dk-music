# DK Music Studio

A local AI music generation and audio workstation built by [DKM.Labs](https://github.com/DKM-Labs), powered by **FastAPI**, **React 19 + WaveSurfer.js**, and **audio.cpp v0.9.6** (CUDA).

DK Music Studio provides an obsidian dark DAW interface for local music synthesis, audio-to-audio covers, section repainting, track continuation, stem extraction/layering, batch take generation, and live GPU telemetry — all running locally with SQLite persistence and real-time Server-Sent Events (SSE).

---

## Features

- **Dual Local Music Engines (`audio.cpp v0.9.6`)**
  - **ACE-Step 1.5**: 48 kHz stereo diffusion across 50+ languages with 5 checkpoints (`xl_turbo_q8dit`, `xl_sft_q8dit`, `turbo_bf16`, `turbo_q8_0`, `base_q8_0`) and 7 synthesis/editing routes:
    - `text2music` — original track generation from style prompt and lyrics
    - `cover` / `cover-nofsq` — arrangement re-interpretation or direct latent cover
    - `repaint` — regenerate a dragged `[start, end]` waveform region and splice seamlessly
    - `complete` — extend an existing audio track forward in time
    - `lego` — add a new stem layer (vocals, drums, guitar, etc.) onto a mix
    - `extract` — isolate an individual stem from source audio
  - **YuE2-3B**: Autoregressive / non-autoregressive music synthesis (`q8_0`, `q4_0`, `bf16`) with Oobleck VAE (`f16`, `f32`), optional symbolic ABC Chain-of-Thought planning (`off`, `melody`, `full`), ABC score overrides, and AR/NAR LoRA support.
- **Interactive DAW Stage & Parameter Guide**
  - WaveSurfer.js waveform playback with draggable repaint region selection (`RegionsPlugin`).
  - Live parameter impact analysis and checkpoint-specific warnings (e.g., Turbo 8-step caps, CFG guidance behavior, VRAM buffer release).
  - Auto-guidance resolution tuned per engine, checkpoint, and route.
- **FIFO GPU Job Queue & Live Telemetry**
  - SQLite-backed (`WAL` mode) single-GPU job queue with real-time SSE updates (`/api/events`).
  - Batch generation (1–8 takes with sequential or random seeds).
  - Active and queued cancellation, one-click retry (including `mem_saver` override), and live `audio.cpp` phase logs + NVIDIA VRAM monitoring.
- **Universal Audio Upload & Deterministic Cover Art**
  - Accepts `.wav`, `.mp3`, `.flac`, `.ogg`, `.opus`, `.m4a`, `.aac`, `.wma`, `.aiff`, `.aif`, `.webm`, `.mp4`, `.mka`, and `.caf`, normalizing inputs to PCM16 WAV via `soundfile` and `ffmpeg` (`imageio-ffmpeg`).
  - Zero-VRAM deterministic 512×512 seeded gradient cover art generator (`CPU/NumPy` + `Pillow`).
- **Track Library, Presets & Model Manager**
  - Automatic discovery and indexing of `outputs/*.wav` on startup, search/favorites filtering, inline renaming, and one-click *Remix* / *Use as Source* / *Use as Reference* workflows.
  - Built-in (`Indie Acoustic`, `Neon Synthwave`, `Cyber Metal`, `Lo-Fi Chill`) and custom user presets.
  - Built-in model catalog with on-demand package installation via `audio_cpp/tools/model_manager_v2.py` and manual GPU VRAM unloading (`/api/models/unload`).

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────┐
│  Frontend (React 19 + TypeScript + Tailwind v4 + WaveSurfer.js)  │
│  TopTransportBar · InspectorDrawer · CenterStage · TrackRail     │
└───────────────────────────────┬──────────────────────────────────┘
                                │ REST + SSE (/api/*, /outputs/*)
┌───────────────────────────────▼──────────────────────────────────┐
│  Backend (FastAPI + Uvicorn · 127.0.0.1:7860)                    │
│  ├─ backend/app.py         App factory, lifespan, SPA fallback   │
│  ├─ backend/db.py          SQLite (WAL) tracks, jobs, presets    │
│  ├─ backend/jobs.py        FIFO GPU worker & SSE EventBroker     │
│  ├─ backend/engine.py      audio.cpp lifecycle & payload builder │
│  ├─ backend/audio_utils.py Upload & non-WAV to PCM16 conversion  │
│  ├─ backend/cover_gen.py   Seeded gradient album cover renderer  │
│  └─ backend/routes/*       system, jobs, tracks, presets, models │
└───────────────────────────────┬──────────────────────────────────┘
                                │ HTTP (127.0.0.1:8085)
┌───────────────────────────────▼──────────────────────────────────┐
│  Local Inference Runtime (audio_cpp/audiocpp_server.exe · CUDA)  │
│  Models stored under models/ (ACE-Step1.5-GGUF, Yue2-3B-GGUF)    │
└──────────────────────────────────────────────────────────────────┘
```

### Repository Structure

```text
dk-music/
├── server.py                  # Uvicorn entrypoint (127.0.0.1:7860)
├── dev.bat                    # Windows launcher for backend + Vite HMR dev server
├── start_ui.bat               # Windows launcher for production build + browser
├── requirements.txt           # Python backend and test dependencies
├── backend/
│   ├── app.py                 # FastAPI app factory & static/SPA serving
│   ├── config.py              # Paths, model catalog, and built-in presets
│   ├── db.py                  # SQLite schema, migrations, and CRUD helpers
│   ├── engine.py              # audio.cpp server management and payload builders
│   ├── jobs.py                # Single-GPU FIFO job queue and SSE EventBroker
│   ├── audio_utils.py         # Audio decoding & PCM16 WAV normalization
│   ├── cover_gen.py           # Seeded NumPy/PIL cover art generator
│   └── routes/                # FastAPI routers (jobs, media, models, presets, system, tracks)
├── frontend/
│   ├── package.json           # Vite 6 + React 19 + Tailwind CSS v4 + WaveSurfer 7
│   ├── vite.config.ts         # Dev proxy (/api, /outputs -> 127.0.0.1:7860)
│   └── src/                   # UI components, hooks, types, parameter guide, API client
└── tests/
    └── test_backend.py        # Automated SQLite, audio conversion, cover, and API tests
```

---

## Prerequisites

- **OS**: Windows (recommended for prebuilt `audiocpp_server.exe` CUDA runtime)
- **GPU**: NVIDIA CUDA-capable GPU (16 GB+ VRAM recommended for XL checkpoints; `mem_saver` is auto-enabled when VRAM ≤ 18 GB)
- **Python**: 3.10+ (tested on Python 3.12)
- **Node.js**: 18+ and `npm` (for building or developing the frontend)
- **audio.cpp v0.9.6**: External inference binaries and CUDA DLLs placed in `audio_cpp/` (not tracked in Git due to binary sizes > 100 MB)

---

## Setup

### 1. Clone and create the Python environment

```sh
git clone https://github.com/DKM-Labs/dk-music.git
cd dk-music
python -m venv .venv
```

Activate the virtual environment and install Python dependencies:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Install and build the frontend

```sh
npm --prefix frontend install
npm --prefix frontend run build
```

This outputs the production bundle to `frontend/dist/`, which FastAPI serves automatically at `/`.

### 3. Add the `audio.cpp v0.9.6` runtime and models

Place the `audio.cpp v0.9.6` release (containing `audiocpp_server.exe`, `audiocpp_cli.exe`, CUDA DLLs, `model_specs/`, and `tools/model_manager_v2.py`) into `audio_cpp/` at the repository root:

```text
dk-music/
├── audio_cpp/
│   ├── audiocpp_server.exe
│   ├── audiocpp_cli.exe
│   ├── model_specs/
│   └── tools/model_manager_v2.py
└── models/   # Populated automatically on demand via the UI or API
```

> **Note**: Model weights (`models/`) are downloaded on demand from the **Models** tab in the studio UI (or automatically on first generation of an uninstalled variant). Generated `audiocpp_config.json`, `dk_music.db`, `outputs/`, and `uploads/` are created at runtime and excluded from Git.

---

## Running

### Production mode (FastAPI serving built `frontend/dist`)

On Windows, run `start_ui.bat` or start the server directly:

```powershell
.\.venv\Scripts\python.exe server.py
```

Then open <http://127.0.0.1:7860>.

### Development mode (Backend + Vite HMR)

On Windows, run `dev.bat` or launch both processes in separate terminals:

```powershell
# Terminal 1: FastAPI backend (port 7860)
.\.venv\Scripts\python.exe server.py

# Terminal 2: Vite dev server with HMR + API proxy (port 5173)
npm --prefix frontend run dev
```

Open <http://127.0.0.1:5173>.

---

## API Overview

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/status` | `GET` | Engine readiness, GPU VRAM info, installed packages, and queue summary |
| `/api/events` | `GET` | Server-Sent Events stream (`engine.status`, `job.*`, `package.installed`) |
| `/api/jobs` | `GET`, `POST` | List recent jobs or enqueue a new generation job (`202 Accepted`) |
| `/api/jobs/batch` | `POST` | Enqueue 1–8 variation takes (`increment` or `random` seed mode) |
| `/api/jobs/cancel-queued` | `POST` | Cancel all pending queued jobs |
| `/api/jobs/retry-failed` | `POST` | Re-queue all failed jobs |
| `/api/jobs/clear-failed` | `POST` | Remove failed/cancelled jobs from the queue list |
| `/api/jobs/{id}/retry` | `POST` | Retry a failed or cancelled job (with optional `mem_saver` override) |
| `/api/jobs/{id}/dismiss` | `POST` | Dismiss a finished/failed/cancelled job |
| `/api/jobs/{id}` | `DELETE` | Cancel a queued or running job |
| `/api/tracks` | `GET` | List generated/imported tracks (`family`, `favorite`, `q` filters) |
| `/api/tracks/{id}` | `PATCH`, `DELETE` | Update track title/favorite/cover or delete track and WAV file |
| `/api/presets` | `GET`, `POST` | List built-in and custom presets, or save/update a custom preset |
| `/api/presets/{id}` | `DELETE` | Delete a custom preset |
| `/api/models` | `GET` | List model catalog, install status, and GPU info |
| `/api/models/install` | `POST` | Download and install a model package from the catalog |
| `/api/models/unload` | `POST` | Unload active models from GPU VRAM |
| `/api/upload-audio` | `POST` | Upload audio and normalize to PCM16 WAV |
| `/api/covers` | `POST` | Generate a deterministic seeded gradient cover PNG |

---

## Testing

The backend test suite uses a `FakeEngine` double so all database, audio conversion, cover generation, and FastAPI queue tests run fast and offline without requiring a GPU or `audiocpp_server.exe`:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

To verify TypeScript typechecking and the Vite production bundle:

```sh
npm --prefix frontend run build
```

---

## License

DK Music Studio is licensed under the [MIT License](LICENSE).

The external `audio.cpp` runtime (`audio_cpp/`) is developed by ShugoAI LLC and distributed separately under the Apache License 2.0.
