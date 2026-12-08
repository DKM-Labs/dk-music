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
- **Studio DAW Workspace (`/api/projects`)**
  - Multitrack timeline with snap-to-grid clip move/trim, split-at-playhead, seekable ruler, zoom, per-track lanes, and volume/pan automation lanes.
  - Mixer with master gain, per-track volume/pan/mute/solo, and a live peak/RMS master meter; clip inspector for start, offset, duration, gain, fades, loop, reverse, and pitch (−24 to +24 semitones).
  - Chat-style command bar (rename track, BPM, add track, mute/solo, volume, split at playhead, help) and a microphone recorder that converts takes to WAV and adds them at the playhead.
  - One-click project duplication (tracks, clips, and asset files) and bounded playback/transform caches.
  - MIDI tracks with a C4–C6 piano roll and a built-in subtractive synth (sine/triangle/sawtooth/square + ADSR), plus Standard MIDI File import/export.
  - Serial effects rack (reverb, delay, compressor, 3-band EQ, distortion, chorus) with bypass, reorder, and remove; effects are playback-only and not baked into exports.
  - Stem splitting through the ACE-Step `extract` route (12 ACE stems) and mix/stem/range export to 48 kHz stereo WAV or a per-track stems ZIP.
- **ACE-Step 1.5 LoRA / LoKR Training**
  - Managed trainer environment: shallow-clones the [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) repo into `training/ACE-Step-1.5`, installs it into an isolated `uv` virtualenv, and downloads the VAE + `Qwen3-Embedding-0.6B` plus the selected base checkpoint into `models/ACE-Step1.5-HF` (XL/2B Turbo, SFT, and Base variants).
  - Dataset builder: create named datasets, upload audio (normalized to WAV) or import existing library tracks with style captions and lyrics, edit per-sample caption/lyrics/BPM/key/language/instrumental metadata, and cache two-pass VAE + Qwen3 + DiT encodings as `.pt` tensors.
  - LoRA (PEFT) and LoKR (LyCORIS) runs with rank/alpha, attention scope (`both`/`self`/`cross`), target modules, learning rate, epochs, batch size, gradient accumulation, save interval, optimizer/scheduler, CFG ratio, seed, gradient checkpointing, and encoder offload.
  - Live run monitoring with epoch/step/loss history, an SSE log stream, adapter discovery under `models/adapters/`, and one-click adapter loading into the generation Parameters.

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
│   ├── studio_service.py      # Studio assets, mixdown/stems, automation, MIDI synth
│   ├── stem_split.py          # ACE-Step extract payloads for the 12 stems
│   ├── midi_utils.py          # Dependency-free Standard MIDI File parse/write
│   ├── training_service.py    # ACE-Step 1.5 trainer env, dataset builder, LoRA/LoKR runs
│   └── routes/                # FastAPI routers (jobs, media, models, presets, studio, system, tracks, training)
├── frontend/
│   ├── package.json           # Vite 6 + React 19 + Tailwind CSS v4 + WaveSurfer 7
│   ├── vite.config.ts         # Dev proxy (/api, /outputs -> 127.0.0.1:7860)
│   └── src/                   # UI components, hooks, types, parameter guide, API client
│       ├── api/projectClient.ts         # Studio API client (/api/projects/*)
│       ├── api/trainingClient.ts        # Training API client (/api/training/*)
│       ├── components/studio/           # Timeline, mixer, piano roll, effects rack, project rail
│       ├── components/TrainingPanel.tsx # Dataset builder, run config, adapters
│       ├── lib/audioEngine.ts           # WebAudio multitrack player (clips, MIDI, FX, automation)
│       ├── lib/effects.ts               # WebAudio effect definitions and chain builder
│       ├── lib/synth.ts                 # Subtractive synth scheduling and offline rendering
│       ├── lib/waveform.ts              # Clip waveform peak loading and caching
│       ├── types/project.ts             # Studio project/track/clip contracts
│       └── types/training.ts            # Training request/response types
├── outputs/                   # Git-ignored generated audio: tracks, covers, exports
│   └── project_assets/        # Per-project clip assets at outputs/project_assets/<project_id>/
├── training/                  # Git-ignored trainer workspace: ACE-Step-1.5/, datasets/, runs/
├── models/                    # Git-ignored weights: ACE-Step1.5-HF/, adapters/, GGUF models
└── tests/
    ├── test_backend.py        # Automated SQLite, audio, cover, Studio, and API tests
    ├── test_stem_split.py     # Stem payload, job registration, and grouping tests
    ├── test_midi_utils.py     # SMF round-trip, tempo, running-status, and error tests
    └── test_studio_integration.py # End-to-end Studio project, export, and error-contract flows
```

---

## Prerequisites

- **OS**: Windows (recommended for prebuilt `audiocpp_server.exe` CUDA runtime)
- **GPU**: NVIDIA CUDA-capable GPU (16 GB+ VRAM recommended for XL checkpoints; `mem_saver` is auto-enabled when VRAM ≤ 18 GB)
- **Python**: 3.10+ (tested on Python 3.12)
- **Node.js**: 18+ and `npm` (for building or developing the frontend)
- **audio.cpp v0.9.6**: External inference binaries and CUDA DLLs placed in `audio_cpp/` (not tracked in Git due to binary sizes > 100 MB)
- **Training (optional)**: `git` and `uv` on `PATH` to install the ACE-Step 1.5 trainer into an isolated environment, plus disk space for Hugging Face PyTorch checkpoints, dataset tensor caches, and adapters. Training shares the NVIDIA GPU with audio.cpp: it takes the GPU lock and unloads resident models before running.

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

### 4. Set up ACE-Step 1.5 training (optional)

The **Training** tab in the Inspector drawer installs and runs ACE-Step 1.5 fine-tuning alongside the audio.cpp inference stack. Both `git` and `uv` must be on `PATH`. **Install ACE-Step 1.5 trainer** shallow-clones <https://github.com/ace-step/ACE-Step-1.5.git> into `training/ACE-Step-1.5`, runs `uv sync --no-dev`, and verifies `torch`, `transformers`, `diffusers`, `peft`, and `lightning`. Checkpoint downloads use `huggingface_hub` and populate `models/ACE-Step1.5-HF` with the VAE, `Qwen3-Embedding-0.6B`, and the selected base variant.

```text
dk-music/
├── training/                  # Git-ignored trainer workspace
│   ├── ACE-Step-1.5/          # Cloned trainer repo and isolated virtualenv
│   ├── datasets/              # Dataset WAVs, dataset.json, tensors/*.pt
│   └── runs/                  # Per-run meta.json and train.log
└── models/
    ├── ACE-Step1.5-HF/        # Hugging Face PyTorch checkpoints for training
    └── adapters/              # Trained LoRA/LoKR adapters, selectable in Parameters
```

> **Note**: `training/` and `models/` are Git-ignored. HF checkpoints are full PyTorch weights kept separately from the GGUF inference models, and each dataset stores its own WAV copies plus cached `.pt` tensors, so plan disk space accordingly. Editing a sample's metadata invalidates that sample's cached tensor.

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

## Studio (DAW Workspace)

Switch between **Compose** and **Studio** with the workspace toggle in the top transport bar. The selected workspace and current project id are persisted in `localStorage`, so a reload returns to the same project. Studio projects live in SQLite and their audio assets under `outputs/project_assets/<project_id>/`.

### Project model

- A **project** has a name, BPM (default 120), master gain, and a computed duration (the end of the last clip or MIDI note).
- Each project holds ordered **tracks** of kind `audio` or `midi`. Audio tracks hold **clips**; MIDI tracks hold **notes**.
- A **clip** references an audio source inside the project's asset directory plus start, offset, duration, gain, fade in/out, loop, reverse, and pitch (−24 to +24 semitones). Pitch resamples the source by `2^(pitch/12)` and back to the clip duration, so the duration never changes; it is applied before reverse and loop.
- A **MIDI track** stores notes (`midi`, start, duration, velocity), a synth patch, effects, and automation.
- Projects live in the `projects`, `project_tracks`, and `project_clips` tables (tracks and clips cascade on delete); idempotent migrations add newer track JSON fields (effects, notes, synth, automation) and clip loop/reverse/pitch columns to existing databases.
- **Duplicate project** copies every track (effects, notes, synth, automation), every clip (loop, reverse, pitch), and the project's asset files into a new project, rewriting clip sources to the copy's asset directory. The copy is named `<name> (Copy)` unless a name is supplied.
- Deleting a project removes its asset directory as well as its database rows. Per-track limits are 16 effects, 2000 MIDI notes, and 500 automation points per lane.

### Timeline and mixer

- **Projects** are created, renamed, duplicated, and deleted in the left project rail.
- **Tracks**: *Add track* creates an audio track; *Add MIDI track* creates a MIDI track named "Synth" and opens its piano roll.
- **Transport**: Play/Pause and Stop live in the timeline toolbar; Space toggles playback when focus is not in a control.
- **Clips**: drag a clip to move it (audio clips only land on audio tracks), drag either edge to trim, or use *Split* at the playhead. Edits snap to 0.25 s and zoom spans 12–480 px/s.
- **Audio sources**: *Upload* sends a file through `/api/upload-audio` and attaches it as a clip at the playhead; *Import library track* copies a generated track and its audio into the project. A clip source referenced from `outputs/` or `uploads/` is imported into the project asset directory when the clip is created.
- **Mixer**: master gain, per-track volume and pan, mute/solo, track delete, and a live peak/RMS master meter. The clip inspector edits start, offset, duration, gain, fade in/out, loop, reverse, and pitch.
- **Command bar**: a chat-style input accepts `rename track 2 to Drums`, `bpm 128`, `add track Bass` / `add midi track Lead`, `mute`/`solo` (and `unmute`/`unsolo`), `volume Drums 0.5`, `split at 12.5` (or `split` at the playhead), and `help`; arrow keys walk the command history.
- **Recorder**: record from the microphone with a live level meter, preview the take, convert it to WAV, and add it to the project as a clip at the playhead.
- **Automation**: toggle the automation lane on any track, choose Volume or Pan, click to add points, drag to move them, and double-click, right-click, or press Delete to remove. The envelope is applied during both playback and mixdown. Automation PATCHes merge per lane: omitted lanes keep their stored points and an explicit empty list clears a lane.
- **Memory bounds**: decoded sources and transformed (pitch/loop/reverse) clip buffers are trimmed against a 256 MB cache budget, with at most 64 transformed buffers.

### MIDI tracks

MIDI tracks are edited in the **Piano roll** tab (C4–C6). Click the grid to add a note, drag notes to move or resize them, double-click to delete, and use the arrow keys to nudge pitch or time. Notes snap to quarter-beat steps against the project BPM.

Playback and mixdown render MIDI tracks with the built-in subtractive synth: a sine, triangle, sawtooth, or square oscillator plus ADSR and gain, stored per track as `synth` (defaults: sine, 0.01 s attack, 0.1 s decay, 0.7 sustain, 0.2 s release, 0.25 gain).

### Effects

Select a track and open the **Effects** tab to build a serial effect chain: Reverb, Delay, Compressor, 3-band EQ, Distortion, or Chorus. Each effect can be bypassed, reordered, or removed and exposes its own parameters. Effects are applied to Studio playback only; exported mixdowns and stems do not include them.

### Stem splitting

Open a track's **Stems** tab, choose any of the 12 ACE-Step stems (lead vocals, backing vocals, drums, bass, guitar, keys, synth, strings, brass, woodwinds, percussion, FX), and click **Split stems**. Each selected stem becomes its own ACE-Step `extract` GPU job over the track's first clip (requesting all 12 queues 12 separate runs); the default selection is lead vocals, drums, and bass. Extract is implemented only by Base checkpoints, so jobs are pinned to `base_q8_0` (download it from the Models tab if it is not installed). The workspace polls the job queue every 2 seconds and imports each completed stem back into the project as a new track.

### Exports and MIDI I/O

- **Export mix** renders the whole project, or the optional start/end range, to a 48 kHz stereo PCM16 WAV under `outputs/`.
- **Stems (zip)** renders each track to its own unmastered WAV and zips them. Mute/solo still gate stems (a gated track is silent) and automation/volume/pan are baked in, but master gain is not applied.
- Exports require at least one clip or MIDI note, and a single export range is capped at 30 minutes (1800 s).
- **MIDI import** (`.mid`/`.midi`, max 5 MB) appends a file's notes to a MIDI track; **MIDI export** downloads that track as a format 1 Standard MIDI File using the project BPM.

---

## Training (LoRA / LoKR)

ACE-Step 1.5 adapters are trained from the **Training** tab in the Inspector drawer:

1. **Install the trainer and base weights** — under *Trainer & base weights*, install the ACE-Step 1.5 trainer (requires `git` + `uv`) and download the selected checkpoint plus VAE/text-encoder weights.
2. **Create a dataset** — enter a name and click **New**, then add samples with **Upload audio** (multiple files, normalized to WAV) or **From library** (copies the track WAV with its style caption, lyrics, and metadata).
3. **Edit sample metadata** — expand a sample to set its style caption, instrumental flag, lyrics, BPM, key, and language, then save. Dataset-level trigger tag and position (**Prepend** / **Append** / **Replace**) are set above the sample list.
4. **Preprocess tensors** — click **Preprocess .pt** to run two-pass VAE + Qwen3 + DiT encoding (default max duration 240 s). Cached tensors are reused; starting a run preprocesses automatically when the dataset is not fully cached, and *Re-preprocess cached .pt tensors* forces it.
5. **Configure a run** — choose the adapter name, base checkpoint, **LoRA (PEFT)** or **LoKR (LyCORIS)**, rank/alpha, epochs, save interval, learning rate, and optimizer, plus advanced attention scope, gradient accumulation, CFG dropout, seed, gradient checkpointing, and encoder offload options.
6. **Start and monitor** — **Start Training** (or **Preprocess & Start Training**) creates a run card with epoch/step/loss progress, a loss sparkline, and collapsible logs. Only one training or preprocessing task runs at a time; runs can be stopped or deleted.
7. **Use the adapter** — a completed run offers **Load Adapter & Switch to Parameters**, or pick a saved adapter under *Trained adapters* / in **Parameters → Adapter (LoRA / LoKr)** and adjust its scale. Adapters are written to `models/adapters/<run name>/final/` and passed to audio.cpp as `ace_step.lora` / `ace_step.lora_scale`.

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
| `/api/projects` | `GET`, `POST` | List project summaries or create a project (`201 Created`) |
| `/api/projects/{id}` | `GET`, `PATCH`, `DELETE` | Get a full project, update name/BPM/master gain, or delete it with its assets |
| `/api/projects/{id}/duplicate` | `POST` | Duplicate a project with its tracks, clips, and asset files (optional `name`; `201 Created`) |
| `/api/projects/{id}/tracks` | `POST` | Add an audio or MIDI track |
| `/api/projects/{id}/tracks/{track_id}` | `PATCH`, `DELETE` | Update mixer, effects, notes, synth, or automation (omitted automation lanes keep their points), or delete a track |
| `/api/projects/{id}/tracks/{track_id}/split-stems` | `POST` | Queue one ACE-Step `extract` job per stem (`202 Accepted`) |
| `/api/projects/{id}/tracks/{track_id}/clips` | `POST` | Add an audio clip (imports the source from outputs/uploads if needed) |
| `/api/projects/{id}/clips/{clip_id}` | `PATCH`, `DELETE` | Update a clip's track, timing, gain, fades, loop, reverse, or pitch, or delete it |
| `/api/projects/{id}/tracks/{track_id}/import-midi` | `POST` | Append notes from an uploaded `.mid`/`.midi` file to a MIDI track |
| `/api/projects/{id}/tracks/{track_id}/export-midi` | `GET` | Download a MIDI track's notes as a format 1 SMF |
| `/api/projects/{id}/import-track` | `POST` | Copy a library track into the project as an audio track and clip |
| `/api/projects/{id}/export` | `POST` | Render a mix WAV or per-track stems ZIP, optionally for a time range |
| `/api/training/environment` | `GET` | Trainer repo/venv status, available base checkpoints, and downloaded HF weights |
| `/api/training/setup` | `POST` | Start trainer installation or checkpoint download (`202 Accepted`) |
| `/api/training/datasets` | `GET` | List datasets with track and tensor-cache counts |
| `/api/training/datasets` | `POST` | Create a training dataset (`201 Created`) |
| `/api/training/datasets/{name}` | `GET` | Get dataset metadata, samples, and preprocessing status |
| `/api/training/datasets/{name}` | `PATCH` | Update dataset trigger tag, tag position, or genre ratio |
| `/api/training/datasets/{name}` | `DELETE` | Delete a dataset (blocked while an active run uses it) |
| `/api/training/datasets/{name}/upload` | `POST` | Upload and normalize audio into a dataset |
| `/api/training/datasets/{name}/import-tracks` | `POST` | Copy library tracks with captions, lyrics, and metadata into a dataset |
| `/api/training/datasets/{name}/samples/{filename}` | `PATCH` | Edit sample metadata (invalidates its cached tensor) |
| `/api/training/datasets/{name}/samples/{filename}` | `DELETE` | Delete a sample, its audio, and its cached tensor |
| `/api/training/datasets/{name}/preprocess` | `POST` | Start two-pass tensor preprocessing (`202 Accepted`) |
| `/api/training/runs` | `GET` | List training and preprocessing runs |
| `/api/training/runs` | `POST` | Start a LoRA/LoKR training run (`202 Accepted`) |
| `/api/training/runs/{run_id}` | `GET` | Get run status, epoch/step/loss, and logs |
| `/api/training/runs/{run_id}/logs` | `GET` | SSE stream of run log lines |
| `/api/training/runs/{run_id}/stop` | `POST` | Stop an active run and terminate its trainer process |
| `/api/training/runs/{run_id}` | `DELETE` | Delete a stopped or finished run |
| `/api/training/adapters` | `GET` | List discovered LoRA/LoKR/GGUF adapters under `models/adapters/` |
| `/api/training/adapters/{name}` | `DELETE` | Delete a saved adapter |

---

## Testing

The backend test suite uses a `FakeEngine` double so all database, audio conversion, cover generation, FastAPI queue, Studio project/mixdown/export, stem-split, MIDI, and training tests run fast and offline without requiring a GPU or `audiocpp_server.exe`. Studio coverage spans project/track/clip CRUD, asset import, mixdown (gain, fades, mute/solo, pan, automation), mix/stem/range export, loop/reverse, MIDI import/export, stem-split payloads, and schema migrations across `tests/test_backend.py`, `tests/test_studio_integration.py`, `tests/test_stem_split.py`, and `tests/test_midi_utils.py`. Training runs are exercised against a mock ACE-Step trainer script, so no real trainer checkout is needed either:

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
