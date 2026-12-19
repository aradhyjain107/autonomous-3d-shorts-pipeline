# Autonomous 3D Shorts & Reels Pipeline

An end-to-end, deterministic Python and Blender 5.3 Cycles production pipeline for generating vertical (`1080x1920`, 30 fps) 3D science & engineering explainer videos—complete with local Kokoro neural narration, 100% Whisper word-for-word alignment verification, cloud-first Google Colab GPU rendering with automatic Apple Silicon Metal fallback, surgical frame/beat re-renders, and scheduled dual-platform publishing to YouTube Shorts and Instagram Reels.

> **Engineering Note:** This system was designed and built through AI-assisted software development and harness engineering—combining deterministic Python orchestration, procedural 3D Blender libraries, automated validation gates, and multi-agent QA specifications.

---

## Architecture Overview

```mermaid
flowchart TD
    A["1. Topic & Script<br/>topic_engine.py + episode_scaffold.py"] --> B["2. Narration & Foley<br/>Kokoro-82M-bf16 TTS + sfx_engine.py"]
    B --> C["3. Whisper Alignment Gate<br/>100% unreconciled word-for-word audit"]
    C --> D["4. Reference & Asset Harvest<br/>reference_engine.py + asset_harvester.py"]
    D --> E["5. Procedural 3D Scene Build<br/>12 blender_lib modules + assets/scene .py"]
    E --> F["6. Deterministic Preflight<br/>scene_validator.py + lookdev stills"]
    F --> G{"7. Visual & Audio QA<br/>qa_auditor.py + parity judge"}
    G -->|Fix needed| H["Surgical Patch<br/>--rerender-frames / --rerender-beats / --remux-audio-only"]
    H --> G
    G -->|PASS| I["8. Cloud-First GPU Render<br/>Colab L4/T4/G4/A100 -> Local Apple M2 Metal fallback"]
    I --> J["9. Mastering & Captions<br/>video_composer.py (-14 LUFS) + caption_engine.py"]
    J --> K["10. Scheduled Publish & Archive<br/>18:30-20:30 IST (YouTube Shorts + IG Reels) + Drive"]
    K --> L["11. Nightly 23:00 IST Council<br/>nightly-council-gate -> upgrade_engine -> patch_gate"]
```

### Core Capabilities
- **27 Pipeline Modules + 12 Reusable Blender 3D Library Modules (`pipeline/blender_lib/`):** Modular procedural world staging (`stage.py`), custom hero props & cutaways (`props_craft.py`), physically calibrated PBR materials (`materials.py`, `uv_pbr.py`), rigid-body/fluid simulation helpers (`physics_engine.py`, `sim_fx.py`), tracked camera rigs (`camera_rig.py`), and compositor passes (`compositor.py`).
- **Cloud-First GPU Rendering with Automatic Local Fallback:** Compiles a packed `.blend` scene once and routes Cycles GPU rendering (`64` adaptive samples + GPU OIDN denoising) to Google Colab (`L4 -> T4 -> G4 -> A100` cascade with detached background drivers, batch frame streaming, and OAuth/OOM auto-recovery). Automatically falls back to local Apple Silicon Metal GPU rendering while preserving already-streamed frames.
- **Strict Audio & Sync QA:** Synthesizes narration with `mlx-community/Kokoro-82M-bf16` (deadpan studio voice), aligns word timestamps via OpenAI Whisper with a 100% unreconciled word-match audit, masters audio to `-14.0 LUFS` / `-1.0 dBTP`, and burns mobile-safe captions (`caption_engine.py`).
- **Surgical Re-Renders:** Fix individual frames (`--rerender-frames 240-310`), specific story beats (`--rerender-beats beat_3`), or audio mixes (`--remux-audio-only` with `-c:v copy`) without re-rendering an entire episode.
- **Disk & Concurrency Safety:** Enforces single-instance locking (`factory_lock.py`) and a `6.0 GB` minimum free disk guard (`MIN_FREE_DISK_GB`) before full renders.
- **Nightly Self-Improvement Gate:** A zero-token trigger gate (`nightly-council-gate`) checks whether new uploads or significant telemetry deltas occurred before invoking the 3-seat nightly review and `patch_gate.py` regression harness.

---

## Repository Structure

```text
autonomous-3d-shorts-pipeline/
├── run_daily.py                         # Main CLI orchestrator (audio, refs, lookdev, render, publish)
├── AUTONOMOUS_WORKFLOW.md               # End-to-end production & multi-agent orchestration playbook
├── CREDENTIALS_SETUP.md                 # Step-by-step OAuth setup for YouTube, Instagram & Colab
├── requirements.txt                     # Python dependencies
├── .env.example                         # Optional environment variable overrides
├── pipeline/
│   ├── config.py                        # Master render, audio, caption, disk & schedule specs
│   ├── topic_engine.py                  # Topic originality validation & history tracking
│   ├── episode_scaffold.py              # Episode folder & boilerplate generator
│   ├── voice_engine.py                  # Kokoro-82M-bf16 MLX narration synthesizer
│   ├── sfx_engine.py                    # Procedural & harvested Foley SFX mixer
│   ├── caption_engine.py                # Mobile-safe ASS/PNG kinetic caption generator
│   ├── reference_engine.py              # Visual reference harvester & anti-copy brief validator
│   ├── benchmark_curator.py             # Dynamic per-episode visual benchmark curation
│   ├── asset_harvester.py               # Commercial-safe CC0/Poly Haven/NIH 3D & PBR harvester
│   ├── audio_harvester.py               # CC0 Foley & sound effect harvester
│   ├── scene_validator.py               # Deterministic raycast, frustum, proxy & emissive gates
│   ├── render_engine.py                 # Speed-first render router (Colab GPU <-> Local Metal)
│   ├── colab_render_backend.py          # Google Colab GPU cascade, batch streaming & auto-recovery
│   ├── colab_monitor.py                 # Detached Colab runtime watchdog & keepalive
│   ├── video_composer.py                # FFmpeg H.264 mastering, loudness normalization & muxing
│   ├── qa_auditor.py                    # Whisper ASR, beat-sync, loudness & visual QA sheets
│   ├── factory_ops.py                   # Preflight, housekeeping & nightly council trigger gate
│   ├── factory_lock.py                  # Cross-process PID lockfile manager
│   ├── daily_review_bundle.py           # Telemetry digest builder for nightly review
│   ├── upgrade_engine.py                # Post-publish retry & self-improvement orchestration
│   ├── patch_gate.py                    # Automated regression test suite for pipeline patches
│   ├── drive_archiver.py                # Checksum-verified archival to Google Drive
│   ├── composio_client.py               # Composio CLI wrapper for YouTube/Instagram publishing
│   ├── security_utils.py                # Secret redaction & strict 0600 credential file writer
│   ├── blender_lib/                     # 12 reusable Blender 5.3 procedural 3D modules
│   │   ├── stage.py                     # Multi-environment sets, lighting moods & Cycles/EEVEE config
│   │   ├── props_craft.py               # Detailed mechanical/scientific hero props & cutaway rigs
│   │   ├── materials.py                 # Calibrated Cycles PBR shaders (glass, metal, skin, fluids)
│   │   ├── uv_pbr.py                    # Procedural UV projection & Poly Haven PBR loader
│   │   ├── geometry.py                  # Mesh builders, bevels, booleans & topology helpers
│   │   ├── characters.py                # Stylized articulated mannequin/hand rigs
│   │   ├── physics_engine.py            # Rigid-body & constraint simulation setup
│   │   ├── sim_fx.py                    # Particle, smoke, water & stress-line FX helpers
│   │   ├── camera_rig.py                # Tracked cameras, DOF, catchlights & cut-key enforcement
│   │   ├── compositor.py                # AgX Punchy color management & subtle glare/vignette
│   │   ├── asset_library.py             # Curated local 3D/HDRI/PBR manifest loader
│   │   └── episode_runtime.py           # Shared beat-timing & frame-range runtime helpers
│   └── uploaders/                       # Dual-platform publishing modules
│       ├── publish_daily.py             # Prime-time scheduler (18:30-20:30 IST, >=20h spacing)
│       ├── youtube_upload.py            # YouTube Shorts (Composio primary + Data API v3 fallback)
│       └── instagram_upload.py          # Instagram Reels (Composio primary + Meta Graph API fallback)
├── scripts/
│   ├── check_setup.py                   # Non-interactive machine & Blender 5.x smoke-test doctor
│   ├── run_housekeeper.sh               # Dynamic-path housekeeping wrapper
│   └── com.shortsfactory.housekeeper.plist.example  # Optional macOS LaunchAgent template
├── docs/                                # Visual style guide, judge rubric, audio/caption specs & flowchart
├── .agents/                             # Multi-agent QA & fixer role specifications + token routing
└── examples/
    └── ep007_soda_can_curved_bottom/    # Complete reference episode (script.json + 3D assets + scene)
```

---

## Prerequisites

- **OS:** macOS on **Apple Silicon (M1/M2/M3/M4)** is the primary supported platform (required out-of-the-box for `mlx-audio` Kokoro TTS and macOS `Avenir Next.ttc` caption font). Linux/Windows can run rendering, validation, and mastering with minor TTS/font configuration changes (see [Limitations](#limitations--known-constraints)).
- **Python:** 3.11+
- **Blender:** **Blender 5.0+** (tested on Blender 5.3) available on `PATH` or `/opt/homebrew/bin/blender`.
- **FFmpeg & FFprobe:** `brew install ffmpeg`
- **OpenAI Whisper CLI:** Installed in your virtual environment (`pip install openai-whisper`).
- **Disk Space:** At least **6 GB** free (enforced automatically by `MIN_FREE_DISK_GB`).

---

## Quick Start: Clone, Install & Run

### 1. Clone the Repository
```bash
git clone https://github.com/aradhyjain107/autonomous-3d-shorts-pipeline
cd autonomous-3d-shorts-pipeline
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# On Apple Silicon Macs (required for local Kokoro-82M-bf16 TTS):
pip install mlx mlx-audio
```

### 3. Configure Environment Variables (Optional)
```bash
cp .env.example .env
# Edit .env if you want to override SHORTS_RENDER_ENGINE (CYCLES or BLENDER_EEVEE)
# or set SHORTS_GOOGLE_DRIVE_MOUNT for automated archival.
```

### 4. Run the Environment & Blender Smoke Test
Verify Python packages, Blender 5.x, FFmpeg, Whisper, disk headroom, and a headless 1-frame Cycles render (`AgX - Punchy`):
```bash
.venv/bin/python scripts/check_setup.py --render
```
A healthy local setup ends with `RESULT: READY` (missing optional Colab/Composio credentials appear as `WARN` and do not block local rendering).

---

## Tutorial: Running an Episode End-to-End

### Option A: Test-Run the Included Example Episode (`ep007_soda_can_curved_bottom`)
Copy the example episode into `episodes/` so it stays untracked by Git:
```bash
mkdir -p episodes
cp -r examples/ep007_soda_can_curved_bottom episodes/ep007_soda_can_curved_bottom
```

1. **Synthesize Narration, Foley & Whisper Timings (`--audio-only`):**
   ```bash
   .venv/bin/python run_daily.py \
     --episode-dir episodes/ep007_soda_can_curved_bottom \
     --audio-only
   ```
   This generates `voice.wav`, runs Whisper word-level alignment (`beat_timings.json`), and audits articulation/pacing.

2. **Run Deterministic Scene Preflight & Lookdev Stills:**
   ```bash
   .venv/bin/python run_daily.py \
     --episode-dir episodes/ep007_soda_can_curved_bottom \
     --audit-lookdev \
     --render-backend local
   ```
   Generates per-beat lookdev stills with burned-in caption previews in `episodes/ep007_soda_can_curved_bottom/build/` and checks exposure, frustum framing, and validator gates.

3. **Full Render & Mastering (Local Metal GPU or Colab GPU):**
   ```bash
   # Local Apple Silicon Metal GPU:
   .venv/bin/python run_daily.py \
     --episode-dir episodes/ep007_soda_can_curved_bottom \
     --render-backend local

   # Or cloud-first Google Colab GPU (falls back to local automatically if Colab is unconfigured):
   .venv/bin/python run_daily.py \
     --episode-dir episodes/ep007_soda_can_curved_bottom \
     --render-backend colab
   ```
   Output: `episodes/ep007_soda_can_curved_bottom/ep007_soda_can_curved_bottom_master.mp4` (`1080x1920`, 30 fps, H.264 CRF 18, `-14.0 LUFS` audio, kinetic captions).

4. **Surgical Re-Renders (Fast Iteration Without Full Re-Render):**
   ```bash
   # Re-render only frames 240 through 310:
   .venv/bin/python run_daily.py \
     --episode-dir episodes/ep007_soda_can_curved_bottom \
     --rerender-frames 240-310 \
     --render-backend local

   # Re-render a specific story beat:
   .venv/bin/python run_daily.py \
     --episode-dir episodes/ep007_soda_can_curved_bottom \
     --rerender-beats beat_3 \
     --render-backend local

   # Adjust Foley/mix and remux without re-encoding video:
   .venv/bin/python run_daily.py \
     --episode-dir episodes/ep007_soda_can_curved_bottom \
     --remux-audio-only
   ```

5. **Dry-Run Publishing (No Upload):**
   ```bash
   .venv/bin/python run_daily.py \
     --episode-dir episodes/ep007_soda_can_curved_bottom \
     --publish-only \
     --publish-dry-run
   ```

### Option B: Scaffolding a Brand-New Episode
```bash
.venv/bin/python -m pipeline.episode_scaffold --slug ep010_your_topic_slug
```
Then populate `episodes/ep010_your_topic_slug/script.json`, fetch visual references and CC0 assets (`--fetch-refs --harvest-assets`), author `assets_<slug>.py` and `scene_<slug>.py` using `pipeline/blender_lib/`, and run `run_daily.py` as shown above.

---

## Optional Integrations (Colab GPU, Publishing & Housekeeping)

- **Google Colab GPU Offload, YouTube Shorts & Instagram Reels:** Follow [`CREDENTIALS_SETUP.md`](CREDENTIALS_SETUP.md) to configure OAuth credentials under `credentials/` (gitignored, written with `chmod 600` via `pipeline/security_utils.py`) or link accounts via Composio CLI (`composio link youtube` / `composio link instagram`).
- **Automated Regression Suite:** Before modifying core pipeline modules, run:
  ```bash
  .venv/bin/python -m pipeline.patch_gate
  ```
- **macOS Background Housekeeping (Optional):** Copy `scripts/com.shortsfactory.housekeeper.plist.example` to `~/Library/LaunchAgents/com.shortsfactory.housekeeper.plist`, replace `/path/to/autonomous-3d-shorts-pipeline` with your clone path, and load it with `launchctl load`.

---

## Limitations & Known Constraints

1. **Apple Silicon & macOS Dependencies:**
   - Local narration (`pipeline/voice_engine.py`) uses `mlx-audio` (`mlx-community/Kokoro-82M-bf16`), which requires an **Apple Silicon Mac (macOS arm64)**. Linux/Windows users must swap the TTS backend or supply pre-rendered `voice.wav` files.
   - Default caption typography (`pipeline/config.py`) points to `/System/Library/Fonts/Avenir Next.ttc`. On non-macOS machines, update `CAPTION_STYLE["font_path"]` to a local `.ttf`/`.otf` font.
2. **Blender 5.x API Requirement:**
   - The 12 `pipeline/blender_lib/` modules target **Blender 5.0+** (tested on Blender 5.3) with `AgX - Punchy` color management and Cycles GPU OIDN. Earlier Blender 3.x/4.x releases may fail on Principled BSDF or compositor node API changes.
3. **External AI Agent Runner Required for Full Hands-Off Authoring:**
   - `run_daily.py` and `pipeline/` are 100% deterministic Python/Blender execution, validation, rendering, and publishing engines. The `.agents/` specs define the multi-agent orchestration loop (script drafting, 3D scene authoring, parity judging, and nightly Argon Council), which requires an external LLM agent runtime to execute autonomously. Without an agent runner, you author `script.json` and the episode's `.py` scene files manually (or via your preferred coding assistant) and let `run_daily.py` handle everything else.
4. **Binary Voice Weights & Curated 3D Assets Not Bundled:**
   - To keep the repository lightweight and license-clean, `studio_deadpan_voice.safetensors`, `narrator_anchor.wav`, harvested CC0 3D models/HDRIs, and rendered `.mp4`/`.blend` files are excluded via `.gitignore`. Kokoro weights download from Hugging Face on first run, and `asset_harvester.py` hydrates CC0/Poly Haven assets on demand.
5. **Cloud GPU Quotas & Free-Tier Rate Limits:**
   - Google Colab GPU offload requires a Google Cloud OAuth Desktop app with `colaboratory.googleapis.com` enabled and is subject to Colab compute-unit/session limits (the pipeline automatically detects quota cooldowns and falls back to local rendering).
   - YouTube Data API v3's free daily quota (`10,000` units/day) supports up to ~6 uploads/day (`1,600` units/upload); Instagram Graph API requires a Professional (Creator/Business) account linked to a Facebook Page, and Composio's HTTP gateway has a 45-second timeout mitigated by media polling in `instagram_upload.py`.
6. **Hardware & Disk Requirements:**
   - Local Cycles rendering on 8–16 GB Apple Silicon Macs is capped to 1 persistent worker (`-t 8`) to prevent Metal OOM crashes; full 30-second 1080p Cycles renders take significantly longer locally than on a Colab L4/A100 GPU.
   - Renders refuse to start if free disk space drops below `6.0 GB` (`MIN_FREE_DISK_GB`).

---

## Security & Secret Hygiene

- **Zero Secrets Committed:** All OAuth client secrets, refresh tokens, API keys, and runtime state (`credentials/`, `.env`, `state/`) are strictly excluded via `.gitignore`.
- **Automated Redaction:** `pipeline/security_utils.py` scrubs tokens/headers from exception traces and enforces owner-only (`0600`) file permissions when writing OAuth tokens locally.

---

## Shipped Episodes Built with This Pipeline

| # | Episode Slug | Engineering Topic |
|---|---|---|
| 1 | `ep001_trieste_conical_window` | Why the Trieste bathyscaphe used a conical acrylic viewport |
| 2 | `ep002_airplane_window_hole` | What the tiny bleed hole in airplane windows actually does |
| 3 | `ep003_spacecraft_blunt_heat_shield` | Why blunt heat shields survive atmospheric reentry better than sharp cones |
| 4 | `ep004_bullet_train_duck_bill_nose` | How kingfisher-inspired noses eliminate Shinkansen tunnel sonic booms |
| 5 | `ep005_round_manhole_covers` | Why manhole covers are round (constant-width geometry) |
| 6 | `ep006_golf_ball_dimples` | How turbulent boundary layers cut aerodynamic drag on golf balls |
| 7 | `ep007_soda_can_curved_bottom` | Why soda cans have an inward-curved dome base *(included in `examples/`)* |
| 8 | `ep008_runaway_truck_gravel_ramp` | How arrester-bed gravel ramps stop runaway trucks without brakes |

---

## License

MIT License — see [`LICENSE`](LICENSE) for details.
