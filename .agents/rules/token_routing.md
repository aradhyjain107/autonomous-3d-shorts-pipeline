# Token-Efficient Agent Routing & Zero-Judgment Automation Policy

Whenever orchestrating builds, remediations, publishing, or nightly reviews in this workspace, enforce this 4-tier routing discipline so **zero output quality is lost** while eliminating redundant token burn:

## 1. Tier 0 — Pure Python (`0` LLM Tokens) for Mundane Tasks
Never spend LLM turns manually checking queues, retrying uploads, re-reading static manuals, approving boilerplate reference briefs, writing `scene_*.py` boilerplate, or doing telemetry arithmetic. Always delegate to `pipeline/factory_ops.py`:
- **One-Command Episode Prep:** `.venv/bin/python -m pipeline.factory_ops prep-episode --episode-dir episodes/<slug>` runs mechanical script normalization (`pause_after_s` clamp, IG fold wrap, SFX `at_word` stem snap), `--audio-only` TTS/Whisper, auto-approved `reference_brief.json` (`--fetch-refs`), theme-matched benchmarks, role-scoped brief compilation, and runnable `assets_<slug>.py` / `scene_<slug>.py` scaffolding.
- **Deterministic Preflight Gate (+ Optional Motion Preview):** `.venv/bin/python -m pipeline.factory_ops preflight --episode-dir episodes/<slug> --motion-preview` runs originality/cliché banlist, 0.0–2.0s premise check, Whisper ASR & zero-dead-air check, `.blend` compile (with orphan purge + hard `UNPACKED []` gate), `scene_validator.py` (including Callout DOF Blur Gate & Floating Rig Cut Gate + `animation_event_summary`), lookdev sanity, and 270px Workbench math scan + compact anomaly sheet.
- **One-Command Render + Master + QA:** `.venv/bin/python -m pipeline.factory_ops produce-episode --episode-dir episodes/<slug>` runs `--resume-render`, RGB caption mastering, 30fps non-cut luminance flicker scan, final-MP4 Whisper audit, and refreshes `build/judge_packet.json`.
- **Housekeeping & Scheduled Publishing:** `.venv/bin/python -m pipeline.factory_ops housekeeping` (retries YouTube quota queue, drains `state/publish_queue.json` inside `18:30–20:30 IST` with `>= 20h` anti-cannibalization spacing, and archives verified uploads to Google Drive).
- **Role-Scoped Briefs (`compile-brief`):** Pass ONLY the matching lean file instead of monolithic `agent_brief.json` or raw source files:
  - `build/brief_script_audio.json` → `zack-script-audio-fixer` (`flash_lite`)
  - `build/brief_assets_shaders.json` → `zack-asset-sculptor` (`flash`)
  - `build/brief_scene_camerawork.json` → `zack-scene-camerawork` (`flash`)
  - `build/judge_packet.json` → `zack-parity-judge` (`pro`)
- **Lossless Tail Trimming:** `.venv/bin/python -m pipeline.factory_ops trim-tail --episode-dir episodes/<slug> --new-closing-text "..."` reuses rendered frames `1..N-1` when tightening a closing payoff/loop beat.
- **Standalone Utilities:** `normalize-script`, `scaffold`, and `.venv/bin/python scripts/check_setup.py --render`.

## 2. Tier 1 — `flash_lite` (`zack-script-audio-fixer`)
Route all `script.json` fixes (premise-in-first-2s hooks, condition-exact facts, replacing comment-bait CTAs with punchy payoffs or seamless loops, `<= 55`-char IG first-line hooks, tight `0.06–0.14s` breath cuts, and tactile `sfx` cues) to `zack-script-audio-fixer` with `Model="flash_lite"`.

## 3. Tier 2 — `flash` (`zack-asset-sculptor`, `zack-scene-camerawork`)
Route localized 3D asset/continuity/environment/lighting/physics fixes from `preflight` or Judge `REVISE` buckets to `zack-asset-sculptor` and `zack-scene-camerawork` in parallel (`Model="flash"` on rounds 1–2; escalate to `Model="pro"` only if `consecutive_failures >= 3`). Reuse `build_beat_environment_set`, `make_literal_force_vectors`, `make_clean_3d_callout_badge`, `build_physical_scale_comparator`, `asset_library`, `uv_pbr`, and `sim_fx`.

## 4. Tier 3 — `pro` Judge & Streamlined 3-Seat `Argon` Council
- **Never invoke `zack-parity-judge` (`Model="pro"`) until `factory_ops preflight` returns `"passed": true`.**
- **Nightly Council (`23:00 IST`):** Run `.venv/bin/python -m pipeline.factory_ops nightly-council-gate` first. If `invoke_council == false`, exit immediately (`0` swarm tokens). When `invoke_council == true`, spawn **3 high-signal seats** (`argon-visual-motion`, `argon-growth-packaging`, `argon-synthesizer`) reading `precomputed_council_digest.json`.
