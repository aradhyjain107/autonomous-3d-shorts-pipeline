# Audio, Narration & Sound Design Guide (Living Document)

*Last Updated: 2026-11-26 | Expressive 6-Emotion Studio Narrator, Multi-Tier Pause Choreography & Dual-Platform Mix*

## 1. Root Causes Eliminated from Legacy Narration

Quantitative YIN F0 and pause-envelope audits on legacy `Qwen3-TTS-1.7B-Base` narrations (`ep007` baseline) exposed three failure modes now permanently eliminated:
1. **Monotone Bass Drone (`107.4 Hz` median F0, `65.9 Hz` span vs Zack's `153–160 Hz` median, `143 Hz` span):** Calling `Qwen3-TTS-Base` with a single `"calm urgency"` VoiceDesign anchor stamped one sleepy low-register contour onto every beat with zero `instruct`/emotion modulation.
2. **Crushed Sentence & Word-Focus Pauses:** Legacy `_tighten_internal_pauses(max_gap_s=0.16, keep_gap_s=0.10)`, `-35 dB` tail clipping, and `pause_after_s: 0.08` wiped out natural breaths—leaving only 3 pauses `>= 120ms` across a 9-beat video and stretching finished caption cards across up to `0.85s` of silence.
3. **Passive Textbook / Telegraphic Phrasing:** Scripts lacked conversational pivots (*"You see,"*, *"Here's the catch:"*) and intra-sentence spotlight pauses (`—`) before key numbers.

---

## 2. Upgraded Studio Voice & Emotion Architecture (`pipeline/voice_engine.py`)

- **Local MLX Studio Engine (`$0`, `1.05 GB` cached, `2.4x` faster):** `mlx-community/chatterbox-4bit` driven by locked real-human studio conditionals (`conds.safetensors`, or optional `assets/voice/custom_studio_narrator.wav`) for `100%` Whisper word clarity and zero double-vocoder slurring.
- **6-Stage Per-Beat Emotional Arc (`EMOTION_PROFILES`):** Each beat uses explicit `beat["emotion"]` or automatic lexical/positional inference (`infer_beat_emotion`):
  - `hook_shock` (`exag=0.74, cfg=0.38`): High-excursion scroll-stopping energy (`~175 Hz` median, `~145 Hz` span).
  - `curious_pivot` (`exag=0.52, cfg=0.48`): Warm, intimate lean-in on *"You see,"* / *"Turns out,"*.
  - `tense_failure` (`exag=0.68, cfg=0.42`): Grounded dramatic tension on physical failure verbs (*bulge, shatter, snap*).
  - `aha_reveal` (`exag=0.66, cfg=0.40`): Bright, enthusiastic engineering discovery (*"So engineers..."*, *"Just like an arch..."*).
  - `payoff_awe` (`exag=0.58, cfg=0.45`): Resolved, authoritative proof.
  - `curiosity_stinger` (`exag=0.78, cfg=0.36`): Playful upward inflection on the closing comment question.

---

## 3. Multi-Tier Pause Choreography, Captions & Foley Sync

| Tier | Duration | Trigger & Cross-Module Behavior |
|---|---|---|
| **Word-Focus Micro-Pause** | **`0.18s – 0.24s`** | Triggered inside a single-take beat by `" — "`, `"..."`, `":"`, `"You see,"`, or `focus_words`. `_sculpt_internal_pauses` widens the natural zero-crossing valley with `-58 dBFS` vocal-booth air while `caption_engine.py` flushes the card *before* the pause so the spotlight number pops onto screen right on cue. |
| **Clause / Cut Continuation** | **`0.19s – 0.26s`** | Mid-sentence comma/dash across a visual camera cut (`compute_inter_beat_pause_s`). |
| **Sentence-End Pause** | **`0.33s – 0.42s`** | Mandatory after every `.`, `!`, or `?` within an act (floor `>= 0.33s` even if `pause_after_s` is omitted). `caption_engine.py` releases finished cards cleanly after `0.15s` instead of freezing text across silence, and `sfx_engine.py` dips `bed.wav` `-40%`. |
| **Act Turn & Pre-Stinger Pivot** | **`0.43s – 0.52s`** | Between narrative acts and right before `beats[-1]`. Visual cuts snap cleanly to pause midpoints (`run_daily.py`), `bed.wav` dips `-55..65%`, and `video_composer.py` uses `release=480ms` sidechain ducking to hit **`-12.5 LUFS` (`TP <= -1.0 dBTP`)** with zero pause pumping. |
| **Automated QA Gates** | **`qa_auditor.py` & `factory_ops.py`** | `measure_narration_prosody` verifies YIN `f0_span_hz >= 85 Hz`, `120 <= f0_median_hz <= 215 Hz`, and `>= 3` sentence pauses `>= 280ms`. |
