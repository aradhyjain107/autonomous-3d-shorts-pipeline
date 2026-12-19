# Part A2 — Comprehensive Audit, Root-Cause Analysis, Scientific Corrections & Revised Workflow for Episode 001

*Baseline Preserved Untouched: `episodes/ep001_trieste_conical_window/ep001_trieste_conical_window_master.mp4` (`1080x1920`, `30fps`, `1074 frames`, `35.80s`, `19,739,877 bytes`)*

---

## A2.1 Detailed Audit of the Existing Video (`ep001_trieste_conical_window_master.mp4`)

Inspection covered direct FFmpeg stream probing, frame-by-frame inspection across 11 extracted timestamps (`1.0s` to `33.5s`) plus `build/qa_sheet.jpg`, listening directly to `audit_ep001_audio.wav`, and `ebur128` / `silencedetect` telemetry.

1. **Visual Quality & Materials:**
   - **Monotonous Turquoise/Cyan Haze:** All 4 stages (`Abyss`, `Station A`, `Station B`, `Station C`) live inside a pervasive cyan mist/teal studio wash (`DeepOceanAtmosphere` + `#5CE0FF` `BaySpot` fill + emissive cyan studio cyclorama), erasing warm/cool hierarchy and depth. Also in `ep001_f_13_4.png`, an unshielded top spotlight creates a harsh blown-out white specular hotspot directly between the crew's feet on the cabin floor.
   - **Plastic / Primitive Assets:** Exterior *Trieste* renders like a glossy white PVC pipe wrapped with 5 torus O-rings, 2 end-caps, bar-stock handrails, twin spotlight dots, and a smooth bowling-ball pressure sphere with **zero keel collar, ballast hoppers, or mounting saddle** (`ep001_f_1_0.png`). Inside `Station A`, only a blank charcoal hemisphere and a single brass dial exist (`0` hull ribs, `0` oxygen tanks, `0` instruments, `0` piping). Inside `Station B/C` (`ep001_f_18_8.png`, `29_7.png`), flat unshaded 2D-looking PowerPoint vector arrows clutter the diagram with zero lighting interaction.
   - **Snowman Crew Figures:** `StationA_Piccard` and `StationA_Walsh` (`ep001_f_13_4.png`) are stacked sphere/ellipsoid dolls with detached neck/shoulder spheres, featureless oval faces, static identical poses, and zero animation.
2. **Animation & Cinematography (Severe `14–30s` Repetition & Unphysical Shards):**
   - Frames `16.5s`, `18.8s`, `20.5s`, `24.5s`, and `29.7s` (`beat_4_flat_fail`, `beat_5_cone_design`, `beat_6_wedge_lock` — **`16.2s` / `45%` of total duration!**) stay locked onto virtually the **exact same front-on tabletop box (`Station B` & `Station C` sharing `_build_hull_wall_and_water_context`)** with an ocean rectangle on top, charcoal slab + lonely dial below, and swapping blue/orange vector arrows. Slow horizontal pan/zoom and arrow swaps do **not** constitute new visual beats.
   - In `ep001_f_5_4.png` (Beat 1), acrylic shards and bubbles burst **outward** into >13,000 psi abyssal water — physically impossible and factually wrong for a free-flooded tube. Inside `Station B` (`18.8s–20.5s`), the unsupported glass disc bows like soft rubber over empty space and breaks into glossy pill-shaped water droplets and icosahedrons. Inside `Station C` (`24.5s–29.7s`), internal refraction/lathe seam rings read like stair-stepped slices rather than solid optical PMMA.
3. **Storytelling Failure:**
   - Hook (`0–5.5s`) focuses on a sterile exterior closeup of an entrance porthole popping out white sticks (`"cracks"`) and shattering into air bubbles/crystal shards (`ep001_f_2_5.png`, `ep001_f_5_4.png`). There is **no human-centered tension or interior reaction** anchoring why the viewer should care before launching into a 16-second diagram lecture.
4. **Captions (`53px` Helvetica Neue @ `y = 77.9%`):**
   - Rendered glyph box measured only **`38px–42px`** (`1.98%–2.19%` of `1920px` height) — ~40% smaller in frame proportion than reference Shorts (`~3.3%–3.4%`). Static single-style white text without semantic contrast hierarchy gets visually lost on phone screens.
5. **Audio Inspection Findings (`audit_ep001_audio.wav`):**
   - Direct listening confirms: (a) voice literally misstates **"sixteen thousand pounds per inch"** (omitting `"square"`), (b) per-beat synthesis causes slight energy/intonation resets AND an **audible waveform splice click at `~9.4s` right before `"broke"`**, (c) transitions between sentences feel rushed (`Water was crushing... yet nobody died`), (d) continuous `-22.9 LUFS` rumble bed + `-10.8 LUFS` `loudnorm` crushes natural breath silences down to just two `>=180ms` pauses (`0.18s`, `0.26s`), and (e) an inaccurate shatter explosion SFX steps over spoken words at `~3.8s` and `~19.5s`.

---

## A2.2 Pipeline Root-Cause Analysis

| Pipeline Component | Exact Root Cause Identified |
|---|---|
| `analysis/zack_d_films_blueprint.md` | Shallow 61-line summary generalizing from 4 Nov 2026 videos; promoted `"glowing cutaway rims"` that directly pushed v1 toward cheap neon shaders and lacked cinematography/shot-variety rules. |
| `pipeline/config.py` | (1) `VOICE_ANCHOR_TEXT` hardcoded EP001 errors (`"window shattered"`, `"pounds per inch"`) into `assets/voice/narrator_anchor.wav`. (2) `CAPTION_STYLE["font_size"] = 53` copied raw `608x1080` font-scale expectations onto `1080x1920`. (3) `TARGET_LUFS = -11.5` (and `-10.8` in composer) over-limited audio dynamics vs `-14.5 LUFS` natural documentary mix. |
| `pipeline/voice_engine.py` | Independent `model.generate()` per beat with shifting seed (`1400 + idx * 17`), fixed pause padding, and aggressive `compand` leveling stripped organic prosody arcs and vocal dynamics. |
| `pipeline/sfx_engine.py` & `video_composer.py` | Continuous `bed.wav` (`-22.9 LUFS`, `LRA 1.2`) + `sidechaincompress` pumped ambient noise into every silence; `sfx_shatter_implosion` placed noisy glass explosions on non-shattering events & masked dialogue. |
| `pipeline/blender_lib/geometry.py` & `stage.py` | `build_stylized_crewmember` assembled unrigged floating sphere/ellipsoid primitives (`caps/balls`); `create_grounded_chamber_stage` built a wide cyan-lit strip (`wall_y = 5.4`, `BaySpot` = `#5CE0FF`) encouraging flat side-scrolling tabletop stations instead of distinct 3D story spaces. |
| `episodes/ep001_trieste_conical_window/scene_trieste.py` | `Station B` and `Station C` shared `_build_hull_wall_and_water_context`, locking `14.8–30.0s` into one camera paradigm; `Stage 1` portrayed false glass shards + air bubbles erupting from a wet entrance tube; `Trieste` float lacked rigging, ballast tanks, propellers, and hull weathering. |
| `episodes/ep001_trieste_conical_window/fact_check.md` & `script.json` | Inherited `"pounds per inch"` unchecked, failed to note free-flooded entrance tube equalization and surface air-blowdown risk, and framed Beat 1 as an explosive air-filled window shatter. |
| `pipeline/qa_auditor.py` | Checked only `width/height/fps/duration`, global `LUFS/LRA`, and `cut_count >= 4` (which passed due to double-counted whip pans at `31.0 / 31.133s`, completely blind to 16 seconds of identical mid-video visuals, small captions, flat-voice discontinuities, and unit errors). |
| `pipeline/topic_engine.py` | `record_episode()` blindly appended to `topics_history.json`, recording `ep001` 4 duplicate times alongside old pre-Composio failed upload records. |
| `.agents/agents/zack-parity-judge/agent.md` & `state/experiments.json` | Binary `PASS | FAIL` verdict without structured `REVISE` gate; `exp_002` awarded `9.5 / PASS` purely on surface shader upgrades over v1 without auditing scientific accuracy, 14–30s shot repetition, character quality, caption scaling, or listening carefully for unit errors. |

---

## A2.3 Failed vs. Successful Requirements Matrix

| Requirement Area | Status | Evidence |
|---|---|---|
| **$0 Budget & Local M2 Compute Viability** | **SUCCESS** | 100% free OSS stack (`Blender EEVEE Next`, local Apache-2.0 `Qwen3-TTS 1.7B 4bit`, `Whisper`, `Pillow`, `FFmpeg`); `12Gi` free disk remains workable if managed cleanly. |
| **Composio Zero-OAuth Dual Distribution Ready** | **SUCCESS** | `pipeline/composio_client.py` + `state/composio_targets.json` cleanly validated dry-run payload (`new_channel` & `<instagram_account_alias>`); publication hold intact. |
| **Technical Encoding Container** | **SUCCESS** | `1080x1920`, `30fps`, H.264 High L4.1 `yuv420p`, `48kHz` stereo AAC-LC, `+faststart`. |
| **Shader & Color Craft / Lighting Realism** | **FAILED** | Monotonous cyan wash, toy PVC/bowling-ball *Trieste*, unweathered smooth plastics, snowmen crew primitives. |
| **Cinematography & Shot Progression (`14–30s`)** | **FAILED** | ~16.2s (`45%` of video) stuck on identical front-on Station B/C slab with vector arrow swaps. |
| **Storytelling & Human Incident Hook** | **FAILED** | Opens on disembodied porthole crack; zero human fear/reaction or interior stakes before exposition. |
| **Caption Readability & Mobile Safe Design** | **FAILED** | `38–42px` (`~2%` height) underscaled typography (`font_size=53`); no emphasis hierarchy. |
| **Scientific & Historical Accuracy** | **FAILED** | States `"pounds per inch"` instead of `psi`; depicts exploding shards/air bubbles instead of thermal-shock crack inside free-flooded equalized entrance tube. |
| **Audio Delivery, Pauses & SFX Harmony** | **FAILED** | Disconnected per-beat TTS, clipped sentence pacing, crushed `-10.8` loudnorm bed erasing silences, intrusive shatter SFX over speech. |
| **QA & Judge Oversight Gate** | **FAILED** | Automated QA missed `14–30s` stall; Judge approved `exp_002` at `9.5 PASS`. |

---

## A2.4 Technical & Scientific Correction Report (*Bathyscaphe Trieste*, Jan 23, 1960 Dive)

Independent verification against Naval History & Heritage Command, Science History Institute, Piccard & Walsh primary dive accounts, and ASME/Trieste engineering documentation establishes the following mandatory corrections:

1. **Exact Pressure Units (`~15,750–16,000 psi`, NEVER `"pounds per inch"`):**
   - At Challenger Deep (`~35,800 ft` / `10,916 m`), hydrostatic pressure reached nearly **8 tons per square inch** — approximately **`15,750` to `16,000` pounds per square inch (`psi`)** (`~1,086–1,100 atm` / `~110 MPa`). Both narration and captions MUST speak and display `"pounds per square inch"` (`psi`).
2. **Free-Flooded Entrance/Access Tube vs. Forged Personnel Sphere (Do Not Conflate Components):**
   - **Personnel Sphere:** A heavy forged **Krupp Steel** sphere (~**`5 inches` / `12.7 cm` thick walls**, reinforced up to `~3.5–6 in` locally around hatches/ports), ~2.16 m diameter housing **Jacques Piccard** and **Lt. Don Walsh** in a pressurized dry cabin behind a sealed steel lower airlock hatch.
   - **Gasoline Float:** ~50 ft unpressurized steel hull filled with aviation gasoline (buoyancy fluid open to ocean pressure via sea valves at bottom) plus iron-shot ballast silos.
   - **Entrance/Access Tube:** Vertical ladder shaft connecting the deck hatch down to the sphere airlock. **Before submerging, this tube was intentionally free-flooded with seawater.** Therefore water pressure was equalized inside and outside the tube during descent!
3. **The `~30,000–32,000 ft` Incident — Thermal-Shock Hairline Crack, NOT Explosive Shatter:**
   - Passing roughly `30,000–32,000 ft`, a deafening bang (*"muffled rifle shot" / "thunderclap"*) jolted the sphere.
   - **Cause:** An **outer curved Plexiglas viewport in the entrance tube** contracted rapidly in freezing deep ocean water relative to its surrounding steel frame and **cracked**.
   - **Physics & Why Nobody Died:** Because the entrance tube was *already filled with seawater on both sides*, **no trapped air pocket imploded** and **no waterfall rushed down onto the lower hatch during the dive**, nor did it shatter into 30 jagged flying shards with bubbles pouring out (`ep001` Beat 1 error). The main cabin sphere and conical viewport remained rock-solid, allowing Piccard and Walsh to continue safely to **`35,800 ft`**.
   - **True Surfacing Hazard:** The real danger came *later upon surfacing*, when crew had to inject **compressed air** to blow seawater out of the entrance tube so they could climb out — risking structural failure of the cracked port during de-watering pressure change.
4. **Conical PMMA Viewport Geometry & Manufacturing (Do Not Assume Bent Flat Glass):**
   - **Material & Fabrication:** **Cast/machined solid Plexiglas (polymethyl methacrylate / PMMA)** shaped intentionally as a **truncated conical frustum** — **NEVER** depict or state that flat glass was physically heated or bent into a cone.
   - **Exact Dimensions:** **`90-degree` included cone angle** (`45°` taper per side), **`5.91 inches` (`15 cm`) thick**, **`3.94 inches` (`10 cm`) inner diameter** (crew side), **`15.75 inches` (`40 cm`) outer diameter** (ocean side), seated cleanly in a machined conical steel flange with gasket seals.
   - **Self-Sealing Mechanism:** High ambient sea pressure pushes inward across the wide outer face, seating the rigid acrylic cone **tighter radially and axially** against the `90°` tapered steel collar — converting depth pressure from a shear/bending hazard (which destroys thin/unsupported flat plates at sharp edge clamps) into pure compressive seating force.

---

## A2.5 Proposed Revised Workflow & Visual Dev System (Phase 3 Design)

### Revised 7-Step Daily Architecture
1. **Step 1 — Channel & Genre Intelligence (`docs/*.md`):** Continuously update living guides from quarterly channel telemetry + shot/audio inspections; enforce original **"Tactile Documentary Diorama"** identity (never clone Zack's shirt logos, mascots, voice, or neon hacks).
2. **Step 2 — Hook-First Topic Selection & Gate:** Pick curiosity-driven stories centered on *human peril + surprising mechanism*; run `is_topic_original()` cleanly with fixed upsert `topics_history.json`.
3. **Step 3 — Dual-Layer Fact-Check (`fact_check.md`):** Separate *Quantitative Specs/Units*, *Component Separation*, and *Historical Sequence*, banning script approval if any visual diagram contradicts verified physics.
4. **Step 4 — Script & Beat-Board Sync:** Write `75–115` word human-centered script with **`8+` distinct visual beats (`<= 4.0s` each)** before opening Blender; pre-verify `script.json` units & phonetic anchor clean-state.
5. **Step 5 — Modular 3D Visual Dev & Local Voice (`pipeline/blender_lib/` + Qwen3-TTS):**
   - Rigged articulated Armature humanoids (`characters.py`) with facial blink/brow/spine animation.
   - Weathered PBR shaders (`AgX`), realistic warm-cool 3:1 interior vs abyss lighting, zero neon cutaway faces, `<=4s` schematic beats grounded on physical rigs.
   - Continuous-arc Qwen3-TTS narration from domain-neutral anchor (`VOICE_ANCHOR_TEXT` fixed!), `-14.5 LUFS` dynamic mix, mobile-legible `76px` captions at `y = 72.5%` with key-fact accents.
6. **Step 6 — Upgraded Multi-Gate Verification (`qa_auditor.py` + `zack-parity-judge` `Model='pro'`):**
   - Automated checks verify frame-to-frame visual change (`banning >4.5s stalled compositions`), rendered caption height (`>=3.2%`), Whisper-vs-script unit parity (`no omitted "square"`), silence intervals, and LUFS.
   - Judge reviews keyframes + contact sheet + listened master WAV + scientific accuracy and issues **`PASS` | `REVISE` | `FAIL`**.
7. **Step 7 — Controlled Distribution & Post-Upload Iteration Loop:** Hold EP001 until approved; log every experiment in `state/experiments.json`; pull Composio retention/views post-publish to guide weekly upgrades.

### Proposed Episode 001 (v3) 10-Shot Architecture Preview (`<= 3.8s` Strict Hold Rule!)
- **Shot 1 (`0.0–3.2s`, `3.2s`) — Interior Krupp Sphere Hook:** Tight inside the dim warm-amber gauge-lit 2-meter sphere; connected-rigged Piccard & Walsh brace in alarm as a muffled rifle-crack shakes the dial needles (*"Seven miles beneath the ocean, a gunshot crack shook their submarine."*).
- **Shot 2 (`3.2–6.8s`, `3.6s`) — Challenger Deep Wide Abyss + Scale:** Sweeping dark trench floodlight pass over detailed weathered *Trieste* float tank, iron-shot ballast silos, sphere cradle straps & underslung forged steel sphere (*"...at sixteen thousand pounds per square inch—yet neither man drowned."*).
- **Shot 3a (`6.8–9.4s`, `2.6s`) — Flooded Entrance Tube Cutaway (Accurate Physics):** 3/4 vertical tower cutaway showing seawater *already filling the shaft on both sides* above the sealed sphere hatch (*"Because that cracked pane sat in the free-flooded entrance tube—with seawater on both sides..."*).
- **Shot 3b (`9.4–11.2s`, `1.8s`) — Outer Port Thermal-Shock Hairline Crack Macro:** Tight macro push onto the outer entrance acrylic port bezel as cold abyssal water etches a jagged hairline crack across the lens with a low acoustic thump—zero exploding air bubbles! (*"...so freezing ocean chill cracked it—without a pressure breach."*).
- **Shot 4 (`11.2–14.8s`, `3.6s`) — Hero Sphere Conical Viewport Macro:** Whip down into the lower steel hull collar orbit revealing the thick `5.91-inch` solid cast-acrylic viewport glowing faintly against the dark cabin (*"Keeping the Pacific out of their dry cabin was one tiny thick acrylic window."*).
- **Shot 5 (`14.8–18.4s`, `3.6s`) — Hydraulic Test Frame: Why Flat Windows Fail (`<=3.6s`):** Dedicated dark engineering lab test press, oblique low-3/4 angle: pressure piston loads an unsupported flat window clamp until concentrated rim shear fractures the clamped edge (*"A flat glass window under that force would concentrate stress at its edges until it failed."*).
- **Shot 6 (`18.4–22.2s`, `3.8s`) — Exploded Cast Conical Frustum (`<=3.8s`):** Suspended exploded mechanical view over dark blueprint stage: machined `90°` steel bezel, twin elastomeric gaskets, and solid **cast** `3.94-in to 15.75-in` PMMA cone slide into alignment (*"So engineers cast solid Plexiglas as a tapered cone—wide outside, narrow inside."*).
- **Shot 7a (`22.2–24.5s`, `2.3s`) — Top-3/4 Conical Pressure Buildup:** Overhead oblique view showing calm abyssal hydrostatic force pressing evenly downward across the wide exterior face (*"As Trieste dove deeper, ocean water pushed straight down on that wide face..."*).
- **Shot 7b (`24.5–26.8s`, `2.3s`) — Extreme O-Ring & Taper Seat Macro:** Tight macro slice right at the `45°` steel collar & vulcanized rubber gasket lip compressing snugly inward as a self-sealing mechanical wedge (*"...wedging the cone even tighter into its steel seat like a plug."*).
- **Shot 8 (`26.8–32.0s`, `3.8s` interior + `1.4s` outer pullback -> split into `8a` crew relief `2.6s` & `8b` Challenger Deep silt pullaway `2.6s`!)** Inside sphere crew watch bright floodlights illuminate Challenger Deep bottom silt before pulling wide over the bathyscaphe settling cleanly while briefly noting the safe surface blowdown (*"They touched down safely—with only one tense blowdown of that cracked tube left on the surface."*).

---

## A2.6 Prioritized Implementation & Change Checklist (Zero-Cost & Disk-Safe)

1. **Upgrade Judge Agent & Audit Criteria First (Phase 4 — Before Any Render):** Update `.agents/agents/zack-parity-judge/agent.md` to support `PASS | REVISE | FAIL` and strict Part A/B/C criteria, then obtain Judge `PASS` on this recovery plan + visual style/storytelling specs.
2. **Fix Narration & Caption Foundations (Phase 5 Controlled Test — `< 1 min` render cost):**
   - Replace polluted `VOICE_ANCHOR_TEXT` in `pipeline/config.py` and re-generate neutral `assets/voice/narrator_anchor.wav`.
   - Upgrade `pipeline/voice_engine.py` for natural continuous prosody + clean deliberate pauses (`0.38s–0.52s`), remove `compand` pumping.
   - Upgrade `pipeline/caption_engine.py` to `76px` SF Pro/Avenir Next Heavy at `y = 72.5%` with charcoal stroke + restrained key-word accent highlight.
   - Upgrade `pipeline/sfx_engine.py` & `pipeline/video_composer.py` to multi-section underscore + exact breath-pocket SFX at `-14.5 LUFS`.
3. **Build Reusable 3D Asset & Shader Upgrades (Phase 5 Look-Dev Stills Only — Never Full Render Yet):**
   - Create `pipeline/blender_lib/characters.py` (armature-rigged expressive crew).
   - Upgrade `pipeline/blender_lib/materials.py` & `stage.py` (ban teal flood, build warm/cool realistic lighting rigs, detailed marine weathering & dark cabin/test-rig stages).
   - Verify 4 keyframe stills (`Interior Hook`, `Wide Abyss`, `Flooded Tube Hairline Crack`, `Conical Seat Macro`) pass visual critique cleanly on Apple M2.
4. **Upgrade Automated QA & State Registry (`pipeline/qa_auditor.py`, `pipeline/topic_engine.py`):**
   - Add visual shot-diversity delta detector, rendered caption height/contrast validator, Whisper script unit guard (`"square"` check!), and deduplicate `topics_history.json` writes.
5. **Rebuild Episode 001 Cleanly in a New Directory (`episodes/ep001_v2_trieste/`):**
   - **Never overwrite `episodes/ep001_trieste_conical_window/`**.
   - Keep working disk within the `12Gi` headroom by rendering diagnostic `540x960` animatic tests before final `1080x1920` pass and pruning only *new* temporary frame bursts if needed after encoding verified `.mp4` + keeping baseline intact.
   - Hold publication strictly until explicit Judge `PASS` + user greenlight.
