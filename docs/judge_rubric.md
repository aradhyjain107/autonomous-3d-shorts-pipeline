# Parity Judge & Narration-Visual Alignment Standard (Living Document)

*Last Updated: 2026-11-16 | Enforces Zero-Mercy 1:1 Audio–Caption–Visual Sync & Sculpted Asset Parity*

## 1. Core Mandate: Visuals Must Be Built Around the Narration

A Short cannot be assembled as generic cutaway dioramas with narration layered on top afterward. Every spoken clause and on-screen caption chunk must have an **unmistakable, richly detailed visual referent** in frame during that exact timestamp window.

The canonical judge specification lives in [`.agents/agents/zack-parity-judge/agent.md`](../.agents/agents/zack-parity-judge/agent.md).

---

## 2. Mandatory Per-Beat Storyboard Contract (`script.json`)

Every beat object in `episodes/<slug>/script.json` MUST define a `"visual_spec"` block before `scene_<slug>.py` is written:

```json
{
  "id": "beat_3_force_analogy",
  "act": "act_1_hook",
  "text": "while cabin air pushes outward with twelve hundred pounds of force—the weight of a grand piano!",
  "visual_spec": {
    "hero_subjects": [
      "Detailed concert grand piano (curved S-rim case, open hinged lid + prop stick, 88-key keyboard bed, music desk, lyre pedals, 3 turned legs) sitting directly atop a hydraulic force scale over the oval fuselage window",
      "Visible digital/analog dial reading 1,200 LB + glowing amber outward force pistons pressing against outer acrylic pane"
    ],
    "hero_action": "Piano settles onto the scale beam synchronized with 'grand piano', driving mechanical force arrows outward through the bowed outer pane",
    "camera_framing": "3/4 elevated fuselage cut from (-1.4, -2.4, 0.45), 35mm lens, piano + window cleanly centered above y=1222px caption strip, zero foreground seat/limb obstruction",
    "multi_part_proof": "Separate bmesh sub-parts for rim, lid, fallboard, keys, legs, scale platform — NO cube/cylinder proxy shapes"
  }
}
```

### Permanent Asset-Detail Bans
1. **No Bare Primitive Proxies:** Never use an unlabeled `bmesh.ops.create_cube`, cylinder, or UV sphere to stand in for a recognizable real-world object (e.g., a tapered cube for a grand piano, a sphere for a heart, a blank tube for an aircraft cabin).
2. **No Invisible Atmospheric Conditions:** When narration cites temperature, altitude, depth, or fluid flow (*"freezing air"*, *"bleed hole airflow"*, *"35,000 feet"*), the scene MUST visibly depict it (ice frost crystals on exterior fuselage bezel, exterior stratified cloud deck, directional glowing airflow streamlines/particles passing physically through the 2mm hole).
3. **No Foreground Blocking & Milky Glass Smear:** Foreground seats, crew limbs, or partition walls may never block the subject being named by the active caption, and stacked acrylic/glass panes must remain optically distinct in silhouette and rim lighting rather than blurring into a white fog blob.
4. **No Giant Emissive Blobs, Clipped 3D Text, Dark Voids, or Cropped Heads:** Never use oversized flat `Emission` discs, rings, or arrows covering >10% of frame; never place 3D text that clips off-screen, renders backwards, or overlaps captions; never leave frames pitch-dark (`min_luma < 0.12`); and never crop a character's head off-frame. Any violation is an automatic **REVISE**.
5. **Theme-Matched Benchmarks & Curated CC0 Assets Only (No Unvetted Meshes / No Copying):** Every episode must dynamically curate per-episode settled `1080x1920` Zack D. Films benchmark frames (`build/benchmarks/episode_benchmark_sheet.jpg`, `episode_benchmark_manifest.json`) matched to the chosen topic, alongside vetted internet visual references (`build/references/reference_sheet.jpg`) and an approved `reference_brief.json` (`status == "APPROVED"`) translating real-world proportions and `>= 3` sub-parts into our high-key PBR aesthetic (`docs/visual_style_guide.md`). SHA-256-verified CC0/Public-Domain assets registered inside `assets_library/manifest.json` (`load_curated_cc0_asset`) are explicitly permitted. Off-style references (anime, cartoon, low-poly, cyberpunk, Zack branding), unvetted external meshes outside `assets_library/`, reference/benchmark photos mapped onto geometry, or copied logos/trademarks trigger automatic **REVISE**.
6. **Zero Spoken Comment-Bait / Crisp Physical Payoff or Loop (`beats[-1]`):** Per `latest_handoff.json` and `pipeline/topic_engine.py`, **never** put spoken engagement bait (e.g., *"Guess in the comments"*) in narration voiceover. End `beats[-1]["text"]` on a crisp physical/human payoff or seamless loop; place any discussion prompts strictly in `youtube_description` and `instagram_caption`.

---

## 3. Required Per-Beat Audit Artifacts

1. **Pre-Render Geometry + Look-Dev Gate (`--audit-lookdev`):**
   - `run_daily.py --audit-lookdev` FIRST executes `pipeline/scene_validator.py` (deterministic Blender raycast occlusion, frustum clipping for 3D text & character heads, oversized emissive blob checks, bare primitive proxy scan, off-domain prop checks, `reference_brief.json` + anti-copy enforcement, and `validate_episode_benchmarks()` -> `build/scene_validation.json`).
   - `scene_<slug>.py` renders a dedicated lookdev PNG for **every single beat** in `script.json` (`build/lookdev/beat_01_<id>.png` .. `beat_NN_<id>.png`), capturing trigger frames when defined (`bleed_frame`, `crack_frame`, `shatters_frame`, etc.), plus optional close-up hero tiles in `build/asset_views/*.png` -> `build/asset_sheet.jpg`.
   - `pipeline/qa_auditor.py::build_lookdev_beat_sheet()` verifies 100% beat coverage AND per-beat visual sanity (`luma >= 0.105`, `contrast_std >= 0.055`, `clipped_white_pct <= 10%`, `flat_cells < 9`), composites `build/captions_png/cap_*.png` onto each still at `y = 72.5%`, and writes `build/lookdev_beat_sheet.jpg` + `build/lookdev_beat_audit.json`.
   - **Always spawn a FRESH `zack-parity-judge` (`Model="pro"`) subagent on every submission/revision** (never reuse an anchored `REVISE` thread) to inspect ALL beat tiles against the episode's **theme-matched benchmark sheet** (`episodes/<slug>/build/benchmarks/episode_benchmark_sheet.jpg` + `episode_benchmark_manifest.json`) and global floor (`research/frames/judge_benchmark_sheet.jpg`, `analysis/zack_d_films_blueprint.md`, `docs/visual_style_guide.md`, and Drive `03_Research_Library/Visual_References/*_sheet.jpg` when needed) **before** full 1,000+ frame rendering begins — never benchmark down to imperfect internal prototypes like `ep001_v2_trieste`. Any shortfall in visual detail or clarity vs. channel parity is rejected. On `VERDICT: REVISE` spanning `>= 2` buckets (`[script_audio]`, `[assets_shaders]`, `[scene_camerawork]`), dispatch up to 3 token-lean `flash_lite`/`flash` remediation subagents in parallel per `AUTONOMOUS_WORKFLOW.md` Step 1 with disjoint file ownership and `py_compile`-only worker checks before running a single unified `--audit-lookdev` re-submission.

2. **Post-Render Master Gate (Final Master Rendered Video Judge):**
   - `run_daily.py` calls `pipeline/qa_auditor.py::build_beat_sync_audit()`, extracting every beat's midpoint/trigger frame directly from the final captioned MP4 into `build/beat_sync_sheet.jpg` + `build/beat_sync_audit.json` (plus `build/qa_sheet.jpg`).
   - For **every frame** in `build/qa_sheet.jpg` and `build/beat_sync_sheet.jpg`, the final master rendered video judge (`zack-parity-judge`) must ask:
     1. **Does it make sense?** One visual mode per shot (if the body is X-ray, ALL of it is X-ray — no shirt sleeves on an X-ray body). Props move with whatever holds them (e.g., gum stays in the hand until the hand reaches the mouth). Nothing appears before its cause.
     2. **Does it match the narration at that moment?** The picture changes just before its line; reveals land on their word.
     3. **Is anything colliding?** Moving things never cross labels, pills, or each other by accident.
     4. **Sound:** Voice clear over the music; effects soft (no harsh ticks or beeps).
   - On any issue: **fix → re-render the sheet (`qa_sheet.jpg` / `beat_sync_sheet.jpg`) → re-check with a fresh judge → tell the user what was caught and fixed** before publishing.
   - `zack-parity-judge` must return zero Hard Vetoes, zero `MISMATCH`/`PARTIAL` beats, `overall >= 8.5 / 10.0`, `narration_caption_visual_sync >= 8.5`, `asset_detail_silhouette >= 8.0`, and all axes `>= 7.5`.
