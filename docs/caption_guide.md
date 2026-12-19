# Caption System Guide (Living Document)

*Last Updated: 2026-11-14 | Mobile-First Legibility, Safe Zones & Timing Calibration*

## 1. Why Baseline EP001 Captions Failed (Quantitative Audit)

In `episodes/ep001_trieste_conical_window/ep001_trieste_conical_window_master.mp4` (`1080x1920`), measured caption bounding height in `ep001_f_13_4.png` / `ep001_f_18_8.png` is **`38px–42px`** (`1.98%–2.19%` of frame height) using `font_size = 53` Helvetica Neue (`pipeline/config.py`).
- By comparison, Zack D. Films references originally measured on `608x1080` extracts (`dgt_12.png`, `gax_08.png`, `myj_04.png` — since replaced by the true `1080x1920` anti-jitter benchmark suite in `research/frames/fullres/` & `research/frames/judge_benchmark_sheet.jpg`) showed glyph heights of `32px–37px` = **`2.96%–3.43%` of height** — meaning `53px` on `1080x1920` inadvertently copied raw point size rather than scaling up to `1080x1920` (**~40% smaller on screen than intended!**).
- Even at ~3.3%, plain static `Helvetica Neue` at `y = 78%` without emphasis hierarchy sits close to Shorts/Reels description overlays and fails to stand out over textured 3D scenes.

---

## 2. Original Channel Caption Spec (`1080x1920`)

Designed for crisp, zero-effort mobile legibility across **both** YouTube Shorts and Instagram Reels without copying any third-party template verbatim:

| Parameter | Revised Standard | Verification Check |
|---|---|---|
| **Primary Typeface** | **SF Pro Display Heavy / Avenir Next Bold** (local macOS `/System/Library/Fonts/`, fallback `Helvetica Neue Bold`), crisp wide tracking (`+1px` letter spacing via Pillow render if supported or balanced kerning). | Zero licensing fees ($0). |
| **Font Size & Rendered Scale** | **Base `76px`–`80px`** (renders ~`64px–72px` cap/ascender box = **`3.3%–3.8%` of `1920px` height**). Auto-steps down smoothly (`76 -> 72 -> 68px`) only when a phrase hits horizontal safe width (`840px` max on `1080px`). | ~1.8x more readable on phone screens than EP001 `53px`. |
| **Mobile Safe Zone Position** | **Center Y = `72.5%` (`y = 1392px`, strip `y = 1222..1562px` -> dynamic `overlay=0:1222` computed from `center_y_pct` in `video_composer.py`, never hardcoded `1340`!)**; **Margins L/R = `120px` (`x = 120..960`)**. | Safely clear of YouTube Shorts title/channel UI (bottom ~21%) and Instagram Reels UI/right-rail engagement icons (`x > 940px`, bottom ~25%). |
| **Contrast & Contour** | Pure crisp off-white fill `#F7F9FC`, heavy dark charcoal stroke (`stroke_width = 6` in `#0B0E14`), plus wide soft feathered shadow (`offset (0, 4)`, blur `radius = 3.5`, opacity `72%`). | High contrast even over bright specular water, white titanium/enamel hulls, or highlights. |
| **Semantic Emphasis Accent (Restrained)** | At most **1 key factual number or action verb per key beat** highlighted in Warm Amber `#FFD166` (crisis/tension/force) or Ice Cyan `#7CE8FF` (cool/water contrast), configured via optional script cue markers. | Guides eye to *"16,000 psi"*, *"cracked"*, *"free-flooded"*, *"90° cone"* cleanly without flashing rainbows. |
| **Word Grouping & Pacing** | **`2–4` words (`<= 19` chars per line)**; hard break at punctuation, clause boundaries, and inter-word pauses `> 0.16s`; minimum display floor **`0.18s`**, zero single-frame flashes, `< 80ms` dead gaps closed cleanly. | 100% locked to reconciled Whisper + exact `script.json` spelling (preserving numerals like `16,000` and exact units like `psi` / `pounds per square inch`). |
