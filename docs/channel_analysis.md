# Step 1 — Channel & Format Analysis (Living Document)

*Last Updated: 2026-11-14 | Baseline Research Scope & Evidence Distinction*

## 1. Evidence Scope & Anti-Extrapolation Disclosure

To prevent false generalizations from a single popular video, our channel study explicitly separates **channel-wide metadata analysis** from **individual frame-by-frame and audio-by-audio inspection**:

| Layer | Sample Inspected | Method |
|---|---|---|
| **Catalog Metadata Inventory** | `650+` YouTube Shorts titles & metadata entries across 3 channel chronological bands (`500` recent Shorts in `research/channel_shorts_500.txt`, `150` top/recent Shorts with IDs+views in `research/channel_shorts_150.txt`, plus `shorts_recent_60.json`, `shorts_mid_500.json`, `shorts_old_1100.json`), plus `12` long-form uploads (`research/channel_longs_sample.txt` / `videos_recent_30.json`). | Programmatic metadata, word-count, title-pattern, keyword-domain, and view-distribution analysis. |
| **Deep Frame & Audio Inspection** | **7 individual reference Shorts** spanning 6 distinct genres and multiple upload dates:<br>1. `D_Gtwf9ISPI` — *Why Soldiers Put Grenades In Glass Cups 😨* (26.51s, 6.15M views, Nov 2026 — historical military/physics)<br>2. `KNUvtyqbqDc` — *How Food Companies Make You Eat More 🤤* (54.75s, 5.92M views, Nov 2026 — food engineering/neuroscience)<br>3. `Myjedyp5Iwo` — *The Tires That Won't Crush You 🤯* (35.19s, 10.38M views, Nov 2026 — mechanical engineering/accident story)<br>4. `gAxnLDUTPm4` — *The Eel That Burst Through A Heron's Body 😵* (30.39s, 9.06M views, Nov 2026 — wildlife anatomy/nature)<br>5. `0BZ1C83I2R4` — *How Electrical Outlets Work 🤔* (24s, 76.23M views, Oct 2026 — wordless visual metaphor comedy)<br>6. `gyOZv_ckZQU` — *Why Dobermans Have Cropped Ears 😞* (31s, 50.51M views, Oct 2026 — veterinary/animal history)<br>7. `zUQy8nzZKss` — *The Fighter Jet That Was Too Loud To Fly 😬* (39s, 4.81M views, Apr 2026 — older aviation engineering failure) | Direct visual inspection of `1fps` contact sheets & full-res extracted frames, Whisper word-level timing logs, `ffprobe`, `ebur128`, `silencedetect`, and direct listening to the extracted `.wav` tracks. |

We do **not** claim to have individually watched all 1,150+ channel Shorts; insights outside those 7 reference Shorts reflect metadata/title patterns only.

---

## 2. Quantitative Catalogue Findings

Across the `150` sampled recent/popular Shorts (`channel_shorts_150.txt`):
- **Views:** `472,000` min | **`9,000,000` median** | `75,000,000+` peak.
- Across chronological bands (`shorts_recent_60`, `shorts_mid_500`, `shorts_old_1100`): median views stay remarkably consistent (`7.05M`, `10.0M`, `7.65M`), showing **format-driven evergreen repeatability**, not one-off luck.
- **Title Structure (`500` recent Shorts):**
  - Average length: **`6.43` words** (range `3–10` words).
  - Top opening words: `How` (`158`), `The` (`104`), `Why` (`62`), `He` (`23`), `What` (`20`), `She` (`14`), `Can` (`10`), `Turning` (`8`).
  - Top trailing single reaction emojis: `🤔` (`123`), `😮` (`109`), `😨` (`44`), `🤨` (`31`), `😱` (`24`), `😢` (`23`), `🤯`/`😵`/`😏` (`15` each).
  - **YouTube Description / Tags (`zack_refs/*.info.json`):** `description: ""`, `tags: []`. Discovery relies on visual retention, loopability, title curiosity gap, and watch-time completion rather than keyword stuffing.
- **Content Domains Across the 500-Title Sample:**
  - *Everyday Curiosity / Strange Scenarios*: ~42% (`Turning A Shoebox Into A Movie Projector 😮`, `How To Trick The Seeker In Hide And Seek 😏`).
  - *Science / Engineering / Physics / Space*: ~42% (`How Electrical Outlets Work 🤔`, `The Fighter Jet That Was Too Loud To Fly 😬`).
  - *Animals / Nature*: ~7% (`The Eel That Burst Through A Heron's Body 😵`, `Why Dobermans Have Cropped Ears 😞`).
  - *Human Body / Medical / Psychology*: ~6% (`How Can A Pill Fix Constipation 🤔`, `How Fear Can Turn Into Attachment 🥲`).
  - *History / War / Crime / Events*: ~2–3% directly flagged in keyword rules, often blended into everyday or mechanical mysteries (`Why Soldiers Put Grenades In Glass Cups 😨`).

---

## 3. Core Production Patterns Observed Across All 7 Audited Videos

1. **Concrete Human or Physical Hook in Under 2.5 Seconds (Zero Abstract Preamble):**
   - `Myjedyp5Iwo`: Starts *mid-action* with a girl falling off her bike directly in front of an oncoming truck tire (`0–3s`).
   - `D_Gtwf9ISPI`: Starts with a soldier in combat webbing slipping a grenade inside a drinking glass and pulling the pin (`0–4s`).
   - `0BZ1C83I2R4`: Starts with a hand plugging an ordinary phone charger into a drywall outlet before gliding *inside the wall* (`0–2s`).
   - `zUQy8nzZKss`: Starts tight on a radial engine assembly stuffed into a fighter nose cone, pulling wide inside a hangar (`0–4s`).
2. **Rapid Environmental & Scale Switching (`~1.5s–3.5s` Shot Rhythm):**
   - Even an entire explanatory video **never stays on one diagram or diorama angle**.
   - In `D_Gtwf9ISPI` (`26.51s`), the camera moves across **6 distinct spatial contexts**: courtyard wide -> tight finger macro -> glass cross-section (`~3s` max!) -> interior hallway with Soviet officers -> exterior transom POV -> hexagonal tile floor shatter & running boots.
   - In `zUQy8nzZKss` (`39s`), it cycles cleanly across **hangar -> desert sky chase -> pilot cockpit POV -> stylized RPM counter graphic (`~4s` max!) -> airport tarmac crew reaction -> newspaper print -> warm museum hall**.
3. **Selective, Purpose-Driven Cutaways (Not Endless Studio Diagrams):**
   - Cutaways (`D_Gtwf9ISPI` green glass cup rim, `gyOZv_ckZQU` translucent dog tail showing bone fracture, `zUQy8nzZKss` jet intake cutaway) appear **only for the specific `2–4s` moment** needed to reveal hidden internal mechanics, then immediately return to grounded 3D rooms, outdoor lighting, and human faces.
   - Studio teal backdrops (`KNUvtyqbqDc`, `gyOZv_ckZQU` healing calendar) are used selectively behind expressive foreground characters/diagrams with warm rim separation, **not** applied as a monochrome wash over entire submarine hulls or machine parts.
4. **Grounded Acoustic Dynamics & Intentional Pauses:**
   - Spoken Shorts run **`152–188 WPM`** with measured loudness between **`-13.4` and `-16.1 LUFS`** (`LRA 1.5–2.8 LU`).
   - Dramatic pauses of **`0.35s–0.66s`** sit cleanly on pivot transitions (`...without a scratch. [0.62s] You see earlier...`, `...blowing up. [0.50s] Now some say...`, `...just a scientist. [0.64s] And he was trying...`), giving SFX (`glass shattering`, `sonic boom`, `hammer/crack`) space to breathe without stepping over narration consonants.
5. **Visual Identity Distinction for Our Channel:**
   - **What we adopt:** Clarity-first visual storytelling, concrete human stakes in frame 1, strict `1.5–4.0s` shot scale progression, grounded physical environments mixed with brief anatomical/mechanical cutaways, deliberate rhetorical pauses, and mobile-legible captions.
   - **What we do NOT clone:** Zack D. Films' likeness/shirt branding (`ZACK D FILMS`), recurring comic mascot/rabbit props, exact character rigs/voice identity, or copying existing scripts. Our channel establishes its own **"Tactile Documentary Diorama"** house identity, custom human narrator voice anchor, original typography/accent caption system, and warm-cool contrast palette.
