# Storytelling & Scriptwriting Guide (Living Document)

*Last Updated: 2026-11-14 | Beat Architecture for 28–48s High-Retention Educational Shorts*

## 1. Narrative Mandate: People + Stakes Before Diagrams

Viewers connect to **human vulnerability and physical curiosity**, not textbook definitions. Across every inspected reference (`D_Gtwf9ISPI`, `Myjedyp5Iwo`, `gyOZv_ckZQU`, `zUQy8nzZKss`), abstract engineering or biological facts only land because they answer an urgent concrete mystery experienced by people or living creatures.

### Core Rules
1. **No Cold Textbook Openers:** Open inside a specific human moment, physical threat, or tangible paradox (`0.0–3.0s`), with matching sound + action from frame 1.
2. **One Central Engineering/Science Question Per Short:** Never overload with three unrelated subplots. Build every shot toward answering the single promise in the title.
3. **Visual-First Narration Coupling (`visual_spec` Per Beat):**
   - Visuals MUST be designed **around the narration**, never vice versa. Every beat in `script.json` requires a `"visual_spec"` object declaring the exact sculpted `hero_subjects`, `hero_action`, `camera_framing`, and `multi_part_proof` visible when those words and captions appear.
   - Every spoken noun, unit, atmospheric condition (*"freezing air"*), or analogy (*"weight of a grand piano"*) MUST visibly appear on screen in that beat's frame span as an unmistakable multi-part 3D asset — never an abstract primitive box/cylinder.
4. **Cause -> Consequence -> Mechanism -> Payoff Progression:**
   - **Act I — Hook Incident (`0–4s`):** Present the gripping moment and immediate paradox (`crew inside a deep-sea sphere hear a loud rifle-crack shudder through the steel`).
   - **Act II — Stakes & Scale (`4–9s`):** Quantify the danger clearly and accurately (`16,000 pounds per square inch` — exact real units!) while keeping the hero visual grounded in context.
   - **Act III — The Misdirection / Pivot (`9–14s`):** Reveal the surprising truth (e.g., *why nobody died*: the cracked pane wasn't holding back cabin air — it sat inside the **free-flooded entrance tube**, with icy ocean water on both sides!).
   - **Act IV — Engineering Contrarian Proof (`14–25s`, split into 3+ distinct visual angles!):**
     - Why intuitive design fails (`~3.5–4.0s` — concentrated shear stress on a flat window edge under load).
     - How the real solution is built (`~3.5–4.0s` — **cast 90° conical PMMA Plexiglas frustum** seated in a tapered steel frame — *never* saying flat glass was bent into a cone!).
     - Why physics flips the threat into safety (`~3.5–4.5s` — hydrostatic pressure wedges the cone tighter against sloped seat & seals).
   - **Act V — Human Resolution & 2-Second Call-to-Curiosity Hook (`25–36s`):**
     - First deliver the tangible human/physical payoff (e.g., `quiet train cabin with still coffee and balanced coin`, `dimpled ball soaring 275m past the 125m marker`).
     - **MANDATORY FINAL 2-SECOND CALL-TO-CURIOSITY QUESTION (`beats[-1]`):** Never end a Short on a purely resolving statement that lets viewers swipe away passively with 0 comments and 0 subscriber intent. Finish the final `~2.0–2.8 seconds` (`10–16 words`) with an **open-ended call-to-curiosity question or guess prompt** tied to a real secondary engineering secret, banned design, or animal/physics inspiration on the same object (for example: *"Did you know another animal inspired the roof of this train? Guess which in the comments."* or *"But why did golf ban one specific dimple pattern? Guess why in the comments."*).
     - **Visual Coupling & Subscriber Conversion:** The closing beat's `"visual_spec"` MUST visually spotlight the physical part or mystery referenced by the question, and `youtube_description` / `instagram_caption` must echo the comment challenge while inviting viewers to follow/subscribe for the next 3D engineering breakdown.

---

## 2. Conversational Zack Rhythm, Emotion Arc & Word-Focus Pauses

Dry Wikipedia/textbook summaries (*"A sealed soda can is built to survive 90 PSI..."*) and clipped caveman telegraphese (*"One fingertip pops it? Guess in comments!"*) kill retention even when 3D visuals look great. Every script MUST follow Zack's conversational spoken craft:

1. **Active *In Media Res* Somatic Hook (`beats[0]`, `emotion: "hook_shock"`):**
   - Never open with passive definitions (`"is built to"`, `"is designed to"`). Put the viewer's hand, ear, or eye directly inside the physical force: *"Grip a sealed soda can, and your hand is holding back — 90 PSI,"* (`beat_1b`: *"nearly three times a car tire!"*).
2. **Conversational Lean-In Pivots (`emotion: "curious_pivot"`):**
   - Bridge from the hook into the paradox with natural human connectors (`"You see, ..."`, `"Here's the catch: ..."`, `"Turns out, ..."`, `"Watch what happens if..."`). `voice_engine.py` automatically sculpts a `~0.20s` lean-in pause right after the pivot!
3. **Intra-Sentence Word-Focus Spotlight Pauses (`—` / `focus_words`):**
   - Place an em-dash (`" — "`) or `"focus_words": ["0.1"]` right before shocking numbers, thicknesses, or contrast words (e.g., *"And the aluminum wall is just — 0.1 millimeters thick."*). `voice_engine.py` preserves single-take vocal intonation while opening a crisp `0.18–0.24s` focus pocket so the spotlight word lands with weight, and `caption_engine.py` pops the new caption card onto screen *after* the pause!
4. **Crisp Single-Thought Sentences & Mandatory Sentence-End Pauses (`0.33–0.42s`):**
   - Keep each beat `6–15` words (`<= 19` hard max). Every beat ending in `.`, `!`, or `?` receives a mandatory `0.33–0.42s` breath pause (`0.44–0.52s` at act turns and before the closing curiosity stinger)—never set `pause_after_s < 0.28` on a finished sentence!
5. **Natural Conversational Closing Stinger (`beats[-1]`, `emotion: "curiosity_stinger"`):**
   - Write a complete, natural `7–13` word human question (`<= 2.6s`, e.g., *"So how does one fingertip pop it open? Guess in the comments!"*), never broken telegraphese.

---

## 3. Scriptwriting Metrics & Discipline

Derived from verified reference telemetry (`D_Gtwf9ISPI`, `KNUvtyqbqDc`, `Myjedyp5Iwo`, `gAxnLDUTPm4`, `gyOZv_ckZQU`, `zUQy8nzZKss`) and live channel engagement data:

| Metric | Target Standard | Rationale |
|---|---|---|
| **Runtime** | **`28s–44s`** (hard cap `55s` only for multi-step explanations) | Tight pacing maximizes completion rate & replay loops. |
| **Word Count** | **`75–120` words** (`~160–185 WPM`) | Fast enough to sustain momentum; room left for dramatic pauses and the closing 2s curiosity hook. |
| **Sentence Length** | **8–16 words average** | Spoken comprehension collapses on nested textbook clauses. |
| **Strategic Pauses** | **`2–4` deliberate `0.35s–0.55s` beats** at hook/pivot/reveal turns | Gives viewer brain time to register visuals + lets SFX hit cleanly. |
| **Closing 2s Call-to-Curiosity** | **Mandatory open-ended question + `"Guess ... in the comments"` in final beat** | Converts passive viewers into active commenters and subscribers by opening a next-level mystery on the hero object. |
| **Caption/Narration Parity** | **`100%` factual & unit accuracy** | Zero truncated units (`"pounds per inch"` ❌ -> `"pounds per square inch"` ✅), zero invented physics. |
| **Title Formula** | **`4–10` words, Title Case, 1 trailing reaction emoji** | Curiosity-gap phrasing (`Why...`, `How...`, `The ... That ...`), zero ALL CAPS clickbait or false claims. |
| **Deduplication** | Must pass `is_topic_original()` against both Zack catalog (`650+` entries) and local `topics_history.json` | Zero topic overlap with Zack scripts or duplicate local entries. |
