# Animation & Cinematography Guide (Living Document)

*Last Updated: 2026-11-14 | Hard Shot-Diversity, Character Rigging & Motion Standards*

## 1. Anti-Repetition Rule (Strict Remediation of EP001 14–30s Defect)

In Episode 001 baseline, nearly `46%` of the video (`14.8–31.0s`) remained locked on a virtually identical front-on tabletop box while camera slowly drifted and vector arrows swapped positions. **That is permanently disallowed.**

### Mandatory Cinematography Laws
1. **3.5–4.0s Maximum Concept/Framing Hold:** No single camera setup or visual metaphor may run longer than **4.0 seconds** without a decisive change in **subject, camera angle (>= 35° shift or reverse POV), or focal scale**.
2. **Continuous Motion Purpose:** Never add random sinusoidal wobble just to simulate motion. Every camera move must motivate discovery:
   - *Reveal Push-In* (wide hull -> tightening onto viewport bolts)
   - *Reverse Interior POV* (exterior threat -> inside cockpit looking at instrument & crew reaction)
   - *Dynamic Whip / Match Cut* (`conning tube hatch` -> `matching circular cabin bulkhead`)
   - *Macro Forensic Sweep* (`3/4 isometric shear stress rim` -> `exploded collar assembly` -> `close gasket pinch macro`)
3. **Minimum Shot Palette Per 30–38s Episode (`>= 8` Distinct Visual Beats):**
   1. **Character / Human Incident Close-Up or Interior POV** (sets human stakes)
   2. **Environmental Wide Establishing Shot** (spatial scale & atmosphere)
   3. **True Mechanical Cutaway (`<= 4.0s`)** (shows hidden interior causality, never static backdrop)
   4. **Hero Engineering Macro (`3/4` oblique angle, shallow DOF)** (material texture + detail)
   5. **Failure Contrarian Test Rig (distinct dark bench/chamber angle, `<= 3.8s`)**
   6. **Exploded / Assembly Build Shot (`<= 3.8s`)** (communicates geometry without words)
   7. **Tight Interface Micro-Shot (`1.5–2.5s`)** (compression seal, crack propagation, valve turn)
   8. **Human Payoff / Atmospheric Pullback** (resolution in real environment)

---

## 2. Character Animation & Modeling Standard (No Snowman Dolls)

Baseline `ep001` stacked disconnected spheres and ellipsoids for crew limbs with frozen identical poses (`SceneA_Piccard` / `SceneA_Walsh`).

### Required Character Upgrade (`pipeline/blender_lib/characters.py`)
1. **Connected Rigged Anatomy:** Single or cleanly overlapped torso/neck/arm/forearm/hand hierarchy driven by an **actual Blender Armature** (pelvis, spine, chest, neck, head, L/R clavicle, upper arm, forearm, hand) with clean weight/parent bindings so bends never expose detached ball sockets.
2. **Expressive Silhouette & Costume:** Proper sculpted coveralls/flightsuit with collar lapels, harness straps, headphones/mic boom, detailed fingers gripping controls or seat rails, distinct hair silhouette & eyebrows.
3. **Facial & Body Acting on Keyframe Beats:**
   - Eye blink & dart (`eyelid` / `pupil` tracks shifting between console dial and overhead hatch on acoustic bang).
   - Startled spine jolt + head whip upward when thunderclap hits at `crack_frame`.
   - Breath chest rise/fall and subtle leaning forward when checking depth telemetry at payoff.

---

## 3. Physical Secondary Motion & Camera Choreography

- **Realistic Mechanical Kinematics:**
  - Gauge needles sweep smoothly with brief overshoot jitter on impact.
  - Hairline thermal-shock crack propagates progressively along a jagged etched groove geometry (`build` / curve trim factor or progressive segment reveal over 10–15 frames), **without** blowing imaginary solid chunks out of a wet equalized tunnel.
  - Conical plug seating shows smooth slide -> mechanical dock + subtle O-ring squish (`volume-preserving radial swell` as Z compresses).
- **Camera Physics:**
  - Intentional `TRACK_TO` smooth Bezier damping with slight overshoot at whip arrivals.
  - Impact tremor triggers **precisely at word/SFX impact frames** (`<= 8–12 frames`, decaying exponentially), never constant shaky-cam nausea.
  - True depth of field (`f/2.8–f/4.0`) separating foreground silhouette frame (`hull bracket`, `pipe`, `pilot shoulder`) from background subject.
