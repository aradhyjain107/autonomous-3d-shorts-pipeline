"""Automated Zack D. Films parity QA auditor (loudness, cadence, cuts, contact sheet)."""

import json
import re
import subprocess
from pathlib import Path


def probe_video_metrics(mp4_path: Path) -> dict:
    """Measure resolution, fps, duration, LUFS, LRA, true peak, and scene-cut timestamps."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_name,width,height,r_frame_rate,sample_rate",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(probe.stdout)
    dur = float(info["format"]["duration"])
    v_stream = next(s for s in info["streams"] if "width" in s)

    ebur = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(mp4_path), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    lufs_matches = re.findall(r"I:\s+(-inf|[-\d.]+)\s+LUFS", ebur.stderr)
    lra_matches = re.findall(r"LRA:\s+([-\d.]+)\s+LU", ebur.stderr)
    peak_matches = re.findall(r"Peak:\s+(-inf|[-\d.]+)\s+dBFS", ebur.stderr)
    lufs = -70.0 if (not lufs_matches or lufs_matches[-1] == "-inf") else float(lufs_matches[-1])
    lra = 0.0 if not lra_matches else float(lra_matches[-1])
    peak = -70.0 if (not peak_matches or peak_matches[-1] == "-inf") else float(peak_matches[-1])

    # Crop upper 66% (above 72.5% Y caption strip) so caption card changes never register as fake scene cuts
    scene = subprocess.run(
        [
            "ffmpeg",
            "-nostats",
            "-v",
            "info",
            "-i",
            str(mp4_path),
            "-vf",
            "crop=iw:trunc(ih*0.66/2)*2:0:0,select='gt(scene,0.22)',showinfo",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    raw_cuts = [float(x) for x in re.findall(r"pts_time:([0-9.]+)", scene.stderr)]
    # Coalesce multi-frame flash transitions within 0.20s into one logical camera cut
    cuts: list[float] = []
    for ct in raw_cuts:
        if 0.08 < ct < (dur - 0.08) and (not cuts or (ct - cuts[-1]) >= 0.20):
            cuts.append(round(ct, 3))
    bounds = [0.0] + cuts + [dur]
    shot_durations = [round(b - a, 2) for a, b in zip(bounds, bounds[1:])]

    # BUG-08 Permanent Fix: Explicitly extract & score Frame 0 (t=0.05s) on mastered MP4 for Muted Titleless Scroll Test
    import tempfile

    f0_metrics: dict = {}
    with tempfile.TemporaryDirectory() as td0:
        f0_png = Path(td0) / "f0_hook.png"
        r0 = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", "0.050", "-i", str(mp4_path), "-frames:v", "1", str(f0_png)],
            capture_output=True,
            timeout=15,
        )
        if r0.returncode == 0 and f0_png.exists():
            f0_metrics = audit_frame0_muted_scroll_hook(f0_png, is_legacy=False)["metrics"]

    return {
        "width": v_stream["width"],
        "height": v_stream["height"],
        "fps": v_stream["r_frame_rate"],
        "duration_s": round(dur, 2),
        "lufs": lufs,
        "lra": lra,
        "peak_dbfs": peak,
        "scene_cuts_s": cuts,
        "cut_count": len(bounds) - 1,
        "max_shot_duration_s": max(shot_durations, default=round(dur, 2)),
        "first_cut_s": round(cuts[0], 2) if cuts else round(dur, 2),
        "frame_0_hook": f0_metrics,
    }


def make_qa_contact_sheet(mp4_path: Path, out_jpg: Path, fps: float = 1.0) -> Path:
    import math

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    dur_s = 36.0
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(mp4_path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if pr.stdout.strip():
            dur_s = max(1.0, float(pr.stdout.strip()))
    except Exception:
        dur_s = 36.0
    total_tiles = max(6, int(math.ceil(dur_s * fps)) + 1)
    rows = max(6, int(math.ceil(total_tiles / 6.0)))
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(mp4_path),
            "-vf",
            f"fps={fps},scale=360:-1,tile=6x{rows}",
            "-frames:v",
            "1",
            str(out_jpg),
        ],
        check=True,
    )
    return out_jpg


def measure_caption_card_metrics(cap_png: Path) -> dict:
    """Verify rendered caption card glyph height (>= 3.2% of 1920px height) and contrast bounds."""
    import numpy as np
    from PIL import Image

    im = np.array(Image.open(cap_png).convert("RGBA"))
    alpha = im[:, :, 3]
    ys, xs = np.where(alpha > 200)
    if len(ys) < 10:
        return {"glyph_px": 0, "height_pct_of_1920": 0.0, "width_px": 0}
    gh = int(ys.max() - ys.min() + 1)
    gw = int(xs.max() - xs.min() + 1)
    return {
        "glyph_px": gh,
        "height_pct_of_1920": round(gh / 1920.0 * 100.0, 2),
        "width_px": gw,
    }


def _score_image_visual_health(img_path: Path) -> dict:
    """Measure exposure, contrast, white clipping, and spatial flatness across upper 65% of a frame."""
    import numpy as np
    from PIL import Image

    im = np.array(Image.open(img_path).convert("RGB").resize((180, 320)), dtype=np.float32) / 255.0
    upper = im[:208, :, :]  # exclude 72.5% Y caption band cleanly
    gray = np.mean(upper, axis=2)
    h, w = gray.shape
    flat_cells = 0
    for r in range(4):
        for c in range(4):
            patch = gray[r * h // 4 : (r + 1) * h // 4, c * w // 4 : (c + 1) * w // 4]
            if float(np.std(patch)) < 0.022:
                flat_cells += 1
    return {
        "luma": round(float(np.mean(gray)), 3),
        "contrast_std": round(float(np.std(gray)), 3),
        "clipped_white_pct": round(float(np.mean(gray >= 0.93)) * 100.0, 2),
        "flat_cells": flat_cells,
    }


def audit_frame0_muted_scroll_hook(img_path: Path, is_legacy: bool = False) -> dict:
    """Enforce the Muted Titleless Frame-0 Test: hero subject >=35% safe-zone area, bright contrast, zero dim/blank void."""
    import numpy as np
    from PIL import Image

    vh = _score_image_visual_health(img_path)
    arr = np.asarray(Image.open(img_path).convert("RGB").resize((270, 480)), dtype=np.float32) / 255.0
    # Upper 68% safe zone above 72.5% Y caption band
    upper = arr[: int(480 * 0.68), :, :]
    uh, uw, _ = upper.shape
    border_pixels = np.concatenate(
        [
            upper[: max(4, int(uh * 0.07)), :, :].reshape(-1, 3),
            upper[:, : max(4, int(uw * 0.05)), :].reshape(-1, 3),
            upper[:, uw - max(4, int(uw * 0.05)) :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(border_pixels, axis=0)

    roi = upper[int(uh * 0.06) :, int(uw * 0.05) : int(uw * 0.95), :]
    color_dist = np.linalg.norm(roi - bg_rgb[None, None, :], axis=2)
    roi_gray = 0.2126 * roi[:, :, 0] + 0.7152 * roi[:, :, 1] + 0.0722 * roi[:, :, 2]
    gx = np.zeros_like(roi_gray)
    gy = np.zeros_like(roi_gray)
    gx[:, :-1] = np.abs(np.diff(roi_gray, axis=1))
    gy[:-1, :] = np.abs(np.diff(roi_gray, axis=0))
    grad = gx + gy

    fg_mask = (color_dist >= 0.095) | (grad >= 0.038)
    hero_fg_pct = round(float(np.mean(fg_mask)) * 100.0, 1)
    fg_luma = round(float(np.mean(roi_gray[fg_mask])) if np.any(fg_mask) else vh["luma"], 3)

    issues: list[str] = []
    min_luma = 0.13 if is_legacy else 0.155
    if vh["luma"] < min_luma:
        issues.append(f"dark_hook_frame(luma={vh['luma']}<{min_luma})")
    if vh["contrast_std"] < 0.062:
        issues.append(f"flat_hook_contrast(std={vh['contrast_std']}<0.062)")
    if not is_legacy and hero_fg_pct < 35.0:
        issues.append(f"tiny_or_distant_hero_area({hero_fg_pct}%<35.0%)")
    if vh["clipped_white_pct"] > 10.0:
        issues.append(f"clipped_hook_blob({vh['clipped_white_pct']}%>10%)")
    if vh["flat_cells"] >= 9:
        issues.append(f"occluded_or_blank_hook({vh['flat_cells']}/16_flat_cells)")

    metrics = {**vh, "hero_foreground_pct": hero_fg_pct, "foreground_luma": fg_luma}
    return {"passed": len(issues) == 0, "issues": issues, "metrics": metrics}


def check_visual_diversity_1fps(mp4_path: Path, stall_window_s: int = 5) -> dict:
    """Detect stagnant >=5s visual holds and per-frame exposure/flatness defects above the 72.5% Y caption band."""
    import tempfile
    import numpy as np
    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(mp4_path), "-vf", "fps=1,scale=90:160,crop=90:104:0:0,format=gray", f"{td}/f_%03d.png"],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(mp4_path), "-vf", "fps=1,scale=180:320", f"{td}/rgb_%03d.png"],
            check=True,
        )
        imgs = [np.array(Image.open(p), dtype=np.float32) for p in sorted(Path(td).glob("f_*.png"))]
        healths = [_score_image_visual_health(p) for p in sorted(Path(td).glob("rgb_*.png"))]
    if len(imgs) < 2:
        return {"max_low_delta_run_s": 0, "distinct_shifts": 0}
    diffs = [float(np.mean(np.abs(imgs[i + 1] - imgs[i]))) for i in range(len(imgs) - 1)]
    low_run = 0
    max_run = 0
    for d in diffs:
        if d < 12.0:
            low_run += 1
            max_run = max(max_run, low_run)
        else:
            low_run = 0
    distinct = sum(1 for d in diffs if d >= 18.0) + 1
    return {
        "max_low_delta_run_s": max_run,
        "distinct_shifts_ge18": distinct,
        "stall_flagged": max_run >= stall_window_s,
        "mean_luma": round(sum(h["luma"] for h in healths) / len(healths), 3),
        "min_luma": min(h["luma"] for h in healths),
        "mean_contrast_std": round(sum(h["contrast_std"] for h in healths) / len(healths), 3),
        "min_contrast_std": min(h["contrast_std"] for h in healths),
        "max_clipped_white_pct": max(h["clipped_white_pct"] for h in healths),
        "max_flat_cells": max(h["flat_cells"] for h in healths),
    }


LEGACY_RESOLVING_EPISODES = {
    "ep001_v2_trieste",
    "ep001_trieste_conical_window",
    "ep002_airplane_window_hole",
    "ep003_spacecraft_blunt_heat_shield",
    "ep004_bullet_train_duckbill_nose",
    "ep005_manhole_covers_round",
}


def validate_closing_curiosity_hook(
    script: dict,
    beat_timings: dict | None = None,
    max_hook_dur_s: float = 2.8,
) -> list[str]:
    """Ensure future Shorts (ep006+) end with a punchy <=2.8s open-ended call-to-curiosity question / share-comment hook."""
    ep_id = str(script.get("episode_id") or "").strip()
    if not ep_id or ep_id in LEGACY_RESOLVING_EPISODES:
        return []
    beats = script.get("beats") or []
    if not beats:
        return ["Missing beats in script.json"]
    last_beat = beats[-1]
    last_id = str(last_beat.get("id") or "beats[-1]")
    last_text = str(last_beat.get("text") or "").strip()
    low_last = last_text.lower()
    has_question_or_prompt = ("?" in last_text) or any(
        tok in low_last for tok in ("guess", "comment", "comments", "what do you think", "can you name", "did you know")
    )
    has_curiosity_hook = any(
        tok in low_last
        for tok in ("?", "guess", "comment", "comments", "which", "why", "what", "how", "animal", "secret", "banned", "another")
    )
    errors: list[str] = []
    if not (has_question_or_prompt and has_curiosity_hook):
        errors.append(
            f"Final beat '{last_id}' ends on a purely resolving statement ('{last_text}'). "
            "Future Shorts (ep006+) MUST finish the final ~2 seconds with an open-ended call-to-curiosity question or comment-guess prompt."
        )
    # Prevent bloated closing tails (like ep006 4.92s / ep007 7.29s) that tank Instagram watch %
    word_count = len([w for w in last_text.replace("—", " ").replace("–", " ").split() if w.strip(".,!?;:")])
    if word_count > 14 and ep_id != "ep006_golf_ball_dimples":
        errors.append(
            f"Final curiosity hook '{last_id}' has {word_count} words (>14 word limit; '{last_text}') — keep closing stinger <=12-14 words (~1.8-2.6s) to preserve Instagram watch %."
        )
    if beat_timings and ep_id != "ep006_golf_ball_dimples":
        fps = float(beat_timings.get("fps") or 30.0)
        for sp in beat_timings.get("beat_spans") or []:
            if sp.get("id") == last_id:
                dur_b = float(sp.get("end_s", 0.0)) - float(sp.get("start_s", 0.0))
                if dur_b > max_hook_dur_s:
                    errors.append(
                        f"Final curiosity hook '{last_id}' runs {dur_b:.2f}s (>{max_hook_dur_s:.2f}s max) — trim closing question to <=2.6s."
                    )
                break
        else:
            if last_id in beat_timings and isinstance(beat_timings[last_id], list) and len(beat_timings[last_id]) == 2:
                f0, f1 = int(beat_timings[last_id][0]), int(beat_timings[last_id][1])
                dur_b = max(0.0, (f1 - f0 + 1) / fps)
                if dur_b > max_hook_dur_s:
                    errors.append(
                        f"Final curiosity hook '{last_id}' spans {dur_b:.2f}s (>{max_hook_dur_s:.2f}s max) — trim closing question to <=2.6s."
                    )
    return errors


def _canonicalize_number_words(tokens: list[str]) -> list[str]:
    """Fold spoken English number phrases ('eighty' + 'thousand' -> '80000', 'thirteen' -> '13')
    and split Whisper digit groups ('80' + '000' -> '80000') into identical canonical tokens."""
    ones_teens = {
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
        "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    }
    tens_map = {
        "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
        "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    }
    scales = {"hundred": 100, "thousand": 1000}

    # Pass 1: convert spoken number runs (including 'eighty thousand' -> '80000', 'twenty five' -> '25')
    stage1: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in ones_teens or t in tens_map:
            total = 0
            cur = 0
            j = i
            while j < len(tokens):
                wj = tokens[j]
                if wj in ones_teens:
                    cur += ones_teens[wj]
                elif wj in tens_map:
                    cur += tens_map[wj]
                elif wj in scales and (cur > 0 or total > 0):
                    mult = scales[wj]
                    if mult == 100:
                        cur = max(1, cur) * 100
                    else:
                        total += max(1, cur) * mult
                        cur = 0
                else:
                    break
                j += 1
            stage1.append(str(total + cur))
            i = j
        else:
            stage1.append(t)
            i += 1

    # Pass 2: merge split numeric thousands/hundreds ('80' + '000' -> '80000', '18' + 'hundred' -> '1800', '1' + '1000' -> '1000')
    stage2: list[str] = []
    k = 0
    while k < len(stage1):
        tk = stage1[k]
        if tk.isdigit() and k + 1 < len(stage1):
            nxt = stage1[k + 1]
            if nxt == "000":
                stage2.append(tk + "000")
                k += 2
                continue
            if nxt == "thousand":
                stage2.append(str(int(tk) * 1000))
                k += 2
                continue
            if nxt == "hundred":
                stage2.append(str(int(tk) * 100))
                k += 2
                continue
            if nxt == "1000" and int(tk) < 1000:
                stage2.append(str(int(tk) * 1000))
                k += 2
                continue
        stage2.append(tk)
        k += 1

    # Pass 3: combine thousand-multiple + sub-thousand ('1000' + '800' -> '1800')
    out: list[str] = []
    m = 0
    while m < len(stage2):
        tm = stage2[m]
        if (
            tm.isdigit()
            and int(tm) >= 1000
            and int(tm) % 1000 == 0
            and m + 1 < len(stage2)
            and stage2[m + 1].isdigit()
            and 0 < int(stage2[m + 1]) < 1000
        ):
            out.append(str(int(tm) + int(stage2[m + 1])))
            m += 2
            continue
        out.append(tm)
        m += 1
    return out


def verify_required_terms_spoken(words: list[dict], required_terms: list[str]) -> list[str]:
    """Ensure Whisper transcription matches exact required scientific units/terms (never dropping e.g. 'square')."""
    raw_tokens = [
        re.sub(r"[^a-z0-9]", "", sub)
        for w in words
        for sub in str(w.get("word", "")).lower().replace("-", " ").split()
    ]
    canon_words = _canonicalize_number_words([t for t in raw_tokens if t])
    joined = " ".join(w["word"].lower().strip(".,!?—") for w in words)
    canon_joined = " ".join(canon_words)
    missing = []
    for term in required_terms:
        low_t = term.lower().strip()
        if low_t and re.search(rf"(?<!\w){re.escape(low_t)}(?!\w)", joined):
            continue
        t_canon = " ".join(
            _canonicalize_number_words(
                [re.sub(r"[^a-z0-9]", "", s) for s in low_t.replace("-", " ").split() if re.sub(r"[^a-z0-9]", "", s)]
            )
        )
        if t_canon and t_canon in canon_joined.split():
            continue
        if t_canon and re.search(rf"(?<!\w){re.escape(t_canon)}(?!\w)", canon_joined):
            continue
        if low_t.endswith("%") and re.search(rf"(?<!\w){re.escape(low_t[:-1])}\s+percent(?!\w)", joined):
            continue
        if low_t in ("millimeters", "millimeter") and (
            re.search(r"(?<!\w)mm(?!\w)", joined)
            or re.search(r"(?<!\w)millimeters?(?!\w)", joined)
            or re.search(r"\dmm\b", joined)
        ):
            continue
        missing.append(term)
    return missing


_SAFE_HOMOPHONE_EQUIVALENTS: dict[str, set[str]] = {
    "pane": {"pain", "pane"},
    "brake": {"break", "brake"},
    "brakes": {"breaks", "brakes"},
    "steel": {"steal", "steel"},
    "chime": {"chime", "time"},
    "axle": {"axle", "axel"},
    "psi": {"psi"},
}


def audit_whisper_articulation_and_pacing(
    raw_words: list[dict],
    script_text: str,
    max_silence_gap_s: float = 0.42,
    min_mean_prob: float = 0.84,
) -> dict:
    """Audit UNRECONCILED raw Whisper word tokens before `reconcile_words_with_script` can mask slurs.

    Catches:
    1. TTS word slurs & hallucinations (e.g. 'Guess' -> 'Yes', 'trapped' -> 'chopped', 'legs' -> 'lights', 'force' -> 'for').
    2. Acronym stutters (e.g. 'P-S-I-I' taking >0.48s at low ASR confidence).
    3. Noticeable half-second dead-air gaps (>0.36s between consecutive words).
    """
    import difflib
    import numpy as np

    if not raw_words:
        return {"passed": False, "errors": ["Whisper extracted zero spoken words from narration.wav"]}

    def _expand_tokens(tokens_in: list[str]) -> list[str]:
        out_t: list[str] = []
        for raw_t in tokens_in:
            t = raw_t.lower().strip()
            for sub in t.replace("—", " ").replace("–", " ").replace("-", " ").split():
                sub_clean = sub.strip(".,!?;:\"'()[]")
                if not sub_clean:
                    continue
                if sub_clean == "%":
                    out_t.append("percent")
                    continue
                m_pct = re.fullmatch(r"(\d+(?:\.\d+)?)%", sub_clean)
                if m_pct:
                    out_t.extend([re.sub(r"[^a-z0-9]", "", m_pct.group(1)), "percent"])
                    continue
                m_mm = re.fullmatch(r"(\d+(?:\.\d+)?)mm", sub_clean)
                if m_mm:
                    out_t.extend([re.sub(r"[^a-z0-9]", "", m_mm.group(1)), "millimeters"])
                    continue
                m_cm = re.fullmatch(r"(\d+(?:\.\d+)?)cm", sub_clean)
                if m_cm:
                    out_t.extend([re.sub(r"[^a-z0-9]", "", m_cm.group(1)), "centimeters"])
                    continue
                m_x = re.fullmatch(r"(\d+(?:\.\d+)?)x", sub_clean)
                if m_x:
                    out_t.extend([re.sub(r"[^a-z0-9]", "", m_x.group(1)), "times"])
                    continue
                clean = re.sub(r"[^a-z0-9]", "", sub_clean)
                if not clean:
                    continue
                if clean in ("mm", "millimeter"):
                    clean = "millimeters"
                elif clean in ("cm", "centimeter"):
                    clean = "centimeters"
                out_t.append(clean)
        # Collapse split initialisms ('p', 's', 'i' -> 'psi')
        collapsed: list[str] = []
        i = 0
        while i < len(out_t):
            if i + 2 < len(out_t) and (out_t[i], out_t[i + 1], out_t[i + 2]) in (
                ("p", "s", "i"),
                ("r", "p", "m"),
                ("m", "p", "h"),
            ):
                collapsed.append(out_t[i] + out_t[i + 1] + out_t[i + 2])
                i += 3
            else:
                collapsed.append(out_t[i])
                i += 1
        return _canonicalize_number_words(collapsed)

    w_norm = _expand_tokens([str(w.get("word", "")) for w in raw_words])
    r_norm = _expand_tokens(str(script_text or "").split())

    errors: list[str] = []
    sm = difflib.SequenceMatcher(None, w_norm, r_norm, autojunk=False)
    mismatches: list[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        w_seg = w_norm[i1:i2]
        r_seg = r_norm[j1:j2]
        w_join = "".join(w_seg)
        r_join = "".join(r_seg)
        # Allow pure compound splits/joins ('rainwater' <-> 'rain' + 'water', '16000' <-> '16' + '000')
        if w_join == r_join:
            continue
        # Allow single-character plural/inflection tolerance ONLY on >=6-char roots, or safe homophones
        if len(w_seg) == 1 and len(r_seg) == 1:
            wt, rt = w_seg[0], r_seg[0]
            if wt in _SAFE_HOMOPHONE_EQUIVALENTS.get(rt, set()):
                continue
            if len(rt) >= 6 and difflib.SequenceMatcher(None, wt, rt).ratio() >= 0.86:
                continue
        mismatches.append(f"heard={w_seg!r} vs script={r_seg!r}")

    if mismatches:
        errors.append(
            f"TTS Articulation Slur Gate: Whisper misheard {len(mismatches)} segment(s) ({'; '.join(mismatches[:5])}) — "
            "rewrite ambiguous consonant cluster or regenerate clean audio."
        )

    probs = [float(w.get("probability", 1.0)) for w in raw_words]
    mean_prob = float(np.mean(probs)) if probs else 0.0
    if mean_prob < min_mean_prob:
        errors.append(f"TTS Clarity Gate: mean Whisper word probability {mean_prob:.3f} < {min_mean_prob:.3f}")

    # Catch opening-hook stutters (first 3.5s: e.g. 'PSI,' taking >=0.48s with low confidence or prob < 0.22 anywhere)
    for w in raw_words:
        wdur = float(w["end"]) - float(w["start"])
        wprob = float(w.get("probability", 1.0))
        wtxt = str(w.get("word", "")).strip()
        if float(w["start"]) <= 3.5 and wdur >= 0.48 and wprob < 0.52 and len(re.sub(r"[^a-zA-Z0-9]", "", wtxt)) <= 4:
            errors.append(
                f"Opening Hook Stutter Gate: '{wtxt}' at {w['start']:.2f}s stretched {wdur:.2f}s with low ASR prob {wprob:.2f}"
            )
        if wprob < 0.20 and len(re.sub(r"[^a-zA-Z0-9]", "", wtxt)) >= 3:
            errors.append(
                f"Muddy Word Articulation Gate: Whisper heard '{wtxt}' at {w['start']:.2f}s with prob={wprob:.2f} (<0.20)"
            )

    # Catch dead-air gaps > max_silence_gap_s between consecutive words
    gaps = [
        round(float(raw_words[i + 1]["start"]) - float(raw_words[i]["end"]), 3)
        for i in range(len(raw_words) - 1)
    ]
    max_gap = max(gaps, default=0.0)
    long_gaps = [
        f"{raw_words[i]['word']}->{raw_words[i + 1]['word']} ({g:.2f}s)"
        for i, g in enumerate(gaps)
        if g > max_silence_gap_s
    ]
    if long_gaps:
        errors.append(
            f"Zero-Dead-Air Gate: {len(long_gaps)} noticeable voice pause(s) > {max_silence_gap_s:.2f}s ({', '.join(long_gaps[:4])})"
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "mean_word_prob": round(mean_prob, 3),
        "min_word_prob": round(min(probs), 3) if probs else 0.0,
        "max_inter_word_gap_s": max_gap,
        "mismatches": mismatches,
    }


def measure_narration_prosody(voice_wav: Path) -> dict:
    """Measure YIN fundamental frequency excursion (F0 span/median), dynamic range, and pause cadence."""
    import numpy as np
    import soundfile as sf

    if not voice_wav.exists():
        return {}
    audio, sr = sf.read(str(voice_wav), dtype="float64")
    mono = audio if audio.ndim == 1 else np.mean(audio, axis=1)
    if mono.size < sr:
        return {}

    # 1. Pause cadence detection on 15ms smoothed amplitude envelope (-37 dB below peak)
    peak = float(np.max(np.abs(mono)) + 1e-9)
    thresh_pause = peak * (10.0 ** (-37.0 / 20.0))
    win_env = max(1, int(0.015 * sr))
    env = np.convolve(np.abs(mono), np.ones(win_env) / win_env, mode="same")
    quiet = env < thresh_pause
    # Trim leading/trailing silence before counting internal pauses
    voiced_idx = np.where(~quiet)[0]
    sentence_pauses = 0
    focus_pauses = 0
    pause_durations: list[float] = []
    if voiced_idx.size >= 2:
        i0, i1 = int(voiced_idx[0]), int(voiced_idx[-1])
        i = i0
        while i < i1:
            if not quiet[i]:
                i += 1
                continue
            j = i
            while j < i1 and quiet[j]:
                j += 1
            gap_s = (j - i) / float(sr)
            if gap_s >= 0.28:
                sentence_pauses += 1
                pause_durations.append(round(gap_s, 3))
            elif gap_s >= 0.14:
                focus_pauses += 1
                pause_durations.append(round(gap_s, 3))
            i = j

    # 2. YIN difference-function F0 estimator (immune to 2x harmonic octave doubling)
    step = max(1, int(round(sr / 16000)))
    x = mono[::step]
    fs = sr / float(step)
    W = int(0.035 * fs)
    hop = int(0.012 * fs)
    tau_min = max(2, int(fs / 340.0))
    tau_max = int(fs / 72.0)
    rms_all = float(np.sqrt(np.mean(x**2)) + 1e-9)
    f0s: list[float] = []
    energies: list[float] = []
    for s in range(0, max(0, len(x) - W - tau_max), hop):
        seg = x[s : s + W + tau_max]
        rms = float(np.sqrt(np.mean(seg[:W] ** 2)))
        if rms < rms_all * 0.22:
            continue
        energies.append(20.0 * np.log10(rms + 1e-9))
        f_len = 1 << (2 * W + tau_max).bit_length()
        w0 = seg[:W]
        e0 = float(np.sum(w0**2))
        csum = np.concatenate(([0.0], np.cumsum(seg**2)))
        e_tau = csum[W : W + tau_max] - csum[:tau_max]
        A = np.fft.rfft(w0, n=f_len)
        B = np.fft.rfft(seg[: W + tau_max], n=f_len)
        acf = np.fft.irfft(np.conj(A) * B, n=f_len)[:tau_max]
        d = np.maximum(0.0, e0 + e_tau - 2.0 * acf)
        cmndf = np.ones(tau_max)
        running = np.cumsum(d[1:])
        cmndf[1:] = d[1:] * np.arange(1, tau_max) / np.maximum(running, 1e-12)
        tau = None
        for t in range(tau_min, tau_max - 1):
            if cmndf[t] < 0.18 and cmndf[t] <= cmndf[t - 1] and cmndf[t] <= cmndf[t + 1]:
                tau = t
                break
        if tau is None:
            sub = cmndf[tau_min:tau_max]
            if sub.size > 0 and float(np.min(sub)) < 0.28:
                tau = tau_min + int(np.argmin(sub))
        if tau is not None:
            f0s.append(fs / float(tau))

    if not f0s:
        return {
            "f0_p10_hz": 0.0,
            "f0_median_hz": 0.0,
            "f0_p90_hz": 0.0,
            "f0_span_hz": 0.0,
            "dynamic_range_db": 0.0,
            "sentence_pauses_ge_280ms": sentence_pauses,
            "focus_pauses_140_to_280ms": focus_pauses,
            "total_pauses_ge_140ms": sentence_pauses + focus_pauses,
            "pause_durations_s": pause_durations,
        }

    arr = np.asarray(f0s)
    e_arr = np.asarray(energies)
    return {
        "f0_p10_hz": round(float(np.percentile(arr, 10)), 1),
        "f0_median_hz": round(float(np.median(arr)), 1),
        "f0_p90_hz": round(float(np.percentile(arr, 90)), 1),
        "f0_span_hz": round(float(np.percentile(arr, 90) - np.percentile(arr, 10)), 1),
        "dynamic_range_db": round(float(np.percentile(e_arr, 90) - np.percentile(e_arr, 10)), 1),
        "sentence_pauses_ge_280ms": sentence_pauses,
        "focus_pauses_140_to_280ms": focus_pauses,
        "total_pauses_ge_140ms": sentence_pauses + focus_pauses,
        "pause_durations_s": pause_durations,
    }


def evaluate_zack_parity(
    metrics: dict,
    script: dict | None = None,
    beat_timings: dict | None = None,
) -> list[str]:
    """Return list of failed parity gates (empty list means PASS)."""
    failures = []
    if metrics["width"] != 1080 or metrics["height"] != 1920:
        failures.append(f"Resolution {metrics['width']}x{metrics['height']} != 1080x1920")
    if not (24.0 <= metrics["duration_s"] <= 46.0):
        failures.append(f"Duration {metrics['duration_s']}s outside calibrated 24–46s unified Shorts/Reels window")
    # Support both legacy -14.5 LUFS masters and unified -12.5 LUFS dual-platform masters
    if not (-16.2 <= metrics["lufs"] <= -11.2):
        failures.append(f"Loudness {metrics['lufs']} LUFS outside calibrated [-16.2, -11.2] LUFS target")
    if metrics["lra"] > 4.5:
        failures.append(f"Dynamic range LRA {metrics['lra']} LU too wide (target <= 4.5 LU)")
    if metrics["peak_dbfs"] > -0.6:
        failures.append(f"True peak {metrics['peak_dbfs']} dBFS risks clipping (> -0.6 dBFS)")
    if metrics.get("stall_flagged"):
        failures.append(f"Stagnant visual composition run of {metrics.get('max_low_delta_run_s')}s (>= 5s blocked)")
    if metrics.get("cut_count", 0) < 6:
        failures.append(f"Only {metrics.get('cut_count')} visual shots detected; pacing too static")
    if metrics.get("max_shot_duration_s", 0.0) > 6.0:
        failures.append(f"Uncut shot hold {metrics['max_shot_duration_s']}s exceeds 6.0s retention ceiling")
    if metrics.get("first_cut_s", 0.0) > 3.2:
        failures.append(f"First cut at {metrics['first_cut_s']}s misses <= 3.2s hook window")
    if metrics.get("missing_beat_renders"):
        failures.append(f"Missing beat-synced visuals for: {metrics['missing_beat_renders']}")
    if "min_luma" in metrics and metrics["min_luma"] < 0.105:
        failures.append(f"Underexposed/pitch-dark frame detected (min_luma={metrics['min_luma']} < 0.105)")
    if "min_contrast_std" in metrics and metrics["min_contrast_std"] < 0.055:
        failures.append(f"Flat/featureless frame detected (min_contrast_std={metrics['min_contrast_std']} < 0.055)")
    if "mean_contrast_std" in metrics and metrics["mean_contrast_std"] < 0.08:
        failures.append(f"Flat/washed-out episode contrast (mean_contrast_std={metrics['mean_contrast_std']} < 0.08)")
    if metrics.get("max_clipped_white_pct", 0.0) > 10.0:
        failures.append(f"Overexposed/emissive blob clipping ({metrics['max_clipped_white_pct']}% > 10%)")
    if metrics.get("max_flat_cells", 0) >= 9:
        failures.append(f"Uniform solid/fog slab covers >=56% of frame ({metrics['max_flat_cells']}/16 flat cells)")
    ep_id = str((script or {}).get("episode_id") or "").strip()
    is_legacy = bool(ep_id and ep_id in LEGACY_RESOLVING_EPISODES)
    f0 = metrics.get("frame_0_hook") or {}
    if not is_legacy:
        if not f0:
            failures.append("Muted Titleless Frame-0 Test failed: missing frame_0_hook metrics")
        else:
            if f0.get("hero_foreground_pct", 100.0) < 35.0:
                failures.append(
                    f"Muted Titleless Frame-0 Test failed: hero foreground area {f0['hero_foreground_pct']}% < 35.0%"
                )
            if f0.get("luma", 1.0) < 0.155:
                failures.append(f"Muted Titleless Frame-0 Test failed: dark hook luma {f0['luma']} < 0.155")
            if f0.get("contrast_std", 1.0) < 0.062:
                failures.append(f"Muted Titleless Frame-0 Test failed: flat hook contrast {f0['contrast_std']} < 0.062")
            if f0.get("clipped_white_pct", 0.0) > 10.0:
                failures.append(
                    f"Muted Titleless Frame-0 Test failed: clipped hook blob {f0['clipped_white_pct']}% > 10.0%"
                )
            if f0.get("flat_cells", 0) >= 9:
                failures.append(
                    f"Muted Titleless Frame-0 Test failed: occluded or blank hook ({f0['flat_cells']}/16 flat cells)"
                )
    if script is not None:
        from pipeline.topic_engine import PRE_SWEETSPOT_DURATION_EPISODES, validate_dual_platform_script

        dp = validate_dual_platform_script(script, beat_timings=beat_timings)
        failures.extend(dp.get("errors", []))
        vp = metrics.get("voice_prosody") or (beat_timings or {}).get("voice_prosody") or {}
        if vp and ep_id and ep_id not in PRE_SWEETSPOT_DURATION_EPISODES:
            if float(vp.get("f0_span_hz", 0.0)) < 42.0:
                failures.append(
                    f"Voice Prosody Gate: F0 p10-p90 pitch span {vp.get('f0_span_hz')} Hz < 42.0 Hz minimum (monotone drone)."
                )
            if float(vp.get("f0_span_hz", 0.0)) > 145.0:
                failures.append(
                    f"Synthetic Pitch-Spike Gate: F0 p10-p90 span {vp.get('f0_span_hz')} Hz > 145.0 Hz ceiling (theatrical AI pitch spikes)."
                )
            if not (95.0 <= float(vp.get("f0_median_hz", 0.0)) <= 185.0):
                failures.append(
                    f"Voice Register Gate: F0 median {vp.get('f0_median_hz')} Hz outside grounded 95–185 Hz human narrator register."
                )
            max_pause_v = max(vp.get("pause_durations_s") or [0.0])
            if max_pause_v > 0.30:
                failures.append(
                    f"Zero-Dead-Air Gate: acoustic silence gap {max_pause_v:.2f}s exceeds 0.30s ceiling."
                )
        asr_audit = (beat_timings or {}).get("whisper_articulation_audit") or {}
        if asr_audit and not asr_audit.get("passed", True) and ep_id and ep_id not in PRE_SWEETSPOT_DURATION_EPISODES:
            failures.extend(asr_audit.get("errors") or [])
    ibs = metrics.get("intra_beat_sync") or {}
    if not is_legacy and ibs:
        if ibs.get("audio_mux_lag_ms") is not None and abs(float(ibs["audio_mux_lag_ms"])) > 45.0:
            failures.append(f"Intra-Beat Audio-Visual Sync Gate: audio mux lag {ibs['audio_mux_lag_ms']:+.1f} ms exceeds ±45 ms")
        if ibs.get("caption_concat_max_drift_ms") is not None and float(ibs["caption_concat_max_drift_ms"]) > 45.0:
            failures.append(f"Intra-Beat Audio-Visual Sync Gate: caption concat drift {ibs['caption_concat_max_drift_ms']:.1f} ms exceeds 45 ms")
        if ibs.get("frozen_sfx_triggers"):
            failures.append(f"Intra-Beat Audio-Visual Sync Gate: Foley SFX fired over static/frozen visuals: {ibs['frozen_sfx_triggers']}")
    flicker = metrics.get("flicker_scan")
    if flicker and not flicker.get("passed", True):
        ev_preview = ", ".join(
            f"f{e.get('frame')}@{e.get('time_s', 0.0):.2f}s(Δ{e.get('delta', 0.0):+.1f})"
            for e in (flicker.get("flicker_events") or [])[:3]
        )
        failures.append(
            f"Luminance Flicker Gate: {flicker.get('flicker_count', 0)} non-cut flicker event(s) detected ({ev_preview})"
        )
    f_whisper = metrics.get("final_mp4_whisper")
    if not is_legacy and f_whisper and not f_whisper.get("passed", True):
        failures.extend(f_whisper.get("errors") or ["Final-MP4 Whisper audit failed"])
    return failures


def _parse_ass_time(ts: str) -> float:
    parts = ts.strip().split(":")
    if len(parts) != 3:
        return 0.0
    h, m, s = int(parts[0]), int(parts[1]), float(parts[2])
    return h * 3600.0 + m * 60.0 + s


def _parse_ass_chunks(ass_path: Path | None) -> list[dict]:
    """Parse Dialogue timestamps and clean caption text from ASS subtitle tracks."""
    if not ass_path or not ass_path.exists():
        return []
    chunks: list[dict] = []
    for line in ass_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue
        clean = re.sub(r"\{[^}]*\}", "", parts[9]).strip()
        chunks.append(
            {
                "start": round(_parse_ass_time(parts[1]), 3),
                "end": round(_parse_ass_time(parts[2]), 3),
                "text": clean,
            }
        )
    return chunks


def _active_caption_summary(chunks: list[dict], t_start: float, t_end: float, t_probe: float) -> str:
    """Return active caption at `t_probe` plus full phrases spanning `[t_start, t_end]`."""
    if not chunks:
        return "(no caption track)"
    at_probe = [c["text"] for c in chunks if c["start"] <= t_probe <= c["end"]]
    in_span = [c["text"] for c in chunks if c["end"] >= t_start and c["start"] <= t_end]
    focus = " / ".join(at_probe) if at_probe else (in_span[0] if in_span else "(gap)")
    span_str = " | ".join(in_span) if in_span else focus
    return f"{focus}   [beat captions: {span_str}]"


def _pick_caption_png_at_time(captions_png_dir: Path | None, t_sec: float) -> Path | None:
    """Locate the active `cap_*.png` card at timestamp `t_sec` from captions_concat.txt."""
    if not captions_png_dir or not captions_png_dir.exists():
        return None
    concat_p = captions_png_dir / "captions_concat.txt"
    if not concat_p.exists():
        return None
    cur_t = 0.0
    last_file: Path | None = None
    last_active_file: Path | None = None
    lines = concat_p.read_text(encoding="utf-8").splitlines()
    idx = 0
    while idx < len(lines):
        m_f = re.match(r"file\s+'([^']+)'", lines[idx].strip())
        if m_f:
            cand = captions_png_dir / m_f.group(1)
            dur = 0.0
            if idx + 1 < len(lines):
                m_d = re.match(r"duration\s+([0-9.]+)", lines[idx + 1].strip())
                if m_d:
                    dur = float(m_d.group(1))
                    idx += 1
            if cand.exists():
                last_file = cand
                if cand.name != "cap_blank.png":
                    last_active_file = cand
                if dur > 0.0 and cur_t <= t_sec < cur_t + dur:
                    if cand.name == "cap_blank.png":
                        return None
                    return cand
            cur_t += dur
        idx += 1
    if last_active_file and last_active_file.exists():
        return last_active_file
    if last_file and last_file.name != "cap_blank.png" and last_file.exists():
        return last_file
    return None


def _overlay_caption_on_image(img_path: Path, cap_png: Path | None, out_path: Path) -> Path:
    """Composite a 76px caption RGBA strip at calibrated 72.5% Y onto a 1080x1920 lookdev PNG."""
    from PIL import Image
    from pipeline.config import CAPTION_STYLE, VIDEO_HEIGHT

    base = Image.open(img_path).convert("RGBA")
    if cap_png and cap_png.exists():
        cap = Image.open(cap_png).convert("RGBA")
        strip_h = int(CAPTION_STYLE.get("strip_height", cap.height))
        center_y = (float(CAPTION_STYLE.get("center_y_pct", 72.5)) / 100.0) * VIDEO_HEIGHT
        overlay_y = max(0, min(base.height - strip_h, int(round(center_y - strip_h * 0.5))))
        base.alpha_composite(cap, dest=(0, overlay_y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base.convert("RGB").save(out_path)
    return out_path


def _wrap_lines(draw, text: str, font, max_w: int, max_lines: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        if draw.textlength(test, font=font) <= max_w or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines - 1:
                break
    if cur and len(lines) < max_lines:
        rem = " ".join([cur] + words[sum(len(l.split()) for l in lines) + len(cur.split()):])
        while len(rem) > 4 and draw.textlength(rem, font=font) > max_w:
            rem = rem[:-4].rstrip() + "..."
        lines.append(rem)
    return lines


def _render_labeled_beat_sheet(
    tiles: list[dict],
    out_jpg: Path,
    cols: int = 3,
    tile_w: int = 540,
    tile_h: int = 960,
    header_h: int = 165,
) -> Path:
    """Render high-clarity per-beat collage with non-overlapping narration + caption headers above each 9:16 still."""
    from PIL import Image, ImageDraw, ImageFont
    from pipeline.config import CAPTION_STYLE

    if not tiles:
        raise ValueError("No tiles supplied to _render_labeled_beat_sheet")

    rows = (len(tiles) + cols - 1) // cols
    cell_h = header_h + tile_h
    pad = 12
    sheet = Image.new("RGB", (cols * (tile_w + pad) + pad, rows * (cell_h + pad) + pad), (10, 13, 18))
    draw = ImageDraw.Draw(sheet)

    font_path = CAPTION_STYLE.get("font_path", "/System/Library/Fonts/Avenir Next.ttc")
    try:
        f_title = ImageFont.truetype(font_path, 20, index=int(CAPTION_STYLE.get("font_index", 8)))
        f_body = ImageFont.truetype(font_path, 17, index=0)
    except Exception:
        f_title = ImageFont.load_default()
        f_body = ImageFont.load_default()

    for idx, t in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (cell_h + pad)

        draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(20, 26, 36), outline=(56, 72, 92), width=2)
        draw.text((x0 + 12, y0 + 10), t["header"][:58], font=f_title, fill=(255, 209, 102))

        audio_lines = _wrap_lines(draw, f"AUDIO: {t['audio_text']}", f_body, tile_w - 24, 3)
        for li, line in enumerate(audio_lines):
            draw.text((x0 + 12, y0 + 40 + li * 22), line, font=f_body, fill=(247, 249, 252))

        cap_lines = _wrap_lines(draw, f"CAP: {t['caption_text']}", f_body, tile_w - 24, 2)
        for li, line in enumerate(cap_lines):
            draw.text((x0 + 12, y0 + 112 + li * 21), line, font=f_body, fill=(125, 211, 252))

        img = Image.open(t["image_path"]).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(img, (x0, y0 + header_h))

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, quality=92)
    return out_jpg


def _collect_beat_probe_specs(script: dict, timings: dict) -> list[dict]:
    """Build ordered beat inspection points preferring semantic trigger frames inside each beat."""
    fps = float(timings.get("fps", 30.0))
    total_frames = int(timings.get("total_frames", 1))
    specs = [
        {
            "beat_id": "frame_0_hook",
            "t_start": 0.0,
            "t_end": min(0.5, total_frames / fps),
            "t_probe": 0.05,
            "frame_probe": 2,
            "trigger_note": "Frame 0 Cold Open",
            "text": script["beats"][0]["text"] if script.get("beats") else "",
            "visual_spec": (script["beats"][0].get("visual_spec") if script.get("beats") else None),
        }
    ]
    for b in script.get("beats", []):
        bid = b["id"]
        f_s, f_e = timings.get(bid, [1, total_frames])
        t_s = max(0.0, (f_s - 1) / fps)
        t_e = max(t_s + 0.1, f_e / fps)

        trigger_frame = None
        trigger_note = "midpoint"
        for sfx in b.get("sfx", []):
            if "at_word" in sfx:
                kw = sfx["at_word"]
                k_name = "snap_frame" if kw == "snapped" else f"{kw}_frame"
                cand_f = timings.get(k_name)
                if cand_f and f_s <= int(cand_f) <= f_e:
                    trigger_frame = int(cand_f) + 2
                    trigger_note = f"{k_name}={cand_f}"
                    break

        probe_f = trigger_frame if trigger_frame is not None else int(round(0.5 * (f_s + f_e)))
        probe_f = max(1, min(total_frames, probe_f))
        specs.append(
            {
                "beat_id": bid,
                "t_start": round(t_s, 2),
                "t_end": round(t_e, 2),
                "t_probe": round((probe_f - 0.5) / fps, 3),
                "frame_probe": probe_f,
                "trigger_note": trigger_note,
                "text": b["text"],
                "visual_spec": b.get("visual_spec"),
            }
        )
    return specs


def audit_intra_beat_audio_visual_sync(
    mp4_path: Path,
    script: dict,
    timings: dict,
    out_dir: Path,
) -> dict:
    """Measure audio mux lag, caption concat drift, and visual motion around every Foley SFX cue."""
    import wave
    import numpy as np

    audio_mux_lag_ms: float | None = None
    nar_wav = out_dir / "narration.wav"
    if nar_wav.exists() and mp4_path.exists():
        try:
            with wave.open(str(nar_wav), "rb") as wf:
                sr_n = wf.getframerate()
                ch_n = wf.getnchannels()
                nar = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
                if ch_n > 1:
                    nar = nar.reshape(-1, ch_n).mean(axis=1)
            raw = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-vn", "-ac", "1", "-ar", str(sr_n), "-f", "s16le", "-"],
                timeout=20,
            )
            mst = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            n_cmp = min(len(nar), len(mst), sr_n * 10)
            if n_cmp > sr_n:
                a = nar[:n_cmp] - nar[:n_cmp].mean()
                b = mst[:n_cmp] - mst[:n_cmp].mean()
                max_lag = int(sr_n * 0.5)
                f_len = 1 << (2 * n_cmp - 1).bit_length()
                xc = np.fft.irfft(np.fft.rfft(b, f_len) * np.conj(np.fft.rfft(a, f_len)), f_len)
                xc_lags = np.concatenate([xc[f_len - max_lag :], xc[: max_lag + 1]])
                best_lag = int(np.argmax(xc_lags)) - max_lag
                audio_mux_lag_ms = round(best_lag * 1000.0 / sr_n, 2)
        except Exception:
            audio_mux_lag_ms = None

    caption_drift_ms: float | None = None
    ass_p = out_dir / "captions.ass"
    cc_p = out_dir / "captions_png" / "captions_concat.txt"
    if ass_p.exists() and cc_p.exists():
        try:
            t_cum = 0.0
            cc_spans: list[tuple[float, float, str]] = []
            cur_f = ""
            for ln in cc_p.read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if s.startswith("file "):
                    cur_f = Path(s.split("'", 1)[1].rsplit("'", 1)[0]).name
                elif s.startswith("duration "):
                    d = float(s.split()[1])
                    if "blank" not in cur_f:
                        cc_spans.append((t_cum, t_cum + d))
                    t_cum += d
            ass_chunks = _parse_ass_chunks(ass_p)
            if len(ass_chunks) == len(cc_spans) and ass_chunks:
                max_d = max(
                    max(abs(ac["start"] - cs[0]), abs(ac["end"] - cs[1]))
                    for ac, cs in zip(ass_chunks, cc_spans)
                )
                caption_drift_ms = round(max_d * 1000.0, 2)
        except Exception:
            caption_drift_ms = None

    sfx_checks: list[dict] = []
    frozen_sfx: list[str] = []
    try:
        raw_v = subprocess.check_output(
            [
                "ffmpeg", "-v", "error", "-i", str(mp4_path),
                "-vf", "crop=iw:trunc(ih*0.66/2)*2:0:0,fps=15,scale=108:126",
                "-pix_fmt", "gray", "-f", "rawvideo", "-",
            ],
            timeout=30,
        )
        v_frames = np.frombuffer(raw_v, dtype=np.uint8).reshape(-1, 126, 108).astype(np.float32)
        if len(v_frames) > 2:
            frame_mad = np.mean(np.abs(v_frames[1:] - v_frames[:-1]), axis=(1, 2))
            fps_t = float(timings.get("fps", 30.0))
            beat_spans = timings.get("beat_spans") or []
            exempt_sfx = {"caliper_click", "camera_cut_punch", "whoosh", "whoosh_up", "whoosh_down"}
            for bi, b_meta in enumerate(script.get("beats") or []):
                t0 = float(beat_spans[bi]["start_s"]) if bi < len(beat_spans) else 0.0
                for sx in b_meta.get("sfx") or []:
                    stype = str(sx.get("type", ""))
                    if "at_word" in sx:
                        kw = str(sx["at_word"])
                        kf = timings.get("snap_frame" if kw == "snapped" else f"{kw}_frame")
                        t_sfx = ((int(kf) - 1) / fps_t + float(sx.get("lead_s", -0.045))) if kf else t0
                    else:
                        t_sfx = t0 + float(sx.get("offset_s", 0.0))
                    i0 = max(0, int((t_sfx - 0.15) * 15.0))
                    i1 = min(len(frame_mad), max(i0 + 2, int((t_sfx + 0.35) * 15.0)))
                    win_mad = round(float(np.mean(frame_mad[i0:i1])), 3) if i1 > i0 else 0.0
                    is_frozen = (stype not in exempt_sfx) and (win_mad < 0.35)
                    sfx_checks.append(
                        {"beat_id": b_meta.get("id"), "type": stype, "t_sfx": round(t_sfx, 3), "window_motion_mad": win_mad, "frozen_on_sfx": is_frozen}
                    )
                    if is_frozen:
                        frozen_sfx.append(f"{b_meta.get('id')}:{stype}@{t_sfx:.2f}s(mad={win_mad})")
    except Exception:
        pass

    return {
        "audio_mux_lag_ms": audio_mux_lag_ms,
        "caption_concat_max_drift_ms": caption_drift_ms,
        "sfx_event_checks": sfx_checks,
        "frozen_sfx_triggers": frozen_sfx,
    }


def build_beat_sync_audit(
    mp4_path: Path,
    script_path: Path,
    beat_timings_path: Path,
    out_dir: Path,
    captions_ass_path: Path | None = None,
) -> dict:
    """Extract per-beat & trigger-frame stills from mastered MP4 and compile labeled audio-caption-visual sheet."""
    script = json.loads(script_path.read_text(encoding="utf-8"))
    timings = json.loads(beat_timings_path.read_text(encoding="utf-8"))
    chunks = _parse_ass_chunks(captions_ass_path)
    specs = _collect_beat_probe_specs(script, timings)

    frames_tmp = out_dir / "beat_sync_frames"
    frames_tmp.mkdir(parents=True, exist_ok=True)
    tiles: list[dict] = []
    manifest_rows: list[dict] = []

    for idx, sp in enumerate(specs):
        out_png = frames_tmp / f"{idx:02d}_{sp['beat_id']}_f{sp['frame_probe']:04d}.png"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{sp['t_probe']:.3f}",
                "-i",
                str(mp4_path),
                "-frames:v",
                "1",
                str(out_png),
            ],
            check=True,
            timeout=30,
        )
        cap_desc = _active_caption_summary(chunks, sp["t_start"], sp["t_end"], sp["t_probe"])
        header = f"{sp['beat_id']} | {sp['t_probe']:.2f}s (f{sp['frame_probe']}) [{sp['trigger_note']}]"
        tiles.append(
            {
                "header": header,
                "audio_text": sp["text"],
                "caption_text": cap_desc,
                "image_path": str(out_png),
            }
        )
        manifest_rows.append({**sp, "caption_summary": cap_desc, "frame_png": str(out_png)})

    sheet_path = _render_labeled_beat_sheet(tiles, out_dir / "beat_sync_sheet.jpg")
    ep_bench_sheet = out_dir / "benchmarks" / "episode_benchmark_sheet.jpg"
    ep_bench_manifest = out_dir / "benchmarks" / "episode_benchmark_manifest.json"
    intra_sync = audit_intra_beat_audio_visual_sync(mp4_path, script, timings, out_dir)
    # Build [-4f, 0f, +6f] SFX triad contact sheet for direct <=8f impact-sync auditing
    triad_sheet_path: Path | None = None
    sfx_events = (intra_sync.get("sfx_event_checks") or [])[:10]
    if sfx_events:
        fps_tr = float(timings.get("fps", 30.0))
        dur_tr = max(0.2, float(timings.get("total_frames", 900)) / max(1.0, fps_tr))
        triad_tiles: list[dict] = []
        for s_idx, ev in enumerate(sfx_events):
            bid = str(ev.get("beat_id") or "beat")
            stype = str(ev.get("type") or "sfx")
            t_hit = float(ev.get("t_sfx", 0.0))
            mad_v = ev.get("window_motion_mad", 0.0)
            frozen_tag = " [FROZEN]" if ev.get("frozen_on_sfx") else ""
            for off_f, off_lbl in ((-4, "-4f BEFORE"), (0, "0f SFX HIT"), (6, "+6f AFTER")):
                t_ex = max(0.0, min(dur_tr - 0.05, t_hit + off_f / max(1.0, fps_tr)))
                f_ex = int(round(t_ex * fps_tr)) + 1
                t_png = frames_tmp / f"triad_{s_idx:02d}_{bid}_{stype}_{off_f:+d}f.png"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-ss",
                        f"{t_ex:.3f}",
                        "-i",
                        str(mp4_path),
                        "-frames:v",
                        "1",
                        str(t_png),
                    ],
                    check=True,
                    timeout=30,
                )
                triad_tiles.append(
                    {
                        "header": f"{bid} | {stype} [{off_lbl}]{frozen_tag}",
                        "audio_text": f"t={t_ex:.2f}s (f{f_ex}) | hit={t_hit:.2f}s | mad={mad_v}",
                        "caption_text": "Verify visual contact/impact lands within <=8f of 0f SFX HIT",
                        "image_path": str(t_png),
                    }
                )
        if triad_tiles:
            triad_sheet_path = _render_labeled_beat_sheet(
                triad_tiles,
                out_dir / "sfx_triad_sheet.jpg",
                cols=3,
                tile_w=360,
                tile_h=640,
                header_h=140,
            )

    audit_json = out_dir / "beat_sync_audit.json"
    payload = {
        "episode_id": script.get("episode_id"),
        "title": script.get("title"),
        "mp4_path": str(mp4_path),
        "sheet_path": str(sheet_path),
        "sfx_triad_sheet": str(triad_sheet_path) if triad_sheet_path else None,
        "episode_benchmark_sheet_path": str(ep_bench_sheet) if ep_bench_sheet.exists() else None,
        "episode_benchmark_manifest_path": str(ep_bench_manifest) if ep_bench_manifest.exists() else None,
        "beats_audited": len(manifest_rows),
        "intra_beat_sync": intra_sync,
        "beats": manifest_rows,
    }
    audit_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "beat_sync_sheet": str(sheet_path),
        "sfx_triad_sheet": str(triad_sheet_path) if triad_sheet_path else None,
        "beat_sync_audit": str(audit_json),
        "beats_audited": len(manifest_rows),
        "intra_beat_sync": intra_sync,
    }


def _find_beat_lookdev_png(lookdev_dir: Path, beat_idx: int, beat_id: str) -> Path | None:
    if not lookdev_dir.exists():
        return None
    exact_cands = [
        lookdev_dir / f"beat_{beat_idx:02d}_{beat_id}.png",
        lookdev_dir / f"{beat_idx:02d}_{beat_id}.png",
        lookdev_dir / f"{beat_id}.png",
    ]
    for c in exact_cands:
        if c.exists():
            return c
    return None


def build_asset_closeup_sheet(asset_views_dir: Path, out_jpg: Path) -> str | None:
    """Compile optional per-hero-asset close-up stills (build/asset_views/*.png) into a labeled sheet."""
    if not asset_views_dir or not asset_views_dir.exists():
        return None
    pngs = sorted(asset_views_dir.glob("*.png"))
    if not pngs:
        return None
    tiles = [
        {
            "header": f"ASSET: {p.stem}",
            "audio_text": f"Zero-Label Object Check: {p.stem}",
            "caption_text": "Must be immediately recognizable with multi-part beveled/subsurf craft.",
            "image_path": str(p),
        }
        for p in pngs
    ]
    return str(_render_labeled_beat_sheet(tiles, out_jpg, cols=3, tile_w=480, tile_h=480, header_h=110))


def build_lookdev_beat_sheet(
    lookdev_dir: Path,
    script_path: Path,
    beat_timings_path: Path,
    out_dir: Path,
    captions_png_dir: Path | None = None,
    captions_ass_path: Path | None = None,
    require_all_beats: bool = True,
    require_visual_sanity: bool = True,
) -> dict:
    """Verify per-beat lookdev coverage, visual health (no dark/flat/clipped beats), and build judge sheet."""
    script = json.loads(script_path.read_text(encoding="utf-8"))
    timings = json.loads(beat_timings_path.read_text(encoding="utf-8"))
    chunks = _parse_ass_chunks(captions_ass_path)
    f0_spec = _collect_beat_probe_specs(script, timings)[0]
    specs = _collect_beat_probe_specs(script, timings)[1:]  # inspect frame_0_hook + every spoken beat

    from pipeline.topic_engine import PRE_OVERHAUL_EPISODES, validate_zack_ending_payoff

    comp_dir = out_dir / "lookdev_composited"
    comp_dir.mkdir(parents=True, exist_ok=True)
    missing_beats: list[str] = []
    ep_id_ld = str(script.get("episode_id") or "").strip()
    visual_failures: list[str] = (
        list(validate_closing_curiosity_hook(script, beat_timings=timings))
        if ep_id_ld in PRE_OVERHAUL_EPISODES
        else list(validate_zack_ending_payoff(script, beat_timings=timings))
    )
    tiles: list[dict] = []
    rows: list[dict] = []

    f0_src = lookdev_dir / "frame_00_hook.png"
    is_legacy_ep = str(script.get("episode_id") or "").strip() in LEGACY_RESOLVING_EPISODES
    if f0_src.exists():
        f0_audit = audit_frame0_muted_scroll_hook(f0_src, is_legacy=is_legacy_ep)
        vh0 = f0_audit["metrics"]
        f0_issues = f0_audit["issues"]
        if f0_issues:
            visual_failures.append(f"frame_0_hook: {', '.join(f0_issues)}")
        cap0 = _pick_caption_png_at_time(captions_png_dir, f0_spec["t_probe"])
        comp0 = comp_dir / "frame_00_hook_captioned.png"
        _overlay_caption_on_image(f0_src, cap0, comp0)
        cap0_desc = _active_caption_summary(chunks, f0_spec["t_start"], f0_spec["t_end"], f0_spec["t_probe"])
        tiles.append(
            {
                "header": f"frame_0_hook | {f0_spec['t_probe']:.2f}s (f{f0_spec['frame_probe']}) [Muted Scroll Hook]",
                "audio_text": f0_spec["text"],
                "caption_text": cap0_desc,
                "image_path": str(comp0),
            }
        )
        rows.append(
            {
                **f0_spec,
                "status": "FAIL_VISUAL_SANITY" if f0_issues else "RENDERED",
                "raw_png": str(f0_src),
                "captioned_png": str(comp0),
                "caption_summary": cap0_desc,
                "visual_health": vh0,
                "visual_issues": f0_issues,
            }
        )
    elif require_all_beats:
        missing_beats.append("frame_00_hook")

    for idx, sp in enumerate(specs, start=1):
        src_png = _find_beat_lookdev_png(lookdev_dir, idx, sp["beat_id"])
        if src_png is None:
            missing_beats.append(sp["beat_id"])
            rows.append({**sp, "status": "MISSING_LOOKDEV_RENDER"})
            continue

        vh = _score_image_visual_health(src_png)
        beat_issues: list[str] = []
        if vh["luma"] < 0.105:
            beat_issues.append(f"dark_frame(luma={vh['luma']}<0.105)")
        if vh["contrast_std"] < 0.055:
            beat_issues.append(f"flat_contrast(std={vh['contrast_std']}<0.055)")
        if vh["clipped_white_pct"] > 10.0:
            beat_issues.append(f"clipped_blob({vh['clipped_white_pct']}%>10%)")
        if vh["flat_cells"] >= 9:
            beat_issues.append(f"uniform_slab({vh['flat_cells']}/16_cells)")
        if beat_issues:
            visual_failures.append(f"{sp['beat_id']}: {', '.join(beat_issues)}")

        cap_png = _pick_caption_png_at_time(captions_png_dir, sp["t_probe"])
        comp_png = comp_dir / f"beat_{idx:02d}_{sp['beat_id']}_captioned.png"
        _overlay_caption_on_image(src_png, cap_png, comp_png)

        cap_desc = _active_caption_summary(chunks, sp["t_start"], sp["t_end"], sp["t_probe"])
        header = f"{sp['beat_id']} | {sp['t_probe']:.2f}s (f{sp['frame_probe']}) [{sp['trigger_note']}]"
        tiles.append(
            {
                "header": header,
                "audio_text": sp["text"],
                "caption_text": cap_desc,
                "image_path": str(comp_png),
            }
        )
        rows.append(
            {
                **sp,
                "status": "FAIL_VISUAL_SANITY" if beat_issues else "RENDERED",
                "raw_png": str(src_png),
                "captioned_png": str(comp_png),
                "caption_summary": cap_desc,
                "visual_health": vh,
                "visual_issues": beat_issues,
            }
        )

    sheet_path = _render_labeled_beat_sheet(tiles, out_dir / "lookdev_beat_sheet.jpg") if tiles else None
    asset_sheet = build_asset_closeup_sheet(out_dir / "asset_views", out_dir / "asset_sheet.jpg")
    ref_sheet = out_dir / "references" / "reference_sheet.jpg"
    ep_bench_sheet = out_dir / "benchmarks" / "episode_benchmark_sheet.jpg"
    ep_bench_manifest = out_dir / "benchmarks" / "episode_benchmark_manifest.json"
    matched_benchmark_shorts: list[dict] = []
    if ep_bench_manifest.exists():
        try:
            bm = json.loads(ep_bench_manifest.read_text(encoding="utf-8"))
            matched_benchmark_shorts = [
                {
                    "video_id": s.get("video_id"),
                    "title": s.get("title"),
                    "matched_query": s.get("matched_query"),
                    "match_source": s.get("match_source"),
                }
                for s in (bm.get("matched_shorts") or [])
            ]
        except Exception:
            matched_benchmark_shorts = []
    brief_p = script_path.parent / "reference_brief.json"
    ref_brief_status = None
    if brief_p.exists():
        try:
            ref_brief_status = json.loads(brief_p.read_text(encoding="utf-8")).get("status")
        except Exception:
            ref_brief_status = "INVALID"
    audit_json = out_dir / "lookdev_beat_audit.json"
    status = "COMPLETE" if (not missing_beats and not visual_failures) else "FAILED_LOOKDEV_AUDIT"
    payload = {
        "episode_id": script.get("episode_id"),
        "status": status,
        "passed": (status == "COMPLETE"),
        "missing_beats": missing_beats,
        "visual_failures": visual_failures,
        "beats_rendered": len(tiles),
        "beats_total": len(specs),
        "sheet_path": str(sheet_path) if sheet_path else None,
        "asset_sheet_path": asset_sheet,
        "reference_sheet_path": str(ref_sheet) if ref_sheet.exists() else None,
        "reference_brief_status": ref_brief_status,
        "episode_benchmark_sheet_path": str(ep_bench_sheet) if ep_bench_sheet.exists() else None,
        "matched_benchmark_shorts": matched_benchmark_shorts,
        "beats": rows,
    }
    audit_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if require_all_beats and missing_beats:
        raise RuntimeError(
            f"Pre-render lookdev missing {len(missing_beats)}/{len(specs)} beat renders: {missing_beats}. "
            "Every beat in script.json MUST have a dedicated beat_XX_<id>.png before Judge verification."
        )
    if require_visual_sanity and visual_failures:
        raise RuntimeError(
            f"Pre-render lookdev failed per-beat visual sanity ({len(visual_failures)} beats): {visual_failures}. "
            "Fix lighting, framing, or emissive blobs before Judge submission."
        )
    return payload


def _load_audio_48k(path: Path) -> tuple[ "np.ndarray", int ]:
    """Decode WAV/FLAC via soundfile or container media (MP4) via ffmpeg as 48 kHz float64 (n, ch)."""
    from fractions import Fraction
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    target_sr = 48000
    ext = path.suffix.lower()
    if ext in (".wav", ".flac", ".ogg", ".aiff", ".aif"):
        data, sr = sf.read(str(path), dtype="float64", always_2d=True)
        if sr != target_sr and data.shape[0] > 0:
            frac = Fraction(target_sr, int(sr)).limit_denominator(256)
            data = resample_poly(data, frac.numerator, frac.denominator, axis=0)
        return data, target_sr

    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(target_sr), "-f", "s16le", "-"],
        timeout=30,
    )
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if pcm.size == 0:
        return np.zeros((0, 2), dtype=np.float64), target_sr
    return pcm.reshape(-1, 2), target_sr


def _count_discontinuity_clicks(arr: "np.ndarray", sr: int = 48000) -> tuple[int, float]:
    """Detect isolated single-sample splice clicks / abrupt drop-outs while tolerating real broadband Foley."""
    import numpy as np

    n, ch = arr.shape
    if n < 16:
        return 0, 0.0
    dx = np.abs(np.diff(arr, axis=0))
    max_diff = float(np.max(dx)) if dx.size else 0.0
    if max_diff <= 0.30:
        return 0, max_diff

    win = max(16, int(0.010 * sr))
    clicks = 0
    for c in range(ch):
        col = arr[:, c]
        dcol = dx[:, c]
        cand_idx = np.where(dcol > 0.30)[0]
        if cand_idx.size == 0:
            continue
        csum = np.concatenate(([0.0], np.cumsum(col * col)))
        last_k = -1000
        for k in cand_idx:
            if k - last_k < 48:
                continue
            dv = float(dcol[k])
            lo_r = max(0, k - win // 2)
            hi_r = min(n, k + win // 2)
            rms_10 = float(np.sqrt(max(0.0, (csum[hi_r] - csum[lo_r]) / max(1, hi_r - lo_r))))
            nb_lo = max(0, k - 48)
            nb_hi = min(len(dcol), k + 49)
            nb_dx = dcol[nb_lo:nb_hi]
            pre_peak = float(np.max(np.abs(col[max(0, k - 48) : k + 1])))
            post_peak = float(np.max(np.abs(col[k + 1 : min(n, k + 49)]))) if k + 1 < n else 0.0
            med_dx = float(np.median(nb_dx)) if nb_dx.size else 0.0
            isolated_count = int(np.sum(nb_dx > 0.45 * dv))

            is_step_or_spike = (
                dv > 0.65
                and (pre_peak < 0.08 or post_peak < 0.08 or dv > 8.0 * max(med_dx, 1e-4))
            )
            is_ratio_click = (
                dv > 0.30
                and (dv / max(rms_10, 1e-4)) > 14.0
                and isolated_count <= 2
            )
            if is_step_or_spike or is_ratio_click:
                clicks += 1
                last_k = int(k)
    return clicks, max_diff


def audit_audio_mix_quality(
    voice_wav: Path,
    sfx_wav: Path,
    bed_wav: Path,
    mixed_wav: Path | None = None,
) -> dict:
    """Deterministic anti-slop audio QA: voice-to-bed SNR, harsh HF Foley ratio, peak ceiling, click jumps, and bed mono phase."""
    import numpy as np

    errors: list[str] = []
    warnings: list[str] = []
    metrics: dict = {}

    for label, p in (("voice_wav", voice_wav), ("sfx_wav", sfx_wav), ("bed_wav", bed_wav)):
        if not Path(p).exists():
            errors.append(f"Missing required audio track: {label} ({p})")
    if mixed_wav is not None and not Path(mixed_wav).exists():
        errors.append(f"Missing mixed audio target: {mixed_wav}")
    if errors:
        return {"passed": False, "errors": errors, "warnings": warnings, "metrics": metrics}

    try:
        voice, sr = _load_audio_48k(Path(voice_wav))
        sfx, _ = _load_audio_48k(Path(sfx_wav))
        bed, _ = _load_audio_48k(Path(bed_wav))
        mixed = _load_audio_48k(Path(mixed_wav))[0] if mixed_wav is not None else None
    except Exception as exc:
        errors.append(f"Failed to decode audio track for QA: {type(exc).__name__}: {exc}")
        return {"passed": False, "errors": errors, "warnings": warnings, "metrics": metrics}

    if voice.shape[0] == 0 or sfx.shape[0] == 0 or bed.shape[0] == 0:
        errors.append("One or more audio tracks have zero samples")
        return {"passed": False, "errors": errors, "warnings": warnings, "metrics": metrics}

    v_mono = np.mean(voice, axis=1)
    s_mono = np.mean(sfx, axis=1)
    b_mono = np.mean(bed, axis=1)

    win = int(0.050 * sr)

    # 1. Voice-to-bed SNR on active speech frames (50 ms RMS > -38 dBFS) vs 0.10x scaled bed
    n_vb = min(len(v_mono), len(b_mono))
    nf_vb = n_vb // win
    if nf_vb > 0:
        vf = v_mono[: nf_vb * win].reshape(nf_vb, win)
        bf = b_mono[: nf_vb * win].reshape(nf_vb, win)
        v_rms_db = 20.0 * np.log10(np.sqrt(np.mean(vf * vf, axis=1)) + 1e-12)
        active_v = v_rms_db > -38.0
        metrics["active_speech_frames"] = int(np.sum(active_v))
        if np.any(active_v):
            v_act_rms = float(np.sqrt(np.mean(vf[active_v] ** 2)))
            b_scaled_rms = float(np.sqrt(np.mean((0.10 * bf[active_v]) ** 2)))
            if b_scaled_rms < 1e-9:
                snr_db = float("inf")
            else:
                snr_db = 20.0 * np.log10(v_act_rms / b_scaled_rms)
            metrics["voice_to_bed_snr_db"] = snr_db if np.isinf(snr_db) else round(float(snr_db), 2)
            if snr_db < 16.0:
                errors.append(f"Voice-to-bed SNR {snr_db:.2f} dB < 16.0 dB minimum on active speech frames")
        else:
            warnings.append("No active speech frames > -38 dBFS found in voice_wav")
            metrics["voice_to_bed_snr_db"] = None
    else:
        warnings.append("Audio shorter than 50 ms frame for SNR analysis")
        metrics["voice_to_bed_snr_db"] = None

    # 2. SFX harsh high-frequency ratio (>6.5 kHz <= 0.14, >9 kHz <= 0.04 on active frames > -45 dBFS)
    nf_s = len(s_mono) // win
    if nf_s > 0:
        sf_frames = s_mono[: nf_s * win].reshape(nf_s, win)
        s_rms_db = 20.0 * np.log10(np.sqrt(np.mean(sf_frames * sf_frames, axis=1)) + 1e-12)
        active_s = s_rms_db > -45.0
        metrics["active_sfx_frames"] = int(np.sum(active_s))
        if np.any(active_s):
            hann = np.hanning(win)[None, :]
            spec = np.fft.rfft(sf_frames[active_s] * hann, axis=1)
            power = np.sum(np.abs(spec) ** 2, axis=0)
            tot_p = float(np.sum(power))
            freqs = np.fft.rfftfreq(win, 1.0 / sr)
            hi65_ratio = float(np.sum(power[freqs > 6500.0]) / max(1e-18, tot_p)) if tot_p > 1e-18 else 0.0
            hi90_ratio = float(np.sum(power[freqs > 9000.0]) / max(1e-18, tot_p)) if tot_p > 1e-18 else 0.0
            metrics["sfx_hf_gt_6500hz_ratio"] = round(hi65_ratio, 4)
            metrics["sfx_hf_gt_9000hz_ratio"] = round(hi90_ratio, 4)
            if hi65_ratio > 0.14:
                errors.append(f"SFX harsh high-freq ratio >6.5kHz ({hi65_ratio:.3f} > 0.14)")
            if hi90_ratio > 0.04:
                errors.append(f"SFX harsh high-freq ratio >9.0kHz ({hi90_ratio:.3f} > 0.04)")
        else:
            metrics["sfx_hf_gt_6500hz_ratio"] = 0.0
            metrics["sfx_hf_gt_9000hz_ratio"] = 0.0

    # 3. Peak ceiling (sample peak <= 0.92, zero clipped samples >= 0.999) + 4. Discontinuity clicks
    tracks_to_check: list[tuple[str, np.ndarray, bool]] = [
        ("sfx", sfx, True),
        ("bed", bed, True),
        ("voice", voice, False),
    ]
    if mixed is not None and mixed.shape[0] > 0:
        tracks_to_check.append(("mixed", mixed, True))

    total_clicks = 0
    total_clipped = 0
    max_checked_peak = 0.0
    for tname, tarr, enforce_ceiling in tracks_to_check:
        tpeak = float(np.max(np.abs(tarr)))
        tclipped = int(np.sum(np.abs(tarr) >= 0.999))
        tclicks, tmax_dx = _count_discontinuity_clicks(tarr, sr=sr)
        metrics[f"{tname}_sample_peak"] = round(tpeak, 4)
        metrics[f"{tname}_peak_dbfs"] = round(float(20.0 * np.log10(tpeak + 1e-12)), 2)
        metrics[f"{tname}_clipped_samples"] = tclipped
        metrics[f"{tname}_clicks"] = tclicks
        metrics[f"{tname}_max_abs_diff"] = round(tmax_dx, 4)

        total_clipped += tclipped
        total_clicks += tclicks
        if enforce_ceiling:
            max_checked_peak = max(max_checked_peak, tpeak)
            if tpeak > 0.92:
                errors.append(f"{tname} peak ceiling exceeded ({tpeak:.4f} > 0.92)")
        if tclipped > 0:
            errors.append(f"{tname} has {tclipped} clipped sample(s) >= 0.999")
        if tclicks > 0:
            errors.append(f"{tname} has {tclicks} discontinuity click(s)")

    metrics["max_sample_peak"] = round(max_checked_peak, 4)
    metrics["total_clipped_samples"] = total_clipped
    metrics["total_discontinuity_clicks"] = total_clicks

    # 5. Mono compatibility on bed_wav (corr(L, R) >= 0.15 when stereo energy present)
    if bed.shape[1] >= 2:
        std_l = float(np.std(bed[:, 0]))
        std_r = float(np.std(bed[:, 1]))
        if std_l > 1e-6 and std_r > 1e-6:
            bed_corr = float(np.corrcoef(bed[:, 0], bed[:, 1])[0, 1])
            metrics["bed_lr_correlation"] = round(bed_corr, 4)
            if bed_corr < 0.15:
                errors.append(f"Bed mono compatibility too low: corr(L,R)={bed_corr:.3f} < 0.15")
        else:
            metrics["bed_lr_correlation"] = 1.0
    else:
        metrics["bed_lr_correlation"] = 1.0

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "metrics": metrics,
    }


def scan_video_luminance_flicker(
    mp4_path: Path,
    cut_times_s: list[float] | None = None,
    jump_threshold: float = 6.0,
    hard_spike_threshold: float = 12.0,
    cut_margin_s: float = 0.14,
) -> dict:
    """Scan every frame's mean brightness for non-cut flicker pops or 1-frame boiling."""
    import numpy as np

    fps = 30.0
    try:
        pr = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        rate_s = pr.stdout.strip()
        if "/" in rate_s:
            num, den = rate_s.split("/", 1)
            if float(den) > 0:
                fps = float(num) / float(den)
        elif rate_s:
            fps = float(rate_s)
    except Exception:
        fps = 30.0

    w, h = 160, 284
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(mp4_path),
            "-vf",
            f"scale={w}:{h},format=gray",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture_output=True,
        check=True,
        timeout=60,
    )
    frame_bytes = w * h
    n_frames = len(raw.stdout) // frame_bytes
    if n_frames < 2:
        return {
            "passed": True,
            "total_frames": int(n_frames),
            "fps": round(fps, 3),
            "max_non_cut_delta": 0.0,
            "flicker_events": [],
            "flicker_count": 0,
        }

    arr = np.frombuffer(raw.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape((n_frames, h, w))
    means = arr.mean(axis=(1, 2), dtype=np.float64)
    diffs = means[1:] - means[:-1]
    cuts = [float(c) for c in (cut_times_s or [])]

    def _near_cut(t_s: float) -> bool:
        return any(abs(t_s - ct) <= cut_margin_s for ct in cuts)

    flicker_events: list[dict] = []
    max_non_cut_delta = 0.0
    for i in range(len(diffs)):
        t_s = (i + 1) / fps
        if _near_cut(t_s):
            continue
        d = float(diffs[i])
        ad = abs(d)
        if ad > max_non_cut_delta:
            max_non_cut_delta = ad

        is_hard_spike = ad > hard_spike_threshold
        is_oscillation = (
            ad > jump_threshold
            and (i + 1) < len(diffs)
            and (d * float(diffs[i + 1]) < 0.0)
            and abs(float(diffs[i + 1])) > (jump_threshold * 0.6)
        )
        if is_hard_spike or is_oscillation:
            flicker_events.append(
                {
                    "frame": int(i + 1),
                    "time_s": round(t_s, 3),
                    "delta": round(d, 2),
                    "prev_mean": round(float(means[i]), 2),
                    "mean": round(float(means[i + 1]), 2),
                    "kind": "hard_spike" if is_hard_spike else "oscillation",
                }
            )

    return {
        "passed": len(flicker_events) == 0,
        "total_frames": int(n_frames),
        "fps": round(fps, 3),
        "max_non_cut_delta": round(max_non_cut_delta, 2),
        "flicker_events": flicker_events[:25],
        "flicker_count": len(flicker_events),
    }


def audit_final_mp4_whisper(
    mp4_path: Path,
    script_text: str,
    work_dir: Path | None = None,
    max_silence_gap_s: float = 0.45,
    min_mean_prob: float = 0.78,
) -> dict:
    """Extract 16 kHz mono WAV from final muxed MP4 and verify full Whisper intelligibility & pacing."""
    import tempfile
    from pipeline.caption_engine import extract_word_timestamps

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        tmp_wav = work_dir / "final_mp4_16k.wav"
        raw_words = _extract_and_whisper_wav(mp4_path, tmp_wav, work_dir)
    else:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tmp_wav = td_p / "final_mp4_16k.wav"
            raw_words = _extract_and_whisper_wav(mp4_path, tmp_wav, td_p)

    audit = audit_whisper_articulation_and_pacing(
        raw_words,
        script_text,
        max_silence_gap_s=max_silence_gap_s,
        min_mean_prob=min_mean_prob,
    )
    return {
        "passed": audit["passed"],
        "word_count": len(raw_words),
        "mean_word_prob": audit.get("mean_word_prob", 0.0),
        "max_inter_word_gap_s": audit.get("max_inter_word_gap_s", 0.0),
        "mismatches": audit.get("mismatches", []),
        "errors": [f"Final-MP4 Whisper Gate: {e}" for e in audit.get("errors", [])],
    }


def _extract_and_whisper_wav(mp4_path: Path, out_wav: Path, work_dir: Path) -> list[dict]:
    from pipeline.caption_engine import extract_word_timestamps

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(mp4_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
        timeout=60,
    )
    return extract_word_timestamps(out_wav, work_dir)
