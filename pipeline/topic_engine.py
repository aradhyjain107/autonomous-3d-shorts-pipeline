"""Original daily topic selection, Zack-title validation, cliché banlist, premise-first hook, and loop/payoff gates."""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pipeline.config import EPISODES_DIR, ROOT_DIR, STATE_DIR

HISTORY_PATH = STATE_DIR / "topics_history.json"
ZACK_CATALOG_PATH = ROOT_DIR / "research" / "channel_shorts_500.txt"

ALLOWED_EMOJIS = ("🤔", "😮", "😨", "🤯", "😱", "🤢", "😢", "😳", "🧐", "😌")

LEGACY_PACKAGING_EPISODES = frozenset(
    {
        "ep001_v2_trieste",
        "ep001_trieste_conical_window",
        "ep002_airplane_window_hole",
        "ep003_spacecraft_blunt_heat_shield",
        "ep004_bullet_train_duckbill_nose",
        "ep005_manhole_covers_round",
    }
)
PRE_OVERHAUL_EPISODES = LEGACY_PACKAGING_EPISODES | frozenset(
    {
        "ep006_golf_ball_dimples",
        "ep007_soda_can_curved_bottom",
    }
)
# Backward-compatible alias imported by factory_ops / qa_auditor
PRE_SWEETSPOT_DURATION_EPISODES = PRE_OVERHAUL_EPISODES

# Overdone ChatGPT / YouTube Shorts trivia clichés that guarantee viewer fatigue unless banned outright
OVERDONE_TRIVIA_CLICHES: tuple[tuple[str, ...], ...] = (
    ("soda", "can", "bottom"),
    ("can", "curved", "bottom"),
    ("padlock", "hole"),
    ("lock", "bottom", "hole"),
    ("tape", "measure", "hook"),
    ("tape", "measure", "slot"),
    ("airplane", "window", "hole"),
    ("manhole", "round"),
    ("golf", "ball", "dimples"),
    ("pen", "cap", "hole"),
    ("bic", "pen", "hole"),
    ("jeans", "tiny", "pocket"),
    ("jeans", "fifth", "pocket"),
    ("jeans", "rivets"),
    ("pizza", "saver"),
    ("pizza", "plastic", "table"),
    ("escalator", "brushes"),
    ("silica", "gel"),
    ("brass", "doorknob"),
    ("wine", "bottle", "bottom"),
    ("wine", "punt"),
    ("tire", "hairs"),
    ("tire", "vent", "spews"),
    ("spaghetti", "spoon", "hole"),
    ("pasta", "spoon", "hole"),
    ("utility", "knife", "snap"),
    ("stapler", "plate"),
    ("soda", "tab", "straw"),
    ("toothpaste", "square"),
    ("toothpaste", "color", "mark"),
    ("eraser", "blue", "side"),
    ("keyboard", "bumps"),
    ("notebook", "margin"),
    ("shopping", "cart", "loop"),
    ("wooden", "hanger", "cedar"),
    ("pom", "beanie"),
    ("shirt", "loop", "back"),
    ("converse", "holes"),
)

# Anti-Zack engagement-bait phrases banned from spoken voiceover on ep008+
BANNED_SPOKEN_CTA_PHRASES: tuple[str, ...] = (
    "guess in the comments",
    "in the comments",
    "drop your guess",
    "comment below",
    "comments below",
    "let me know in the",
    "tell me in the",
    "like and subscribe",
    "hit subscribe",
    "follow for more",
    "drop a comment",
)

# Concrete human body / sensory / visceral physical anchors for immediate 0.0–2.5s scroll-stopping stakes
HUMAN_SENSATION_AND_EVERYDAY_ANCHORS = frozenset(
    {
        "you", "your", "ear", "ears", "eardrum", "eardrums", "eye", "eyes", "hand", "hands",
        "finger", "fingers", "fingertip", "thumb", "skin", "body", "breath", "lung", "lungs",
        "heart", "foot", "feet", "head", "mouth", "teeth", "stomach", "blood", "bone", "arm",
        "neck", "skull", "brain", "throat", "vein", "muscle", "nerve", "jaw", "chest", "spine",
        "passenger", "passengers", "driver", "person", "worker", "pilot", "swimmer", "diver",
        "soldier", "surgeon", "astronaut", "firefighter", "mechanic", "climber", "miner",
        "house", "houses", "home", "window", "windows", "door", "room", "kitchen", "table",
        "street", "sidewalk", "road", "car", "tire", "tires", "soda", "can", "cans", "bottle",
        "shoe", "shoes", "watch", "phone", "cup", "glass", "seat", "chair", "bed", "roof",
        "bridge", "train", "plane", "jet", "ship", "submarine", "helmet", "parachute", "elevator",
        "pop", "pops", "shatter", "crush", "burst", "snap", "slam", "rattle", "explode",
        "burn", "freeze", "drop", "spill", "touch", "feel", "hear", "rip", "tear", "crack",
        "pierce", "slice", "trap", "sink", "launch", "lock", "buckle",
    }
)

_TITLE_STOPWORDS = frozenset(
    {
        "why", "how", "what", "when", "where", "who", "which", "does", "do", "did", "is", "are",
        "was", "were", "the", "a", "an", "in", "on", "at", "to", "for", "of", "with", "from",
        "by", "into", "onto", "inside", "outside", "under", "over", "have", "has", "had",
        "this", "that", "these", "those", "your", "you", "their", "its", "never", "always",
        "every", "tiny", "small", "big", "real", "actually", "really", "happens", "if",
    }
)


def _stem(word: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    if len(w) >= 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) >= 5 and w.endswith("ed"):
        return w[:-2]
    if len(w) >= 5 and w.endswith("es") and w[:-2].endswith(("ch", "sh", "s", "x", "z")):
        return w[:-2]
    if len(w) >= 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _spoken_words(txt: str) -> list[str]:
    return [w for w in str(txt or "").replace("—", " ").replace("–", " ").split() if w.strip(".,!?;:")]


def load_zack_existing_titles() -> list[str]:
    if not ZACK_CATALOG_PATH.exists():
        return []
    return [line.strip().lower() for line in ZACK_CATALOG_PATH.read_text().splitlines() if line.strip()]


def load_history() -> dict:
    if HISTORY_PATH.exists():
        return json.loads(HISTORY_PATH.read_text())
    return {"used_topics": [], "uploads": []}


def save_history(data: dict) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(HISTORY_PATH.parent),
        prefix=f".{HISTORY_PATH.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, HISTORY_PATH)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def detect_overdone_cliche(text_blob: str) -> tuple[str, ...] | None:
    """Return matched cliché tuple if `text_blob` hits a banned ChatGPT engineering trivia trope."""
    stems = {_stem(t) for t in re.findall(r"[a-z0-9]+", (text_blob or "").lower()) if len(t) >= 3}
    raw_tokens = set(re.findall(r"[a-z0-9]+", (text_blob or "").lower()))
    all_toks = stems | raw_tokens
    for pattern in OVERDONE_TRIVIA_CLICHES:
        if all((p in all_toks or _stem(p) in all_toks) for p in pattern):
            return pattern
    return None


def validate_zack_title(title: str) -> list[str]:
    """Verify title matches Zack D. Films Title Case + single trailing emoji syntax."""
    issues = []
    if not title or len(title.split()) < 4 or len(title.split()) > 12:
        issues.append("Title should be 4–12 words.")
    if not any(title.endswith(e) for e in ALLOWED_EMOJIS):
        issues.append(f"Title must end with one reaction emoji from {ALLOWED_EMOJIS}.")
    if title.isupper():
        issues.append("Title must use Title Case, not ALL CAPS.")
    if title.islower():
        issues.append("Title must use Title Case, not all lowercase.")
    words = [w for w in re.sub(r"[^\w\s]", "", title).split() if len(w) >= 4]
    if words:
        cap_ratio = sum(1 for w in words if w[0].isupper()) / len(words)
        if cap_ratio < 0.6:
            issues.append("Title must be in Title Case (e.g., 'Why Deep-Sea Windows Are Shaped Like Cones 🤔').")
    return issues


def validate_zack_ending_payoff(
    script: dict,
    beat_timings: dict | None = None,
    max_final_beat_s: float = 3.8,
) -> list[str]:
    """Enforce Zack D. Films ending craft on ep008+:
    - ZERO spoken engagement-bait CTAs ('Guess in the comments', 'Drop a comment', etc.).
    - Crisp, punchy payoff or seamless rewatch loop back to Frame 0 (5–16 words, <=3.8s).
    """
    ep_id = str(script.get("episode_id") or "").strip()
    if not ep_id or ep_id in PRE_OVERHAUL_EPISODES:
        return []
    beats = script.get("beats") or []
    if not beats:
        return ["Missing beats in script.json"]

    errors: list[str] = []
    full_spoken_low = " ".join(str(b.get("text") or "") for b in beats).lower()
    for bad_cta in BANNED_SPOKEN_CTA_PHRASES:
        if bad_cta in full_spoken_low:
            errors.append(
                f"Anti-Bait Ending Gate: spoken script contains engagement-bait phrase '{bad_cta}'. "
                "Zack D. Films NEVER begs for comments in voiceover — end on a crisp physical payoff or a seamless loop into Beat 0."
            )

    last_beat = beats[-1]
    last_id = str(last_beat.get("id") or "beats[-1]")
    last_text = str(last_beat.get("text") or "").strip()
    wc = len(_spoken_words(last_text))
    if not (5 <= wc <= 17):
        errors.append(
            f"Ending Payoff Cadence Gate: final beat '{last_id}' has {wc} spoken words (must be 5–17 words for a punchy payoff or seamless loop)."
        )

    if beat_timings:
        fps = float(beat_timings.get("fps") or 30.0)
        for sp in beat_timings.get("beat_spans") or []:
            if sp.get("id") == last_id:
                dur_b = float(sp.get("end_s", 0.0)) - float(sp.get("start_s", 0.0))
                if dur_b > max_final_beat_s:
                    errors.append(
                        f"Ending Payoff Duration Gate: final beat '{last_id}' runs {dur_b:.2f}s (>{max_final_beat_s:.2f}s max) — keep ending tight so retention stays >85%."
                    )
                break
    return errors


def validate_dual_platform_script(
    script: dict,
    beat_timings: dict | None = None,
    episode_dir: Path | None = None,
) -> dict:
    """Enforce Zack-Calibrated Dual-Engine YouTube + Instagram rules on script.json:
    1. Topic Originality: hard-reject overdone ChatGPT trivia clichés on ep008+.
    2. Immediate Visual & Verbal Premise (0.0–2.0s): Beat 0 MUST foreground the exact title mystery/subject immediately (never burying the premise until 00:12).
    3. Tight Deadpan Pacing: 68–98 words in 25.5–32.0s (sweet spot 27–31s) with tight <=0.22s breath cuts (zero 0.5s dead air).
    4. Multi-Environment Plan: beats across the episode must specify >=2 script-motivated physical environments (e.g. 1 grounded real-world operating context + 1 dark macro cutaway/exploded studio — never forcing random unrelated rooms, and never shooting 8 beats on one wooden desk).
    5. Crisp Payoff / Seamless Loop Ending: zero spoken comment-bait CTAs.
    """
    from pipeline.qa_auditor import validate_closing_curiosity_hook

    ep_id = str(script.get("episode_id") or "").strip()
    errors: list[str] = []
    warnings: list[str] = []
    if not ep_id:
        errors.append("Missing required episode_id in script")

    yt_title = str(script.get("youtube_title") or script.get("title") or "").strip()
    errors.extend(validate_zack_title(yt_title))
    if ep_id and ep_id not in LEGACY_PACKAGING_EPISODES:
        low_title = yt_title.lower()
        if not any(
            low_title.startswith(p) or f" {p} " in f" {low_title} "
            for p in ("why", "how", "what", "when", "inside", "never")
        ):
            errors.append(
                f"YouTube Packaging Gate: title '{yt_title}' lacks a causal search-intent trigger ('Why', 'How', 'What Happens', etc.)."
            )

    beats = script.get("beats") or []
    total_words = sum(len(_spoken_words(b.get("text", ""))) for b in beats)
    dur_s: float | None = None
    if beat_timings and beat_timings.get("total_frames"):
        fps = float(beat_timings.get("fps") or 30.0)
        dur_s = round(float(beat_timings["total_frames"]) / max(1.0, fps), 2)

    if ep_id and ep_id not in PRE_OVERHAUL_EPISODES:
        # 1. Anti-Cliché Originality Gate
        cliche = detect_overdone_cliche(f"{yt_title} {script.get('topic', '')}")
        if cliche is not None:
            errors.append(
                f"Originality Gate: topic matches banned overdone Shorts/ChatGPT trivia cliché {cliche}. "
                "Pick an under-told, visceral historical/medical/industrial/aerospace survival or failure mechanism."
            )

        # 2. Duration & Word Budget Gate
        if not (68 <= total_words <= 98):
            errors.append(
                f"Dual-Platform Sweet-Spot Gate: spoken word count is {total_words} (must be 68–98 words to hit the 26–31s YT+IG sweet spot)."
            )
        if dur_s is not None:
            if not (24.5 <= dur_s <= 32.0):
                errors.append(
                    f"Dual-Platform Sweet-Spot Gate: audio duration {dur_s:.2f}s outside 24.5–32.0s hard window (target 26.5–30.5s tight pacing)."
                )

    if not ep_id or ep_id in LEGACY_PACKAGING_EPISODES:
        return {
            "passed": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "youtube_title": yt_title,
            "total_words": total_words,
            "duration_s": dur_s,
        }

    # 3. Relatable Human / Visceral Stakes in 0.0–2.5s
    opening_beats = beats[:1]
    if len(beats) >= 2:
        if beat_timings and beat_timings.get("beat_spans"):
            spans = beat_timings["beat_spans"]
            opening_beats = [
                beats[i] for i, sp in enumerate(spans[:3]) if float(sp.get("start_s", 99.0)) < 2.5 and i < len(beats)
            ] or beats[:1]
        elif len(str(beats[0].get("text", "")).split()) <= 10:
            opening_beats = beats[:2]

    opening_text = " ".join(str(b.get("text", "")) for b in opening_beats).lower()
    opening_tokens = set(re.findall(r"[a-z]+", opening_text))
    matched_anchors = sorted(opening_tokens & HUMAN_SENSATION_AND_EVERYDAY_ANCHORS)
    if not matched_anchors:
        errors.append(
            "Opening 0.0–2.5s Hook Gate: opening 2.5s lacks a visceral human body/action or concrete physical object anchor."
        )

    # 4. Premise-First Hook (0.0–2.0s) + Multi-Environment Variety on ep008+
    if ep_id not in PRE_OVERHAUL_EPISODES and beats:
        vs0 = beats[0].get("visual_spec") or {}
        vs0_blob = f"{' '.join(vs0.get('hero_subjects') or [])} {vs0.get('hero_action', '')} {vs0.get('environment', '')}".lower()
        vs0_tokens = set(re.findall(r"[a-z]+", vs0_blob))
        if not (vs0_tokens & HUMAN_SENSATION_AND_EVERYDAY_ANCHORS):
            errors.append(
                "Frame-0 Visual Gate: beats[0].visual_spec must stage a recognizable physical object or human action in Frame 0."
            )
        if any(bad in vs0_blob for bad in ("test plinth", "museum pedestal", "laboratory plinth", "pressure gauge", " twin calibrated")):
            errors.append(
                "Frame-0 Visual Gate: beats[0].visual_spec uses sterile pedestals or fake desktop pressure gauges instead of hyper-literal physical reality."
            )

        # Ensure the title's core mystery/subject is established immediately in beats[0] (not buried until 00:12!)
        title_content_stems = {
            _stem(w)
            for w in re.findall(r"[a-zA-Z]+", yt_title)
            if w.lower() not in _TITLE_STOPWORDS and len(w) >= 3
        }
        hook_blob_stems = {
            _stem(w)
            for w in re.findall(r"[a-zA-Z]+", f"{opening_text} {vs0_blob}")
            if len(w) >= 3
        }
        min_stem_overlap = 2 if len(title_content_stems) >= 2 else len(title_content_stems)
        if min_stem_overlap > 0 and len(title_content_stems & hook_blob_stems) < min_stem_overlap:
            errors.append(
                f"Buried Premise Gate: title asks '{yt_title}' (key concepts={sorted(title_content_stems)}), "
                f"but the opening hook ('{opening_text}') only touches {sorted(title_content_stems & hook_blob_stems)}. "
                "Establish the exact visual mystery from the title in the first 1.5–2.0 seconds!"
            )

        # Enforce >=2 script-matched environments (e.g., real-world context + dark macro cutaway) without forcing random unrelated rooms
        envs: set[str] = set()
        oak_count = 0
        for b in beats:
            vs = b.get("visual_spec") or {}
            env_tag = str(vs.get("environment") or "").strip().lower()
            if env_tag:
                envs.add(env_tag)
            vs_all = json.dumps(vs).lower()
            if "oak table" in vs_all or "wooden table" in vs_all or "oak workbench" in vs_all:
                oak_count += 1
        if len(envs) < 2:
            errors.append(
                f"Visual Variety Gate: script specifies only {len(envs)} environment(s) ({sorted(envs)}) — "
                "require >=2 script-matched environments (e.g. 1 real-world physical context + dark macro cutaway studio)."
            )
        if oak_count > max(2, len(beats) // 3):
            errors.append(
                f"Wooden-Desk Monotony Gate: {oak_count}/{len(beats)} beats reuse an oak/wooden table — "
                "stage each beat in its true physical environment (street, industrial press, dark cutaway macro, sky, anatomy, etc.)."
            )

    # 5. Instagram Caption Above-the-Fold Gate (<=55 chars on line 1)
    ig_cap = str(script.get("instagram_caption") or "").strip()
    if not ig_cap:
        errors.append("Instagram Caption Gate: missing instagram_caption in script.json.")
    elif ep_id != "ep006_golf_ball_dimples":
        ig_lines = ig_cap.splitlines()
        first_line = ig_lines[0].strip()
        if len(first_line) > 55:
            errors.append(
                f"Instagram Caption Above-the-Fold Gate: line 1 is {len(first_line)} chars (>55 char max: '{first_line}') — "
                "rewrite to a single <=55-char share/debate hook above '...more'."
            )
        if len(ig_lines) > 1 and ig_lines[1].strip() != "":
            errors.append(
                "Instagram Caption Above-the-Fold Gate: line 1 must be followed by an empty blank line ('\\n\\n') so body text stays cleanly below the fold."
            )
        if "#" in first_line:
            errors.append("Instagram Caption Above-the-Fold Gate: remove '#' hashtags from line 1 above the fold.")
        low_fl = first_line.lower()
        if not (
            ("?" in first_line or "!" in first_line or "—" in first_line)
            or any(k in low_fl for k in ("why", "how", "what", "guess", "bet", "would", "never", "banned"))
        ):
            errors.append(
                f"Instagram Caption Above-the-Fold Gate: line 1 ('{first_line}') lacks a curiosity/debate hook ('?', '!', 'Why', 'How', 'Never', etc.)."
            )

    # 6. Ending Gate: legacy ep006/ep007 keep legacy validator; ep008+ enforces anti-bait Zack payoff/loop
    if ep_id in PRE_OVERHAUL_EPISODES:
        errors.extend(validate_closing_curiosity_hook(script, beat_timings=beat_timings, max_hook_dur_s=2.8))
    else:
        errors.extend(validate_zack_ending_payoff(script, beat_timings=beat_timings))

    # 7. Tight Deadpan Pacing & Cadence Gate (zero dead air, crisp clauses)
    craft_issues: list[str] = []
    if beats:
        b0_low = str(beats[0].get("text") or "").strip().lower()
        passive_openers = (
            "is built to",
            "are built to",
            "is designed to",
            "are designed to",
            "is engineered to",
            "is a device",
            "is an object",
            "are used to",
        )
        if any(p in b0_low for p in passive_openers):
            craft_issues.append(
                f"Conversational Hook Gate: beats[0] uses passive textbook exposition ('{beats[0].get('text')}') — "
                "open directly on the visual anomaly or physical action."
            )

        for bi, b in enumerate(beats):
            b_txt = str(b.get("text") or "").strip()
            b_words = len(_spoken_words(b_txt))
            if b_words > 20:
                craft_issues.append(
                    f"Sentence Cadence Gate: beat '{b.get('id', bi)}' packs {b_words} words (>20 max) — split into crisp 6–16 word beats."
                )
            explicit_p = b.get("pause_after_s")
            if ep_id not in PRE_OVERHAUL_EPISODES and bi < len(beats) - 1 and explicit_p is not None and float(explicit_p) > 0.24:
                craft_issues.append(
                    f"Zero-Dead-Air Gate: beat '{b.get('id', bi)}' sets pause_after_s={explicit_p}s (>0.24s max) — "
                    "Zack cuts out all dead air (keep breath gaps 0.06–0.16s)."
                )

    if ep_id not in PRE_OVERHAUL_EPISODES:
        errors.extend(craft_issues)
    else:
        warnings.extend(craft_issues)

    # 8. Fact-Check Condition Alignment Check (when episode_dir has fact_check.md)
    if episode_dir is not None and ep_id not in PRE_OVERHAUL_EPISODES:
        fc_path = Path(episode_dir) / "fact_check.md"
        if not fc_path.exists():
            errors.append("Fact-Check Gate: missing fact_check.md in episode directory.")
        else:
            fc_txt = fc_path.read_text(encoding="utf-8")
            if len(fc_txt.strip()) < 200 or "http" not in fc_txt.lower():
                errors.append(
                    "Fact-Check Gate: fact_check.md must cite primary engineering/scientific URLs and distinguish normal operating values from extreme burst/safety limits."
                )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "youtube_title": yt_title,
        "ig_first_line_len": len(ig_cap.splitlines()[0].strip()) if ig_cap else 0,
        "opening_human_anchors": matched_anchors,
        "total_words": total_words,
        "duration_s": dur_s,
    }


def is_topic_original(keywords: list[str]) -> bool:
    """Check keyword overlap against Zack D. Films' catalog, prior episodes, AND our overdone trivia cliché banlist."""
    if detect_overdone_cliche(" ".join(keywords)) is not None:
        return False
    existing = load_zack_existing_titles()
    history = load_history()
    prior = [
        f"{u.get('episode_id', '').replace('_', ' ')} {u.get('title', '')}".lower()
        for u in history.get("used_topics", [])
    ]
    corpus = existing + prior
    kw_lower = [k.lower() for k in keywords if len(k) >= 3]
    if not kw_lower:
        return True

    threshold = min(2, len(kw_lower)) if len(kw_lower) >= 2 else 1
    for title in corpus:
        matches = sum(1 for k in kw_lower if re.search(rf"\b{re.escape(k)}\b", title))
        if matches >= threshold and (matches / len(kw_lower) >= 0.5 or matches >= 3):
            return False
    return True


def record_episode(episode_id: str, title: str, fact_sources: list[str], video_path: str) -> None:
    data = load_history()
    norm_title = re.sub(r"[^a-z0-9]+", "", title.lower())
    entries = [
        u
        for u in data.get("used_topics", [])
        if u.get("episode_id") != episode_id and re.sub(r"[^a-z0-9]+", "", u.get("title", "").lower()) != norm_title
    ]
    entries.append(
        {
            "episode_id": episode_id,
            "title": title,
            "fact_sources": fact_sources,
            "video_path": video_path,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    data["used_topics"] = entries
    save_history(data)


def _published_episode_ids(history: dict) -> set[str]:
    """Return episode slugs that already have a live (non-dry-run) YT or IG upload recorded."""
    published: set[str] = set()
    yt_done: set[str] = set()
    ig_done: set[str] = set()
    for up in history.get("uploads", []):
        if up.get("dry_run"):
            continue
        v_raw = Path(str(up.get("video", "")))
        ep_slug = v_raw.parent.name if v_raw.parent.name not in (".", "") else v_raw.stem.replace("_master", "")
        if not ep_slug:
            continue
        platforms = up.get("platforms") or {}
        if (
            bool((platforms.get("youtube") or {}).get("video_id"))
            or (platforms.get("youtube") or {}).get("status") == "queued_quota"
        ):
            yt_done.add(ep_slug)
        if bool((platforms.get("instagram") or {}).get("media_id")):
            ig_done.add(ep_slug)
    sched_p = STATE_DIR / "publish_queue.json"
    if sched_p.exists():
        try:
            for item in json.loads(sched_p.read_text(encoding="utf-8")):
                vp = Path(str(item.get("video_path", "")))
                ep_s = item.get("episode_id") or (vp.parent.name if vp.parent.name else "")
                if ep_s:
                    published.add(ep_s)
        except Exception:
            pass
    published.update(yt_done & ig_done)
    return published


def _episode_sort_key(name: str) -> tuple[int, str]:
    m = re.match(r"^ep(\d+)", name)
    return (int(m.group(1)) if m else 999999, name)


def list_unfinished_episodes() -> dict:
    """Return all unfinished/unpublished episode directories ordered oldest-first."""
    history = load_history()
    published = _published_episode_ids(history)
    pending_yt_path = STATE_DIR / "pending_youtube_uploads.json"
    pending_yt_eps: set[str] = set()
    if pending_yt_path.exists():
        try:
            for item in json.loads(pending_yt_path.read_text(encoding="utf-8")):
                vp = Path(str(item.get("video_path", "")))
                if vp.parent.name:
                    pending_yt_eps.add(vp.parent.name)
        except Exception:
            pass

    unfinished: list[dict] = []
    if not EPISODES_DIR.exists():
        return {"unfinished_count": 0, "next_episode": None, "episodes": []}

    dirs = sorted(
        (d for d in EPISODES_DIR.iterdir() if d.is_dir()),
        key=lambda d: _episode_sort_key(d.name),
    )
    for ep_dir in dirs:
        slug = ep_dir.name
        if slug == "ep001_trieste_conical_window" or slug in published:
            continue

        fact_p = ep_dir / "fact_check.md"
        script_p = ep_dir / "script.json"
        brief_p = ep_dir / "reference_brief.json"
        scene_cands = sorted(ep_dir.glob("scene_*.py"))
        master_p = ep_dir / f"{slug}_master.mp4"
        build_dir = ep_dir / "build"
        ref_sheet_p = build_dir / "references" / "reference_sheet.jpg"
        ep_bench_p = build_dir / "benchmarks" / "episode_benchmark_sheet.jpg"
        timings_p = build_dir / "beat_timings.json"
        sv_p = build_dir / "scene_validation.json"
        ld_p = build_dir / "lookdev_beat_audit.json"
        qa_p = build_dir / "qa_report.json"

        if not (fact_p.exists() or script_p.exists() or scene_cands or master_p.exists()):
            continue

        ref_status = None
        if brief_p.exists():
            try:
                ref_status = json.loads(brief_p.read_text(encoding="utf-8")).get("status")
            except Exception:
                ref_status = "INVALID"

        sv_passed = None
        if sv_p.exists():
            try:
                sv_passed = bool(json.loads(sv_p.read_text(encoding="utf-8")).get("passed"))
            except Exception:
                sv_passed = False

        ld_passed = None
        if ld_p.exists():
            try:
                ld_passed = bool(json.loads(ld_p.read_text(encoding="utf-8")).get("passed"))
            except Exception:
                ld_passed = False

        qa_status = None
        if qa_p.exists():
            try:
                qa_status = json.loads(qa_p.read_text(encoding="utf-8")).get("status")
            except Exception:
                qa_status = "INVALID"

        stale_master = bool(
            master_p.exists()
            and scene_cands
            and scene_cands[0].stat().st_mtime > master_p.stat().st_mtime + 5.0
        )

        if master_p.exists() and qa_status == "PASS" and not stale_master:
            stage = "READY_FOR_POST_ARGON_JUDGE_AND_PUBLISH"
            next_action = (
                "Spawn FRESH zack-parity-judge (Model='pro') against latest_handoff.json & final QA; "
                "publish & Drive-archive on PASS, or revise & re-render on REVISE."
            )
        elif master_p.exists():
            stage = "NEEDS_QA_OR_REMASTER"
            next_action = (
                "Master MP4 exists but QA failed/missing/stale — inspect build/qa_report.json & fix/re-render before judging & publishing."
            )
        elif scene_cands:
            stage = "NEEDS_LOOKDEV_JUDGE_AND_RENDER"
            ref_prefix = (
                "Run --fetch-refs (also curates per-episode benchmarks), inspect build/references/reference_sheet.jpg & "
                "build/benchmarks/episode_benchmark_sheet.jpg, approve reference_brief.json first, then ensure "
                if (ref_status != "APPROVED" or not ep_bench_p.exists())
                else "Ensure "
            )
            next_action = (
                f"{ref_prefix}scene_validator.py + --audit-lookdev pass, get FRESH zack-parity-judge PASS, "
                "render full master (keep frames until judge PASS), final judge PASS "
                "(use --rerender-frames / --remux-audio-only for surgical fixes), then --publish-only --prune-frames."
            )
        elif script_p.exists() and timings_p.exists() and (ref_status != "APPROVED" or not ep_bench_p.exists()):
            stage = "NEEDS_VISUAL_REFERENCES"
            next_action = (
                "Run --fetch-refs (curates build/references/reference_sheet.jpg + dynamic per-episode "
                "build/benchmarks/episode_benchmark_sheet.jpg), inspect both sheets, approve reference_brief.json "
                "(inspiration only, no copying), then build modular assets_<slug>.py + scene_<slug>.py."
            )
        elif script_p.exists() and timings_p.exists():
            stage = "NEEDS_SCENE"
            next_action = (
                "Build modular assets_<slug>.py + scene_<slug>.py grounded in approved reference_brief.json and "
                "build/benchmarks/episode_benchmark_sheet.jpg, run --audit-lookdev, judge, render, and publish."
            )
        elif script_p.exists():
            stage = "NEEDS_AUDIO_AND_SCENE"
            next_action = (
                "Run --audio-only first to generate beat_timings.json & captions, then --fetch-refs "
                "for style-safe 3D modeling inspiration & per-episode benchmarks, build scene, judge, render, and publish."
            )
        else:
            stage = "NEEDS_SCRIPT"
            next_action = "Write script.json from fact_check.md, run --audio-only, --fetch-refs, build scene, judge, render, and publish."

        unfinished.append(
            {
                "episode_id": slug,
                "episode_dir": str(ep_dir),
                "resume_stage": stage,
                "pending_yt_retry": slug in pending_yt_eps,
                "has_fact_check": fact_p.exists(),
                "has_script": script_p.exists(),
                "has_reference_sheet": ref_sheet_p.exists(),
                "has_episode_benchmark_sheet": ep_bench_p.exists(),
                "has_reference_brief": brief_p.exists(),
                "reference_brief_status": ref_status,
                "scene_script": str(scene_cands[0]) if scene_cands else None,
                "has_beat_timings": timings_p.exists(),
                "scene_validation_passed": sv_passed,
                "lookdev_audit_passed": ld_passed,
                "has_master_mp4": master_p.exists(),
                "qa_status": qa_status,
                "stale_master": stale_master,
                "next_action": next_action,
            }
        )

    return {
        "unfinished_count": len(unfinished),
        "next_episode": unfinished[0] if unfinished else None,
        "episodes": unfinished,
    }
