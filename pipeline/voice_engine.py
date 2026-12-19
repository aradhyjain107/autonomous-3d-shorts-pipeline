"""Full-precision local Apple-Silicon deadpan studio narration & zero-dead-air pacing engine.

Uses `mlx-community/Kokoro-82M-bf16` (100% deterministic G2P phonemization + `bfloat16` StyleTTS2/iSTFTNet
synthesis, $0 API cost, ~165 MB footprint) with a custom blended American male deadpan voice pack
(`assets/voice/studio_deadpan_voice.safetensors`: `0.62 * am_liam + 0.38 * am_michael`):
1. Zero 4-bit LLM token hallucinations: eliminates `"P-S-I-I"` stutters, `"Yes"`-for-`"Guess"` slurs,
   and synthetic end-of-statement upward pitch spikes (all declarative sentences settle cleanly downward).
2. Full-Sentence Coherent Synthesis: groups multi-beat clauses into complete grammatical sentences before
   synthesis so natural coarticulation and downward cadence are never broken across mid-sentence visual cuts.
3. Tight Zack Broadcast Pacing: `0.09–0.14s` breath cuts between sentences and capped `<=0.15s` internal
   clause pockets so viewers never sit through `0.5s` dead-air gaps.
"""

from __future__ import annotations

import gc
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from pipeline.config import (
    AUDIO_SAMPLE_RATE,
    VOICE_ANCHOR_TEXT,
    VOICE_ANCHOR_WAV,
    VOICE_PAUSE_SPEC,
    VOICE_STUDIO_PACK,
    VOICE_TTS_MODEL,
)

# Subtle rhythmic pacing & gain contour per narrative beat role (deadpan, tight, authoritative)
EMOTION_PROFILES: dict[str, dict[str, float]] = {
    "hook_shock": {"speed": 1.07, "gain": 1.03},
    "curious_pivot": {"speed": 1.05, "gain": 1.00},
    "tense_failure": {"speed": 1.06, "gain": 1.02},
    "aha_reveal": {"speed": 1.05, "gain": 1.01},
    "payoff_awe": {"speed": 1.05, "gain": 1.00},
    "curiosity_stinger": {"speed": 1.06, "gain": 1.01},
}

_PIVOT_PREFIXES: tuple[str, ...] = (
    "you see",
    "turns out",
    "here's why",
    "here's the",
    "here is the",
    "now normally",
    "now,",
    "think about",
    "the catch",
    "watch what",
)

_FAILURE_TOKENS: frozenset[str] = frozenset(
    {
        "bulge", "bulges", "shatter", "shatters", "shattered", "crush", "crushes",
        "explode", "explodes", "burst", "bursts", "snap", "snaps", "snapped",
        "slam", "slams", "crack", "cracks", "tip", "tipped", "tips", "buckle",
        "rip", "rips", "tear", "tears", "collapse", "danger", "deadly", "trap",
    }
)

_REVEAL_PHRASES: tuple[str, ...] = (
    "so engineers",
    "engineers",
    "instead,",
    "instead ",
    "just like",
    "that's why",
    "by curving",
    "by shaping",
    "copied",
    "channels",
    "redirects",
    "wedges",
)


def _ensure_hf_env() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def infer_beat_emotion(beat: dict, idx: int, total_beats: int) -> str:
    """Classify beat narrative role for subtle rhythmic speed & presence contouring."""
    explicit = str(beat.get("emotion") or "").strip().lower()
    if explicit in EMOTION_PROFILES:
        return explicit

    txt = str(beat.get("text") or "").strip()
    low = txt.lower()
    tokens = set(re.findall(r"[a-z]+", low))

    if idx == total_beats - 1 and ("?" in txt or "comment" in low or "guess" in low):
        return "curiosity_stinger"
    if idx == 0:
        return "hook_shock"
    if any(low.startswith(p) for p in _PIVOT_PREFIXES):
        return "curious_pivot"
    if tokens & _FAILURE_TOKENS or low.startswith(("if the ", "if a ", "without ")):
        return "tense_failure"
    if any(p in low for p in _REVEAL_PHRASES):
        return "aha_reveal"
    if idx == 1 and not txt.endswith("."):
        return "hook_shock"
    return "payoff_awe"


def prepare_beat_tts_plan(raw_text: str, focus_words: list[str] | None = None) -> dict:
    """Normalize units & acronyms cleanly for deterministic G2P articulation without stutter punctuation."""
    txt = str(raw_text or "").strip()
    focus_count = 0

    dash_matches = re.findall(r"\s*[—–]\s*|\.{3,}", txt)
    if dash_matches:
        focus_count += len(dash_matches)
        txt = re.sub(r"\s*[—–]\s*", ", ", txt)
        txt = re.sub(r"\.{3,}\s*", ", ", txt)

    if ":" in txt[:-1]:
        focus_count += 1
        txt = re.sub(r":\s+", ", ", txt)

    if focus_words:
        focus_count += len([fw for fw in focus_words if str(fw).strip()])
    elif focus_count == 0:
        if re.search(r"\b(just|only|nearly|almost)\s+(\d+(?:\.\d+)?|one|two|three)\b", txt, flags=re.IGNORECASE):
            focus_count = 1

    # Expand symbols & space-separate initialisms cleanly (prevents 'P.S.I.,' -> 'P-S-I-I' stutter!)
    txt = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", txt)
    txt = re.sub(r"\b(\d+(?:\.\d+)?)\s*mm\b", r"\1 millimeters", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\b(\d+(?:\.\d+)?)\s*cm\b", r"\1 centimeters", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\b(\d+)\s*x\b", r"\1 times", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bPSI\b", "P S I", txt)
    txt = re.sub(r"\bRPM\b", "R P M", txt)
    txt = re.sub(r"\bMPH\b", "M P H", txt)
    txt = re.sub(r"\bCO2\b", "C O 2", txt)
    txt = re.sub(r",\s*,+", ",", txt)
    txt = re.sub(r"\s+", " ", txt).strip()

    return {
        "tts_text": txt,
        "expected_focus_pauses": min(2, focus_count),
    }


def _make_studio_room_pause(
    n_samples: int,
    sr: int,
    level_db: float = float(VOICE_PAUSE_SPEC.get("room_tone_dbfs", -60.0)),
    seed: int = 404,
) -> np.ndarray:
    """Generate ultra-subtle vocal-booth floor so tight breath cuts never produce digital clicks."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = np.random.default_rng(seed)
    white = rng.normal(0.0, 1.0, max(64, n_samples))
    nyq = 0.5 * sr
    sos = butter(2, [95.0 / nyq, min(0.45 * sr, 1500.0) / nyq], btype="band", output="sos")
    air = sosfilt(sos, white)[:n_samples].astype(np.float32)
    rms = float(np.sqrt(np.mean(air**2)) + 1e-9)
    target_rms = float(10.0 ** (level_db / 20.0))
    air = air * (target_rms / rms)
    fade = min(int(0.008 * sr), n_samples // 4)
    if fade > 2:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade, dtype=np.float32)))
        air[:fade] *= ramp
        air[-fade:] *= ramp[::-1]
    return air


def _trim_silence(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -42.0,
    pad_start_s: float = 0.022,
    pad_end_s: float = 0.032,
) -> np.ndarray:
    """Tight broadcast trim removing leading/trailing TTS padding while keeping plosives & consonant releases intact."""
    if audio.size == 0:
        return audio
    mono = audio if audio.ndim == 1 else np.mean(audio, axis=1)
    peak = float(np.max(np.abs(mono)))
    if peak <= 1e-6:
        return audio
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    win = max(1, int(0.008 * sr))
    env = np.convolve(np.abs(mono), np.ones(win) / win, mode="same")
    voiced = env >= thresh
    if not np.any(voiced):
        return audio
    idx = np.where(voiced)[0]
    s = max(0, int(idx[0]) - int(pad_start_s * sr))
    e = min(len(audio), int(idx[-1]) + int(pad_end_s * sr))
    trimmed = audio[s:e].copy()
    fade_in = min(int(0.005 * sr), len(trimmed) // 8)
    fade_out = min(int(0.014 * sr), len(trimmed) // 6)
    if fade_in > 2:
        ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_in, dtype=trimmed.dtype)))
        trimmed[:fade_in] *= ramp_in[:, None] if trimmed.ndim > 1 else ramp_in
    if fade_out > 2:
        ramp_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_out, dtype=trimmed.dtype)))
        trimmed[-fade_out:] *= ramp_out[:, None] if trimmed.ndim > 1 else ramp_out
    return trimmed


def _tighten_internal_dead_air(
    audio: np.ndarray,
    sr: int,
    max_internal_gap_s: float = 0.16,
    target_gap_s: float = 0.10,
) -> tuple[np.ndarray, int]:
    """Compress any >0.16s internal comma/clause dead air down to a crisp ~0.10s breath pocket."""
    if audio.size == 0 or len(audio) < int(0.6 * sr):
        return audio, 0
    mono = audio.astype(np.float32) if audio.ndim == 1 else np.mean(audio, axis=1).astype(np.float32)
    peak = float(np.max(np.abs(mono)))
    if peak <= 1e-6:
        return mono, 0
    thresh = peak * (10.0 ** (-38.0 / 20.0))
    win = max(1, int(0.010 * sr))
    env = np.convolve(np.abs(mono), np.ones(win) / win, mode="same")
    quiet = env < thresh

    lo = int(0.05 * len(mono))
    hi = int(0.95 * len(mono))
    chunks: list[np.ndarray] = []
    pos = 0
    tightened = 0
    i = lo
    while i < hi:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < hi and quiet[j]:
            j += 1
        gap_s = (j - i) / float(sr)
        if gap_s > max_internal_gap_s:
            keep_each = int(0.5 * target_gap_s * sr)
            left_end = min(j, i + keep_each)
            right_start = max(left_end, j - keep_each)
            chunks.append(mono[pos:left_end])
            pos = right_start
            tightened += 1
        elif gap_s >= 0.08:
            tightened += 1
        i = j
    chunks.append(mono[pos:])
    return (np.concatenate(chunks) if len(chunks) > 1 else mono), tightened


def compute_inter_beat_pause_s(
    cur_beat: dict,
    next_beat: dict,
    idx: int,
    total_beats: int,
    default_sentence_gap_s: float = 0.045,
) -> tuple[float, str]:
    """Compute ripple-deleted Zack broadcast breath gaps (combined with consonant pads => ~0.11..0.14s)."""
    txt = str(cur_beat.get("text") or "").rstrip()
    raw_explicit = cur_beat.get("pause_after_s")
    explicit = float(raw_explicit) if raw_explicit is not None else None

    ends_sentence = txt.endswith((".", "!", "?"))
    act_cur = cur_beat.get("act")
    act_nxt = next_beat.get("act")
    act_changes = act_cur is not None and act_nxt is not None and act_cur != act_nxt

    p_act_lo, p_act_hi = VOICE_PAUSE_SPEC["act_pivot_pause_s"]
    p_sent_lo, p_sent_hi = VOICE_PAUSE_SPEC["sentence_pause_s"]
    p_cls_lo, p_cls_hi = VOICE_PAUSE_SPEC["clause_pause_s"]

    if act_changes and ends_sentence:
        val = explicit if (explicit is not None and explicit <= p_act_hi) else 0.065
        return round(float(np.clip(val, p_act_lo, p_act_hi)), 3), "act_turn"

    if ends_sentence:
        val = explicit if (explicit is not None and explicit <= p_sent_hi) else default_sentence_gap_s
        return round(float(np.clip(val, p_sent_lo, p_sent_hi)), 3), "sentence_end"

    val = explicit if (explicit is not None and explicit <= p_cls_hi) else 0.03
    return round(float(np.clip(val, p_cls_lo, p_cls_hi)), 3), "clause_focus"


def _ensure_studio_deadpan_voice_pack(k_model) -> str:
    """Create or return our locked `0.62 * am_liam + 0.38 * am_michael` studio deadpan voice tensor."""
    if VOICE_STUDIO_PACK.exists() and VOICE_STUDIO_PACK.stat().st_size > 10_000:
        return str(VOICE_STUDIO_PACK)
    import mlx.core as mx

    pipe = k_model._get_pipeline("a")
    v_liam = pipe.load_single_voice("am_liam")
    v_mich = pipe.load_single_voice("am_michael")
    v_blend = 0.62 * v_liam + 0.38 * v_mich
    VOICE_STUDIO_PACK.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(VOICE_STUDIO_PACK), {"voice": v_blend})
    return str(VOICE_STUDIO_PACK)


def ensure_channel_voice_anchor(
    anchor_wav: Path = VOICE_ANCHOR_WAV,
    anchor_text: str = VOICE_ANCHOR_TEXT,
    force_regen: bool = False,
) -> Path:
    """Ensure a playable reference sample WAV of our studio deadpan voice exists in `assets/voice/`."""
    if not force_regen and anchor_wav.exists() and anchor_wav.stat().st_size > 10_000:
        return anchor_wav

    _ensure_hf_env()
    import mlx.core as mx
    from mlx_audio.tts import load

    anchor_wav.parent.mkdir(parents=True, exist_ok=True)
    model = load(VOICE_TTS_MODEL)
    try:
        v_pack = _ensure_studio_deadpan_voice_pack(model)
        segs = list(
            model.generate(
                text=prepare_beat_tts_plan(anchor_text)["tts_text"],
                voice=v_pack,
                speed=1.06,
                lang_code="a",
            )
        )
        if not segs:
            raise RuntimeError("Kokoro-bf16 generated zero audio segments for channel voice sample.")
        sr = int(segs[0].sample_rate)
        audio = np.concatenate([np.asarray(s.audio, dtype=np.float32) for s in segs])
        audio = _trim_silence(audio, sr)
        audio, _ = _tighten_internal_dead_air(audio, sr)
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            audio = audio * (0.82 / peak)
        sf.write(str(anchor_wav), audio, sr, subtype="PCM_16")
    finally:
        del model
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    return anchor_wav


def _postprocess_narration_wav(raw_wav: Path, out_wav: Path, target_sr: int) -> None:
    """Clean studio broadcast vocal EQ + transparent leveling (warm chest presence, crisp consonants)."""
    af_chain = ",".join(
        [
            "highpass=f=75",
            "equalizer=f=155:width_type=q:w=1.1:g=1.2",
            "equalizer=f=3100:width_type=q:w=1.2:g=1.1",
            "deesser=i=0.35:m=0.40:f=0.5:s=o",
            "acompressor=threshold=-16dB:ratio=1.8:attack=18:release=150:makeup=1.15",
            "alimiter=limit=0.90:level=0:attack=5:release=60",
            f"aresample={target_sr}",
        ]
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_wav),
            "-af",
            af_chain,
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _group_beats_into_sentences(beats: list[dict]) -> list[list[int]]:
    """Group consecutive beats into unbroken grammatical sentences so mid-sentence cuts never break intonation."""
    groups: list[list[int]] = []
    cur: list[int] = []
    for idx, b in enumerate(beats):
        cur.append(idx)
        txt = str(b.get("text") or "").rstrip()
        if txt.endswith((".", "!", "?")) or idx == len(beats) - 1:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def synthesize_episode_narration(
    beats: list[dict],
    out_wav: Path,
    default_gap_s: float = 0.045,
    lead_in_s: float = 0.025,
    speed_override: float | None = None,
) -> list[dict]:
    """Synthesize tight, deadpan full-sentence studio narration with zero dead air."""
    if not beats:
        raise ValueError("Cannot synthesize narration for empty beats list.")

    _ensure_hf_env()
    import mlx.core as mx
    from mlx_audio.tts import load

    model = load(VOICE_TTS_MODEL)
    total_beats = len(beats)
    sentence_groups = _group_beats_into_sentences(beats)

    group_wavs: list[np.ndarray] = []
    group_focus_counts: list[int] = []
    beat_emotions = [infer_beat_emotion(b, i, total_beats) for i, b in enumerate(beats)]
    sr_tts: int | None = None

    try:
        v_pack = _ensure_studio_deadpan_voice_pack(model)
        for g_indices in sentence_groups:
            lead_emotion = beat_emotions[g_indices[0]]
            prof = EMOTION_PROFILES[lead_emotion]
            spd = float(speed_override) if speed_override is not None else float(prof["speed"])

            # Join multi-beat clauses into ONE single sentence so intonation settles downward cleanly at the period
            combined_raw = " ".join(str(beats[bi].get("text") or "").strip() for bi in g_indices)
            combined_focus = []
            for bi in g_indices:
                combined_focus.extend(beats[bi].get("focus_words") or [])
            plan = prepare_beat_tts_plan(combined_raw, focus_words=combined_focus or None)
            tts_sentence = plan["tts_text"]
            if not tts_sentence.endswith((".", "!", "?")):
                tts_sentence += "."

            segs = list(
                model.generate(
                    text=tts_sentence,
                    voice=v_pack,
                    speed=spd,
                    lang_code="a",
                    split_pattern=r"\n+",
                )
            )
            if not segs:
                raise RuntimeError(f"Kokoro-bf16 failed on sentence group {g_indices}: {tts_sentence!r}")
            sr_tts = int(segs[0].sample_rate)
            raw = np.concatenate([np.asarray(s.audio, dtype=np.float32) for s in segs])
            # Preserve -44dB unvoiced stop release bursts (/k/, /t/, /p/) with 58ms tail pad so final consonants stay razor-crisp
            trimmed = _trim_silence(raw, sr_tts, threshold_db=-44.0, pad_start_s=0.020, pad_end_s=0.058)
            tight, focus_n = _tighten_internal_dead_air(trimmed, sr_tts, max_internal_gap_s=0.14, target_gap_s=0.085)

            rms = float(np.sqrt(np.mean(tight**2)) + 1e-9)
            tight = tight * (0.155 / rms) * float(prof["gain"])
            pk = float(np.max(np.abs(tight)))
            if pk > 0.92:
                tight = tight * (0.92 / pk)

            group_wavs.append(tight)
            group_focus_counts.append(focus_n)
    finally:
        try:
            del model
            gc.collect()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        except Exception:
            pass

    assert sr_tts is not None
    lead_samples = int(round(lead_in_s * sr_tts))
    parts: list[np.ndarray] = [_make_studio_room_pause(lead_samples, sr_tts, seed=101)]
    cursor_s = lead_samples / float(sr_tts)
    spans: list[dict] = []

    for g_pos, (g_indices, g_wav, g_focus) in enumerate(zip(sentence_groups, group_wavs, group_focus_counts)):
        g_dur_s = len(g_wav) / float(sr_tts)
        g_start_s = cursor_s
        g_end_s = g_start_s + g_dur_s

        # Partition multi-beat sentence span proportionally by character/word weight (refined to exact word boundary by Whisper in run_daily.py)
        weights = [
            max(1, len(re.findall(r"[A-Za-z0-9]", str(beats[bi].get("text") or ""))))
            for bi in g_indices
        ]
        w_sum = float(sum(weights))
        sub_cursor = g_start_s
        for local_i, (bi, w_val) in enumerate(zip(g_indices, weights)):
            is_last_in_sent = local_i == len(g_indices) - 1
            b_end = g_end_s if is_last_in_sent else (sub_cursor + g_dur_s * (w_val / w_sum))

            pause_s = 0.0
            pause_kind = "intra_sentence_seamless"
            if bi == total_beats - 1:
                pause_kind = "tail"
            elif is_last_in_sent:
                pause_s, pause_kind = compute_inter_beat_pause_s(
                    beats[bi],
                    beats[bi + 1],
                    bi,
                    total_beats,
                    default_sentence_gap_s=default_gap_s,
                )

            spans.append(
                {
                    "id": beats[bi]["id"],
                    "act": beats[bi].get("act"),
                    "sentence_group": g_pos,
                    "emotion": beat_emotions[bi],
                    "focus_pauses": g_focus if local_i == 0 else 0,
                    "start_s": round(sub_cursor, 3),
                    "speech_end_s": round(b_end, 3),
                    "end_s": round(b_end, 3),
                    "pause_after_s": pause_s,
                    "pause_kind": pause_kind,
                }
            )
            sub_cursor = b_end

        parts.append(g_wav)
        cursor_s = g_end_s

        last_bi = g_indices[-1]
        if last_bi < total_beats - 1:
            p_after = spans[-1]["pause_after_s"]
            if p_after > 0.0:
                gap_samples = int(round(p_after * sr_tts))
                parts.append(_make_studio_room_pause(gap_samples, sr_tts, seed=300 + g_pos))
                cursor_s += gap_samples / float(sr_tts)

    parts.append(_make_studio_room_pause(int(0.04 * sr_tts), sr_tts, seed=999))
    full_audio = np.concatenate(parts)

    peak = float(np.max(np.abs(full_audio)))
    if peak > 1e-6:
        full_audio = full_audio * (0.84 / peak)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    raw_tmp = out_wav.with_name(f"{out_wav.stem}_raw_tmp.wav")
    sf.write(str(raw_tmp), full_audio, sr_tts, subtype="PCM_16")
    try:
        _postprocess_narration_wav(raw_tmp, out_wav, AUDIO_SAMPLE_RATE)
    finally:
        raw_tmp.unlink(missing_ok=True)

    return spans
