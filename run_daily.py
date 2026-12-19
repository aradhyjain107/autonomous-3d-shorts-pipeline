"""Daily autonomous Shorts generation, Zack-parity QA gate, and dual-platform publish runner."""

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(os.environ.get("SHORTS_ROOT_DIR") or Path(__file__).resolve().parent)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.caption_engine import (
    chunk_words_for_zack_style,
    extract_word_timestamps,
    reconcile_words_with_script,
    render_caption_overlay_track,
    write_ass_file,
)
from pipeline.config import (
    AUDIO_SAMPLE_RATE,
    STATE_DIR,
    TARGET_LRA,
    TARGET_LUFS,
    TARGET_TP,
    VIDEO_FPS,
    WHISPER_CLI,
)
from pipeline.drive_archiver import archive_episode_post_publish
from pipeline.factory_lock import acquire_factory_lock
from pipeline.qa_auditor import (
    audit_final_mp4_whisper,
    build_beat_sync_audit,
    build_lookdev_beat_sheet,
    check_visual_diversity_1fps,
    evaluate_zack_parity,
    make_qa_contact_sheet,
    measure_narration_prosody,
    probe_video_metrics,
    scan_video_luminance_flicker,
    verify_required_terms_spoken,
)
from pipeline.benchmark_curator import curate_episode_benchmark_suite, validate_episode_benchmarks
from pipeline.reference_engine import fetch_episode_references, validate_episode_references
from pipeline.render_engine import (
    DEFAULT_COLAB_GPU,
    DEFAULT_COLAB_RUNTIMES,
    DEFAULT_COLAB_WORKERS,
    DEFAULT_PNG_COMPRESSION,
    DEFAULT_RENDER_BACKEND,
    DEFAULT_RENDER_WORKERS,
    compile_episode_blend,
    export_distributed_render_bundle,
    import_rendered_shards,
    render_episode_parallel,
    render_lookdev_stills_smart,
)
from pipeline.scene_validator import run_blender_scene_validation
from pipeline.sfx_engine import render_sfx_and_bed_mix
from pipeline.topic_engine import (
    list_unfinished_episodes,
    record_episode,
    validate_dual_platform_script,
    validate_zack_title,
)
from pipeline.upgrade_engine import retry_pending_youtube_uploads, update_inter_episode_handoff
from pipeline.uploaders.instagram_upload import select_best_reel_cover_offset_ms
from pipeline.uploaders.publish_daily import publish_to_platforms
from pipeline.video_composer import assert_disk_headroom, master_episode_video, remux_episode_audio


def _find_word_time(words: list[dict], target: str, t_min: float, t_max: float) -> float | None:
    clean = target.lower().strip(".,!?—")
    pat = re.compile(rf"(?<!\w){re.escape(clean)}(?!\w)")
    for w in words:
        if t_min <= w["start"] <= t_max and pat.search(w["word"].lower()):
            return w["start"]
    return None


def _norm_tok(tok: str) -> str:
    return re.sub(r"[^a-z0-9]", "", tok.lower())


def _refine_beat_spans_with_whisper(
    beat_spans: list[dict],
    beats: list[dict],
    words: list[dict],
) -> list[dict]:
    """Refine intra-act beat boundaries from matched Whisper word timestamps."""
    if not beat_spans or not words or len(beat_spans) != len(beats):
        return beat_spans

    # Group consecutive beats belonging to the same full-sentence synthesis unit (or legacy act)
    groups: list[list[int]] = []
    for idx, sp in enumerate(beat_spans):
        grp_key = sp.get("sentence_group") if sp.get("sentence_group") is not None else sp.get("act")
        prev_key = (
            beat_spans[groups[-1][0]].get("sentence_group")
            if groups and beat_spans[groups[-1][0]].get("sentence_group") is not None
            else (beat_spans[groups[-1][0]].get("act") if groups else None)
        )
        if grp_key is not None and groups and prev_key == grp_key:
            groups[-1].append(idx)
        else:
            groups.append([idx])

    refined = [dict(sp) for sp in beat_spans]
    for g_idx, idx_list in enumerate(groups):
        if len(idx_list) <= 1:
            continue

        g_start = beat_spans[idx_list[0]]["start_s"]
        g_end = beat_spans[idx_list[-1]]["end_s"]
        prev_end = beat_spans[groups[g_idx - 1][-1]]["end_s"] if g_idx > 0 else -1.0
        next_start = beat_spans[groups[g_idx + 1][0]]["start_s"] if g_idx < len(groups) - 1 else 1e9
        win_lo = 0.5 * (prev_end + g_start) if g_idx > 0 else -1.0
        win_hi = 0.5 * (g_end + next_start) if g_idx < len(groups) - 1 else 1e9

        act_words = [w for w in words if win_lo <= w["start"] < win_hi]
        if len(act_words) < len(idx_list):
            continue

        ref_tokens: list[tuple[str, int]] = []
        for local_b, bi in enumerate(idx_list):
            for raw_tok in str(beats[bi]["text"]).replace("—", " ").replace("–", " ").split():
                parts = raw_tok.split("-") if ("-" in raw_tok and len(raw_tok) > 3) else [raw_tok]
                for p in parts:
                    nt = _norm_tok(p)
                    if nt:
                        ref_tokens.append((nt, local_b))

        if not ref_tokens:
            continue

        w_norm = [_norm_tok(w["word"]) for w in act_words]
        r_norm = [rt[0] for rt in ref_tokens]
        sm = difflib.SequenceMatcher(None, w_norm, r_norm, autojunk=False)
        word_to_beat: list[int | None] = [None] * len(act_words)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for wi, rj in zip(range(i1, i2), range(j1, j2)):
                    word_to_beat[wi] = ref_tokens[rj][1]
            elif tag == "replace" and j2 > j1:
                for k, wi in enumerate(range(i1, i2)):
                    rj = j1 + min(j2 - j1 - 1, int(k * (j2 - j1) / max(1, i2 - i1)))
                    word_to_beat[wi] = ref_tokens[rj][1]

        # Fill any unmatched word entries monotonically left-to-right
        last_b = 0
        for wi in range(len(word_to_beat)):
            if word_to_beat[wi] is None:
                word_to_beat[wi] = last_b
            else:
                if word_to_beat[wi] < last_b:
                    word_to_beat[wi] = last_b
                last_b = word_to_beat[wi]

        # Place internal cuts at exact natural breath midpoints between beats
        cursor_lo = g_start
        new_cuts: list[float] = []
        valid = True
        for b_boundary in range(len(idx_list) - 1):
            w_end_left = [act_words[i]["end"] for i, b in enumerate(word_to_beat) if b <= b_boundary]
            w_start_right = [act_words[i]["start"] for i, b in enumerate(word_to_beat) if b >= b_boundary + 1]
            if not w_end_left or not w_start_right:
                valid = False
                break
            cut = 0.5 * (w_end_left[-1] + w_start_right[0])
            cut = max(cursor_lo + 0.35, min(g_end - 0.35 * (len(idx_list) - 1 - b_boundary), cut))
            new_cuts.append(round(cut, 3))
            cursor_lo = cut

        if valid and len(new_cuts) == len(idx_list) - 1:
            pts = [g_start] + new_cuts + [g_end]
            for local_b, bi in enumerate(idx_list):
                refined[bi]["start_s"] = round(pts[local_b], 3)
                refined[bi]["end_s"] = round(pts[local_b + 1], 3)

    return refined


def parse_frame_selection(spec: str, total_frames: int | None = None) -> list[int]:
    """Parse comma-separated 1-based frames/ranges (e.g. '240-310' or '12,45-60,300-325')."""
    import math

    raw = str(spec or "").strip()
    if not raw:
        raise ValueError("Empty frame selection spec")
    frames: set[int] = set()
    max_f = int(total_frames) if total_frames is not None else None
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"Empty token in frame selection spec: {spec!r}")
        if "-" in tok:
            bounds = tok.split("-", 1)
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"Invalid frame range token {tok!r} in {spec!r}")
            a, b = int(bounds[0].strip()), int(bounds[1].strip())
            if a < 1 or b < 1 or a > b:
                raise ValueError(f"Invalid frame range bounds {a}-{b} in {spec!r}")
            if max_f is not None:
                if a > max_f:
                    raise ValueError(f"Frame range {a}-{b} starts past total_frames={max_f}")
                b = min(b, max_f)
            frames.update(range(a, b + 1))
        else:
            if not tok.isdigit():
                raise ValueError(f"Invalid frame number token {tok!r} in {spec!r}")
            f = int(tok)
            if f < 1:
                raise ValueError(f"Frame number must be >= 1, got {f}")
            if max_f is not None and f > max_f:
                raise ValueError(f"Frame {f} exceeds total_frames={max_f}")
            frames.add(f)
    if not frames:
        raise ValueError(f"No valid frames parsed from {spec!r}")
    return sorted(frames)


def resolve_beat_frame_ranges(
    beat_spec: str,
    beat_timings: dict,
    fps: float = VIDEO_FPS,
) -> list[int]:
    """Resolve comma-separated beat IDs (exact or prefix) or 1-based beat indices to 1-based frame numbers."""
    import math

    spans = beat_timings.get("beat_spans") or []
    if not spans:
        raise ValueError("beat_timings.json contains no beat_spans")
    total_f = int(beat_timings.get("total_frames") or math.ceil(max(float(s["end_s"]) for s in spans) * float(fps)))
    frames: set[int] = set()
    for part in str(beat_spec or "").split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"Empty token in beat selection spec: {beat_spec!r}")
        matched = []
        if tok.isdigit():
            idx = int(tok) - 1
            if 0 <= idx < len(spans):
                matched = [spans[idx]]
        else:
            low = tok.lower()
            exact = [s for s in spans if str(s.get("id", "")).lower() == low]
            matched = exact if exact else [s for s in spans if str(s.get("id", "")).lower().startswith(low)]
        if not matched:
            raise ValueError(f"Beat token {tok!r} matched no beats in beat_timings.json")
        for sp in matched:
            f0 = max(1, int(math.floor(float(sp["start_s"]) * float(fps))) + 1)
            f1 = min(total_f, int(math.ceil(float(sp["end_s"]) * float(fps))) + 1)
            if f0 <= f1:
                frames.update(range(f0, f1 + 1))
    if not frames:
        raise ValueError(f"No valid frames resolved from beat spec {beat_spec!r}")
    return sorted(frames)


def _prune_episode_frames_safe(episode_dir: Path, frames_dir: Path) -> int:
    """Safely prune raw frame PNGs (always protecting baseline ep001_trieste_conical_window)."""
    if episode_dir.resolve().name == "ep001_trieste_conical_window" or not frames_dir.exists():
        return 0
    removed = 0
    for frame_png in frames_dir.glob("frame_*.png"):
        frame_png.unlink(missing_ok=True)
        removed += 1
    return removed


def build_and_publish_episode(
    episode_dir: Path,
    publish: bool = False,
    skip_render: bool = False,
    audio_only: bool = False,
    prune_frames: bool = False,
    yt_privacy: str = "public",
    yt_account: str | None = None,
    ig_account: str | None = None,
    publish_dry_run: bool = False,
    publish_only: bool = False,
    render_workers: int = DEFAULT_RENDER_WORKERS,
    png_compression: int = DEFAULT_PNG_COMPRESSION,
    resume_render: bool = True,
    render_backend: str = DEFAULT_RENDER_BACKEND,
    colab_gpu: str = DEFAULT_COLAB_GPU,
    colab_workers: int = DEFAULT_COLAB_WORKERS,
    colab_runtimes: int = DEFAULT_COLAB_RUNTIMES,
    hybrid_local: bool = False,
    force_publish_now: bool = False,
    rerender_frames: str | None = None,
    rerender_beats: str | None = None,
    remux_audio_only: bool = False,
    force_prune_before_judge: bool = False,
) -> dict:
    """Run full audio -> word-sync -> Blender 3D -> SFX -> captions -> QA -> publish pipeline."""
    script_path = episode_dir / "script.json"
    script = json.loads(script_path.read_text())
    title = str(script.get("youtube_title") or script["title"]).strip()
    dp_pre = validate_dual_platform_script(script, episode_dir=episode_dir)
    if not dp_pre["passed"]:
        raise ValueError(f"Script failed Dual-Engine YouTube+Instagram packaging gate: {dp_pre['errors']}")

    build_dir = episode_dir / "build"
    out_mp4 = episode_dir / f"{script['episode_id']}_master.mp4"

    if publish_only:
        meta_qa = STATE_DIR / "daily_reviews" / "metadata" / script["episode_id"] / "qa_report.json"
        qa_path = (build_dir / "qa_report.json") if (build_dir / "qa_report.json").exists() else meta_qa
        if not out_mp4.exists() or not qa_path.exists():
            raise FileNotFoundError(f"Expected mastered video & qa_report.json before --publish-only: {out_mp4}")
        report = json.loads(qa_path.read_text())
        if report.get("status") != "PASS":
            raise RuntimeError(f"Refusing to publish unapproved video (QA status={report.get('status')})")
        report["publish"] = publish_to_platforms(
            video_path=out_mp4,
            title=title,
            description=script.get("youtube_description", script.get("instagram_caption", title)),
            tags=script.get("tags"),
            ig_caption=script.get("instagram_caption", title),
            thumb_offset_ms=report.get("thumb_offset_ms"),
            yt_privacy=yt_privacy,
            yt_account=yt_account,
            ig_account=ig_account,
            dry_run=publish_dry_run,
            force_now=force_publish_now,
        )
        if not publish_dry_run:
            qa_path.write_text(json.dumps(report, indent=2))
            pubs = (report.get("publish") or {}).get("platforms") or {}
            yt_ok = bool((pubs.get("youtube") or {}).get("video_id")) or (pubs.get("youtube") or {}).get("status") == "queued_quota"
            ig_ok = bool((pubs.get("instagram") or {}).get("media_id"))
            is_scheduled = (report.get("publish") or {}).get("status") == "scheduled_for_window"
            if yt_ok and ig_ok and not is_scheduled:
                try:
                    report["archive"] = archive_episode_post_publish(
                        episode_dir,
                        script["episode_id"],
                        prune_local_scratch=True,
                    )
                except Exception as exc:
                    report["archive"] = {"archive_error": str(exc)[:300]}
            if prune_frames or (yt_ok and ig_ok):
                report["pruned_frames"] = _prune_episode_frames_safe(episode_dir, episode_dir / "frames")
                qa_path.write_text(json.dumps(report, indent=2))
        return report

    if remux_audio_only and not out_mp4.exists():
        raise FileNotFoundError(f"Cannot run --remux-audio-only: existing master MP4 not found: {out_mp4}")

    build_dir.mkdir(parents=True, exist_ok=True)
    voice_wav = build_dir / "narration.wav"
    sfx_wav = build_dir / "sfx.wav"
    bed_wav = build_dir / "bed.wav"
    ass_path = build_dir / "captions.ass"
    captions_concat = build_dir / "captions_png" / "captions_concat.txt"
    beat_timings_json = build_dir / "beat_timings.json"

    _script_mtime = script_path.stat().st_mtime
    _whisper_json_path = build_dir / "whisper" / "narration.json"
    _remux_sfx_only = (
        bool(remux_audio_only)
        and not audio_only
        and voice_wav.exists()
        and beat_timings_json.exists()
        and _whisper_json_path.exists()
    )
    _cached_audio_ready = (
        not audio_only
        and not _remux_sfx_only
        and all(
            p.exists() and p.stat().st_size > 0 and p.stat().st_mtime >= _script_mtime
            for p in (voice_wav, sfx_wav, bed_wav, ass_path, captions_concat, beat_timings_json)
        )
    )
    if _remux_sfx_only:
        timings_payload = json.loads(beat_timings_json.read_text(encoding="utf-8"))
        beat_spans = timings_payload.get("beat_spans", [])
        if beat_spans:
            total_dur = max(float(b["end_s"]) for b in beat_spans) + 0.06
        else:
            total_dur = float(timings_payload.get("total_frames", 900)) / float(timings_payload.get("fps", VIDEO_FPS))
        act_breaks = timings_payload.get("act_breaks", [])
        pause_windows = timings_payload.get("pause_windows", [])
        whisper_raw = json.loads(_whisper_json_path.read_text(encoding="utf-8"))
        words: list[dict] = []
        for seg in whisper_raw.get("segments", []):
            words.extend(seg.get("words", []))
        sfx_cues = []
        for b_meta, b_span in zip(script["beats"], beat_spans):
            t0, t1 = float(b_span["start_s"]), float(b_span["end_s"])
            for sfx in b_meta.get("sfx", []):
                if "at_word" in sfx:
                    wt = _find_word_time(words, sfx["at_word"], max(0.0, t0 - 0.15), t1 + 0.25)
                    cue_t = max(0.0, (wt if wt is not None else (t0 + t1) * 0.5) + float(sfx.get("lead_s", -0.045)))
                else:
                    cue_t = max(0.0, t0 + float(sfx.get("offset_s", 0.0)))
                sfx_cues.append(
                    {
                        "type": sfx["type"],
                        "time": cue_t,
                        "gain": sfx.get("gain", 0.7),
                        "pan": sfx.get("pan", 0.0),
                    }
                )
        beat_cut_times = [round(float(sp["start_s"]), 3) for sp in beat_spans[1:]]
        render_sfx_and_bed_mix(
            total_dur,
            sfx_cues,
            sfx_wav,
            bed_wav,
            act_breaks=act_breaks,
            pause_windows=pause_windows,
            cut_times_s=beat_cut_times,
        )
    elif _cached_audio_ready:
        timings_payload = json.loads(beat_timings_json.read_text(encoding="utf-8"))
        beat_spans = timings_payload.get("beat_spans", [])
        if beat_spans:
            total_dur = max(float(b["end_s"]) for b in beat_spans) + 0.06
        else:
            total_dur = float(timings_payload.get("total_frames", 900)) / float(timings_payload.get("fps", VIDEO_FPS))
        act_breaks = timings_payload.get("act_breaks", [])
    else:
        # 1. Synthesize emotionally dynamic local voice + multi-tier pause choreography
        from pipeline.voice_engine import synthesize_episode_narration

        raw_beat_spans = synthesize_episode_narration(script["beats"], voice_wav)
        pause_windows = [
            {
                "after_beat": sp["id"],
                "kind": sp.get("pause_kind", "sentence_end"),
                "start_s": round(float(sp.get("speech_end_s", sp["end_s"])), 3),
                "end_s": round(float(raw_beat_spans[i + 1]["start_s"]), 3),
                "duration_s": round(float(raw_beat_spans[i + 1]["start_s"]) - float(sp.get("speech_end_s", sp["end_s"])), 3),
            }
            for i, sp in enumerate(raw_beat_spans[:-1])
            if (float(raw_beat_spans[i + 1]["start_s"]) - float(sp.get("speech_end_s", sp["end_s"]))) >= 0.15
        ]
        beat_spans = list(raw_beat_spans)
        total_dur = max(b["end_s"] for b in beat_spans) + 0.06
        voice_prosody = measure_narration_prosody(voice_wav)

        # Capture exact TTS onset per beat & per act before Whisper beat refinement
        tts_act_starts: dict[str, float] = {}
        for _sp in beat_spans:
            _ak = str(_sp.get("act") or "")
            if _ak and _ak not in tts_act_starts:
                tts_act_starts[_ak] = float(_sp["start_s"])

        # 2. Extract word timestamps & enforce UNRECONCILED Whisper word-for-word articulation + zero-dead-air gate
        from pipeline.qa_auditor import audit_whisper_articulation_and_pacing
        from pipeline.topic_engine import PRE_OVERHAUL_EPISODES

        full_script_text = " ".join(b["text"] for b in script["beats"])
        raw_words = extract_word_timestamps(voice_wav, build_dir / "whisper")
        asr_audit = audit_whisper_articulation_and_pacing(raw_words, full_script_text)
        if not asr_audit["passed"] and script.get("episode_id") not in PRE_OVERHAUL_EPISODES:
            # Auto-retry once at slightly calmer 1.01x speed before failing hard
            raw_beat_spans = synthesize_episode_narration(script["beats"], voice_wav, speed_override=1.01)
            pause_windows = [
                {
                    "after_beat": sp["id"],
                    "kind": sp.get("pause_kind", "sentence_end"),
                    "start_s": round(float(sp.get("speech_end_s", sp["end_s"])), 3),
                    "end_s": round(float(raw_beat_spans[i + 1]["start_s"]), 3),
                    "duration_s": round(float(raw_beat_spans[i + 1]["start_s"]) - float(sp.get("speech_end_s", sp["end_s"])), 3),
                }
                for i, sp in enumerate(raw_beat_spans[:-1])
                if (float(raw_beat_spans[i + 1]["start_s"]) - float(sp.get("speech_end_s", sp["end_s"]))) >= 0.15
            ]
            beat_spans = list(raw_beat_spans)
            total_dur = max(b["end_s"] for b in beat_spans) + 0.05
            voice_prosody = measure_narration_prosody(voice_wav)
            raw_words = extract_word_timestamps(voice_wav, build_dir / "whisper")
            asr_audit = audit_whisper_articulation_and_pacing(raw_words, full_script_text)
            if not asr_audit["passed"]:
                raise RuntimeError(f"TTS failed strict Whisper word-for-word articulation/pacing gate: {asr_audit['errors']}")

        words = reconcile_words_with_script(raw_words, full_script_text)

        # Map words to beats by script word count (or SequenceMatcher fallback) so inter-beat pauses never bleed next beat's first word backward
        beat_word_ranges: list[tuple[int, int, float]] = []
        _w_cursor = 0
        for _bi, _b in enumerate(script["beats"]):
            _bw = len(str(_b["text"]).replace("—", " ").replace("–", " ").split())
            if _bi < len(raw_beat_spans):
                beat_word_ranges.append((_w_cursor, _w_cursor + _bw, float(raw_beat_spans[_bi]["start_s"])))
            _w_cursor += _bw
        if len(words) == _w_cursor:
            for _lo, _hi, _b_start in beat_word_ranges:
                for _wi in range(_lo, min(_hi, len(words))):
                    if words[_wi]["start"] < _b_start - 0.025:
                        words[_wi]["start"] = round(_b_start, 3)
                        words[_wi]["end"] = max(words[_wi]["end"], round(words[_wi]["start"] + 0.06, 3))
        elif words and beat_word_ranges:
            import difflib as _difflib
            _ref_tokens = [t.lower().strip(".,!?—–;:") for t in full_script_text.replace("—", " ").replace("–", " ").split()]
            _w_tokens = [str(w.get("word", "")).lower().strip(".,!?—–;:") for w in words]
            _ref_to_w: dict[int, int] = {}
            for _tag, _i1, _i2, _j1, _j2 in _difflib.SequenceMatcher(None, _w_tokens, _ref_tokens, autojunk=False).get_opcodes():
                if _tag in ("equal", "replace") and _i2 > _i1:
                    for _rj in range(_j1, _j2):
                        _rel = int(((_rj - _j1) / max(1, _j2 - _j1)) * (_i2 - _i1))
                        _ref_to_w[_rj] = min(_i2 - 1, _i1 + _rel)
            for _lo, _hi, _b_start in beat_word_ranges:
                _w_lo = _ref_to_w.get(_lo)
                if _w_lo is not None and _w_lo < len(words) and words[_w_lo]["start"] < _b_start - 0.025:
                    words[_w_lo]["start"] = round(_b_start, 3)
                    words[_w_lo]["end"] = max(words[_w_lo]["end"], round(words[_w_lo]["start"] + 0.06, 3))

        # Clamp non-opening words out of silent gaps using voice_wav RMS envelope (preserve Frame-0 <= 0.25s clamp)
        try:
            import soundfile as _sf
            import numpy as _np
            _wav, _sr = _sf.read(str(voice_wav), dtype="float32")
            if _wav.ndim > 1:
                _wav = _np.mean(_wav, axis=1)
            _thr = float(_np.max(_np.abs(_wav))) * 0.015
            _win = max(1, int(0.015 * _sr))
            _env = _np.convolve(_np.abs(_wav), _np.ones(_win) / _win, mode="same")
            for _wi, _w in enumerate(words):
                if _wi == 0:
                    continue
                _i0 = max(0, int(_w["start"] * _sr))
                _i1 = min(len(_env), int(_w["end"] * _sr))
                if _i1 > _i0 and _env[_i0] < _thr and (_w["start"] - words[_wi - 1]["end"]) >= 0.16:
                    _nz = _np.where(_env[_i0:_i1] >= _thr)[0]
                    if _nz.size > 0:
                        _w["start"] = round(max(_w["start"], (_i0 + int(_nz[0])) / _sr), 3)
        except Exception:
            pass

        # Guard against dropped scientific units/terms (e.g. 'square', '16,000', 'inch')
        missing_terms = verify_required_terms_spoken(words, script.get("required_terms", []))
        if missing_terms:
            raise RuntimeError(f"Required scientific terms/units missing from Whisper transcript: {missing_terms}")

        # Snap contiguous visual camera-cut boundaries seamlessly into inter-beat pause midpoints
        beat_spans = _refine_beat_spans_with_whisper(beat_spans, script["beats"], words)
        for _i in range(len(beat_spans) - 1):
            _mid = round(0.5 * (float(beat_spans[_i]["end_s"]) + float(beat_spans[_i + 1]["start_s"])), 3)
            if float(beat_spans[_i + 1]["start_s"]) > float(beat_spans[_i]["end_s"]):
                beat_spans[_i]["end_s"] = _mid
                beat_spans[_i + 1]["start_s"] = _mid
        act_breaks = [
            round(0.5 * (beat_spans[i]["end_s"] + beat_spans[i + 1]["start_s"]), 3)
            for i in range(len(beat_spans) - 1)
            if beat_spans[i].get("act") is not None and beat_spans[i].get("act") != beat_spans[i + 1].get("act")
        ]

        highlight_terms = {str(t) for t in script.get("highlight_terms", [])}
        chunks = chunk_words_for_zack_style(words)
        ass_path = write_ass_file(chunks, ass_path, total_dur=total_dur)
        captions_concat = render_caption_overlay_track(
            chunks, total_dur, build_dir / "captions_png", highlight_terms=highlight_terms
        )

        total_frames = int(round(total_dur * VIDEO_FPS))
        timings_payload = {
            "total_frames": total_frames,
            "fps": VIDEO_FPS,
            "act_breaks": act_breaks,
            "pause_windows": pause_windows,
            "voice_prosody": voice_prosody,
            "whisper_articulation_audit": asr_audit,
            "beat_spans": beat_spans,
        }
        for b in beat_spans:
            f_s = max(1, int(round(b["start_s"] * VIDEO_FPS)) + 1)
            f_e = min(total_frames, max(f_s + 6, int(round(b["end_s"] * VIDEO_FPS))))
            timings_payload[b["id"]] = [f_s, f_e]

        # Map key semantic words -> exact animation keyframes & Foley SFX times
        trigger_keywords = (
            "crack",
            "shattered",
            "nobody",
            "broke",
            "held",
            "bend",
            "snapped",
            "cone",
            "tighter",
            "sank",
            "sealed",
            "hole",
            "shatters",
            "pushes",
            "three",
            "bleed",
            "rotating",
            "tilting",
            "diagonal",
            "wheel",
        )
        for kw in trigger_keywords:
            wt_any = _find_word_time(words, kw, 0.0, total_dur)
            if wt_any is not None:
                key_name = "snap_frame" if kw == "snapped" else f"{kw}_frame"
                timings_payload[key_name] = int(round(wt_any * VIDEO_FPS)) + 1

        sfx_cues: list[dict] = []
        for b_meta, b_span in zip(script["beats"], beat_spans):
            t0, t1 = b_span["start_s"], b_span["end_s"]
            for sfx in b_meta.get("sfx", []):
                if "at_word" in sfx:
                    wt = _find_word_time(words, sfx["at_word"], max(0.0, t0 - 0.15), t1 + 0.25)
                    cue_t = max(0.0, (wt if wt is not None else (t0 + t1) * 0.5) + float(sfx.get("lead_s", -0.045)))
                    kw = sfx["at_word"]
                    key_name = "snap_frame" if kw == "snapped" else f"{kw}_frame"
                    if wt is not None:
                        timings_payload[key_name] = int(round(wt * VIDEO_FPS)) + 1
                else:
                    cue_t = max(0.0, t0 + float(sfx.get("offset_s", 0.0)))
                sfx_cues.append(
                    {
                        "type": sfx["type"],
                        "time": cue_t,
                        "gain": sfx.get("gain", 0.7),
                        "pan": sfx.get("pan", 0.0),
                    }
                )

        beat_timings_json.write_text(json.dumps(timings_payload, indent=2))

        # 3. Synthesize punchy frame-locked Foley SFX + cut punches + continuous curiosity bed
        beat_cut_times = [round(float(sp["start_s"]), 3) for sp in beat_spans[1:]]
        render_sfx_and_bed_mix(
            total_dur,
            sfx_cues,
            sfx_wav,
            bed_wav,
            act_breaks=act_breaks,
            pause_windows=pause_windows,
            cut_times_s=beat_cut_times,
        )

        if audio_only:
            from pipeline.qa_auditor import audit_audio_mix_quality
            from pipeline.video_composer import build_audio_mix_filter_complex

            preview_mix = build_dir / "audio_preview_mix.wav"
            fc = build_audio_mix_filter_complex(
                total_dur,
                voice_idx=0,
                sfx_idx=1,
                bed_idx=2,
                out_label="aout",
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(voice_wav), "-i", str(sfx_wav), "-i", str(bed_wav),
                    "-filter_complex", fc, "-map", "[aout]", "-t", f"{total_dur:.3f}", "-c:a", "pcm_s16le", str(preview_mix),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            audio_mix_qa = audit_audio_mix_quality(voice_wav, sfx_wav, bed_wav, mixed_wav=preview_mix)
            return {
                "status": "AUDIO_CAPTIONS_READY",
                "total_dur": round(total_dur, 3),
                "act_breaks": act_breaks,
                "pause_windows": pause_windows,
                "voice_prosody": voice_prosody,
                "timings": timings_payload,
                "chunks_count": len(chunks),
                "audio_preview_mix": str(preview_mix),
                "audio_mix_quality": audio_mix_qa,
            }

    # 4. Compile .blend once, validate, and render 3D Blender frames in parallel (zero quality loss)
    frames_dir = episode_dir / "frames"
    render_summary: dict | None = None
    surgical_rerender_meta: dict | None = None
    if not remux_audio_only and (rerender_frames or rerender_beats):
        timings_for_sel = json.loads(beat_timings_json.read_text(encoding="utf-8"))
        total_f_sel = int(timings_for_sel.get("total_frames") or round(total_dur * VIDEO_FPS))
        target_set: set[int] = set()
        if rerender_frames:
            target_set.update(parse_frame_selection(rerender_frames, total_frames=total_f_sel))
        if rerender_beats:
            target_set.update(resolve_beat_frame_ranges(rerender_beats, timings_for_sel, fps=VIDEO_FPS))
        target_frames = sorted(target_set)
        invalidated_count = 0
        for fno in target_frames:
            fp = frames_dir / f"frame_{fno:04d}.png"
            if fp.exists():
                fp.unlink(missing_ok=True)
                invalidated_count += 1
        surgical_rerender_meta = {
            "requested_frames": len(target_frames),
            "invalidated_existing": invalidated_count,
            "min_frame": target_frames[0],
            "max_frame": target_frames[-1],
        }
        print(
            f"[surgical_rerender] Invalidated {invalidated_count} frame(s) ({target_frames[0]}..{target_frames[-1]}); "
            "reusing all other existing PNGs.",
            file=sys.stderr,
            flush=True,
        )
        skip_render = False
        resume_render = True

    if remux_audio_only:
        skip_render = True
    if not skip_render:
        existing_pngs = len(list(frames_dir.glob("frame_*.png"))) if frames_dir.exists() and resume_render else 0
        est_total_f = int(round(total_dur * VIDEO_FPS))
        assert_disk_headroom(frames_dir, missing_frames_estimate=max(0, est_total_f - existing_pngs))
        if not validate_episode_benchmarks(episode_dir).get("passed"):
            curate_episode_benchmark_suite(episode_dir, force=False)
        scene_script = next(episode_dir.glob("scene_*.py"))
        compile_meta = compile_episode_blend(
            scene_py=scene_script,
            beat_timings_json=beat_timings_json,
            png_compression=png_compression,
        )
        compiled_blend = Path(compile_meta["blend_path"])
        run_blender_scene_validation(
            scene_script,
            beat_timings_json,
            script_path,
            build_dir / "scene_validation.json",
            compiled_blend=compiled_blend,
        )
        render_summary = render_episode_parallel(
            scene_py=scene_script,
            beat_timings_json=beat_timings_json,
            frames_dir=frames_dir,
            workers=render_workers,
            png_compression=png_compression,
            compiled_blend=compiled_blend,
            resume=resume_render,
            render_backend=render_backend,
            colab_gpu=colab_gpu,
            colab_workers=colab_workers,
            colab_runtimes=colab_runtimes,
            hybrid_local=hybrid_local,
        )

    # 5. Master 9:16 video at calibrated LUFS with Pillow RGBA captions (or lossless -c:v copy audio remux)
    out_mp4 = episode_dir / f"{script['episode_id']}_master.mp4"
    if remux_audio_only:
        remux_episode_audio(
            existing_mp4=out_mp4,
            voice_wav=voice_wav,
            sfx_wav=sfx_wav,
            bed_wav=bed_wav,
            out_mp4=out_mp4,
            duration_sec=total_dur,
        )
    else:
        master_episode_video(
            frames_pattern=str(frames_dir / "frame_%04d.png"),
            voice_wav=voice_wav,
            sfx_wav=sfx_wav,
            bed_wav=bed_wav,
            captions_concat=captions_concat,
            out_mp4=out_mp4,
            duration_sec=total_dur,
        )

    # 6. Zack D. Films parity QA gate (including 1fps visual diversity + 30fps flicker scan + prosody/pause cadence + final-MP4 Whisper + per-beat sync sheet)
    metrics = probe_video_metrics(out_mp4)
    metrics.update(check_visual_diversity_1fps(out_mp4))
    metrics["flicker_scan"] = scan_video_luminance_flicker(
        out_mp4,
        cut_times_s=metrics.get("scene_cuts_s") or [],
    )
    full_script_text = " ".join(
        str(b.get("text", "")).strip()
        for b in script.get("beats", [])
        if str(b.get("text", "")).strip()
    )
    if full_script_text and WHISPER_CLI.exists():
        metrics["final_mp4_whisper"] = audit_final_mp4_whisper(
            out_mp4,
            full_script_text,
            work_dir=build_dir / "whisper_final",
        )
    timings_for_qa = json.loads(beat_timings_json.read_text(encoding="utf-8")) if beat_timings_json.exists() else None
    if voice_wav.exists():
        metrics["voice_prosody"] = (timings_for_qa or {}).get("voice_prosody") or measure_narration_prosody(voice_wav)
    existing_qa_sheet = build_dir / "qa_sheet.jpg"
    if remux_audio_only and existing_qa_sheet.exists():
        qa_sheet = existing_qa_sheet
    else:
        qa_sheet = make_qa_contact_sheet(out_mp4, existing_qa_sheet, fps=1.0)
    existing_sync_sheet = build_dir / "beat_sync_sheet.jpg"
    existing_sync_json = build_dir / "beat_sync_audit.json"
    if remux_audio_only and existing_sync_sheet.exists() and existing_sync_json.exists():
        beat_sync = {
            "beat_sync_sheet": str(existing_sync_sheet),
            "beat_sync_audit": str(existing_sync_json),
            "intra_beat_sync": json.loads(existing_sync_json.read_text(encoding="utf-8")).get("intra_beat_sync"),
        }
    else:
        beat_sync = build_beat_sync_audit(
            mp4_path=out_mp4,
            script_path=script_path,
            beat_timings_path=beat_timings_json,
            out_dir=build_dir,
            captions_ass_path=ass_path,
        )
    metrics["intra_beat_sync"] = beat_sync.get("intra_beat_sync")
    failures = evaluate_zack_parity(metrics, script=script, beat_timings=timings_for_qa)
    audio_mix_qa: dict | None = None
    if voice_wav.exists() and sfx_wav.exists() and bed_wav.exists():
        from pipeline.qa_auditor import audit_audio_mix_quality

        audio_mix_qa = audit_audio_mix_quality(voice_wav, sfx_wav, bed_wav, mixed_wav=out_mp4)
        metrics["audio_mix_quality"] = audio_mix_qa
        if not audio_mix_qa.get("passed"):
            failures.extend(audio_mix_qa.get("errors") or ["Audio mix quality gate failed"])
    ep_bench_sheet = build_dir / "benchmarks" / "episode_benchmark_sheet.jpg"
    ep_bench_manifest = build_dir / "benchmarks" / "episode_benchmark_manifest.json"
    cover_preview_jpg = build_dir / "reel_cover_preview.jpg"
    thumb_offset_ms = (
        int(script["thumb_offset_ms"])
        if script.get("thumb_offset_ms") is not None
        else select_best_reel_cover_offset_ms(
            out_mp4,
            beat_timings_path=beat_timings_json,
            save_preview_jpg=cover_preview_jpg,
        )
    )
    report = {
        "episode_id": script["episode_id"],
        "title": title,
        "thumb_offset_ms": thumb_offset_ms,
        "reel_cover_preview": str(cover_preview_jpg) if cover_preview_jpg.exists() else None,
        "output_mp4": str(out_mp4),
        "qa_sheet": str(qa_sheet),
        "beat_sync_sheet": beat_sync["beat_sync_sheet"],
        "beat_sync_audit": beat_sync["beat_sync_audit"],
        "episode_benchmark_sheet": str(ep_bench_sheet) if ep_bench_sheet.exists() else None,
        "episode_benchmark_manifest": str(ep_bench_manifest) if ep_bench_manifest.exists() else None,
        "render_summary": render_summary,
        "surgical_rerender": surgical_rerender_meta,
        "remux_audio_only": bool(remux_audio_only),
        "audio_mix_quality": audio_mix_qa,
        "metrics": metrics,
        "qa_failures": failures,
        "status": "PASS" if not failures else "FAIL",
    }
    (build_dir / "qa_report.json").write_text(json.dumps(report, indent=2))

    if failures:
        update_inter_episode_handoff(
            script["episode_id"],
            title,
            "QA_FAIL",
            qa_metrics=metrics,
            issues=failures,
        )
        raise RuntimeError(f"QA Parity Gate FAILED: {failures}")

    update_inter_episode_handoff(
        script["episode_id"],
        title,
        "QA_PASS",
        qa_metrics=metrics,
        issues=[],
    )

    if prune_frames and episode_dir.resolve().name != "ep001_trieste_conical_window" and frames_dir.exists():
        if publish or force_prune_before_judge:
            report["pruned_frames"] = _prune_episode_frames_safe(episode_dir, frames_dir)
        else:
            print(
                "[prune_frames] Deferring raw PNG cleanup until post-judge --publish-only so surgical "
                "--rerender-frames stays instant (pass --force-prune-before-judge to delete now).",
                file=sys.stderr,
                flush=True,
            )

    record_episode(script["episode_id"], title, [str(episode_dir / "fact_check.md")], str(out_mp4))

    if publish or publish_dry_run:
        report["publish"] = publish_to_platforms(
            video_path=out_mp4,
            title=title,
            description=script.get("youtube_description", script.get("instagram_caption", title)),
            tags=script.get("tags"),
            ig_caption=script.get("instagram_caption", title),
            thumb_offset_ms=thumb_offset_ms,
            yt_privacy=yt_privacy,
            yt_account=yt_account,
            ig_account=ig_account,
            dry_run=publish_dry_run,
            force_now=force_publish_now,
        )
        if not publish_dry_run:
            (build_dir / "qa_report.json").write_text(json.dumps(report, indent=2))
            pubs = (report.get("publish") or {}).get("platforms") or {}
            yt_ok = bool((pubs.get("youtube") or {}).get("video_id")) or (pubs.get("youtube") or {}).get("status") == "queued_quota"
            ig_ok = bool((pubs.get("instagram") or {}).get("media_id"))
            is_scheduled = (report.get("publish") or {}).get("status") == "scheduled_for_window"
            if yt_ok and ig_ok and not is_scheduled:
                try:
                    report["archive"] = archive_episode_post_publish(
                        episode_dir,
                        script["episode_id"],
                        prune_local_scratch=True,
                    )
                except Exception as exc:
                    report["archive"] = {"archive_error": str(exc)[:300]}

    return report


def main():
    parser = argparse.ArgumentParser(description="Run Zack-style daily Blender Shorts factory")
    parser.add_argument("--episode-dir", type=Path, required=False)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--publish-only", action="store_true", help="Publish existing QA-approved master MP4")
    parser.add_argument("--publish-dry-run", action="store_true", help="Validate publish payloads without uploading")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--audio-only", action="store_true")
    parser.add_argument(
        "--render-backend",
        default=DEFAULT_RENDER_BACKEND,
        choices=["colab", "colab-only", "auto", "local"],
        help="Render backend: colab (default: cloud-first with automated Colab troubleshooting and local M2 fallback), colab-only (strict cloud-only, no local fallback), auto (speed heuristic + fallback), or local",
    )
    parser.add_argument(
        "--colab-gpu",
        default=DEFAULT_COLAB_GPU,
        choices=["L4", "T4", "G4", "A100", "auto"],
        help=f"Preferred Google Colab GPU accelerator (default {DEFAULT_COLAB_GPU}; auto-cascades L4->T4->G4->A100 if busy)",
    )
    parser.add_argument(
        "--colab-workers",
        type=int,
        default=DEFAULT_COLAB_WORKERS,
        help="Persistent Blender workers per Colab GPU (0 = auto: 3 on L4/G4/A100, 2 on T4)",
    )
    parser.add_argument(
        "--colab-runtimes",
        type=int,
        default=DEFAULT_COLAB_RUNTIMES,
        help=f"Number of parallel Google Colab GPU runtimes to shard across (1-2, default {DEFAULT_COLAB_RUNTIMES})",
    )
    parser.add_argument(
        "--hybrid-local",
        action="store_true",
        help="Co-render a speed-proportional tail share of frames locally on Mac M2 simultaneously with Colab GPU (zero extra cloud CU)",
    )
    parser.add_argument(
        "--render-workers",
        type=int,
        default=DEFAULT_RENDER_WORKERS,
        help=f"Parallel headless Blender worker processes (0 = engine/RAM-aware auto: 1 for Cycles on <=16GB macOS, 2 on 24GB+/Linux, 3 for EEVEE; default {DEFAULT_RENDER_WORKERS}; zero quality loss)",
    )
    parser.add_argument(
        "--png-compression",
        type=int,
        default=DEFAULT_PNG_COMPRESSION,
        help=f"Lossless PNG compression 0-100 (default {DEFAULT_PNG_COMPRESSION} = fast zlib level 1; 0 = uncompressed if disk allows)",
    )
    parser.add_argument(
        "--no-resume-render",
        action="store_true",
        help="Re-render all frames from scratch instead of resuming over valid existing 1080x1920 PNGs",
    )
    parser.add_argument(
        "--export-render-bundle",
        action="store_true",
        help="Compile packed scene_compiled.blend + standalone shard runner in build/render_bundle/ for multi-machine/GPU rendering",
    )
    parser.add_argument(
        "--shards",
        type=int,
        default=4,
        help="Number of frame shards to generate for --export-render-bundle (default 4)",
    )
    parser.add_argument(
        "--import-render-shards",
        type=Path,
        default=None,
        help="Validate and merge externally rendered shard PNGs from this directory into episodes/<slug>/frames/",
    )
    parser.add_argument(
        "--fetch-refs",
        action="store_true",
        help="Fetch style-filtered internet visual references into build/references/ and curate per-episode theme benchmarks",
    )
    parser.add_argument(
        "--force-refs",
        action="store_true",
        help="Force re-fetching internet references even if cached locally",
    )
    parser.add_argument(
        "--curate-benchmarks",
        action="store_true",
        help="Dynamically curate per-episode theme-matched Zack D. Films 1080x1920 benchmark frames into build/benchmarks/",
    )
    parser.add_argument(
        "--force-benchmarks",
        action="store_true",
        help="Force rebuilding per-episode benchmarks even if cached locally",
    )
    parser.add_argument(
        "--audit-refs",
        action="store_true",
        help="Validate reference_brief.json, per-episode benchmarks, Tactile Documentary Diorama style alignment, and anti-copy compliance",
    )
    parser.add_argument(
        "--queries-json",
        type=Path,
        default=None,
        help="Optional JSON file of curated extra reference URLs/queries for --fetch-refs",
    )
    parser.add_argument(
        "--harvest-assets",
        action="store_true",
        help="Auto-search and harvest commercial-safe 3D models/HDRIs/PBR maps from the internet for this episode's hero subjects",
    )
    parser.add_argument(
        "--render-lookdev",
        action="store_true",
        help="Render per-beat lookdev stills via the speed-first Colab/local router (routes to Mac only when Colab isn't faster)",
    )
    parser.add_argument(
        "--audit-lookdev",
        action="store_true",
        help="Composite captions onto per-beat lookdev stills (auto-rendering missing beats via speed-first router) and generate build/lookdev_beat_sheet.jpg",
    )
    parser.add_argument(
        "--prune-frames",
        action="store_true",
        help="Remove raw PNG frames after post-judge --publish-only (deferred on pre-judge renders unless --force-prune-before-judge is set)",
    )
    parser.add_argument(
        "--rerender-frames",
        type=str,
        default=None,
        help="Surgical re-render of specific 1-based frames/ranges only (e.g. '240-310' or '12,45-60'), reusing all other cached PNGs",
    )
    parser.add_argument(
        "--rerender-beats",
        type=str,
        default=None,
        help="Surgical re-render of specific beat IDs or 1-based beat indices (e.g. 'beat_3' or '3,4'), reusing all other cached PNGs",
    )
    parser.add_argument(
        "--remux-audio-only",
        action="store_true",
        help="Regenerate SFX/bed and remux audio onto existing *_master.mp4 (-c:v copy) in ~2s with zero Blender render",
    )
    parser.add_argument(
        "--force-prune-before-judge",
        action="store_true",
        help="Force immediate deletion of raw PNGs when --prune-frames is passed before final judge approval",
    )
    parser.add_argument(
        "--archive-and-clean",
        action="store_true",
        help="Archive episode artifacts to Google Drive, verify checksums, evict cache, and clean local scratch",
    )
    parser.add_argument(
        "--retry-pending-yt",
        action="store_true",
        help="Retry deferred YouTube uploads queued under daily quota guard before running",
    )
    parser.add_argument(
        "--publish-due",
        action="store_true",
        help="Drain any QA-approved episodes in state/publish_queue.json whose IST prime-time + >=20h slot has arrived",
    )
    parser.add_argument(
        "--force-publish-now",
        action="store_true",
        help="Bypass the IST prime-time / >=20h spacing scheduler and upload immediately",
    )
    parser.add_argument(
        "--list-unfinished",
        action="store_true",
        help="List all unpublished/unfinished episode folders oldest-first so incomplete work resumes first",
    )
    parser.add_argument("--yt-privacy", default="public", choices=["public", "unlisted", "private"])
    parser.add_argument("--yt-account", default=None, help="Composio YouTube account alias or word_id")
    parser.add_argument("--ig-account", default=None, help="Composio Instagram account alias or word_id")
    args = parser.parse_args()

    if args.list_unfinished:
        print(json.dumps(list_unfinished_episodes(), indent=2))
        return

    if args.episode_dir and args.audit_refs:
        ref_res = validate_episode_references(args.episode_dir, require_approved_brief=True)
        bench_res = validate_episode_benchmarks(args.episode_dir)
        combined = {
            "passed": bool(ref_res.get("passed")) and bool(bench_res.get("passed")),
            "reference_audit": ref_res,
            "benchmark_audit": bench_res,
        }
        print(json.dumps(combined, indent=2))
        if not combined["passed"]:
            raise SystemExit(2)
        return

    if args.episode_dir and args.harvest_assets and not args.fetch_refs:
        from pipeline.asset_harvester import harvest_assets_for_episode

        with acquire_factory_lock(mode="harvest_assets", episode_id=args.episode_dir.name, timeout_s=30.0):
            print(json.dumps({"harvested_3d_assets": harvest_assets_for_episode(args.episode_dir)}, indent=2))
        return

    if args.episode_dir and args.fetch_refs:
        from pipeline.asset_harvester import harvest_assets_for_episode

        with acquire_factory_lock(mode="fetch_refs", episode_id=args.episode_dir.name, timeout_s=30.0):
            extra_urls = None
            if args.queries_json and args.queries_json.exists():
                loaded = json.loads(args.queries_json.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    extra_urls = loaded
            ref_payload = fetch_episode_references(
                args.episode_dir,
                force=args.force_refs,
                extra_urls=extra_urls,
            )
            bench_payload = curate_episode_benchmark_suite(
                args.episode_dir,
                force=bool(args.force_refs or args.force_benchmarks),
            )
            try:
                assets_3d_payload = harvest_assets_for_episode(args.episode_dir)
            except Exception as exc:
                assets_3d_payload = {"warning": str(exc)}
            print(
                json.dumps(
                    {
                        "references": ref_payload,
                        "benchmarks": bench_payload,
                        "harvested_3d_assets": assets_3d_payload,
                    },
                    indent=2,
                )
            )
        return

    if args.episode_dir and args.curate_benchmarks:
        with acquire_factory_lock(mode="curate_benchmarks", episode_id=args.episode_dir.name, timeout_s=30.0):
            print(
                json.dumps(
                    {
                        "benchmarks": curate_episode_benchmark_suite(
                            args.episode_dir,
                            force=bool(args.force_benchmarks),
                        )
                    },
                    indent=2,
                )
            )
        return

    if args.episode_dir and args.export_render_bundle:
        with acquire_factory_lock(mode="export_render_bundle", episode_id=args.episode_dir.name, timeout_s=30.0):
            print(
                json.dumps(
                    {
                        "render_bundle": export_distributed_render_bundle(
                            args.episode_dir,
                            num_shards=args.shards,
                            png_compression=args.png_compression,
                        )
                    },
                    indent=2,
                )
            )
        return

    if args.episode_dir and args.import_render_shards is not None:
        with acquire_factory_lock(mode="import_render_shards", episode_id=args.episode_dir.name, timeout_s=30.0):
            imp = import_rendered_shards(args.episode_dir, args.import_render_shards)
            print(json.dumps({"import_shards": imp}, indent=2))
            if not imp.get("complete"):
                raise SystemExit(2)
        return

    if not args.episode_dir and not args.retry_pending_yt and not args.publish_due:
        parser.error("--episode-dir is required unless running --retry-pending-yt, --publish-due, or --list-unfinished standalone")

    with acquire_factory_lock(mode="run_daily"):
        out: dict = {}
        if args.retry_pending_yt:
            out["pending_yt_retry"] = retry_pending_youtube_uploads(account_selector=args.yt_account)
        if args.publish_due:
            from pipeline.uploaders.publish_daily import drain_scheduled_publish_queue

            out["scheduled_publish_drain"] = drain_scheduled_publish_queue(force_all=bool(args.force_publish_now))

        if args.episode_dir:
            if args.render_lookdev and not args.audit_lookdev:
                out["lookdev_render"] = render_lookdev_stills_smart(
                    episode_dir=args.episode_dir,
                    render_backend=args.render_backend,
                    colab_gpu=args.colab_gpu,
                    colab_workers=args.colab_workers,
                    local_workers=args.render_workers,
                    png_compression=args.png_compression,
                    force=bool(args.no_resume_render),
                )
            elif args.audit_lookdev:
                build_dir = args.episode_dir / "build"
                if not validate_episode_benchmarks(args.episode_dir).get("passed"):
                    curate_episode_benchmark_suite(args.episode_dir, force=bool(args.force_benchmarks))
                lookdev_dir = build_dir / "lookdev"
                if not lookdev_dir.exists() and (args.episode_dir / "preview_frames").exists():
                    lookdev_dir = args.episode_dir / "preview_frames"
                scene_cands = sorted(args.episode_dir.glob("scene_*.py"))
                lookdev_render_meta = None
                if scene_cands:
                    compile_meta = compile_episode_blend(
                        scene_py=scene_cands[0],
                        beat_timings_json=build_dir / "beat_timings.json",
                        png_compression=args.png_compression,
                    )
                    compiled_blend_p = Path(compile_meta["blend_path"])
                    scene_val = run_blender_scene_validation(
                        scene_cands[0],
                        build_dir / "beat_timings.json",
                        args.episode_dir / "script.json",
                        build_dir / "scene_validation.json",
                        compiled_blend=compiled_blend_p,
                    )
                    if args.render_lookdev or args.no_resume_render or not compile_meta.get("cached", False) or not (lookdev_dir.exists() and list(lookdev_dir.glob("beat_*.png"))):
                        lookdev_render_meta = render_lookdev_stills_smart(
                            episode_dir=args.episode_dir,
                            render_backend=args.render_backend,
                            colab_gpu=args.colab_gpu,
                            colab_workers=args.colab_workers,
                            local_workers=args.render_workers,
                            png_compression=args.png_compression,
                            compiled_blend=compiled_blend_p,
                            force=bool(args.no_resume_render or not compile_meta.get("cached", False)),
                        )
                        lookdev_dir = build_dir / "lookdev"
                else:
                    scene_val = {"skipped": "no scene_*.py found"}
                out["lookdev_audit"] = build_lookdev_beat_sheet(
                    lookdev_dir=lookdev_dir,
                    script_path=args.episode_dir / "script.json",
                    beat_timings_path=build_dir / "beat_timings.json",
                    out_dir=build_dir,
                    captions_png_dir=build_dir / "captions_png",
                    captions_ass_path=build_dir / "captions.ass",
                )
                out["lookdev_audit"]["scene_validation"] = scene_val
                if lookdev_render_meta is not None:
                    out["lookdev_audit"]["lookdev_render"] = lookdev_render_meta
            elif args.archive_and_clean and not (args.publish or args.publish_only or args.publish_dry_run or args.audio_only):
                script = json.loads((args.episode_dir / "script.json").read_text())
                out["archive"] = archive_episode_post_publish(
                    args.episode_dir,
                    script["episode_id"],
                    prune_local_scratch=True,
                )
            else:
                out["episode"] = build_and_publish_episode(
                    episode_dir=args.episode_dir,
                    publish=args.publish,
                    skip_render=args.skip_render,
                    audio_only=args.audio_only,
                    prune_frames=args.prune_frames,
                    yt_privacy=args.yt_privacy,
                    yt_account=args.yt_account,
                    ig_account=args.ig_account,
                    publish_dry_run=args.publish_dry_run,
                    publish_only=args.publish_only,
                    render_workers=args.render_workers,
                    png_compression=args.png_compression,
                    resume_render=not args.no_resume_render,
                    render_backend=args.render_backend,
                    colab_gpu=args.colab_gpu,
                    colab_workers=args.colab_workers,
                    colab_runtimes=args.colab_runtimes,
                    hybrid_local=args.hybrid_local,
                    force_publish_now=bool(args.force_publish_now),
                    rerender_frames=args.rerender_frames,
                    rerender_beats=args.rerender_beats,
                    remux_audio_only=bool(args.remux_audio_only),
                    force_prune_before_judge=bool(args.force_prune_before_judge),
                )
                if args.archive_and_clean and not args.publish_dry_run and not args.audio_only:
                    ep_out = out["episode"]
                    if "archive" not in ep_out:
                        pub_res = ep_out.get("publish") or {}
                        can_archive = True
                        if args.publish or args.publish_only:
                            pubs = pub_res.get("platforms") or {}
                            yt_ok = bool((pubs.get("youtube") or {}).get("video_id")) or (pubs.get("youtube") or {}).get("status") == "queued_quota"
                            ig_ok = bool((pubs.get("instagram") or {}).get("media_id"))
                            is_scheduled = pub_res.get("status") == "scheduled_for_window"
                            can_archive = bool(yt_ok and ig_ok and not is_scheduled)
                        if can_archive:
                            try:
                                ep_out["archive"] = archive_episode_post_publish(
                                    args.episode_dir,
                                    ep_out["episode_id"],
                                    prune_local_scratch=True,
                                )
                            except Exception as exc:
                                ep_out["archive"] = {"archive_error": str(exc)[:300]}
        print(json.dumps(out if args.retry_pending_yt or args.archive_and_clean else out.get("episode", out), indent=2))


if __name__ == "__main__":
    main()
