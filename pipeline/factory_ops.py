"""Zero-Token Deterministic Factory Operations, Context Compiler & Intelligent Agent Router.

Offloads every mundane, zero-judgment pipeline task to deterministic Python so LLM tokens
are spent strictly on creative authoring, multimodal parity judging, and strategic Council synthesis:
  1. `housekeeping`: 0-token YT quota retries + IST prime-time publish queue drain + Drive archival + disk check.
  2. `compile-brief`: pre-digests `latest_handoff.json` + AST-extracted `blender_lib` signatures into a
     <160-line `build/agent_brief.json` (~1.1k tokens vs ~35k tokens of re-reading 7 docs).
  3. `preflight`: runs deterministic audio/caption cadence, reference/benchmark, `.blend` compile,
     `scene_validator`, and `lookdev` checks, outputting exact `flash_lite`/`flash`/`pro` agent routing
     and blocking `pro` `zack-parity-judge` runs whenever math/framing/duration gates fail.
  4. `nightly-council-gate`: runs `--check-trigger` + `--build-bundle` + statistical cross-platform
     delta tables in pure Python (0 LLM tokens when `invoke_council == False`).
  5. `trim-tail`: lossless frame-reusing closing-hook trimmer (reuses rendered frames `1..f_last_start-1`,
     re-rendering ONLY the ~65 frames of a tightened `<=2.6s` closing curiosity stinger).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from pipeline.config import (
    CURATED_ASSETS_DIR,
    DAILY_REVIEWS_DIR,
    EPISODES_DIR,
    MIN_FREE_DISK_GB,
    PIPELINE_DIR,
    PUBLISH_SCHEDULE_SPEC,
    RENDER_SPEC,
    ROOT_DIR,
    STATE_DIR,
    TARGET_LUFS,
    VIDEO_FPS,
)
from pipeline.factory_lock import acquire_factory_lock, read_lock_status
from pipeline.video_composer import assert_disk_headroom

IST = ZoneInfo("Asia/Kolkata")


def _extract_blender_lib_api_index() -> dict[str, list[str]]:
    """Extract compact `def func(args)` signatures from `pipeline/blender_lib/*.py` via Python AST."""
    lib_dir = PIPELINE_DIR / "blender_lib"
    index: dict[str, list[str]] = {}
    if not lib_dir.exists():
        return index
    for py_p in sorted(lib_dir.glob("*.py")):
        if py_p.name.startswith("_"):
            continue
        sigs: list[str] = []
        try:
            tree = ast.parse(py_p.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                    args_str = ", ".join(a.arg for a in node.args.args[:6])
                    if len(node.args.args) > 6:
                        args_str += ", ..."
                    sigs.append(f"{node.name}({args_str})")
        except Exception:
            continue
        if sigs:
            index[f"pipeline.blender_lib.{py_p.stem}"] = sigs
    return index


def compile_compact_agent_brief(episode_dir: Path) -> dict:
    """Build a ~1.1k-token `build/agent_brief.json` replacing ~35k tokens of repeated doc reads."""
    build_dir = episode_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    handoff_p = DAILY_REVIEWS_DIR / "latest_handoff.json"
    handoff = json.loads(handoff_p.read_text(encoding="utf-8")) if handoff_p.exists() else {}

    script_p = episode_dir / "script.json"
    script = json.loads(script_p.read_text(encoding="utf-8")) if script_p.exists() else {}

    manifest_p = CURATED_ASSETS_DIR / "manifest.json"
    asset_manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    matched_3d_p = build_dir / "matched_3d_assets.json"
    matched_3d = json.loads(matched_3d_p.read_text(encoding="utf-8")) if matched_3d_p.exists() else {}

    brief = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "episode_id": script.get("episode_id", episode_dir.name),
        "title": script.get("title", ""),
        "handoff_date_ist": handoff.get("date_ist"),
        "mandatory_upgrades": (handoff.get("mandatory_upgrades") or [])[:6],
        "inter_episode_guardrails": (handoff.get("inter_episode_guardrails") or [])[-8:],
        "hard_gates": {
            "render_engine": RENDER_SPEC["engine"],
            "cycles_samples": RENDER_SPEC.get("cycles_samples", 64),
            "topic_originality": "Zero overdone ChatGPT trivia clichés (no soda can bottoms, padlock holes, tape measure hooks, pen cap holes, etc.)",
            "premise_in_first_2s": "Establish the exact visual mystery named in the title in 0.0-2.0s (never bury the premise until 00:12)",
            "target_duration_s": "26.5..30.5s sweet spot (68..98 words; hard cap 24.5..32.0s on ep008+)",
            "ig_caption_above_fold": "Single <= 55-char curiosity/debate hook on line 1 before blank line ('\\n\\n'), zero '#' on line 1",
            "ending_craft": "Crisp physical payoff or seamless rewatch loop back into Beat 0 (5-17 words, <=3.8s) — ZERO spoken 'Guess in the comments' bait",
            "multi_environment_variety": "Require >= 2 script-motivated `build_beat_environment_set(...)` 3D worlds + lighting moods per episode; camera_backdrop_color=None (match environments strictly to the script; never force unrelated rooms or repeat one oak table / flat baby-blue wall)",
            "continuity_and_literal_physics": "Lock hero object color/brand/chronology across beats; raw metal in presses; rigid `make_literal_force_vectors` aligned to narrated direction; `make_clean_3d_callout_badge` + `build_physical_scale_comparator` instead of tiny desktop gauges; clothed forearm sleeves & verified contact",
            "voice_and_asr": "Full-precision Kokoro-82M-bf16 studio deadpan voice (95..185 Hz median, 42..145 Hz span, <=0.16s tight breath cuts, zero >0.36s dead air, 100% unreconciled Whisper word-for-word match)",
            "intra_beat_audio_visual_sfx_sync": "Every 3D impact, rebound/launch, pour/flow, force-vector/badge pop-in, and final stop MUST align within <=0.25s (<=8 frames) of its spoken Whisper word timestamp & Foley SFX transient; zero frozen objects during active verbs; zero ghost SFX",
            "target_lufs": TARGET_LUFS,
            "publish_schedule_ist": PUBLISH_SCHEDULE_SPEC,
        },
        "curated_asset_library": {
            "episode_matched_3d_assets": matched_3d.get("matched_assets", []),
            "hdris": sorted((asset_manifest.get("hdris") or {}).keys()),
            "scanned_pbr_materials": sorted((asset_manifest.get("pbr_materials") or {}).keys()),
            "models_3d": {
                aid: {"bbox_m": m.get("bbox_m"), "parts": m.get("mesh_parts"), "provider": m.get("provider")}
                for aid, m in (asset_manifest.get("assets") or {}).items()
            },
            "on_demand_harvester_cli": ".venv/bin/python -m pipeline.asset_harvester search --query '<noun>' | fetch --provider <p> --id <id>",
        },
        "blender_lib_public_api": _extract_blender_lib_api_index(),
        "token_routing_tiers": {
            "tier_0_python": "factory_ops (housekeeping, compile-brief, preflight, nightly-council-gate, trim-tail)",
            "tier_1_flash_lite": "zack-script-audio-fixer (word budget, <=2.6s closing hook, pauses, SFX, IG first-line hook)",
            "tier_2_flash": "zack-asset-sculptor & zack-scene-camerawork (localized shader/UV-PBR/camera/sim_fx fixes)",
            "tier_3_pro": "zack-parity-judge (invoked ONLY after factory_ops preflight returns passed=True)",
        },
    }
    timings_p = build_dir / "beat_timings.json"
    timings = json.loads(timings_p.read_text(encoding="utf-8")) if timings_p.exists() else {}
    whisper_p = build_dir / "whisper" / "narration.json"
    whisper_data = json.loads(whisper_p.read_text(encoding="utf-8")) if whisper_p.exists() else {}
    raw_words: list[dict] = []
    for seg in whisper_data.get("segments") or []:
        raw_words.extend(seg.get("words") or [])
    fps_sync = float(timings.get("fps") or 30.0)
    sync_timeline: list[dict] = []
    beat_spans = timings.get("beat_spans") or []
    for bi, b_meta in enumerate(script.get("beats") or []):
        bid = b_meta.get("id")
        b_sp = beat_spans[bi] if bi < len(beat_spans) else {}
        t0 = float(b_sp.get("start_s", 0.0))
        t1 = float(b_sp.get("end_s", 0.0))
        b_words = [
            [str(w.get("word", "")).strip(), round(float(w.get("start", 0.0)), 3), int(round(float(w.get("start", 0.0)) * fps_sync)) + 1]
            for w in raw_words
            if float(w.get("end", 0.0)) >= t0 - 0.05 and float(w.get("start", 0.0)) <= t1 + 0.05
        ]
        b_sfx: list[dict] = []
        for sx in b_meta.get("sfx") or []:
            if "at_word" in sx:
                kw = str(sx["at_word"])
                kf = timings.get("snap_frame" if kw == "snapped" else f"{kw}_frame")
                ts = round((int(kf) - 1) / fps_sync + float(sx.get("lead_s", -0.045)), 3) if kf else None
                b_sfx.append({"type": sx.get("type"), "at_word": kw, "target_s": ts, "target_frame": int(kf) if kf else None})
            else:
                ts = round(t0 + float(sx.get("offset_s", 0.0)), 3)
                b_sfx.append({"type": sx.get("type"), "target_s": ts, "target_frame": int(round(ts * fps_sync)) + 1})
        sync_timeline.append({"beat_id": bid, "start_s": round(t0, 3), "end_s": round(t1, 3), "words": b_words, "sfx": b_sfx})
    brief["word_and_sfx_sync_timeline"] = sync_timeline

    out_p = build_dir / "agent_brief.json"
    out_p.write_text(json.dumps(brief, indent=2), encoding="utf-8")

    # Emit 4 lean role-scoped briefs so subagents never burn tokens on irrelevant APIs or raw source code
    api_idx = brief["blender_lib_public_api"]
    asset_api = {
        k: v for k, v in api_idx.items()
        if any(k.endswith(s) for s in (".materials", ".uv_pbr", ".asset_library", ".props_craft", ".geometry"))
    }
    scene_api = {
        k: v for k, v in api_idx.items()
        if any(k.endswith(s) for s in (".camera_rig", ".stage", ".physics_engine", ".sim_fx", ".episode_runtime"))
    }

    brief_script_audio = {
        "episode_id": brief["episode_id"],
        "title": brief["title"],
        "hard_gates": {
            k: brief["hard_gates"][k]
            for k in ("topic_originality", "premise_in_first_2s", "target_duration_s", "ig_caption_above_fold", "ending_craft", "voice_and_asr", "target_lufs")
            if k in brief["hard_gates"]
        },
        "word_and_sfx_sync_timeline": sync_timeline,
    }
    p_script_audio = build_dir / "brief_script_audio.json"
    p_script_audio.write_text(json.dumps(brief_script_audio, indent=2), encoding="utf-8")

    brief_assets_shaders = {
        "episode_id": brief["episode_id"],
        "title": brief["title"],
        "hard_gates": {
            k: brief["hard_gates"][k]
            for k in ("render_engine", "continuity_and_literal_physics")
            if k in brief["hard_gates"]
        },
        "curated_asset_library": {
            "episode_matched_3d_assets": brief["curated_asset_library"]["episode_matched_3d_assets"],
            "hdris": brief["curated_asset_library"]["hdris"],
            "scanned_pbr_materials": brief["curated_asset_library"]["scanned_pbr_materials"],
            "on_demand_harvester_cli": brief["curated_asset_library"]["on_demand_harvester_cli"],
        },
        "blender_lib_api": asset_api,
    }
    p_assets_shaders = build_dir / "brief_assets_shaders.json"
    p_assets_shaders.write_text(json.dumps(brief_assets_shaders, indent=2), encoding="utf-8")

    brief_scene_camerawork = {
        "episode_id": brief["episode_id"],
        "title": brief["title"],
        "hard_gates": {
            k: brief["hard_gates"][k]
            for k in ("render_engine", "multi_environment_variety", "continuity_and_literal_physics", "intra_beat_audio_visual_sfx_sync")
            if k in brief["hard_gates"]
        },
        "blender_lib_api": scene_api,
        "beat_spans": [
            {"beat_id": st["beat_id"], "start_s": st["start_s"], "end_s": st["end_s"], "sfx": st["sfx"]}
            for st in sync_timeline
        ],
    }
    p_scene_camerawork = build_dir / "brief_scene_camerawork.json"
    p_scene_camerawork.write_text(json.dumps(brief_scene_camerawork, indent=2), encoding="utf-8")

    def _read_json_safe(path: Path) -> dict:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    sv = _read_json_safe(build_dir / "scene_validation.json")
    ld = _read_json_safe(build_dir / "lookdev_beat_audit.json")
    qa = _read_json_safe(build_dir / "qa_report.json")
    qa_m = qa.get("metrics") or {}
    judge_packet = {
        "episode_id": brief["episode_id"],
        "title": brief["title"],
        "beats": [
            {
                "id": b.get("id"),
                "text": b.get("text"),
                "environment": (b.get("visual_spec") or {}).get("environment"),
                "hero_subjects": (b.get("visual_spec") or {}).get("hero_subjects"),
                "hero_action": (b.get("visual_spec") or {}).get("hero_action"),
            }
            for b in (script.get("beats") or [])
        ],
        "deterministic_checks": {
            "scene_validation_passed": sv.get("passed"),
            "scene_validation_failures": (sv.get("critical_failures") or [])[:10],
            "shot_cuts": sv.get("shot_cuts") or [],
            "animation_event_summary": (sv.get("animation_event_summary") or [])[:50],
            "lookdev_audit_passed": ld.get("passed"),
            "lookdev_failures": (ld.get("visual_failures") or [])[:10],
            "qa_status": qa.get("status"),
            "qa_failures": (qa.get("qa_failures") or [])[:15],
            "audio_mix_passed": (qa.get("audio_mix_quality") or {}).get("passed"),
            "audio_mix_errors": (qa.get("audio_mix_quality") or {}).get("errors") or [],
            "audio_telemetry": {
                "lufs": qa_m.get("lufs"),
                "lra": qa_m.get("lra"),
                "peak_dbfs": qa_m.get("peak_dbfs"),
                "voice_prosody": qa_m.get("voice_prosody"),
                "mix_metrics": (qa.get("audio_mix_quality") or {}).get("metrics"),
            },
            "intra_beat_sync": qa_m.get("intra_beat_sync"),
            "flicker_scan": qa_m.get("flicker_scan"),
            "final_mp4_whisper": {
                k: (qa_m.get("final_mp4_whisper") or {}).get(k)
                for k in ("passed", "word_count", "mean_word_prob", "max_inter_word_gap_s", "errors")
            } if qa_m.get("final_mp4_whisper") else None,
        },
        "word_and_sfx_sync_timeline": sync_timeline,
        "visual_artifacts": {
            k: str(build_dir / v)
            for k, v in (
                ("lookdev_beat_sheet", "lookdev_beat_sheet.jpg"),
                ("asset_sheet", "asset_sheet.jpg"),
                ("motion_preview_sheet", "motion_preview_sheet.jpg"),
                ("qa_sheet", "qa_sheet.jpg"),
                ("beat_sync_sheet", "beat_sync_sheet.jpg"),
                ("sfx_triad_sheet", "sfx_triad_sheet.jpg"),
            )
            if (build_dir / v).exists()
        },
    }
    p_judge_packet = build_dir / "judge_packet.json"
    p_judge_packet.write_text(json.dumps(judge_packet, indent=2), encoding="utf-8")

    return {
        "agent_brief": str(out_p),
        "approx_tokens": len(json.dumps(brief)) // 4,
        "role_briefs": {
            "brief_script_audio": {"path": str(p_script_audio), "approx_tokens": len(json.dumps(brief_script_audio)) // 4},
            "brief_assets_shaders": {"path": str(p_assets_shaders), "approx_tokens": len(json.dumps(brief_assets_shaders)) // 4},
            "brief_scene_camerawork": {"path": str(p_scene_camerawork), "approx_tokens": len(json.dumps(brief_scene_camerawork)) // 4},
            "judge_packet": {"path": str(p_judge_packet), "approx_tokens": len(json.dumps(judge_packet)) // 4},
        },
    }


def _atomic_write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def normalize_script_mechanical(episode_dir: Path) -> dict:
    """Deterministically normalize pauses, whitespace, IG fold length, and SFX at_word stems (0 LLM tokens)."""
    from pipeline.topic_engine import _stem
    from pipeline.uploaders.instagram_upload import _normalize_ig_caption

    episode_dir = Path(episode_dir)
    script_p = episode_dir / "script.json"
    if not script_p.exists():
        return {"modified": False, "changes": [], "error": "missing script.json"}

    script = json.loads(script_p.read_text(encoding="utf-8"))
    changes: list[str] = []

    ig_cap = script.get("instagram_caption")
    if isinstance(ig_cap, str) and ig_cap.strip():
        first_line = ig_cap.splitlines()[0].strip()
        if len(first_line) > 55:
            norm_ig = _normalize_ig_caption(ig_cap)
            if norm_ig != ig_cap:
                script["instagram_caption"] = norm_ig
                changes.append(f"normalized instagram_caption first line ({len(first_line)} -> {len(norm_ig.splitlines()[0])} chars)")

    for bi, b in enumerate(script.get("beats") or []):
        bid = str(b.get("id") or f"beat_{bi + 1}")
        raw_txt = b.get("text")
        if isinstance(raw_txt, str):
            cleaned_txt = re.sub(r"\s+", " ", raw_txt).strip()
            if cleaned_txt != raw_txt:
                b["text"] = cleaned_txt
                changes.append(f"{bid}: normalized text whitespace")

        if "pause_after_s" in b and b["pause_after_s"] is not None:
            try:
                p_val = float(b["pause_after_s"])
                p_clamped = round(max(0.04, min(0.14, p_val)), 3)
                if abs(p_clamped - p_val) > 1e-6:
                    b["pause_after_s"] = p_clamped
                    changes.append(f"{bid}: clamped pause_after_s {p_val} -> {p_clamped}")
            except (TypeError, ValueError):
                pass

        beat_tokens = [re.sub(r"[^a-z0-9]", "", t.lower()) for t in str(b.get("text") or "").split()]
        beat_tokens = [t for t in beat_tokens if t]
        for sx in b.get("sfx") or []:
            if "at_word" not in sx or not beat_tokens:
                continue
            aw_raw = str(sx["at_word"]).strip()
            aw_clean = re.sub(r"[^a-z0-9]", "", aw_raw.lower())
            if not aw_clean or aw_clean in beat_tokens:
                continue
            aw_stem = _stem(aw_clean)
            matched_tok = next(
                (bt for bt in beat_tokens if _stem(bt) == aw_stem or bt.startswith(aw_clean) or aw_clean.startswith(bt)),
                None,
            )
            if matched_tok and matched_tok != aw_raw:
                sx["at_word"] = matched_tok
                changes.append(f"{bid}: snapped sfx at_word '{aw_raw}' -> '{matched_tok}'")

    if changes:
        _atomic_write_json(script_p, script)
    return {"modified": bool(changes), "changes": changes}


def prep_episode_deterministic(
    episode_dir: Path,
    force_audio: bool = False,
    scaffold: bool = True,
) -> dict:
    """Single 0-token Python command prepping audio, Whisper timing, refs, benchmarks, briefs, and scaffold."""
    from pipeline.benchmark_curator import curate_episode_benchmark_suite, validate_episode_benchmarks
    from pipeline.config import VENV_PYTHON
    from pipeline.episode_scaffold import scaffold_episode_files
    from pipeline.reference_engine import fetch_episode_references, validate_episode_references

    episode_dir = Path(episode_dir)
    build_dir = episode_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    py = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable

    norm_res = normalize_script_mechanical(episode_dir)
    audio_err: str | None = None
    if force_audio or not (build_dir / "beat_timings.json").exists() or not (build_dir / "narration.wav").exists():
        res = subprocess.run(
            [py, str(ROOT_DIR / "run_daily.py"), "--episode-dir", str(episode_dir), "--audio-only"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=240,
        )
        if res.returncode != 0:
            audio_err = (res.stderr or res.stdout or "")[-600:].strip()

    audio_gate = run_audio_script_cadence_gate(episode_dir)
    refs_passed = False
    try:
        if not (episode_dir / "reference_brief.json").exists() or not validate_episode_references(episode_dir).get("passed"):
            fetch_episode_references(episode_dir, force=False)
        refs_passed = bool(validate_episode_references(episode_dir).get("passed"))
    except Exception as exc:
        refs_passed = False
        audio_gate.setdefault("warnings", []).append(f"references: {exc}")

    bench_passed = False
    try:
        if not validate_episode_benchmarks(episode_dir).get("passed"):
            curate_episode_benchmark_suite(episode_dir, force=False)
        bench_passed = bool(validate_episode_benchmarks(episode_dir).get("passed"))
    except Exception as exc:
        bench_passed = False
        audio_gate.setdefault("warnings", []).append(f"benchmarks: {exc}")

    briefs = compile_compact_agent_brief(episode_dir)
    scaff = scaffold_episode_files(episode_dir, force=False) if scaffold else {"skipped": "disabled"}

    ok_audio = bool(audio_gate.get("passed")) and audio_err is None
    return {
        "next_action": "READY_FOR_CREATIVE_SCENE" if ok_audio else "FIX_SCRIPT_AUDIO",
        "normalize_script": norm_res,
        "audio_error": audio_err,
        "audio_gate": audio_gate,
        "references_passed": refs_passed,
        "benchmarks_passed": bench_passed,
        "briefs": briefs,
        "scaffold": scaff,
    }


def produce_episode_deterministic(
    episode_dir: Path,
    render_backend: str = "colab",
    hybrid_local: bool = False,
) -> dict:
    """Single 0-token command running resume-render + master + QA + flicker + final-MP4 Whisper + refreshed judge_packet."""
    from pipeline.config import VENV_PYTHON

    episode_dir = Path(episode_dir)
    build_dir = episode_dir / "build"
    py = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    cmd = [
        py,
        str(ROOT_DIR / "run_daily.py"),
        "--episode-dir",
        str(episode_dir),
        "--resume-render",
        "--render-backend",
        str(render_backend),
    ]
    if hybrid_local:
        cmd.append("--hybrid-local")
    res = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True, timeout=7200)
    briefs = compile_compact_agent_brief(episode_dir)
    qa_p = build_dir / "qa_report.json"
    qa = json.loads(qa_p.read_text(encoding="utf-8")) if qa_p.exists() else {}
    return {
        "returncode": res.returncode,
        "status": qa.get("status") or ("PASS" if res.returncode == 0 else "FAIL"),
        "qa_failures": qa.get("qa_failures") or ([] if res.returncode == 0 else [(res.stderr or res.stdout)[-500:].strip()]),
        "output_mp4": qa.get("output_mp4"),
        "judge_packet": briefs["role_briefs"]["judge_packet"]["path"],
    }


def run_audio_script_cadence_gate(episode_dir: Path) -> dict:
    """Deterministic pre-Blender gate catching Dual-Engine YT+IG script/audio/prosody/pause defects in <0.3s (0 LLM tokens)."""
    from pipeline.qa_auditor import measure_narration_prosody
    from pipeline.topic_engine import PRE_SWEETSPOT_DURATION_EPISODES, validate_dual_platform_script

    script_p = episode_dir / "script.json"
    if not script_p.exists():
        return {"passed": False, "errors": ["Missing script.json"], "warnings": []}

    script = json.loads(script_p.read_text(encoding="utf-8"))
    ep_id = str(script.get("episode_id") or "").strip()
    timings_p = episode_dir / "build" / "beat_timings.json"
    voice_p = episode_dir / "build" / "narration.wav"
    timings = json.loads(timings_p.read_text(encoding="utf-8")) if timings_p.exists() else None
    dp = validate_dual_platform_script(script, beat_timings=timings, episode_dir=episode_dir)
    errors = list(dp.get("errors") or [])
    warnings = list(dp.get("warnings") or [])

    if timings:
        total_dur = float(timings.get("total_frames", 0)) / float(timings.get("fps", VIDEO_FPS))
        if not (24.0 <= total_dur <= 46.0):
            errors.append(f"Audio duration {total_dur:.2f}s outside 24..46s window")
        asr_rep = timings.get("whisper_articulation_audit") or {}
        if asr_rep and not asr_rep.get("passed", True) and ep_id not in PRE_SWEETSPOT_DURATION_EPISODES:
            errors.extend(asr_rep.get("errors") or [])

    prosody: dict = {}
    if voice_p.exists():
        prosody = (timings or {}).get("voice_prosody") or measure_narration_prosody(voice_p)
        if prosody:
            p_issues: list[str] = []
            span_hz = float(prosody.get("f0_span_hz", 0.0))
            med_hz = float(prosody.get("f0_median_hz", 0.0))
            max_p = max(prosody.get("pause_durations_s") or [0.0])
            if span_hz < 42.0:
                p_issues.append(f"Monotone voice F0 span {span_hz} Hz (<42 Hz minimum)")
            if span_hz > 145.0:
                p_issues.append(f"Synthetic pitch-spike voice F0 span {span_hz} Hz (>145 Hz ceiling)")
            if not (95.0 <= med_hz <= 185.0):
                p_issues.append(f"Off-register F0 median {med_hz} Hz (target 95..185 Hz deadpan human register)")
            if max_p > 0.30:
                p_issues.append(f"Dead-air acoustic pause {max_p:.2f}s exceeds 0.30s max")
            if ep_id and ep_id not in PRE_SWEETSPOT_DURATION_EPISODES:
                errors.extend(p_issues)
            else:
                warnings.extend(p_issues)

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "total_words": dp.get("total_words", 0),
        "ig_first_line_len": dp.get("ig_first_line_len", 0),
        "opening_human_anchors": dp.get("opening_human_anchors", []),
        "voice_prosody": prosody,
    }


def run_deterministic_preflight(
    episode_dir: Path,
    skip_lookdev_render: bool = False,
    render_backend: str | None = None,
    motion_preview: bool = False,
) -> dict:
    """Run all 0-token deterministic gates and emit an exact subagent/model routing decision."""
    from pipeline.benchmark_curator import curate_episode_benchmark_suite, validate_episode_benchmarks
    from pipeline.qa_auditor import build_lookdev_beat_sheet
    from pipeline.reference_engine import validate_episode_references
    from pipeline.render_engine import compile_episode_blend, render_lookdev_stills_smart
    from pipeline.scene_validator import run_blender_scene_validation

    compile_compact_agent_brief(episode_dir)
    audio_gate = run_audio_script_cadence_gate(episode_dir)
    buckets: dict[str, list[str]] = {"script_audio": [], "assets_shaders": [], "scene_camerawork": []}
    if not audio_gate["passed"]:
        buckets["script_audio"].extend(audio_gate["errors"])

    ref_audit = validate_episode_references(episode_dir, require_approved_brief=True)
    if not ref_audit.get("passed"):
        buckets["assets_shaders"].extend(ref_audit.get("errors") or ["reference_brief_not_approved"])

    bench_audit = validate_episode_benchmarks(episode_dir)
    if not bench_audit.get("passed"):
        curate_episode_benchmark_suite(episode_dir, force=False)

    build_dir = episode_dir / "build"
    scene_cands = sorted(episode_dir.glob("scene_*.py"))
    if not scene_cands:
        buckets["scene_camerawork"].append("missing scene_*.py")
    if not (build_dir / "beat_timings.json").exists():
        buckets["script_audio"].append("missing build/beat_timings.json")
    scene_val: dict = {"passed": False}
    lookdev_audit: dict = {"passed": False}

    if scene_cands and (build_dir / "beat_timings.json").exists() and not buckets["script_audio"]:
        try:
            with acquire_factory_lock(mode="preflight_lookdev", episode_id=episode_dir.name, timeout_s=30.0):
                cmeta = compile_episode_blend(scene_py=scene_cands[0], beat_timings_json=build_dir / "beat_timings.json")
                blend_p = Path(cmeta["blend_path"])
                try:
                    scene_val = run_blender_scene_validation(
                        scene_cands[0],
                        build_dir / "beat_timings.json",
                        episode_dir / "script.json",
                        build_dir / "scene_validation.json",
                        compiled_blend=blend_p,
                    )
                except Exception as exc:
                    sv_json = build_dir / "scene_validation.json"
                    scene_val = json.loads(sv_json.read_text(encoding="utf-8")) if sv_json.exists() else {"passed": False, "critical_failures": [str(exc)]}
                    for cf in scene_val.get("critical_failures") or [str(exc)]:
                        low = cf.lower()
                        if any(k in low for k in ("proxy", "emissive", "submarine", "anti-copy", "reference")):
                            buckets["assets_shaders"].append(cf)
                        else:
                            buckets["scene_camerawork"].append(cf)

                if scene_val.get("passed"):
                    if not skip_lookdev_render:
                        ld_kw = {
                            "episode_dir": episode_dir,
                            "compiled_blend": blend_p,
                            "force": not cmeta.get("cached", False),
                        }
                        if render_backend:
                            ld_kw["render_backend"] = render_backend
                        render_lookdev_stills_smart(**ld_kw)
                        lookdev_audit = build_lookdev_beat_sheet(
                            lookdev_dir=build_dir / "lookdev",
                            script_path=episode_dir / "script.json",
                            beat_timings_path=build_dir / "beat_timings.json",
                            out_dir=build_dir,
                            captions_png_dir=build_dir / "captions_png",
                            captions_ass_path=build_dir / "captions.ass",
                        )
                    else:
                        lookdev_audit = build_lookdev_beat_sheet(
                            lookdev_dir=build_dir / "lookdev",
                            script_path=episode_dir / "script.json",
                            beat_timings_path=build_dir / "beat_timings.json",
                            out_dir=build_dir,
                            captions_png_dir=build_dir / "captions_png",
                            captions_ass_path=build_dir / "captions.ass",
                            require_all_beats=False,
                            require_visual_sanity=False,
                        )
                    for vf in lookdev_audit.get("visual_failures") or []:
                        buckets["scene_camerawork"].append(vf)
                    if motion_preview:
                        from pipeline.render_engine import render_workbench_motion_preview

                        mp_audit = render_workbench_motion_preview(
                            compiled_blend=blend_p,
                            beat_timings_json=build_dir / "beat_timings.json",
                            out_dir=build_dir,
                        )
                        if not mp_audit.get("passed"):
                            for an in (mp_audit.get("anomalies") or [])[:6]:
                                buckets["scene_camerawork"].append(
                                    f"Workbench Motion Preview: {an.get('kind')} at f{an.get('frame')} ({an.get('time_s')}s)"
                                )
        except Exception as exc:
            buckets["scene_camerawork"].append(str(exc))

    active_buckets = {k: v for k, v in buckets.items() if v}
    all_passed = len(active_buckets) == 0 and bool(scene_val.get("passed")) and bool(lookdev_audit.get("passed"))

    # Track consecutive deterministic failure count to decide flash vs pro escalation
    state_p = build_dir / "preflight_routing_state.json"
    prev_fails = 0
    if state_p.exists():
        try:
            prev_fails = int(json.loads(state_p.read_text(encoding="utf-8")).get("consecutive_failures", 0))
        except Exception:
            prev_fails = 0
    cur_fails = 0 if all_passed else (prev_fails + 1)

    dispatches: list[dict] = []
    if all_passed:
        next_action = "INVOKE_PRO_JUDGE"
        dispatches.append({"agent": "zack-parity-judge", "model": "pro", "reason": "All deterministic gates passed"})
    else:
        next_action = "DISPATCH_SCOPED_FIXERS_NO_PRO_JUDGE"
        if "script_audio" in active_buckets:
            dispatches.append({"agent": "zack-script-audio-fixer", "model": "flash_lite", "issues": active_buckets["script_audio"]})
        fix_model = "pro" if cur_fails >= 3 else "flash"
        if "assets_shaders" in active_buckets:
            dispatches.append({"agent": "zack-asset-sculptor", "model": fix_model, "issues": active_buckets["assets_shaders"]})
        if "scene_camerawork" in active_buckets:
            dispatches.append({"agent": "zack-scene-camerawork", "model": fix_model, "issues": active_buckets["scene_camerawork"]})

    out = {
        "passed": all_passed,
        "consecutive_failures": cur_fails,
        "next_action": next_action,
        "dispatches": dispatches,
        "buckets": active_buckets,
    }
    state_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_housekeeping() -> dict:
    """Zero-LLM background maintenance: disk check, YT quota retries, & IST prime-time publish drain."""
    try:
        with acquire_factory_lock(mode="housekeeping", timeout_s=0.0):
            from pipeline.upgrade_engine import retry_pending_youtube_uploads
            from pipeline.uploaders.publish_daily import drain_scheduled_publish_queue

            free_gb = assert_disk_headroom(ROOT_DIR, min_free_gb=0.5)
            yt_retries = retry_pending_youtube_uploads()
            pub_drained = drain_scheduled_publish_queue(force_all=False)
            return {
                "status": "ok",
                "checked_utc": datetime.now(timezone.utc).isoformat(),
                "free_disk_gb": round(free_gb, 2),
                "below_render_floor_warning": free_gb < MIN_FREE_DISK_GB,
                "yt_quota_retries": yt_retries,
                "scheduled_publishes": pub_drained,
            }
    except RuntimeError:
        return {"status": "skipped_lock_busy", "lock": read_lock_status()}


def run_nightly_council_gate(date_str: str | None = None) -> dict:
    """Zero-LLM nightly pre-gate: evaluates council trigger and pre-computes statistical deltas if triggered."""
    from pipeline.daily_review_bundle import build_evening_review_bundle, evaluate_council_trigger

    gate = evaluate_council_trigger(date_str=date_str, days_window=14)
    if not gate.get("invoke_council"):
        return {"invoke_council": False, "gate": gate, "llm_seats_needed": 0}

    bundle = build_evening_review_bundle(date_str=gate["date_ist"], days_window=14)
    # Pre-compute exact cross-platform ratios & survivor retention so 3-seat Argon Council spends 0 tokens on math
    rows = []
    for ep in bundle.get("episodes") or []:
        tel = ep.get("telemetry") or {}
        yt_pub = tel.get("youtube") or {}
        ig_m = ((tel.get("instagram") or {}).get("metrics")) or {}
        dur = float((ep.get("video_audio_probe") or {}).get("duration_s") or yt_pub.get("duration") or 32.0)
        yt_v = int(yt_pub.get("view_count") or 0)
        ig_v = int(ig_m.get("views") or 0)
        ig_reach = int(ig_m.get("reach") or 0)
        ig_skip = float(ig_m.get("reels_skip_rate") or 0.0)
        ig_avg_s = float(ig_m.get("ig_reels_avg_watch_time") or 0.0) / 1000.0
        stayed_frac = max(0.05, 1.0 - ig_skip / 100.0)
        survivor_s = max(0.0, (ig_avg_s - 1.5 * (ig_skip / 100.0)) / stayed_frac)
        rows.append(
            {
                "episode_id": ep["episode_id"],
                "title": ep.get("title"),
                "upload_utc": ep.get("upload_timestamp_utc"),
                "duration_s": round(dur, 2),
                "yt_views": yt_v,
                "yt_likes": int(yt_pub.get("like_count") or 0),
                "ig_views": ig_v,
                "ig_reach": ig_reach,
                "ig_3s_skip_pct": round(ig_skip, 2),
                "ig_avg_watch_s": round(ig_avg_s, 2),
                "ig_watch_pct_of_dur": round((ig_avg_s / max(1.0, dur)) * 100.0, 1),
                "ig_survivor_watch_pct": round((survivor_s / max(1.0, dur)) * 100.0, 1),
                "ig_shares": int(ig_m.get("shares") or 0),
                "yt_to_ig_view_ratio": round(yt_v / max(1, ig_v), 2),
            }
        )
    digest_p = DAILY_REVIEWS_DIR / gate["date_ist"] / "precomputed_council_digest.json"
    digest_p.write_text(json.dumps({"date_ist": gate["date_ist"], "episodes": rows}, indent=2), encoding="utf-8")
    return {
        "invoke_council": True,
        "date_ist": gate["date_ist"],
        "gate": gate,
        "precomputed_digest": str(digest_p),
        "recommended_council_seats": ["argon-visual-motion", "argon-growth-packaging", "argon-synthesizer"],
    }


def trim_episode_closing_hook(episode_dir: Path, new_closing_text: str) -> dict:
    """Losslessly tighten `beats[-1]["text"]` to <=2.6s while reusing ALL rendered frames from Beats 1..N-1."""
    import subprocess
    from pipeline.config import VENV_PYTHON
    from run_daily import build_and_publish_episode

    py = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    script_p = episode_dir / "script.json"
    timings_p = episode_dir / "build" / "beat_timings.json"
    frames_dir = episode_dir / "frames"
    orig_script_text = script_p.read_text(encoding="utf-8")
    script = json.loads(orig_script_text)
    old_timings = json.loads(timings_p.read_text(encoding="utf-8")) if timings_p.exists() else {}
    last_id = script["beats"][-1]["id"]
    old_last_span = old_timings.get(last_id)
    keep_before_frame = int(old_last_span[0]) if (isinstance(old_last_span, list) and len(old_last_span) == 2) else 999999

    try:
        script["beats"][-1]["text"] = new_closing_text.strip()
        script_p.write_text(json.dumps(script, indent=2), encoding="utf-8")

        # 1. Run --audio-only in an isolated child process so 1.8 GiB MLX/Whisper swap frees completely before Blender!
        subprocess.run(
            [py, str(ROOT_DIR / "run_daily.py"), "--episode-dir", str(episode_dir), "--audio-only"],
            check=True,
        )

        with acquire_factory_lock(mode="trim_closing_hook", episode_id=episode_dir.name, timeout_s=30.0):
            new_timings = json.loads(timings_p.read_text(encoding="utf-8"))
            new_total = int(new_timings["total_frames"])
            new_last_span = new_timings.get(last_id, [keep_before_frame, new_total])
            invalidation_start = min(keep_before_frame, int(new_last_span[0]))
            for b in script.get("beats") or []:
                bid = b.get("id")
                if not bid:
                    continue
                old_span = old_timings.get(bid)
                new_span = new_timings.get(bid)
                if old_span != new_span:
                    cand_frames = []
                    if isinstance(old_span, list) and old_span:
                        cand_frames.append(int(old_span[0]))
                    if isinstance(new_span, list) and new_span:
                        cand_frames.append(int(new_span[0]))
                    if cand_frames:
                        invalidation_start = min(invalidation_start, min(cand_frames))
                    break

            # 2. Restore any hardlinked pre-prune cache (e.g. frames_reusable_b1_7) and remove ONLY frames >= invalidation_start!
            frames_dir.mkdir(parents=True, exist_ok=True)
            for cache_dir in sorted(episode_dir.glob("frames_reusable_*")):
                if cache_dir.is_dir():
                    for cp in cache_dir.glob("frame_*.png"):
                        try:
                            fno_c = int(cp.stem.split("_")[1])
                        except Exception:
                            continue
                        dst_f = frames_dir / cp.name
                        if fno_c < invalidation_start and not dst_f.exists():
                            try:
                                import os as _os
                                _os.link(cp, dst_f)
                            except OSError:
                                import shutil as _shutil
                                _shutil.copy2(cp, dst_f)

            removed_tail = 0
            if frames_dir.exists():
                for fp in frames_dir.glob("frame_*.png"):
                    try:
                        fno = int(fp.stem.split("_")[1])
                    except Exception:
                        continue
                    if fno >= invalidation_start or fno > new_total:
                        fp.unlink(missing_ok=True)
                        removed_tail += 1

            # 3. Resume render ONLY on the ~65 trimmed tail frames + master at -12.5 LUFS + run QA gate
            final_rep = build_and_publish_episode(
                episode_dir=episode_dir,
                publish=False,
                skip_render=False,
                audio_only=False,
                prune_frames=False,
                resume_render=True,
            )
            if final_rep.get("status") == "PASS":
                import shutil as _shutil
                for cache_dir in sorted(episode_dir.glob("frames_reusable_*")):
                    if cache_dir.is_dir():
                        _shutil.rmtree(cache_dir, ignore_errors=True)
            return {
                "episode_id": script["episode_id"],
                "reused_frames_before": invalidation_start,
                "invalidated_tail_frames": removed_tail,
                "new_total_frames": new_total,
                "new_duration_s": round(new_total / float(VIDEO_FPS), 2),
                "qa_status": final_rep.get("status"),
            }
    except Exception:
        script_p.write_text(orig_script_text, encoding="utf-8")
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-token deterministic ShortsFactory operations & router")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("housekeeping", help="Run 0-token YT quota retries + IST prime-time scheduled publish drain")

    p_br = sub.add_parser("compile-brief", help="Compile compact ~1.1k-token agent_brief.json for an episode")
    p_br.add_argument("--episode-dir", type=Path, required=True)

    p_pf = sub.add_parser("preflight", help="Run all deterministic gates and output model/subagent routing JSON")
    p_pf.add_argument("--episode-dir", type=Path, required=True)
    p_pf.add_argument("--skip-lookdev-render", action="store_true")
    p_pf.add_argument("--render-backend", type=str, default=None, help="Override lookdev render backend ('colab', 'colab-only', 'auto', or 'local')")
    p_pf.add_argument("--motion-preview", action="store_true", help="Run 270px Workbench every-frame motion preflight and anomaly sheet")

    p_ng = sub.add_parser("nightly-council-gate", help="Run 0-token council trigger & statistical digest")
    p_ng.add_argument("--date", type=str, default=None)

    p_tr = sub.add_parser("trim-tail", help="Tighten closing hook beat while reusing rendered frames 1..N-1")
    p_tr.add_argument("--episode-dir", type=Path, required=True)
    p_tr.add_argument("--new-closing-text", type=str, required=True)

    p_ns = sub.add_parser("normalize-script", help="Deterministically normalize pauses, whitespace, IG fold, and SFX at_word stems")
    p_ns.add_argument("--episode-dir", type=Path, required=True)

    p_sc = sub.add_parser("scaffold", help="Generate runnable assets_<slug>.py and scene_<slug>.py boilerplate (0 tokens)")
    p_sc.add_argument("--episode-dir", type=Path, required=True)
    p_sc.add_argument("--force", action="store_true")

    p_pp = sub.add_parser("prep-episode", help="Single 0-token prep: normalize + audio + refs + benchmarks + role briefs + scaffold")
    p_pp.add_argument("--episode-dir", type=Path, required=True)
    p_pp.add_argument("--force-audio", action="store_true")
    p_pp.add_argument("--no-scaffold", action="store_true")

    p_pr = sub.add_parser("produce-episode", help="Single 0-token render + master + QA + flicker + final Whisper + refreshed judge_packet")
    p_pr.add_argument("--episode-dir", type=Path, required=True)
    p_pr.add_argument("--render-backend", type=str, default="colab")
    p_pr.add_argument("--hybrid-local", action="store_true")

    args = ap.parse_args()
    if args.cmd == "housekeeping":
        print(json.dumps(run_housekeeping(), indent=2))
    elif args.cmd == "compile-brief":
        print(json.dumps(compile_compact_agent_brief(args.episode_dir), indent=2))
    elif args.cmd == "preflight":
        res = run_deterministic_preflight(
            args.episode_dir,
            skip_lookdev_render=args.skip_lookdev_render,
            render_backend=args.render_backend,
            motion_preview=args.motion_preview,
        )
        print(json.dumps(res, indent=2))
        if not res["passed"]:
            sys.exit(2)
    elif args.cmd == "nightly-council-gate":
        print(json.dumps(run_nightly_council_gate(args.date), indent=2))
    elif args.cmd == "trim-tail":
        print(json.dumps(trim_episode_closing_hook(args.episode_dir, args.new_closing_text), indent=2))
    elif args.cmd == "normalize-script":
        print(json.dumps(normalize_script_mechanical(args.episode_dir), indent=2))
    elif args.cmd == "scaffold":
        from pipeline.episode_scaffold import scaffold_episode_files

        print(json.dumps(scaffold_episode_files(args.episode_dir, force=args.force), indent=2))
    elif args.cmd == "prep-episode":
        print(json.dumps(prep_episode_deterministic(args.episode_dir, force_audio=args.force_audio, scaffold=not args.no_scaffold), indent=2))
    elif args.cmd == "produce-episode":
        res = produce_episode_deterministic(args.episode_dir, render_backend=args.render_backend, hybrid_local=args.hybrid_local)
        print(json.dumps(res, indent=2))
        if res["returncode"] != 0:
            sys.exit(res["returncode"])


if __name__ == "__main__":
    main()
