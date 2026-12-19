"""Part F Isolated Self-Upgrade Gate: backup, regression verify, zack-parity-judge gate, & auto-rollback."""

from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from pipeline.config import (
    PATCH_BACKUPS_DIR,
    PIPELINE_DIR,
    RENDER_SPEC,
    ROOT_DIR,
    VENV_PYTHON,
)
from pipeline.factory_lock import acquire_factory_lock
from pipeline.security_utils import resolve_within_root, validate_safe_identifier
from pipeline.upgrade_engine import load_experiments, log_experiment, save_experiments

# Control-plane, security-gate, and credential paths that autonomous council patches may NEVER overwrite
_PATCH_DENY_PREFIXES: tuple[str, ...] = (
    "credentials/",
    ".git/",
    ".venv/",
    ".agents/",
    "state/",
    "episodes/ep001_trieste_conical_window/",
    "research/",
)
_PATCH_DENY_EXACT: frozenset[str] = frozenset(
    {
        "pipeline/patch_gate.py",
        "pipeline/security_utils.py",
        "pipeline/factory_lock.py",
        "pipeline/config.py",
        "pipeline/composio_client.py",
        "run_daily.py",
        ".gitignore",
    }
)
_PATCH_ALLOW_PREFIXES: tuple[str, ...] = (
    "pipeline/blender_lib/",
    "pipeline/sfx_engine.py",
    "pipeline/audio_harvester.py",
    "pipeline/voice_engine.py",
    "pipeline/caption_engine.py",
    "pipeline/qa_auditor.py",
    "pipeline/scene_validator.py",
    "pipeline/topic_engine.py",
    "pipeline/reference_engine.py",
    "pipeline/benchmark_curator.py",
    "docs/",
)


def _validate_patch_target(rel_str: str) -> tuple[str, Path]:
    clean_rel = str(rel_str or "").strip().lstrip("/").replace("\\", "/")
    if not clean_rel or ".." in clean_rel.split("/"):
        raise ValueError(f"Unsafe relative patch target: {rel_str!r}")
    if clean_rel in _PATCH_DENY_EXACT or any(clean_rel.startswith(p) for p in _PATCH_DENY_PREFIXES):
        raise PermissionError(f"Autonomous patch gate forbids modifying protected control-plane file: {clean_rel}")
    if not any(clean_rel == p or clean_rel.startswith(p) for p in _PATCH_ALLOW_PREFIXES):
        raise PermissionError(f"Patch target outside autonomous allowlist: {clean_rel}")
    target_path = resolve_within_root(ROOT_DIR / clean_rel, ROOT_DIR, reject_symlinks=True)
    return clean_rel, target_path


def stage_isolated_patch(
    experiment_id: str,
    candidate_changes: dict[str, str],
    rationale: str,
) -> dict:
    """Save verbatim backups before applying candidate changes transactionally under factory.lock."""
    safe_exp_id = validate_safe_identifier(experiment_id, "experiment_id")
    if not candidate_changes:
        raise ValueError("candidate_changes cannot be empty")

    with acquire_factory_lock(mode="patch_gate", episode_id=safe_exp_id, timeout_s=30.0):
        patch_dir = resolve_within_root(PATCH_BACKUPS_DIR / safe_exp_id, PATCH_BACKUPS_DIR, reject_symlinks=True)
        manifest_p = patch_dir / "patch_manifest.json"
        if manifest_p.exists():
            prev = json.loads(manifest_p.read_text(encoding="utf-8"))
            if prev.get("status") == "STAGED_UNVERIFIED":
                raise RuntimeError(
                    f"Experiment '{safe_exp_id}' already has an unfinalized staged patch; rollback first to avoid backup clobber."
                )

        # Phase 1: Validate ALL targets in memory before touching disk
        validated: list[tuple[str, Path, str, bool, str]] = []
        for raw_rel, new_content in candidate_changes.items():
            clean_rel, target_path = _validate_patch_target(raw_rel)
            existed = target_path.exists()
            old_text = target_path.read_text(encoding="utf-8") if existed else ""
            validated.append((clean_rel, target_path, str(new_content), existed, old_text))

        patch_dir.mkdir(parents=True, exist_ok=True)
        orig_dir = patch_dir / "originals"
        orig_dir.mkdir(parents=True, exist_ok=True)

        diffs: dict[str, str] = {}
        targets: list[dict] = []

        # Phase 2: Persist all backups + manifest FIRST (write-ahead log) before mutating live targets
        for clean_rel, target_path, new_content, existed, old_text in validated:
            backup_path = resolve_within_root(orig_dir / clean_rel, orig_dir, reject_symlinks=True)
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            if existed:
                shutil.copy2(target_path, backup_path)

            diff_lines = list(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_content.splitlines(keepends=True),
                    fromfile=f"a/{clean_rel}",
                    tofile=f"b/{clean_rel}",
                )
            )
            diffs[clean_rel] = "".join(diff_lines)
            targets.append(
                {
                    "rel_path": clean_rel,
                    "abs_path": str(target_path),
                    "existed": existed,
                    "backup_path": str(backup_path),
                }
            )

        manifest = {
            "experiment_id": safe_exp_id,
            "staged_utc": datetime.now(timezone.utc).isoformat(),
            "rationale": rationale,
            "targets": targets,
            "diffs": diffs,
            "status": "STAGED_UNVERIFIED",
        }
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # Phase 3: Apply candidate writes atomically; auto-restore on any write failure
        try:
            for clean_rel, target_path, new_content, _existed, _old_text in validated:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_t = target_path.with_suffix(target_path.suffix + ".patchtmp")
                tmp_t.write_text(new_content, encoding="utf-8")
                tmp_t.replace(target_path)
        except Exception:
            for t in targets:
                abs_p = Path(t["abs_path"])
                bak_p = Path(t["backup_path"])
                if t["existed"] and bak_p.exists():
                    shutil.copy2(bak_p, abs_p)
                elif not t["existed"] and abs_p.exists():
                    abs_p.unlink(missing_ok=True)
            raise

        return manifest


def run_regression_suite(touched_rel_paths: list[str] | None = None) -> dict:
    """Execute automated syntax, config invariance, QA unit assertions, and Blender smoke check."""
    py = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    py_files = [str(p) for p in sorted(PIPELINE_DIR.rglob("*.py"))] + [str(ROOT_DIR / "run_daily.py")]
    subprocess.run([py, "-m", "py_compile", *py_files], check=True, timeout=60)

    # Verify locked Blender 5.3 EEVEE quality & speed settings + basic pipeline invariants
    check_code = """
import json
from pipeline.config import MIN_FREE_DISK_GB, RENDER_SPEC, ROOT_DIR, TARGET_LUFS, VIDEO_FPS, VIDEO_HEIGHT, VIDEO_WIDTH
from pipeline.qa_auditor import evaluate_zack_parity
from pipeline.scene_validator import EXCLUDED_ENV_TOKENS
from pipeline.topic_engine import validate_zack_title
from pipeline.drive_archiver import is_protected_local_path
from pipeline.reference_engine import is_candidate_style_and_copy_safe, extract_subject_queries_from_script
from pipeline.benchmark_curator import extract_episode_theme_queries, validate_episode_benchmarks
from pipeline.render_engine import (
    DEFAULT_COLAB_GPU,
    DEFAULT_COLAB_RUNTIMES,
    DEFAULT_CYCLES_LOCAL_WORKERS,
    DEFAULT_PNG_COMPRESSION,
    DEFAULT_RENDER_BACKEND,
    DEFAULT_RENDER_WORKERS,
    _claim_next_micro_batch,
    _is_valid_1080x1920_png,
    _record_completed_batch,
    compute_hybrid_local_frame_split,
    compute_threads_per_local_worker,
    decide_render_backend,
    partition_frame_ranges,
    resolve_local_worker_count,
)
from pipeline.colab_render_backend import (
    ColabUnavailableError,
    REMOTE_DRIVER_SCRIPT,
    _build_remote_cycles_gpu_init_expr,
    _build_worker_frame_ranges,
    _is_auth_error,
    _is_deadline_error,
    _is_precondition_error,
    _is_rate_limit_error,
    _is_transient_error,
    _is_vram_or_optix_crash,
    _provision_gpu_runtime_with_cascade,
    _rank_eligible_gpu_specs,
    _select_best_gpu_spec,
)
import ast as _ast
_ast.parse(REMOTE_DRIVER_SCRIPT)

assert VIDEO_WIDTH == 1080 and VIDEO_HEIGHT == 1920 and VIDEO_FPS == 30
assert RENDER_SPEC["engine"] in ("CYCLES", "BLENDER_EEVEE")
assert RENDER_SPEC.get("cycles_samples", 64) >= 32 and RENDER_SPEC["samples_render"] >= 22 and RENDER_SPEC["ao_samples"] == 8
assert RENDER_SPEC["use_raytracing"] and RENDER_SPEC["use_fast_gi"] and RENDER_SPEC["use_motion_blur"]
assert MIN_FREE_DISK_GB >= 6.0
assert -15.5 <= TARGET_LUFS <= -11.5
assert 1 <= DEFAULT_RENDER_WORKERS <= 4 and 0 <= DEFAULT_PNG_COMPRESSION <= 100
assert DEFAULT_RENDER_BACKEND == "colab" and DEFAULT_COLAB_GPU == "L4" and DEFAULT_COLAB_RUNTIMES == 1
# Default ("colab") MUST route even 1 single lookdev still to Colab GPU (zero Mac GPU load)
assert decide_render_backend(1, blend_size_mb=15.0, warm_colab_runtime=False, ignore_cooldown=True)["use_colab"]
assert decide_render_backend(9, blend_size_mb=15.0, warm_colab_runtime=False, ignore_cooldown=True)["use_colab"]
# Explicit render_backend="auto" still preserves speed-comparison heuristic if requested
assert not decide_render_backend(3, blend_size_mb=15.0, render_backend="auto", warm_colab_runtime=False, ignore_cooldown=True)["use_colab"]
assert decide_render_backend(3, blend_size_mb=15.0, render_backend="auto", warm_colab_runtime=True, ignore_cooldown=True)["use_colab"]
assert decide_render_backend(10, blend_size_mb=15.0, render_backend="auto", warm_colab_runtime=False, ignore_cooldown=True)["use_colab"]
assert _is_precondition_error("Colab MCP tool error: Precondition check failed.")
assert _is_precondition_error("FAILED_PRECONDITION: quota exhausted")
assert _is_deadline_error("Colab MCP tool error: Deadline exceeded.")
assert _is_rate_limit_error("Colab MCP HTTP 429: Resource exhausted")
assert _is_transient_error("Colab MCP HTTP 503: Service unavailable")
assert _is_auth_error("Colab MCP auth/permission error (401)")
assert _is_vram_or_optix_crash("Blender failed: CUDA_ERROR_OUT_OF_MEMORY")
assert decide_render_backend(1, blend_size_mb=15.0, render_backend="colab-only", warm_colab_runtime=False, ignore_cooldown=False)["use_colab"]
_mock_specs = {
    "runtimeSpecs": [
        {"key": {"accelerator": "H100", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"}},
        {"eligible": True, "key": {"accelerator": "T4", "shape": "SHAPE_HIGHMEM", "variant": "VARIANT_GPU"}},
        {"eligible": True, "key": {"accelerator": "T4", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"}},
        {"eligible": True, "key": {"accelerator": "L4", "shape": "SHAPE_STANDARD", "variant": "VARIANT_GPU"}},
    ]
}
assert [s["accelerator"] for s in _rank_eligible_gpu_specs(_mock_specs, preferred_gpu="L4")] == ["L4", "T4", "T4"]
assert _select_best_gpu_spec(_mock_specs, preferred_gpu="H100")["accelerator"] == "L4"

class _MockCascadeClient:
    def __init__(self):
        self.tried = []
    def list_runtimes(self):
        return {}
    def create_runtime(self, sp):
        self.tried.append((sp["accelerator"], sp["shape"]))
        if sp["accelerator"] == "L4":
            raise ColabUnavailableError("Colab GPU unavailable / quota exhausted: Colab MCP tool error: Precondition check failed.")
        return {"name": "runtimes/mock-t4", "runtimeSpec": sp}

_mc = _MockCascadeClient()
_rt, _created = _provision_gpu_runtime_with_cascade(
    _mc, _mock_specs, preferred_gpu="L4", reuse_existing=False, ignore_cooldown=True, record_health=False
)
assert _created and _rt["runtimeSpec"]["accelerator"] == "T4" and _mc.tried == [("L4", "SHAPE_STANDARD"), ("T4", "SHAPE_STANDARD")]
assert _build_worker_frame_ranges(list(range(1, 10)), 3) == [[(1, 3)], [(4, 6)], [(7, 9)]]
assert partition_frame_ranges(1, 25, 3) == [(1, 9), (10, 17), (18, 25)]
assert resolve_local_worker_count(0, 100, engine="CYCLES") == DEFAULT_CYCLES_LOCAL_WORKERS
assert resolve_local_worker_count(0, 100, engine="BLENDER_EEVEE") == 3
assert resolve_local_worker_count(3, 1, engine="CYCLES") == 1
assert compute_threads_per_local_worker(2, cpu_cores=8) == 4
assert compute_threads_per_local_worker(1, cpu_cores=8) == 8
import tempfile as _tf_re
from pathlib import Path as _Path_re
with _tf_re.TemporaryDirectory() as _qd:
    _qp = _Path_re(_qd) / "q.json"
    _lp = _Path_re(_qd) / "q.lock"
    _qp.write_text(json.dumps({"frames": [2, 38, 85, 237], "cursor": 0, "completed_batches": []}))
    assert _claim_next_micro_batch(_qp, _lp, 6, 2, 1) == [2]
    assert _claim_next_micro_batch(_qp, _lp, 6, 2, 2) == [38]
    assert _claim_next_micro_batch(_qp, _lp, 6, 2, 1) == [85]
    assert _claim_next_micro_batch(_qp, _lp, 6, 2, 2) == [237]
    assert _claim_next_micro_batch(_qp, _lp, 6, 2, 1) == []
    _qp.write_text(json.dumps({"frames": list(range(1, 21)), "cursor": 0, "completed_batches": []}))
    _claimed_all = []
    while True:
        _b = _claim_next_micro_batch(_qp, _lp, 6, 2, 1)
        if not _b:
            break
        assert len(_b) <= 6 and _b == list(range(_b[0], _b[-1] + 1))
        _record_completed_batch(_qp, _lp, 1, _b)
        _claimed_all.extend(_b)
    assert _claimed_all == list(range(1, 21)), _claimed_all
    assert _claimed_all[-1] == 20 and len(json.loads(_qp.read_text())["completed_batches"]) >= 4
    # Descending tail micro-batch claiming (--hybrid-local backward Mac Metal queue)
    _qp.write_text(json.dumps({"frames": [777, 776, 775, 774, 773, 772, 771, 770], "cursor": 0, "completed_batches": []}))
    _desc_b1 = _claim_next_micro_batch(_qp, _lp, 6, 1, 1)
    assert _desc_b1 == [777, 776, 775, 774], _desc_b1
    _desc_b2 = _claim_next_micro_batch(_qp, _lp, 6, 1, 1)
    assert _desc_b2 == [773, 772], _desc_b2
    _desc_b3 = _claim_next_micro_batch(_qp, _lp, 6, 1, 1)
    assert _desc_b3 == [771], _desc_b3
    _desc_b4 = _claim_next_micro_batch(_qp, _lp, 6, 1, 1)
    assert _desc_b4 == [770], _desc_b4

assert RENDER_SPEC["cycles_samples"] == 64 and RENDER_SPEC["cycles_adaptive_threshold"] == 0.02
_init_cpu_comp = _build_remote_cycles_gpu_init_expr("OPTIX", True, use_gpu_compositor=False)
assert "s.render.use_persistent_data = True" in _init_cpu_comp
assert "s.cycles.tile_size = 2048" in _init_cpu_comp
assert "s.cycles.denoiser = 'OPENIMAGEDENOISE'" in _init_cpu_comp
assert "s.cycles.denoising_prefilter = 'ACCURATE'" in _init_cpu_comp
assert "d.use = (d.type == bt)" in _init_cpu_comp
assert "s.render.compositor_device = 'CPU'" in _init_cpu_comp
assert "s.render.compositor_device = 'GPU'" in _build_remote_cycles_gpu_init_expr("OPTIX", True, use_gpu_compositor=True)

_col_s, _loc_s, _h_meta = compute_hybrid_local_frame_split(
    list(range(279, 778)),
    backend_choice="colab",
    effective_colab_gpu="T4",
    eff_local_workers=1,
    engine="CYCLES",
    free_disk_gb_override=12.0,
)
assert _h_meta["enabled"] and 110 <= len(_loc_s) <= 155, _h_meta
assert _loc_s[0] == 777 and _loc_s == sorted(_loc_s, reverse=True)
assert _col_s[0] == 279 and _col_s == sorted(_col_s)
assert set(_col_s) | set(_loc_s) == set(range(279, 778)) and set(_col_s).isdisjoint(_loc_s)
assert compute_hybrid_local_frame_split(list(range(1, 501)), backend_choice="colab-only", effective_colab_gpu="T4", free_disk_gb_override=12.0)[1] == []
assert compute_hybrid_local_frame_split(list(range(1, 501)), backend_choice="colab", effective_colab_gpu="T4", free_disk_gb_override=3.0)[1] == []
assert _is_valid_1080x1920_png(next((ROOT_DIR / "research/frames/fullres").glob("*.png")))
assert not validate_zack_title("Why Deep-Sea Windows Are Shaped Like Cones 🤔")
assert is_protected_local_path("pipeline/config.py")
assert is_protected_local_path("credentials/colab_token.json")
assert is_protected_local_path(".venv/bin/python")
assert is_protected_local_path("episodes/ep001_v2_trieste/ep001_v2_trieste_master.mp4")
assert is_protected_local_path("research/frames/judge_benchmark_sheet.jpg")
assert is_protected_local_path("research/frames/benchmark_manifest.json")
assert (ROOT_DIR / "research/frames/judge_benchmark_sheet.jpg").exists()
assert len(list((ROOT_DIR / "research/frames/fullres").glob("*.png"))) >= 10
assert not is_candidate_style_and_copy_safe({"image_url": "https://sketchfab.com/models/x.glb", "title": "manhole"}, {"manhole"})[0]
assert not is_candidate_style_and_copy_safe({"image_url": "https://example.com/a.jpg", "title": "anime chibi golf ball"}, {"golf", "ball"})[0]
assert is_candidate_style_and_copy_safe({"image_url": "https://upload.wikimedia.org/a.jpg", "title": "Cast iron manhole cover detail", "mime": "image/jpeg", "width": 800, "height": 600}, {"manhole", "cover"})[0]
assert extract_subject_queries_from_script({"topic": "Golf", "beats": [{"visual_spec": {"hero_subjects": ["336-Dimple Golf Ball"]}}]})
assert "golf" in " ".join(extract_episode_theme_queries({"title": "Why Do Golf Balls Have Dimples?", "topic": "Golf ball dimples", "beats": [{"visual_spec": {"hero_subject": "336-Dimple Golf Ball"}}]}))

good = {
    "width": 1080, "height": 1920, "duration_s": 30.5,
    "lufs": -12.5, "lra": 2.9, "peak_dbfs": -1.0,
    "stall_flagged": False, "cut_count": 11,
    "frame_0_hook": {"hero_foreground_pct": 48.0, "luma": 0.45, "contrast_std": 0.14, "clipped_white_pct": 1.0, "flat_cells": 2},
}
assert not evaluate_zack_parity(good), evaluate_zack_parity(good)
assert evaluate_zack_parity({k: v for k, v in good.items() if k != "frame_0_hook"})
bad = {**good, "lufs": -9.5, "stall_flagged": True, "cut_count": 3}
assert len(evaluate_zack_parity(bad)) == 3
from pipeline.security_utils import redact_secrets, validate_numeric_id
assert "[REDACTED]" in redact_secrets("https://graph.facebook.com/v22.0/123?access_token=EAABsecret123456")
assert validate_numeric_id("18204250678389865") == "18204250678389865"

# Verify 3-Pillar Dual-Platform Fix Plan invariants (18:30-20:30 IST window, >=20h spacing, <=55-char IG fold, Dual-Engine script, Frame-0 >=35%)
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pipeline.config import PUBLISH_SCHEDULE_SPEC
from pipeline.topic_engine import validate_dual_platform_script
from pipeline.uploaders.publish_daily import compute_next_publish_slot_utc
from pipeline.uploaders.instagram_upload import _normalize_ig_caption

assert (PUBLISH_SCHEDULE_SPEC["window_start_hour_ist"], PUBLISH_SCHEDULE_SPEC["window_start_minute_ist"]) == (18, 30)
assert (PUBLISH_SCHEDULE_SPEC["window_end_hour_ist"], PUBLISH_SCHEDULE_SPEC["window_end_minute_ist"]) == (20, 30)
assert PUBLISH_SCHEDULE_SPEC["min_inter_post_hours"] >= 20.0

_ist = ZoneInfo("Asia/Kolkata")
import pipeline.uploaders.publish_daily as _pd_mod
_orig_latest_pub_fn = _pd_mod._latest_published_or_queued_utc
_pd_mod._latest_published_or_queued_utc = lambda **kw: None
try:
    # 02:04 AM IST must NEVER publish immediately; must snap to 18:30 IST (08:00 ET)
    _ok_2am, _slot_2am, _ = compute_next_publish_slot_utc(datetime(2027, 5, 10, 2, 4, tzinfo=_ist).astimezone(timezone.utc))
    assert not _ok_2am and (_slot_2am.astimezone(_ist).hour, _slot_2am.astimezone(_ist).minute) == (18, 30)
    # 19:00 IST with >20h gap must publish immediately
    _ok_7pm, _slot_7pm, _ = compute_next_publish_slot_utc(datetime(2027, 5, 10, 19, 0, tzinfo=_ist).astimezone(timezone.utc))
    assert _ok_7pm
    # 21:15 IST (after 20:30 close) must hold until next day 18:30 IST
    _ok_9pm, _slot_9pm, _ = compute_next_publish_slot_utc(datetime(2027, 5, 10, 21, 15, tzinfo=_ist).astimezone(timezone.utc))
    assert not _ok_9pm and _slot_9pm.astimezone(_ist).day == 11 and (_slot_9pm.astimezone(_ist).hour, _slot_9pm.astimezone(_ist).minute) == (18, 30)
finally:
    _pd_mod._latest_published_or_queued_utc = _orig_latest_pub_fn

assert len(_normalize_ig_caption("Why does a bullet train rattle houses a quarter mile away without this nose? 🤔\\n\\nBody").splitlines()[0]) <= 55

_good_dp = {
    "episode_id": "ep099_test_dual",
    "youtube_title": "Why Bullet Trains Have Duck-Bill Noses 🤔",
    "instagram_caption": "Your eardrums would pop inside this tunnel! 🤯\\n\\nFull physics breakdown below.\\n\\n#engineering",
    "beats": [
        {
            "id": "b1",
            "text": "Look at the long duck-bill nose on this bullet train before it slams into a tunnel.",
            "visual_spec": {
                "environment": "asphalt_street",
                "hero_subjects": ["Bullet Train Duck-Bill Nose", "Passenger Window"],
                "hero_action": "Close-up of bullet train duck-bill nose racing into concrete tunnel portal",
            },
        },
        {
            "id": "b2",
            "text": "If that nose were flat, trapped air would pile up like a solid piston and pop your eardrums.",
            "visual_spec": {"environment": "dark_macro_cyclorama"},
        },
        {
            "id": "b3",
            "text": "Engineers copied the kingfisher beak so compressed air parts smoothly along the tunnel walls.",
            "visual_spec": {"environment": "hangar_concrete_bay"},
        },
        {
            "id": "b4",
            "text": "That sculpted profile slashes sonic boom pressure while saving fifteen percent electricity at two hundred miles per hour.",
            "visual_spec": {"environment": "industrial_press_bay"},
        },
        {
            "id": "b5",
            "text": "And every silent exit proves why a tiny diving bird reshaped modern high-speed rail.",
            "visual_spec": {"environment": "asphalt_street"},
        },
    ],
}
_dp_ok = validate_dual_platform_script(_good_dp, beat_timings={"fps": 30, "total_frames": 870})
assert _dp_ok["passed"], _dp_ok
# Must reject long IG fold, banned ChatGPT clichés, buried premise, and 'Guess in the comments' engagement bait!
_bad_dp = {**_good_dp, "instagram_caption": "This first line is intentionally way longer than fifty five characters above the fold without break"}
assert not validate_dual_platform_script(_bad_dp, beat_timings={"fps": 30, "total_frames": 870})["passed"]
_cliche_dp = {**_good_dp, "youtube_title": "Why Soda Cans Have A Curved Bottom 🤔", "topic": "Soda can curved bottom"}
assert not validate_dual_platform_script(_cliche_dp, beat_timings={"fps": 30, "total_frames": 870})["passed"]
_bait_dp = {**_good_dp, "beats": [*_good_dp["beats"][:-1], {"id": "b5", "text": "Guess in the comments how one fingertip pops it!", "visual_spec": {"environment": "asphalt_street"}}]}
assert not validate_dual_platform_script(_bait_dp, beat_timings={"fps": 30, "total_frames": 870})["passed"]

# Verify Kokoro-82M-bf16 deadpan voice engine, zero-dead-air breath cuts, unreconciled Whisper slur gate & unit reconciliation
from pipeline.voice_engine import compute_inter_beat_pause_s, infer_beat_emotion, prepare_beat_tts_plan
from pipeline.caption_engine import _resolve_card_end_time, reconcile_words_with_script
from pipeline.qa_auditor import audit_whisper_articulation_and_pacing
assert infer_beat_emotion({"text": "Grip a sealed soda can!"}, 0, 6) == "hook_shock"
assert infer_beat_emotion({"text": "You see, on a flat bottom it bulges."}, 1, 6) == "curious_pivot"
assert infer_beat_emotion({"text": "So engineers curved the dome inward."}, 2, 6) == "aha_reveal"
_plan = prepare_beat_tts_plan("The wall is just — 0.1 mm thick, holding 90 PSI and saving 30% metal.")
assert "0.1 millimeters" in _plan["tts_text"] and "30 percent" in _plan["tts_text"] and "P S I" in _plan["tts_text"] and "P.S.I." not in _plan["tts_text"]
# Sentence breath cuts MUST stay ripple-delete tight (0.03..0.08s + consonant release pad => ~0.11s total)
_p_sent, _k_sent = compute_inter_beat_pause_s({"act": "a1", "text": "Almost three times a car tire."}, {"act": "a1", "text": "Next."}, 1, 5)
assert 0.02 <= _p_sent <= 0.09 and _k_sent == "sentence_end"
assert _resolve_card_end_time(1.0, 2.0, 2.42, "car tire.", total_dur=10.0) <= 2.16
# Unreconciled Whisper audit MUST catch 'Yes' for 'Guess' and 'chopped' for 'trapped' and >0.36s dead air
_slur_audit = audit_whisper_articulation_and_pacing(
    [{"word": "Yes", "start": 0.0, "end": 0.4, "probability": 0.14}, {"word": "chopped", "start": 1.1, "end": 1.4, "probability": 0.61}, {"word": "water", "start": 1.4, "end": 1.7, "probability": 0.99}],
    "Guess trapped water",
)
assert not _slur_audit["passed"] and len(_slur_audit["errors"]) >= 2
_clean_audit = audit_whisper_articulation_and_pacing(
    [{"word": "Watch", "start": 0.0, "end": 0.25, "probability": 0.96}, {"word": "trapped", "start": 0.28, "end": 0.55, "probability": 0.95}, {"word": "water", "start": 0.56, "end": 0.85, "probability": 0.99}],
    "Watch trapped water",
)
assert _clean_audit["passed"], _clean_audit
# Reconcile Whisper '0.1mm' and '30' + 'percent' cleanly back to script tokens
_rec = reconcile_words_with_script(
    [{"word": "just", "start": 0.0, "end": 0.2}, {"word": "0.1mm", "start": 0.4, "end": 0.9}, {"word": "and", "start": 1.0, "end": 1.1}, {"word": "30", "start": 1.2, "end": 1.4}, {"word": "percent", "start": 1.4, "end": 1.7}],
    "just — 0.1 millimeters and 30%",
)
assert [w["word"] for w in _rec] == ["just", "0.1", "millimeters", "and", "30%"], _rec

# Verify Whisper numbers/units, cliché stemming, required-term boundaries, caption end-time cap & short SFX safety
from pipeline.qa_auditor import verify_required_terms_spoken
from pipeline.topic_engine import _stem as _topic_stem
from pipeline.sfx_engine import (
    sfx_shatter_implosion,
    sfx_water_rush,
    sfx_gravel_arrestor_plow,
    sfx_pebble_cascade,
)
_num_unit_audit = audit_whisper_articulation_and_pacing(
    [
        {"word": "eighteen", "start": 0.0, "end": 0.2, "probability": 0.96},
        {"word": "hundred", "start": 0.2, "end": 0.4, "probability": 0.96},
        {"word": "at", "start": 0.4, "end": 0.5, "probability": 0.98},
        {"word": "two", "start": 0.5, "end": 0.7, "probability": 0.97},
        {"word": "times", "start": 0.7, "end": 0.9, "probability": 0.96},
        {"word": "and", "start": 0.9, "end": 1.0, "probability": 0.99},
        {"word": "fifty", "start": 1.0, "end": 1.2, "probability": 0.97},
        {"word": "percent", "start": 1.2, "end": 1.5, "probability": 0.98},
    ],
    "1800 at 2x and 50%",
)
assert _num_unit_audit["passed"], _num_unit_audit
assert _topic_stem("holes") == _topic_stem("hole") and _topic_stem("brakes") == _topic_stem("brake")
assert verify_required_terms_spoken([{"word": "simple"}], ["dimple"]) == ["dimple"]
assert verify_required_terms_spoken([{"word": "dimple"}], ["dimple"]) == []
assert _resolve_card_end_time(1.0, 2.0, 2.10, "car tire.", total_dur=10.0) <= 2.10
for _sfx_fn in (sfx_shatter_implosion, sfx_water_rush, sfx_gravel_arrestor_plow, sfx_pebble_cascade):
    assert len(_sfx_fn(0.02)) > 0

# Verify upgraded anti-slop audio DSP, mastering filter_complex parity, and QA gate
import numpy as _np_aud
import soundfile as _sf_aud
from pipeline.config import TARGET_LRA, TARGET_TP
from pipeline.sfx_engine import SFX_GENERATORS, render_sfx_and_bed_mix
from pipeline.video_composer import build_audio_mix_filter_complex
from pipeline.qa_auditor import audit_audio_mix_quality

assert TARGET_LUFS == -14.0 and TARGET_LRA == 5.0 and TARGET_TP == -1.0
_fc_10 = build_audio_mix_filter_complex(10.0)
_fc_prev = build_audio_mix_filter_complex(10.0, voice_idx=0, sfx_idx=1, bed_idx=2, out_label="aout")
for _tok in (
    "highpass=f=75",
    "sidechaincompress=threshold=0.06:ratio=2.0:attack=12:release=160",
    "sidechaincompress=threshold=0.035:ratio=3.0:attack=20:release=420",
    "equalizer=f=130:t=q:w=1.2:g=-2.5",
    "equalizer=f=2800:t=q:w=1.0:g=-4.5",
    "loudnorm=I=-14.0:TP=-1.0:LRA=5.0:linear=true",
    "alimiter=limit=0.891",
):
    assert _tok in _fc_10 and _tok in _fc_prev, (_tok, _fc_10)

assert len(SFX_GENERATORS) == 27
for _k_sfx, _fn_sfx in SFX_GENERATORS.items():
    _short_arr = _fn_sfx(0.02)
    assert len(_short_arr) > 0 and _np_aud.all(_np_aud.isfinite(_short_arr)), _k_sfx

with _tf_re.TemporaryDirectory() as _ad:
    _ap = _Path_re(_ad)
    _sfx_empty, _bed_empty = render_sfx_and_bed_mix(2.0, [], _ap / "sfx_e.wav", _ap / "bed_e.wav")
    _se_dat, _se_sr = _sf_aud.read(str(_sfx_empty), dtype="float64")
    _be_dat, _be_sr = _sf_aud.read(str(_bed_empty), dtype="float64")
    assert _se_sr == 48000 and _be_sr == 48000 and _se_dat.ndim == 2 and _se_dat.shape[1] == 2 and _be_dat.shape[1] == 2
    assert float(_np_aud.max(_np_aud.abs(_se_dat))) <= 0.92 and float(_np_aud.max(_np_aud.abs(_be_dat))) <= 0.92

    _cues_rep = [
        {"type": "caliper_click", "time": 0.20, "gain": 0.70},
        {"type": "caliper_click", "time": 0.90, "gain": 0.70},
        {"type": "water_plip", "time": 1.50, "gain": 0.65},
        {"type": "can_pop_fizz", "time": 2.00, "gain": 0.75},
        {"type": "hot_brake_screech", "time": 2.80, "gain": 0.70},
    ]
    _sfx_m, _bed_m = render_sfx_and_bed_mix(4.0, _cues_rep, _ap / "sfx_m.wav", _ap / "bed_m.wav", act_breaks=[2.0])
    _sm_dat, _ = _sf_aud.read(str(_sfx_m), dtype="float64")
    _bm_dat, _ = _sf_aud.read(str(_bed_m), dtype="float64")
    assert float(_np_aud.max(_np_aud.abs(_sm_dat))) <= 0.92 and float(_np_aud.max(_np_aud.abs(_bm_dat))) <= 0.92
    # Repeated cue humanization MUST make consecutive occurrences distinct
    assert not _np_aud.allclose(_sm_dat[int(0.20 * 48000) : int(0.42 * 48000)], _sm_dat[int(0.90 * 48000) : int(1.12 * 48000)]), "Expected humanized variation across repeated cues"

    _t_v = _np_aud.linspace(0.0, 4.0, 4 * 48000, endpoint=False)
    _voice_sig = (0.32 * _np_aud.sin(2.0 * _np_aud.pi * 135.0 * _t_v) * (0.6 + 0.4 * _np_aud.sin(2.0 * _np_aud.pi * 3.0 * _t_v))).astype(_np_aud.float32)
    _voice_p = _ap / "voice.wav"
    _sf_aud.write(str(_voice_p), _voice_sig, 48000)
    _clean_qa = audit_audio_mix_quality(_voice_p, _sfx_m, _bed_m)
    assert _clean_qa["passed"], _clean_qa

    _bad_sfx = (_np_aud.sin(2.0 * _np_aud.pi * 8200.0 * _t_v) * 1.0).astype(_np_aud.float32)
    _bad_sfx = _np_aud.stack([_bad_sfx, _bad_sfx], axis=1)
    _bad_sfx_p = _ap / "bad_sfx.wav"
    _sf_aud.write(str(_bad_sfx_p), _bad_sfx, 48000)
    _bad_qa = audit_audio_mix_quality(_voice_p, _bad_sfx_p, _bed_m)
    assert not _bad_qa["passed"] and len(_bad_qa["errors"]) >= 2, _bad_qa

from pipeline.audio_harvester import (
    ALLOWED_AUDIO_LICENSES as _AH_LIC,
    resolve_music_bed as _resolve_music_bed_pg,
)
assert _AH_LIC == frozenset({"CC0", "PUBLIC_DOMAIN"}), _AH_LIC
assert _resolve_music_bed_pg("zzz_qwerty_999", allow_network=False) is None
for _sfx_k, _sfx_fn_z in SFX_GENERATORS.items():
    assert len(_sfx_fn_z(0.0)) >= 1, f"{_sfx_k}(0.0) failed"

from run_daily import parse_frame_selection as _pfs, resolve_beat_frame_ranges as _rbfr
from pipeline.video_composer import remux_episode_audio as _remux_audio
assert callable(_remux_audio)
assert _pfs("240-245", total_frames=600) == [240, 241, 242, 243, 244, 245]
assert _pfs("12, 45-47, 300") == [12, 45, 46, 47, 300]
for _bad_spec in ("310-240", "0", "abc", ""):
    try:
        _pfs(_bad_spec, total_frames=600)
        raise AssertionError(f"Expected ValueError for {_bad_spec!r}")
    except ValueError:
        pass
_mock_bt = {
    "total_frames": 120,
    "beat_spans": [
        {"id": "beat_1_hook", "start_s": 0.0, "end_s": 1.0},
        {"id": "beat_2_problem", "start_s": 1.0, "end_s": 2.0},
        {"id": "beat_3_reveal", "start_s": 2.0, "end_s": 3.0},
    ],
}
_bf = _rbfr("beat_2,3", _mock_bt, fps=30)
assert _bf[0] == 31 and _bf[-1] == 91 and len(_bf) == 61, _bf

from pipeline.asset_harvester import search_internet_3d_assets
_gravel_cands = search_internet_3d_assets("gravel", max_results=12)
assert all(c.get("provider") != "kenney" for c in _gravel_cands), _gravel_cands
assert not any("graveyard" in str(c.get("title", "")).lower() for c in _gravel_cands), _gravel_cands

# Phase A QA/bugfix assertions: RGB caption overlay, luminance flicker scan, final-MP4 Whisper API, Workbench anomaly scan
import inspect as _inspect
import subprocess as _sp_pqa
from pipeline.qa_auditor import scan_video_luminance_flicker as _scan_flicker, audit_final_mp4_whisper as _audit_final_wh
from pipeline.render_engine import analyze_workbench_sequence as _analyze_wb
from pipeline.video_composer import master_episode_video as _master_vid
from PIL import Image as _PILImage

assert callable(_audit_final_wh)
_mv_src = _inspect.getsource(_master_vid)
assert "format=rgb24[vbase]" in _mv_src and "overlay=0:{overlay_y}:eof_action=pass:format=rgb,format=yuv420p[vout]" in _mv_src

with _tf_re.TemporaryDirectory() as _pqa_d:
    _pq = _Path_re(_pqa_d)
    # 1. Synthetic smooth gray video -> flicker scan MUST pass
    _smooth_mp4 = _pq / "smooth.mp4"
    _sp_pqa.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=#606060:s=160x284:r=30:d=0.6", "-pix_fmt", "yuv420p", str(_smooth_mp4)],
        check=True,
    )
    _fl_ok = _scan_flicker(_smooth_mp4, cut_times_s=[])
    assert _fl_ok["passed"] and _fl_ok["flicker_count"] == 0, _fl_ok

    # 2. Synthetic video with 1-frame white pop at f5 -> flicker scan catches it when NOT a cut, exempts when cut
    _wb_test_dir = _pq / "wb_seq"
    _wb_test_dir.mkdir(parents=True, exist_ok=True)
    for _fi in range(1, 13):
        _val = 250 if _fi == 6 else (80 + _fi)
        _img = _PILImage.fromarray(_np_aud.full((160, 90, 3), _val, dtype=_np_aud.uint8))
        if _fi == 10:
            _img = _PILImage.fromarray(_np_aud.full((160, 90, 3), 20, dtype=_np_aud.uint8))
        _img.save(_wb_test_dir / f"wb_{_fi:04d}.png")
    _wb_res = _analyze_wb(_wb_test_dir, cut_frames=set(), fps=30.0, max_anomaly_tiles=12, out_sheet_jpg=_pq / "wb_sheet.jpg")
    assert not _wb_res["passed"] and _wb_res["anomaly_count"] >= 2 and (_pq / "wb_sheet.jpg").exists(), _wb_res
    _pop_mp4 = _pq / "pop.mp4"
    _sp_pqa.run(
        ["ffmpeg", "-y", "-v", "error", "-framerate", "30", "-i", str(_wb_test_dir / "wb_%04d.png"), "-pix_fmt", "yuv420p", str(_pop_mp4)],
        check=True,
    )
    _fl_bad = _scan_flicker(_pop_mp4, cut_times_s=[])
    assert not _fl_bad["passed"] and _fl_bad["flicker_count"] >= 1, _fl_bad
    _fl_cut = _scan_flicker(_pop_mp4, cut_times_s=[5/30.0, 6/30.0, 9/30.0, 10/30.0], cut_margin_s=0.05)
    assert _fl_cut["passed"], _fl_cut

# Phase B zero-token automation assertions: normalize_script_mechanical, auto-approved brief, scaffold, role briefs
from pipeline.factory_ops import normalize_script_mechanical as _norm_sc, compile_compact_agent_brief as _comp_brief
from pipeline.reference_engine import _write_skeleton_brief as _wsb, validate_episode_references as _val_refs
from pipeline.episode_scaffold import scaffold_episode_files as _scaff_ep
import py_compile as _pyc

with _tf_re.TemporaryDirectory() as _auto_d:
    _ae = _Path_re(_auto_d) / "ep999_auto_test"
    (_ae / "build" / "references").mkdir(parents=True, exist_ok=True)
    _ref_img = _ae / "build" / "references" / "ref_01_test.jpg"
    _PILImage.new("RGB", (64, 64), (120, 140, 160)).save(_ref_img)
    (_ae / "build" / "references" / "reference_sheet.jpg").write_bytes(_ref_img.read_bytes())
    _manifest_d = {
        "subject_packs": [{"subject": "Steel Hydraulic Piston", "queries": ["hydraulic piston"]}],
        "refs": [
            {
                "ref_id": "ref_01",
                "subject": "Steel Hydraulic Piston",
                "rel_path": "build/references/ref_01_test.jpg",
                "source_url": "https://commons.wikimedia.org/wiki/File:Piston_test.jpg",
                "license": "CC0",
                "ref_kind": "real_world_photo",
            }
        ],
    }
    (_ae / "build" / "references" / "references_manifest.json").write_text(json.dumps(_manifest_d), encoding="utf-8")
    _sc_data = {
        "episode_id": "ep999_auto_test",
        "title": "How Hydraulic Pistons Stop Runaway Loads 🤔",
        "instagram_caption": "This single steel cylinder stops forty tons instantly without melting its brakes!\\n\\n#engineering",
        "beats": [
            {
                "id": "b1",
                "text": "Watch this   heavy tire slam into the ramp.",
                "pause_after_s": 0.55,
                "sfx": [{"type": "turf_impact", "at_word": "tires"}],
                "visual_spec": {
                    "environment": "asphalt_street",
                    "hero_subjects": ["Steel Hydraulic Piston", "Heavy Rubber Tire"],
                    "hero_action": "Tire compresses piston",
                    "multi_part_proof": "beveled steel rod, machined cylinder housing, bolted end cap",
                },
            }
        ],
    }
    (_ae / "script.json").write_text(json.dumps(_sc_data), encoding="utf-8")
    _nr = _norm_sc(_ae)
    assert _nr["modified"], _nr
    _sc_after = json.loads((_ae / "script.json").read_text(encoding="utf-8"))
    assert _sc_after["beats"][0]["pause_after_s"] == 0.14, _sc_after["beats"][0]["pause_after_s"]
    assert _sc_after["beats"][0]["sfx"][0]["at_word"] == "tire", _sc_after["beats"][0]["sfx"][0]
    assert len(_sc_after["instagram_caption"].splitlines()[0]) <= 55, _sc_after["instagram_caption"]
    _wsb(_ae / "reference_brief.json", _sc_after, _manifest_d, auto_approve=True)
    _rv = _val_refs(_ae, require_approved_brief=True)
    assert _rv["passed"], _rv
    _sf = _scaff_ep(_ae, force=True)
    assert "assets_ep999_auto_test.py" in _sf["created"] and "scene_ep999_auto_test.py" in _sf["created"], _sf
    _pyc.compile(str(_ae / "assets_ep999_auto_test.py"), doraise=True)
    _pyc.compile(str(_ae / "scene_ep999_auto_test.py"), doraise=True)

_ep8 = ROOT_DIR / "episodes" / "ep008_runaway_truck_gravel_ramp"
if _ep8.exists():
    _br_res = _comp_brief(_ep8)
    _rb = _br_res["role_briefs"]
    assert set(_rb.keys()) == {"brief_script_audio", "brief_assets_shaders", "brief_scene_camerawork", "judge_packet"}, _rb
    assert _rb["brief_script_audio"]["approx_tokens"] < 1500, _rb["brief_script_audio"]
    assert _rb["judge_packet"]["approx_tokens"] < _br_res["approx_tokens"], (_rb["judge_packet"], _br_res["approx_tokens"])
    _jp_obj = json.loads(_Path_re(_rb["judge_packet"]["path"]).read_text(encoding="utf-8"))
    _jp_dc = _jp_obj["deterministic_checks"]
    for _req_k in ("shot_cuts", "animation_event_summary", "audio_mix_errors", "audio_telemetry", "intra_beat_sync"):
        assert _req_k in _jp_dc, (_req_k, list(_jp_dc.keys()))

print("REGRESSION_ASSERTIONS_PASS")
"""
    res = subprocess.run(
        [py, "-c", check_code],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    blender_checked = False
    if touched_rel_paths and any(k in p for p in touched_rel_paths for k in ("blender_lib", "asset_harvester", "benchmark_curator", "scene_validator", "reference_engine", "render_engine", "colab_render_backend")):
        blender_bin = shutil.which("blender") or "/opt/homebrew/bin/blender"
        b_expr = (
            f"import sys; sys.path.insert(0, {str(ROOT_DIR)!r}); "
            "from pipeline.blender_lib.stage import clear_scene, configure_render_eevee, configure_render_cycles_gpu, build_zack_highkey_cyclorama, setup_hdri_world, setup_zack_daylight_sky_world, build_beat_environment_set, configure_camera_dof; "
            "from pipeline.blender_lib.compositor import setup_zack_compositor; "
            "from pipeline.blender_lib.materials import make_textured_metal, make_machined_cutaway_steel, make_glowing_cutaway_rim, make_xray_shell_material, make_acrylic_glass, make_automotive_car_paint, make_anisotropic_brushed_metal, make_tinted_automotive_glass, make_vulcanized_tire_rubber, make_mineral_aggregate_stone, make_stylized_skin_material, make_matte_black_material; "
            "from pipeline.blender_lib.camera_rig import create_tracked_camera, attach_catchlight_to_camera, enforce_constant_cut_key, park_object_off_set; "
            "from pipeline.blender_lib.geometry import build_profile_lofted_mesh, part_box, part_cyl, apply_bevel; "
            "from pipeline.blender_lib.episode_runtime import collect_hierarchy, keyframe_visibility, lerp_knots, bind_shot_camera; "
            "from pipeline.blender_lib.props_craft import make_domain_instrument_dial, make_contoured_passenger_seat, make_literal_force_vectors, build_physical_scale_comparator, build_heavy_truck_wheel_assembly; "
            "from pipeline.blender_lib.physics_engine import PhysicsSimulation, settle_granular_bed, bake_simulation_to_keyframes; "
            "from pipeline.blender_lib.uv_pbr import make_uv_wood_pbr, make_uv_printed_can_label_pbr, make_uv_masonry_brick_pbr, make_clean_3d_callout_badge; "
            "from pipeline.blender_lib.asset_library import build_articulated_human_hand, build_pbr_beverage_can, load_curated_cc0_asset, load_scanned_pbr_material; "
            "from pipeline.blender_lib.sim_fx import add_dynamic_wave_ripples, add_advected_particle_stream; "
            "from pipeline.benchmark_curator import validate_episode_benchmarks; "
            "from pipeline.render_engine import partition_frame_ranges, _is_valid_1080x1920_png; "
            "import bpy; clear_scene(); configure_render_cycles_gpu(); assert getattr(bpy.context.scene.cycles, 'denoising_use_gpu', True) is True; assert bpy.context.scene.view_settings.look == 'AgX - Punchy'; setup_hdri_world('hdri_studio_small_09'); "
            "build_beat_environment_set('S0', 'asphalt_street', (0,0,0)); build_beat_environment_set('S1', 'industrial_press_bay', (30,0,0)); build_beat_environment_set('S2', 'dark_macro_cyclorama', (60,0,0)); "
            "make_literal_force_vectors('FV', [((0,0,0.4),(0,0,0.1))]); build_physical_scale_comparator('Hair', 'human_hair'); make_clean_3d_callout_badge('Badge', '32 PSI', 'CAR TIRE'); "
            "make_textured_metal('T'); make_glowing_cutaway_rim('G'); make_xray_shell_material('X'); "
            "_cp = make_automotive_car_paint('CP'); _bm = make_anisotropic_brushed_metal('BM', 'chrome'); _tg = make_tinted_automotive_glass('TG'); _tr = make_vulcanized_tire_rubber('TR'); _ms = make_mineral_aggregate_stone('MS', 'river_pebble'); "
            "_lm = build_profile_lofted_mesh('LM', [(0.0, [(-0.2, 0.0), (0.0, 0.2), (0.2, 0.0)]), (0.5, [(-0.1, 0.0), (0.0, 0.1), (0.1, 0.0)])], _cp); assert len(_lm.data.vertices) >= 6; "
            "_glass = make_acrylic_glass('A'); _outs = [n for n in _glass.node_tree.nodes if n.type == 'OUTPUT_MATERIAL']; assert {'CYCLES', 'EEVEE'}.issubset({n.target for n in _outs}), _outs; "
            "setup_zack_compositor(); _nt = bpy.context.scene.compositing_node_group; _glares = [n for n in _nt.nodes if n.type == 'GLARE']; assert _glares and all(float(n.inputs['Size'].default_value) <= 1.0 for n in _glares); "
            "make_uv_wood_pbr('W'); load_scanned_pbr_material('pbr_oak_wood_fine'); "
            "load_curated_cc0_asset('tool_adjustable_wrench_pbr'); build_pbr_beverage_can('CanFlat', bottom_mode='flat', finish='raw_aluminum'); build_articulated_human_hand('Hand'); "
            "_sky_w, _sky_sun = setup_zack_daylight_sky_world(); assert _sky_w.get('is_zack_daylight_sky') is True; "
            "_tw = build_heavy_truck_wheel_assembly('SmokeWheel', dual_pair=False); assert _tw['root'] is not None; "
            "_sk = make_stylized_skin_material('SmokeSkin'); _mb = make_matte_black_material('SmokeMatteBlack'); assert abs(_mb.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value - 0.90) < 1e-4; "
            "_cam_s, _tgt_s = create_tracked_camera('SmokeCam', (0, -2.0, 0.2), (0, 0, 0)); _cc = attach_catchlight_to_camera(_cam_s); assert _cc.parent == _cam_s; "
            "park_object_off_set(_tgt_s, 1); assert enforce_constant_cut_key(_tgt_s, 1) >= 1; "
            "clear_scene(); _sim = PhysicsSimulation(); bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0,0,-0.05)); _fl = bpy.context.active_object; _fl.scale=(2,2,0.1); bpy.ops.object.transform_apply(scale=True); _sim.add_passive_collider(_fl, 'BOX'); bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.05, location=(0,0,0.5)); _st = bpy.context.active_object; _sim.add_active_body(_st, mass_kg=0.5); settle_granular_bed(_sim, [_st], settle_frames=25); bake_simulation_to_keyframes(_sim, 1, 10, [_st], cleanup_rigidbody=True); assert _st.location.z <= 0.14 and bpy.context.scene.rigidbody_world is None; "
            "print('BLENDER_LIB_SMOKE_PASS')"
        )
        subprocess.run([blender_bin, "-b", "-Y", "--python-exit-code", "1", "--python-expr", b_expr], check=True, timeout=90)
        blender_checked = True

    return {
        "py_compile_files": len(py_files),
        "assertions": res.stdout.strip(),
        "blender_lib_smoke": blender_checked,
        "passed": True,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_copy2(src: Path, dst: Path) -> None:
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _rollback_patch_unlocked(safe_exp_id: str, reason: str = "") -> dict:
    """Restore pre-patch file state from state/patch_backups/<experiment_id>/ (caller holds factory.lock)."""
    patch_dir = resolve_within_root(PATCH_BACKUPS_DIR / safe_exp_id, PATCH_BACKUPS_DIR, reject_symlinks=True)
    manifest_p = patch_dir / "patch_manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Missing patch manifest for rollback: {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    missing_backups: list[str] = []
    for t in manifest["targets"]:
        abs_p = resolve_within_root(Path(t["abs_path"]), ROOT_DIR, reject_symlinks=True)
        bak_p = Path(t["backup_path"])
        if t["existed"]:
            if bak_p.exists():
                _atomic_copy2(bak_p, abs_p)
            else:
                missing_backups.append(t["rel_path"])
        elif not t["existed"] and abs_p.exists():
            abs_p.unlink(missing_ok=True)

    manifest["status"] = "REVERTED"
    manifest["reverted_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["revert_reason"] = reason
    if missing_backups:
        manifest["missing_backups"] = missing_backups
    _atomic_write_text(manifest_p, json.dumps(manifest, indent=2))

    # Ensure reverted state compiles cleanly
    run_regression_suite()
    return manifest


def rollback_patch(experiment_id: str, reason: str = "") -> dict:
    """Restore pre-patch file state from state/patch_backups/<experiment_id>/."""
    safe_exp_id = validate_safe_identifier(experiment_id, "experiment_id")
    with acquire_factory_lock(mode="patch_gate", timeout_s=30.0):
        return _rollback_patch_unlocked(safe_exp_id, reason=reason)


def finalize_patch_with_judge(
    experiment_id: str,
    episode_id: str,
    judge_verdict: str,
    judge_scores: dict[str, float],
    regression_report: dict | None = None,
    learnings: str = "",
) -> dict:
    """Promote patch strictly on explicit PASS verdict AND internally verified regression suite; rollback otherwise."""
    safe_exp_id = validate_safe_identifier(experiment_id, "experiment_id")
    patch_dir = resolve_within_root(PATCH_BACKUPS_DIR / safe_exp_id, PATCH_BACKUPS_DIR, reject_symlinks=True)
    manifest_p = patch_dir / "patch_manifest.json"
    verdict_up = judge_verdict.strip().upper()

    with acquire_factory_lock(mode="patch_gate", timeout_s=30.0):
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        touched = [t["rel_path"] for t in manifest.get("targets", [])]

        # Always run regression verification internally rather than trusting caller-supplied dict
        try:
            verified_reg = run_regression_suite(touched_rel_paths=touched)
        except Exception as exc:
            verified_reg = {"passed": False, "error": str(exc)}

        if verdict_up != "PASS" or not verified_reg.get("passed"):
            rev = _rollback_patch_unlocked(safe_exp_id, reason=f"Judge={verdict_up}, regression={verified_reg}")
            log_experiment(
                experiment_id=safe_exp_id,
                episode_id=episode_id,
                hypothesis=manifest["rationale"],
                changes=touched,
                judge_verdict=f"REVERTED ({verdict_up})",
                judge_scores=judge_scores,
                qa_metrics=verified_reg,
                learnings=f"Auto-rolled back under Part F gate: {learnings}",
            )
            return {"promoted": False, **rev}

        manifest["status"] = "PROMOTED_PASS"
        manifest["promoted_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_text(manifest_p, json.dumps(manifest, indent=2))

        data = load_experiments()
        data.setdefault("active_standards", {})["last_promoted_patch"] = safe_exp_id
        save_experiments(data)

        log_experiment(
            experiment_id=safe_exp_id,
            episode_id=episode_id,
            hypothesis=manifest["rationale"],
            changes=touched,
            judge_verdict="PASS",
            judge_scores=judge_scores,
            qa_metrics=verified_reg,
            learnings=learnings,
        )
        return {"promoted": True, "experiment_id": safe_exp_id, "targets": touched}
