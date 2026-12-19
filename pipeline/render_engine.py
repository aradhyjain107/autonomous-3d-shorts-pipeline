"""Zero-loss parallel & distributed Blender 5.3 render engine.

Provides three strictly lossless render accelerations while keeping ``RENDER_SPEC``
in ``pipeline/config.py`` completely unchanged:
1. Single-compile ``build/scene_compiled.blend`` cached by SHA-256 fingerprint of
   scene code, sibling asset/station modules, ``beat_timings.json``, and ``RENDER_SPEC``.
2. Multi-worker local frame-chunk rendering (default 3 concurrent headless Blender
   workers on Apple Silicon) with crash-resume and corrupt-frame recovery.
3. Fast lossless PNG compression (default ``12`` -> zlib level 1; ``0`` optional when
   disk headroom allows) plus portable multi-machine/GPU shard bundle export & import.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline.config import MIN_FREE_DISK_GB, RENDER_SPEC, ROOT_DIR

def _host_ram_gb() -> float:
    """Return total physical host RAM in GiB (pure stdlib; falls back to 16.0 GiB)."""
    try:
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024.0**3)
    except Exception:
        return 16.0


# On <=20 GB Apple Silicon (16 GB unified memory), macOS caps Metal GPU pool at ~10.6 GB:
# 1 persistent Cycles Metal worker + Metal GPU OIDN saturates all 8 M2 GPU cores with zero Metal OOM.
DEFAULT_CYCLES_LOCAL_WORKERS = 1 if (sys.platform == "darwin" and _host_ram_gb() <= 20.0) else 2
DEFAULT_EEVEE_LOCAL_WORKERS = 3    # 3 workers for rasterized EEVEE
DEFAULT_RENDER_WORKERS = (
    DEFAULT_CYCLES_LOCAL_WORKERS
    if str(RENDER_SPEC.get("engine", "CYCLES")).upper() == "CYCLES"
    else DEFAULT_EEVEE_LOCAL_WORKERS
)
MAX_LOCAL_RENDER_WORKERS = 4
CYCLES_LOCAL_MAX_MICRO_BATCH = 6   # Guided self-scheduling cap for Cycles
EEVEE_LOCAL_MAX_MICRO_BATCH = 12   # Guided self-scheduling cap for EEVEE
DEFAULT_PNG_COMPRESSION = 12  # Maps to zlib level 1 in Blender 5.3: 100% lossless, ~1MB/frame, fast encode
DEFAULT_RENDER_BACKEND = os.environ.get("SHORTS_RENDER_BACKEND", "colab")  # Cloud-first: prefers Colab GPU with auto-troubleshooting, then falls back to local Mac M2
DEFAULT_COLAB_GPU = "L4"         # Ada Lovelace 24GB (auto-cascades L4 -> T4 -> G4 -> A100)
DEFAULT_COLAB_WORKERS = 0        # 0 = auto-tuned per GPU & engine (2 Cycles OptiX workers on L4/G4/A100, 1 on T4)
DEFAULT_COLAB_RUNTIMES = 1       # 1-2 parallel Colab GPU runtimes
DEFAULT_COLAB_BATCH_SIZE = 24    # Frequent async streaming tar batches (~20-35s per checkpoint on Cycles GPU)
# Empirical wall-clock speed model constants (measured on Apple M2 vs Colab Vulkan persistent workers)
LOCAL_M2_STARTUP_SEC = 5.0
LOCAL_M2_SEC_PER_FRAME_3W = 9.96   # Measured ep005 3-worker parallel throughput
LOCAL_M2_SEC_PER_FRAME_1W = 12.40  # Measured ep005 1-worker throughput
COLAB_COLD_BOOT_SEC = 45.0         # Runtime provision + parallel apt + streaming curl|tar Blender 5.3.0
COLAB_WARM_OVERHEAD_SEC = 10.0     # When an active Colab GPU runtime is already running
COLAB_SEC_PER_FRAME_BY_GPU = {
    "T4": 2.5,
    "L4": 1.4,
    "G4": 1.1,
    "A100": 1.2,
}
UNCOMPRESSED_PNG_MB_PER_FRAME = 6.2
COMPRESSED_PNG_MB_PER_FRAME = 1.6
# Empirical 1080x1920 64-sample Cycles + OIDN throughput (used strictly for --hybrid-local tail split)
CYCLES_COLAB_SEC_PER_FRAME_BY_GPU = {
    "T4": 34.0,
    "L4": 15.0,
    "G4": 13.0,
    "A100": 12.0,
}
CYCLES_LOCAL_M2_SEC_PER_FRAME_1W = 82.0
CYCLES_LOCAL_M2_SEC_PER_FRAME_2W = 55.0
HYBRID_LOCAL_TAIL_SAFETY_FACTOR = 0.88  # Ensures slower Mac finishes slightly ahead of Colab (zero tail straggler stall)
HYBRID_LOCAL_MIN_FRAMES = 24


def _blender_bin() -> str:
    return shutil.which("blender") or "/opt/homebrew/bin/blender"


def resolve_local_worker_count(
    requested_workers: int | None,
    num_frames: int,
    engine: str | None = None,
) -> int:
    """Select engine- and RAM-aware local worker count (1 for Cycles on <=16GB macOS, 2 on 24GB+/Linux, 3 for EEVEE)."""
    eng = (engine or RENDER_SPEC.get("engine", "CYCLES")).strip().upper()
    if requested_workers is None or int(requested_workers) <= 0:
        base = DEFAULT_CYCLES_LOCAL_WORKERS if eng == "CYCLES" else DEFAULT_EEVEE_LOCAL_WORKERS
    else:
        base = max(1, min(MAX_LOCAL_RENDER_WORKERS, int(requested_workers)))
    if eng == "CYCLES" and sys.platform == "darwin" and _host_ram_gb() <= 20.0:
        base = 1
    return max(1, min(MAX_LOCAL_RENDER_WORKERS, base, max(1, int(num_frames))))


def compute_threads_per_local_worker(eff_workers: int, cpu_cores: int | None = None) -> int:
    """Partition host CPU cores cleanly across concurrent Blender workers (avoids N*cores oversubscription)."""
    cores = max(2, int(cpu_cores or os.cpu_count() or 8))
    return max(2, cores // max(1, int(eff_workers)))


def _is_valid_1080x1920_png(png_path: Path) -> bool:
    """Pure-stdlib validation that ``png_path`` is a complete, non-truncated 1080x1920 PNG."""
    try:
        st = png_path.stat()
        if st.st_size < 4096:
            return False
        with png_path.open("rb") as fh:
            header = fh.read(24)
            if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
                return False
            w, h = struct.unpack(">II", header[16:24])
            if (w, h) != (int(RENDER_SPEC["width"]), int(RENDER_SPEC["height"])):
                return False
            fh.seek(-12, os.SEEK_END)
            tail = fh.read(12)
            # PNG files end with 12-byte IEND chunk: length=0 (4B), 'IEND' (4B), CRC (4B)
            if tail[4:8] != b"IEND":
                return False
        return True
    except OSError:
        return False


def compute_scene_fingerprint(
    scene_py: Path,
    beat_timings_json: Path,
    png_compression: int = DEFAULT_PNG_COMPRESSION,
) -> str:
    """Compute a deterministic SHA-256 fingerprint covering scene code, sibling modules, timings, and RENDER_SPEC."""
    h = hashlib.sha256()
    ep_dir = scene_py.parent
    h.update(json.dumps(RENDER_SPEC, sort_keys=True).encode("utf-8"))
    h.update(f"|png_compression={int(png_compression)}|".encode("utf-8"))

    watched_files: list[Path] = [scene_py, beat_timings_json]
    watched_files.extend(sorted(ep_dir.glob("assets_*.py")))
    if (ep_dir / "stations").is_dir():
        watched_files.extend(sorted((ep_dir / "stations").glob("*.py")))
    # Also track core blender_lib modules so library upgrades trigger a clean recompile
    blender_lib_dir = ROOT_DIR / "pipeline" / "blender_lib"
    if blender_lib_dir.is_dir():
        watched_files.extend(sorted(blender_lib_dir.glob("*.py")))

    seen: set[Path] = set()
    for path in watched_files:
        rp = path.resolve()
        if rp in seen or not rp.exists():
            continue
        seen.add(rp)
        h.update(rp.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(rp.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def partition_frame_ranges(start_frame: int, end_frame: int, num_parts: int) -> list[tuple[int, int]]:
    """Split inclusive [start_frame, end_frame] into up to ``num_parts`` balanced non-overlapping ranges."""
    if end_frame < start_frame:
        return []
    total = end_frame - start_frame + 1
    parts = max(1, min(int(num_parts), total))
    base = total // parts
    rem = total % parts
    ranges: list[tuple[int, int]] = []
    cursor = start_frame
    for idx in range(parts):
        span = base + (1 if idx < rem else 0)
        ranges.append((cursor, cursor + span - 1))
        cursor += span
    return ranges


def _group_missing_frame_spans(missing_frames: list[int], num_workers: int) -> list[tuple[int, int]]:
    """Group sorted missing frame numbers into contiguous spans, splitting large spans across workers."""
    if not missing_frames:
        return []
    spans: list[tuple[int, int]] = []
    run_start = missing_frames[0]
    prev = missing_frames[0]
    for fno in missing_frames[1:]:
        if fno == prev + 1:
            prev = fno
        else:
            spans.append((run_start, prev))
            run_start = prev = fno
    spans.append((run_start, prev))

    # Partition sorted missing_frames evenly across `num_workers` workers (fixes 1/4+1/4+1/2 bisection skew)
    target = max(1, min(int(num_workers), len(missing_frames)))
    if len(spans) < target:
        base, rem = divmod(len(missing_frames), target)
        balanced_spans: list[tuple[int, int]] = []
        cursor = 0
        for wi in range(target):
            ln = base + (1 if wi < rem else 0)
            sub = missing_frames[cursor : cursor + ln]
            cursor += ln
            if not sub:
                continue
            r_s = sub[0]
            r_p = sub[0]
            for fn in sub[1:]:
                if fn == r_p + 1:
                    r_p = fn
                else:
                    balanced_spans.append((r_s, r_p))
                    r_s = r_p = fn
            balanced_spans.append((r_s, r_p))
        return balanced_spans
    return spans


def _resolve_safe_png_compression(
    frames_dir: Path,
    frame_count: int,
    requested_compression: int,
) -> tuple[int, str | None]:
    """Ensure requested lossless PNG compression fits comfortably within APFS free disk headroom."""
    comp = max(0, min(100, int(requested_compression)))
    if comp >= 11:
        return comp, None

    # Blender maps compression 0..10 to zlib level 0 (uncompressed, ~6.2 MB/frame)
    probe_dir = frames_dir if frames_dir.exists() else frames_dir.parent
    probe_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(probe_dir).free / (1024**3)
    est_gb = (frame_count * UNCOMPRESSED_PNG_MB_PER_FRAME) / 1024.0
    required_gb = max(MIN_FREE_DISK_GB + 3.0, est_gb + 3.0)
    if free_gb < required_gb:
        return (
            DEFAULT_PNG_COMPRESSION,
            f"Free disk {free_gb:.2f} GB < {required_gb:.2f} GB needed for uncompressed lossless PNG; "
            f"using lossless fast compression={DEFAULT_PNG_COMPRESSION} (zlib level 1).",
        )
    return comp, None


def get_cached_compiled_blend(
    scene_py: Path,
    beat_timings_json: Path,
    out_blend: Path | None = None,
    png_compression: int = DEFAULT_PNG_COMPRESSION,
) -> Path | None:
    """Return ``out_blend`` if it exists and matches the current scene/timings fingerprint."""
    blend_path = out_blend or (scene_py.parent / "build" / "scene_compiled.blend")
    meta_path = blend_path.with_suffix(".meta.json")
    if not blend_path.exists() or not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_fp = compute_scene_fingerprint(scene_py, beat_timings_json, png_compression=png_compression)
        if meta.get("fingerprint") == expected_fp:
            return blend_path
    except Exception:
        return None
    return None


def compile_episode_blend(
    scene_py: Path,
    beat_timings_json: Path,
    out_blend: Path | None = None,
    png_compression: int = DEFAULT_PNG_COMPRESSION,
    force: bool = False,
) -> dict:
    """Build and animate ``scene_py`` once inside Blender and save a self-contained packed ``.blend``."""
    blend_path = (out_blend or (scene_py.parent / "build" / "scene_compiled.blend")).resolve()
    meta_path = blend_path.with_suffix(".meta.json")
    comp = max(0, min(100, int(png_compression)))
    fp = compute_scene_fingerprint(scene_py, beat_timings_json, png_compression=comp)

    if not force and blend_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == fp:
                return {**meta, "cached": True, "blend_path": str(blend_path)}
        except Exception:
            pass

    blend_path.parent.mkdir(parents=True, exist_ok=True)
    blend_tmp = blend_path.with_name(f"{blend_path.name}.tmp")
    blend_tmp.unlink(missing_ok=True)
    t0 = time.perf_counter()
    cmd = [
        _blender_bin(),
        "-b",
        "--python-exit-code",
        "1",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--compile",
        str(scene_py.resolve()),
        str(beat_timings_json.resolve()),
        str(blend_tmp),
        str(comp),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if (
        res.returncode != 0
        or "COMPILED_BLEND_OK:" not in (res.stdout or "")
        or not blend_tmp.exists()
        or blend_tmp.stat().st_size == 0
    ):
        blend_tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to compile {scene_py.name} into {blend_path} (rc={res.returncode}): "
            f"{res.stderr[-800:] or res.stdout[-800:]}"
        )
    os.replace(blend_tmp, blend_path)

    dt = round(time.perf_counter() - t0, 2)
    timings = json.loads(beat_timings_json.read_text(encoding="utf-8")) if beat_timings_json.exists() else {}
    total_frames = int(timings.get("total_frames", 850))
    meta = {
        "compiled_utc": datetime.now(timezone.utc).isoformat(),
        "scene_py": str(scene_py.resolve()),
        "beat_timings": str(beat_timings_json.resolve()),
        "blend_path": str(blend_path),
        "fingerprint": fp,
        "total_frames": total_frames,
        "frame_start": 1,
        "frame_end": total_frames,
        "png_compression": comp,
        "render_spec": dict(RENDER_SPEC),
        "blend_size_mb": round(blend_path.stat().st_size / (1024 * 1024), 3),
        "compile_seconds": dt,
        "cached": False,
    }
    meta_tmp = meta_path.with_name(f"{meta_path.name}.tmp")
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    return meta


def _get_warm_colab_gpu_accelerator() -> str | None:
    """Return the accelerator name (e.g. 'L4', 'T4') if an active Colab GPU runtime is already alive, else None."""
    try:
        from pipeline.colab_render_backend import (
            TOKEN_PATH as COLAB_TOKEN_PATH,
            ColabMCPClient,
            _pick_existing_gpu_runtime,
        )
        if not COLAB_TOKEN_PATH.exists():
            return None
        client = ColabMCPClient(interactive_auth=False)
        existing = _pick_existing_gpu_runtime(client.list_runtimes())
        if existing is None:
            return None
        acc = str((existing.get("runtimeSpec") or {}).get("accelerator", "")).upper()
        return acc or "GPU"
    except Exception:
        return None


def _has_warm_colab_gpu_runtime() -> bool:
    """Quickly check whether an active Colab GPU runtime is already alive (drops cold-boot overhead)."""
    return _get_warm_colab_gpu_accelerator() is not None


def _write_render_routing_status(log_dir: Path, payload: dict) -> None:
    """Atomically persist live backend routing/fallback state so monitors never guess why local vs Colab ran."""
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        doc = dict(payload)
        doc["updated_utc"] = datetime.now(timezone.utc).isoformat()
        dst = log_dir / "render_routing.json"
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        os.replace(tmp, dst)
    except Exception:
        pass


def decide_render_backend(
    num_frames: int,
    blend_size_mb: float = 15.0,
    render_backend: str = DEFAULT_RENDER_BACKEND,
    colab_gpu: str = DEFAULT_COLAB_GPU,
    local_workers: int = DEFAULT_RENDER_WORKERS,
    samples: int | None = None,
    warm_colab_runtime: bool | None = None,
    colab_runtimes: int = DEFAULT_COLAB_RUNTIMES,
    ignore_cooldown: bool = False,
) -> dict:
    """Cloud-first / speed-aware render router.

    Modes:
    - ``colab`` (default): Always prefers Colab Cloud GPU first (even for 1-8 lookdev stills),
      runs automated Colab troubleshooting on failure, and automatically falls back to local Mac M2
      if Colab is unauthenticated, in confirmed quota cooldown (with no warm GPU), or fails after troubleshooting.
    - ``colab-only``: Strict cloud-only override (ignores cooldown; raises on Colab failure with zero local fallback).
    - ``auto``: Speed-comparison heuristic (``estimated_colab_s < estimated_local_s``) with Colab troubleshooting + local fallback.
    - ``local``: Explicit local Apple M2 override.
    """
    from pipeline.colab_render_backend import (
        PREFERRED_GPU_ORDER,
        TOKEN_PATH as COLAB_TOKEN_PATH,
        get_colab_gpu_health,
    )

    choice = (render_backend or DEFAULT_RENDER_BACKEND).strip().lower()
    n = max(0, int(num_frames))
    sample_scale = float(samples or RENDER_SPEC["samples_render"]) / float(RENDER_SPEC["samples_render"])

    # Local Mac M2 wall-clock estimate (cannot exceed n concurrent workers when rendering < workers frames)
    eff_local_w = max(1, min(MAX_LOCAL_RENDER_WORKERS, int(local_workers), max(1, n)))
    local_spf = (LOCAL_M2_SEC_PER_FRAME_1W if eff_local_w == 1 else LOCAL_M2_SEC_PER_FRAME_3W) * sample_scale
    est_local_s = round(LOCAL_M2_STARTUP_SEC + n * local_spf, 2)

    token_ready = COLAB_TOKEN_PATH.exists()
    check_health = (not ignore_cooldown) and choice in ("colab", "auto") and token_ready
    health = get_colab_gpu_health() if check_health else {}
    active_gpu_cd = health.get("gpu_cooldowns") or {}
    known_gpus = [g for g in PREFERRED_GPU_ORDER if g in COLAB_SEC_PER_FRAME_BY_GPU]
    all_individual_cooled = bool(known_gpus) and all(g in active_gpu_cd for g in known_gpus)
    cooldown_blocks_cold = bool(health.get("all_gpus_cooldown_active")) or all_individual_cooled

    # Detect already-alive warm Colab GPU runtime for small auto batches (1..16) OR whenever cold-boot is in cooldown
    # (so an existing warm GPU runtime is still reused even if new runtime creation is cooled down!).
    warm_acc: str | None = None
    if warm_colab_runtime is not None:
        is_warm = bool(warm_colab_runtime)
    elif token_ready and (
        (choice == "auto" and (1 <= n <= 16 or cooldown_blocks_cold))
        or (choice == "colab" and cooldown_blocks_cold)
    ):
        warm_acc = _get_warm_colab_gpu_accelerator()
        is_warm = warm_acc is not None
    else:
        is_warm = False

    gpu_key = (colab_gpu or DEFAULT_COLAB_GPU).upper()
    if gpu_key == "AUTO":
        gpu_key = DEFAULT_COLAB_GPU
    if is_warm and warm_acc and warm_acc in COLAB_SEC_PER_FRAME_BY_GPU:
        effective_gpu = warm_acc
    else:
        effective_gpu = gpu_key
        if not is_warm and active_gpu_cd and effective_gpu in active_gpu_cd:
            for cand in known_gpus:
                if cand not in active_gpu_cd:
                    effective_gpu = cand
                    break

    eff_rt = max(1, min(3, int(colab_runtimes))) if n >= 120 else 1
    colab_spf = (COLAB_SEC_PER_FRAME_BY_GPU.get(effective_gpu, COLAB_SEC_PER_FRAME_BY_GPU["T4"]) / eff_rt) * sample_scale
    boot_s = COLAB_WARM_OVERHEAD_SEC if is_warm else COLAB_COLD_BOOT_SEC
    upload_s = max(3.0, float(blend_size_mb) / 6.0)
    est_colab_s = round(boot_s + upload_s + n * colab_spf, 2)

    base_meta = {
        "estimated_colab_s": est_colab_s,
        "estimated_local_s": est_local_s,
        "warm_colab_runtime": is_warm,
        "colab_token_ready": token_ready,
        "effective_colab_gpu": effective_gpu,
        "colab_cooldown_active": bool(cooldown_blocks_cold and not is_warm),
    }

    if choice == "local":
        return {"use_colab": False, "reason": "explicit_local_override", **base_meta}
    if choice == "colab-only":
        return {"use_colab": True, "reason": "explicit_colab_only_override", **base_meta}
    if not token_ready:
        return {
            "use_colab": False,
            "reason": "colab_oauth_token_missing_fallback_local",
            **{**base_meta, "warm_colab_runtime": False},
        }
    if cooldown_blocks_cold and not is_warm:
        if health.get("all_gpus_cooldown_active"):
            rem_s = health.get("all_gpus_cooldown_remaining_s", 0)
            cd_reason = health.get("all_gpus_reason") or "quota/precondition exhausted"
            return {
                "use_colab": False,
                "reason": f"colab_gpu_quota_cooldown_fallback_local({rem_s}s left: {cd_reason[:140]})",
                **base_meta,
            }
        min_rem = round(max(0.0, min(active_gpu_cd[g] for g in known_gpus) - time.time()), 1)
        return {
            "use_colab": False,
            "reason": f"colab_all_gpus_cooled_down_fallback_local({min_rem}s left across {','.join(known_gpus)})",
            **base_meta,
        }
    if choice == "colab":
        return {
            "use_colab": True,
            "reason": f"cloud_first_prefer_colab(gpu={effective_gpu}, warm={is_warm}, fallback_local_on_failure=True)",
            **base_meta,
        }

    if est_colab_s < est_local_s:
        return {
            "use_colab": True,
            "reason": f"colab_faster({est_colab_s}s<{est_local_s}s for {n} frames on {effective_gpu}, warm={is_warm})",
            **base_meta,
        }
    return {
        "use_colab": False,
        "reason": f"local_faster_or_equal({est_local_s}s<={est_colab_s}s for {n} frames vs {effective_gpu}, warm={is_warm})",
        **base_meta,
    }


def compute_hybrid_local_frame_split(
    missing_frames: list[int],
    *,
    backend_choice: str,
    effective_colab_gpu: str | None,
    colab_runtimes: int = 1,
    eff_local_workers: int = 1,
    engine: str | None = None,
    frames_dir: Path | None = None,
    free_disk_gb_override: float | None = None,
) -> tuple[list[int], list[int], dict]:
    """Split ``missing_frames`` into ascending ``colab_slice`` (head) and descending ``local_slice`` (tail).

    Works for ``backend_choice`` in ``("colab", "auto")`` whenever ``--hybrid-local`` is requested,
    never activates on ``"colab-only"``, checks local disk headroom first, accounts for T4/L4 Cycles
    throughput ratios (and any already-warm Colab GPU), and orders ``local_slice`` descending from the
    highest frame down so Colab (forward) and Mac Metal (backward) converge cleanly toward the middle.
    """
    sorted_frames = sorted(set(int(f) for f in missing_frames))
    choice = (backend_choice or DEFAULT_RENDER_BACKEND).strip().lower()
    if choice in ("colab-only", "local") or len(sorted_frames) < HYBRID_LOCAL_MIN_FRAMES:
        return sorted_frames, [], {
            "enabled": False,
            "reason": "colab_only_or_local" if choice in ("colab-only", "local") else f"too_few_frames({len(sorted_frames)}<{HYBRID_LOCAL_MIN_FRAMES})",
        }

    # Guard local disk space before enabling dual-stream rendering
    est_png_gb = (len(sorted_frames) * COMPRESSED_PNG_MB_PER_FRAME) / 1024.0
    req_free_gb = float(MIN_FREE_DISK_GB) + min(1.5, est_png_gb)
    if free_disk_gb_override is not None:
        free_gb = float(free_disk_gb_override)
    elif frames_dir is not None:
        probe_dir = frames_dir if frames_dir.exists() else frames_dir.parent
        free_gb = shutil.disk_usage(probe_dir).free / (1024 ** 3)
    else:
        free_gb = 999.0
    if free_gb < req_free_gb:
        return sorted_frames, [], {
            "enabled": False,
            "reason": f"low_disk_headroom({free_gb:.2f}GB<{req_free_gb:.2f}GB)",
        }

    eng = (engine or RENDER_SPEC.get("engine", "CYCLES")).strip().upper()
    gpu_key = (effective_colab_gpu or DEFAULT_COLAB_GPU).strip().upper()
    if gpu_key == "AUTO":
        gpu_key = DEFAULT_COLAB_GPU

    # Resolve against active per-GPU cooldowns if caller passed an un-cascaded GPU key
    try:
        from pipeline.colab_render_backend import PREFERRED_GPU_ORDER, get_colab_gpu_health
        health = get_colab_gpu_health()
        cd = health.get("gpu_cooldowns") or {}
        if cd and gpu_key in cd:
            for cand in PREFERRED_GPU_ORDER:
                if cand in CYCLES_COLAB_SEC_PER_FRAME_BY_GPU and cand not in cd:
                    gpu_key = cand
                    break
    except Exception:
        pass

    eff_rt = max(1, int(colab_runtimes))
    if eng == "CYCLES":
        colab_spf = CYCLES_COLAB_SEC_PER_FRAME_BY_GPU.get(gpu_key, CYCLES_COLAB_SEC_PER_FRAME_BY_GPU["T4"]) / eff_rt
        local_spf = CYCLES_LOCAL_M2_SEC_PER_FRAME_1W if int(eff_local_workers) <= 1 else CYCLES_LOCAL_M2_SEC_PER_FRAME_2W
    else:
        colab_spf = COLAB_SEC_PER_FRAME_BY_GPU.get(gpu_key, COLAB_SEC_PER_FRAME_BY_GPU["T4"]) / eff_rt
        local_spf = LOCAL_M2_SEC_PER_FRAME_1W if int(eff_local_workers) <= 1 else LOCAL_M2_SEC_PER_FRAME_3W

    raw_share = colab_spf / (colab_spf + local_spf)
    tuned_share = raw_share * HYBRID_LOCAL_TAIL_SAFETY_FACTOR
    local_n = max(6, min(len(sorted_frames) // 2, int(round(len(sorted_frames) * tuned_share))))
    if len(sorted_frames) - local_n < 12:
        return sorted_frames, [], {"enabled": False, "reason": "slice_too_small"}

    colab_slice = sorted_frames[:-local_n]
    # Reverse tail order (e.g. 777 -> 601) so Mac works backward from the end while Colab works forward
    local_slice = list(reversed(sorted_frames[-local_n:]))
    return colab_slice, local_slice, {
        "enabled": True,
        "effective_gpu": gpu_key,
        "engine": eng,
        "colab_spf_est": round(colab_spf, 2),
        "local_spf_est": round(local_spf, 2),
        "local_share": round(local_n / len(sorted_frames), 4),
        "colab_frames_assigned": len(colab_slice),
        "local_frames_assigned": len(local_slice),
        "local_direction": "descending_tail",
    }


def _claim_next_micro_batch(
    queue_path: Path,
    lock_path: Path,
    max_batch_size: int,
    num_workers: int,
    worker_id: int,
) -> list[int]:
    """Atomically claim the next contiguous micro-batch (or 1 sparse frame) via POSIX flock."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            data = json.loads(queue_path.read_text(encoding="utf-8"))
            frames = data.get("frames") or []
            cursor = int(data.get("cursor", 0))
            remaining = len(frames) - cursor
            if remaining <= 0:
                return []

            step = 0
            if remaining > 1:
                diff = int(frames[cursor + 1]) - int(frames[cursor])
                if diff in (1, -1):
                    step = diff
            if step == 0:
                take = 1
            else:
                guided = max(1, remaining // max(2, int(num_workers) * 2))
                cap = max(1, min(int(max_batch_size), guided))
                take = 1
                while take < cap and (cursor + take) < len(frames):
                    if int(frames[cursor + take]) - int(frames[cursor + take - 1]) == step:
                        take += 1
                    else:
                        break

            claimed = [int(f) for f in frames[cursor : cursor + take]]
            data["cursor"] = cursor + take
            tmp = queue_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, queue_path)
            return claimed
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _record_completed_batch(
    queue_path: Path,
    lock_path: Path,
    worker_id: int,
    batch: list[int],
) -> None:
    """Atomically append a completed batch record to the shared work-stealing queue JSON."""
    if not batch:
        return
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            data = json.loads(queue_path.read_text(encoding="utf-8"))
            completed = data.setdefault("completed_batches", [])
            completed.append(
                {
                    "worker": int(worker_id),
                    "frame_start": int(min(batch)),
                    "frame_end": int(max(batch)),
                    "count": len(batch),
                }
            )
            tmp = queue_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, queue_path)
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _run_local_blender_workers(
    blend_path: Path,
    frames_dir: Path,
    missing_frames: list[int],
    eff_workers: int,
    log_dir: Path,
    log_prefix: str = "worker",
    preserve_order: bool = False,
) -> list[dict]:
    """Execute ``missing_frames`` locally across persistent work-stealing headless Blender workers."""
    if preserve_order:
        seen_f: set[int] = set()
        ordered_frames: list[int] = []
        for f in missing_frames:
            fi = int(f)
            if fi not in seen_f:
                seen_f.add(fi)
                ordered_frames.append(fi)
    else:
        ordered_frames = sorted(set(int(f) for f in missing_frames))
    if not ordered_frames:
        return []

    worker_count = resolve_local_worker_count(eff_workers, len(ordered_frames))
    threads_per_worker = compute_threads_per_local_worker(worker_count)
    is_cycles = str(RENDER_SPEC.get("engine", "CYCLES")).upper() == "CYCLES"
    max_batch = CYCLES_LOCAL_MAX_MICRO_BATCH if is_cycles else EEVEE_LOCAL_MAX_MICRO_BATCH

    log_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    run_tag = f"{log_prefix}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    queue_path = log_dir / f".{run_tag}_queue.json"
    lock_path = log_dir / f".{run_tag}_queue.lock"
    queue_path.write_text(
        json.dumps({"frames": ordered_frames, "cursor": 0, "completed_batches": []}),
        encoding="utf-8",
    )

    blender_bin = _blender_bin()
    active: list[tuple[int, subprocess.Popen, Path, object]] = []
    try:
        for w_idx in range(worker_count):
            log_path = log_dir / f"{log_prefix}_{w_idx + 1}_dynamic.log"
            log_fh = log_path.open("w", encoding="utf-8")
            cmd = [
                blender_bin,
                "-b",
                "-Y",
                str(blend_path),
                "-t",
                str(threads_per_worker),
                "--python-exit-code",
                "1",
                "--python",
                str(Path(__file__).resolve()),
                "--",
                "--local-worker",
                str(queue_path),
                str(lock_path),
                str(frames_dir),
                str(max_batch),
                str(worker_count),
                str(w_idx + 1),
                str(threads_per_worker),
            ]
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
            active.append((w_idx, proc, log_path, log_fh))

        while active:
            time.sleep(0.25)
            still_running = []
            for w_idx, proc, log_path, log_fh in active:
                rc = proc.poll()
                if rc is None:
                    still_running.append((w_idx, proc, log_path, log_fh))
                    continue
                log_fh.close()
                if rc != 0:
                    tail = log_path.read_text(encoding="utf-8", errors="ignore")[-800:]
                    raise RuntimeError(
                        f"Parallel Blender worker #{w_idx + 1} failed (rc={rc}): {tail}"
                    )
            active = still_running

        final_doc = json.loads(queue_path.read_text(encoding="utf-8"))
        return [
            {
                "worker": b["worker"],
                "frame_start": b["frame_start"],
                "frame_end": b["frame_end"],
            }
            for b in (final_doc.get("completed_batches") or [])
        ]
    except Exception:
        for _w_idx, proc, _lp, log_fh in active:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                log_fh.close()
            except Exception:
                pass
        raise
    finally:
        for _w_idx, proc, _lp, log_fh in active:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=5)
                    except Exception:
                        pass
                except Exception:
                    pass
            else:
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
            try:
                log_fh.close()
            except Exception:
                pass
        queue_path.unlink(missing_ok=True)
        lock_path.unlink(missing_ok=True)


def render_episode_parallel(
    scene_py: Path,
    beat_timings_json: Path,
    frames_dir: Path,
    workers: int = DEFAULT_RENDER_WORKERS,
    png_compression: int = DEFAULT_PNG_COMPRESSION,
    compiled_blend: Path | None = None,
    resume: bool = True,
    frame_start: int = 1,
    frame_end: int | None = None,
    force_recompile: bool = False,
    render_backend: str = DEFAULT_RENDER_BACKEND,
    colab_gpu: str = DEFAULT_COLAB_GPU,
    colab_workers: int = DEFAULT_COLAB_WORKERS,
    colab_runtimes: int = DEFAULT_COLAB_RUNTIMES,
    colab_batch_size: int = DEFAULT_COLAB_BATCH_SIZE,
    hybrid_local: bool = False,
) -> dict:
    """Render an episode's frames via Colab MCP GPU (auto/colab, 1-2 runtimes, optional hybrid Mac co-render) or local M2."""
    timings = json.loads(beat_timings_json.read_text(encoding="utf-8")) if beat_timings_json.exists() else {}
    f_start = max(1, int(frame_start))
    f_end = int(frame_end) if frame_end is not None else int(timings.get("total_frames", 850))
    total_expected = max(0, f_end - f_start + 1)
    if total_expected == 0:
        raise ValueError(f"Empty frame range [{f_start}, {f_end}]")

    eff_workers = resolve_local_worker_count(workers, total_expected)
    eff_comp, disk_warning = _resolve_safe_png_compression(frames_dir, total_expected, png_compression)

    compile_meta = compile_episode_blend(
        scene_py=scene_py,
        beat_timings_json=beat_timings_json,
        out_blend=compiled_blend,
        png_compression=eff_comp,
        force=force_recompile,
    )
    blend_path = Path(compile_meta["blend_path"])

    frames_dir.mkdir(parents=True, exist_ok=True)
    corrupt_removed = 0
    existing_valid = 0
    missing_frames: list[int] = []

    if not resume:
        for fno in range(f_start, f_end + 1):
            (frames_dir / f"frame_{fno:04d}.png").unlink(missing_ok=True)
        missing_frames = list(range(f_start, f_end + 1))
    else:
        for fno in range(f_start, f_end + 1):
            fp = frames_dir / f"frame_{fno:04d}.png"
            if fp.exists():
                if _is_valid_1080x1920_png(fp):
                    existing_valid += 1
                else:
                    fp.unlink(missing_ok=True)
                    corrupt_removed += 1
                    missing_frames.append(fno)
            else:
                missing_frames.append(fno)

    t_render_start = time.perf_counter()
    chunks_run: list[dict] = []
    backend_used = "local_parallel"
    colab_meta: dict | None = None
    colab_fallback_reason: str | None = None
    hybrid_meta: dict | None = None

    blend_size_mb = round(blend_path.stat().st_size / (1024 * 1024), 3) if blend_path.exists() else 15.0
    is_cycles = str(RENDER_SPEC.get("engine", "CYCLES")).upper() == "CYCLES"
    actual_samples = int(RENDER_SPEC.get("cycles_samples", 64)) if is_cycles else int(RENDER_SPEC["samples_render"])
    routing_decision = decide_render_backend(
        num_frames=len(missing_frames),
        blend_size_mb=blend_size_mb,
        render_backend=render_backend,
        colab_gpu=colab_gpu,
        local_workers=eff_workers,
        colab_runtimes=colab_runtimes,
        samples=actual_samples,
    )

    backend_choice = (render_backend or DEFAULT_RENDER_BACKEND).strip().lower()
    log_dir = scene_py.parent / "build" / "render_logs"
    if missing_frames:
        _write_render_routing_status(
            log_dir,
            {
                "stage": "full_render",
                "status": "DISPATCHING_COLAB" if routing_decision["use_colab"] else "RUNNING_LOCAL",
                "frames_missing": len(missing_frames),
                "total_expected": total_expected,
                "routing_decision": routing_decision,
                "colab_fallback_reason": None,
            },
        )
        print(
            f"[render_router] full_render ({len(missing_frames)} frames): "
            f"{'COLAB' if routing_decision['use_colab'] else 'LOCAL'} — {routing_decision['reason']}",
            file=sys.stderr,
            flush=True,
        )

    if missing_frames and routing_decision["use_colab"]:
        from pipeline.colab_render_backend import render_episode_on_colab

        local_hybrid_slice: list[int] = []
        colab_slice = list(missing_frames)
        hybrid_split_plan: dict = {}
        if hybrid_local:
            warm_hybrid_gpu = _get_warm_colab_gpu_accelerator() if routing_decision.get("colab_token_ready") else None
            colab_slice, local_hybrid_slice, hybrid_split_plan = compute_hybrid_local_frame_split(
                missing_frames,
                backend_choice=backend_choice,
                effective_colab_gpu=warm_hybrid_gpu or routing_decision.get("effective_colab_gpu") or colab_gpu,
                colab_runtimes=colab_runtimes,
                eff_local_workers=eff_workers,
                frames_dir=frames_dir,
            )
            if local_hybrid_slice:
                print(
                    f"[render_router] --hybrid-local active ({hybrid_split_plan['effective_gpu']} + Mac Metal): "
                    f"Colab renders {len(colab_slice)} frames ({colab_slice[0]}..{colab_slice[-1]}) | "
                    f"Mac renders {len(local_hybrid_slice)} tail frames backward ({local_hybrid_slice[0]}->{local_hybrid_slice[-1]})",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                print(
                    f"[render_router] --hybrid-local skipped ({hybrid_split_plan.get('reason')}); keeping all {len(colab_slice)} frames on Colab.",
                    file=sys.stderr,
                    flush=True,
                )

        local_thread = None
        local_hybrid_err: list[Exception] = []
        local_hybrid_chunks: list[dict] = []
        if local_hybrid_slice:
            import threading

            def _run_hybrid_local() -> None:
                try:
                    local_hybrid_chunks.extend(
                        _run_local_blender_workers(
                            blend_path=blend_path,
                            frames_dir=frames_dir,
                            missing_frames=local_hybrid_slice,
                            eff_workers=eff_workers,
                            log_dir=log_dir,
                            log_prefix="hybrid_local",
                            preserve_order=True,
                        )
                    )
                except Exception as exc:
                    local_hybrid_err.append(exc)

            local_thread = threading.Thread(target=_run_hybrid_local, daemon=True)
            local_thread.start()

        try:
            colab_slice_est_local_s = routing_decision["estimated_local_s"]
            if local_hybrid_slice:
                eff_local_w_slice = max(1, min(MAX_LOCAL_RENDER_WORKERS, eff_workers, max(1, len(colab_slice))))
                slice_spf = LOCAL_M2_SEC_PER_FRAME_1W if eff_local_w_slice == 1 else LOCAL_M2_SEC_PER_FRAME_3W
                colab_slice_est_local_s = round(LOCAL_M2_STARTUP_SEC + len(colab_slice) * slice_spf, 2)
            colab_meta = render_episode_on_colab(
                blend_path=blend_path,
                frames_dir=frames_dir,
                total_frames=f_end,
                missing_frames=colab_slice,
                workers=(int(colab_workers) if int(colab_workers) > 0 else None),
                batch_size=max(1, int(colab_batch_size)),
                preferred_gpu=routing_decision.get("effective_colab_gpu") or colab_gpu,
                num_runtimes=max(1, int(colab_runtimes)),
                cleanup_runtime=True,
                interactive_auth=False,
                samples=actual_samples,
                est_local_s=colab_slice_est_local_s,
                enforce_faster_than_local=(backend_choice == "auto"),
                ignore_cooldown=(backend_choice == "colab-only"),
            )
            backend_used = "colab_hybrid_local" if local_hybrid_slice else "colab_mcp"
            _write_render_routing_status(
                log_dir,
                {
                    "stage": "full_render",
                    "status": "COLAB_COMPLETE",
                    "backend": backend_used,
                    "routing_decision": routing_decision,
                    "colab_accelerator": colab_meta.get("accelerator") or colab_meta.get("accelerators"),
                    "colab_fallback_reason": None,
                },
            )
        except Exception as exc:
            if backend_choice == "colab-only":
                if local_thread is not None:
                    local_thread.join()
                raise
            colab_fallback_reason = f"{type(exc).__name__}: {exc}"
            print(
                f"[render_router] Colab failed after troubleshooting -> falling back to local M2: {colab_fallback_reason}",
                file=sys.stderr,
                flush=True,
            )
            _write_render_routing_status(
                log_dir,
                {
                    "stage": "full_render",
                    "status": "FALLBACK_TO_LOCAL",
                    "backend": "local_parallel",
                    "routing_decision": routing_decision,
                    "troubleshooting_attempted": True,
                    "colab_fallback_reason": colab_fallback_reason,
                },
            )
        finally:
            if local_thread is not None:
                local_thread.join()

        if local_hybrid_chunks:
            chunks_run.extend(local_hybrid_chunks)
        if local_hybrid_slice:
            hybrid_meta = {
                **hybrid_split_plan,
                "enabled": True,
                "colab_frames_assigned": len(colab_slice),
                "local_frames_assigned": len(local_hybrid_slice),
                "local_error": str(local_hybrid_err[0]) if local_hybrid_err else None,
            }

        # Re-scan frames_dir so every frame streamed back from Colab or finished by hybrid local is preserved
        missing_frames = [
            fno
            for fno in range(f_start, f_end + 1)
            if not _is_valid_1080x1920_png(frames_dir / f"frame_{fno:04d}.png")
        ]
        if missing_frames and colab_fallback_reason and len(missing_frames) < total_expected - existing_valid:
            backend_used = "colab_partial_then_local"

    if missing_frames:
        chunks_run.extend(
            _run_local_blender_workers(
                blend_path=blend_path,
                frames_dir=frames_dir,
                missing_frames=missing_frames,
                eff_workers=eff_workers,
                log_dir=log_dir,
            )
        )

    # Final lossless integrity check across all requested frames
    still_missing = [
        fno for fno in range(f_start, f_end + 1) if not _is_valid_1080x1920_png(frames_dir / f"frame_{fno:04d}.png")
    ]
    if still_missing:
        raise RuntimeError(
            f"Render integrity check failed: {len(still_missing)} missing/corrupt 1080x1920 PNGs "
            f"(first 10: {still_missing[:10]})"
        )

    render_s = round(time.perf_counter() - t_render_start, 2)
    rendered_total = max(0, total_expected - existing_valid)
    reported_workers = 0
    if rendered_total > 0:
        if backend_used.startswith("colab") and isinstance(colab_meta, dict):
            if colab_meta.get("workers_used"):
                reported_workers = int(colab_meta["workers_used"])
            elif isinstance(colab_meta.get("shards"), list):
                reported_workers = sum(int(s.get("workers_used", 0)) for s in colab_meta["shards"] if isinstance(s, dict))
            else:
                reported_workers = int(colab_workers)
        else:
            reported_workers = min(eff_workers, max(1, rendered_total))
    return {
        "backend": backend_used,
        "routing_decision": routing_decision,
        "colab": colab_meta,
        "hybrid_local": hybrid_meta,
        "colab_fallback_reason": colab_fallback_reason,
        "blend_path": str(blend_path),
        "blend_cached": bool(compile_meta.get("cached")),
        "compile_seconds": compile_meta.get("compile_seconds", 0.0),
        "workers_used": reported_workers,
        "png_compression": eff_comp,
        "disk_warning": disk_warning,
        "frame_start": f_start,
        "frame_end": f_end,
        "total_frames": total_expected,
        "reused_existing_frames": existing_valid,
        "corrupt_frames_repaired": corrupt_removed,
        "rendered_now": rendered_total,
        "render_seconds": render_s,
        "sec_per_rendered_frame": round(render_s / rendered_total, 3) if rendered_total else 0.0,
        "chunks": chunks_run,
    }


def render_lookdev_stills_smart(
    episode_dir: Path,
    render_backend: str = DEFAULT_RENDER_BACKEND,
    colab_gpu: str = DEFAULT_COLAB_GPU,
    colab_workers: int = DEFAULT_COLAB_WORKERS,
    local_workers: int = DEFAULT_RENDER_WORKERS,
    png_compression: int = DEFAULT_PNG_COMPRESSION,
    compiled_blend: Path | None = None,
    force: bool = False,
    cleanup_runtime: bool = True,
) -> dict:
    """Render per-beat lookdev stills (`frame_00_hook.png` + `beat_NN_<id>.png`) using the speed-first router.

    Routes to Colab Cloud GPU whenever faster than local Mac M2 (e.g., full 10-13 beat lookdev pass,
    or >=2 stills when a Colab GPU runtime is warm); routes to Mac M2 ONLY when local is faster
    (e.g., 1-8 tweaked stills on a cold boot) or if Colab quota is busy.
    """
    from pipeline.qa_auditor import _collect_beat_probe_specs

    script_p = episode_dir / "script.json"
    timings_p = episode_dir / "build" / "beat_timings.json"
    scene_cands = sorted(episode_dir.glob("scene_*.py"))
    if not scene_cands:
        raise FileNotFoundError(f"No scene_*.py found in {episode_dir}")
    if not script_p.exists() or not timings_p.exists():
        raise FileNotFoundError(f"Missing script.json or beat_timings.json in {episode_dir}")

    script = json.loads(script_p.read_text(encoding="utf-8"))
    timings = json.loads(timings_p.read_text(encoding="utf-8"))
    all_specs = _collect_beat_probe_specs(script, timings)

    lookdev_dir = episode_dir / "build" / "lookdev"
    lookdev_dir.mkdir(parents=True, exist_ok=True)

    # Map each target lookdev filename -> exact frame number to render
    target_map: list[tuple[Path, int]] = []
    if all_specs:
        target_map.append((lookdev_dir / "frame_00_hook.png", int(all_specs[0]["frame_probe"])))
        for idx, sp in enumerate(all_specs[1:], start=1):
            target_map.append((lookdev_dir / f"beat_{idx:02d}_{sp['beat_id']}.png", int(sp["frame_probe"])))

    needed_targets = [
        (dst, fno)
        for dst, fno in target_map
        if force or not _is_valid_1080x1920_png(dst)
    ]
    if not needed_targets:
        return {
            "status": "ALREADY_COMPLETE",
            "backend": "cached",
            "lookdev_dir": str(lookdev_dir),
            "stills_total": len(target_map),
            "stills_rendered": 0,
        }

    compile_meta = compile_episode_blend(
        scene_py=scene_cands[0],
        beat_timings_json=timings_p,
        out_blend=compiled_blend,
        png_compression=png_compression,
    )
    blend_path = Path(compile_meta["blend_path"])
    blend_size_mb = round(blend_path.stat().st_size / (1024 * 1024), 3) if blend_path.exists() else 15.0
    unique_frames = sorted({fno for _, fno in needed_targets})

    # Price routing at exact active engine sample count (Cycles 64 samples vs EEVEE 24 samples)
    is_cycles = str(RENDER_SPEC.get("engine", "CYCLES")).upper() == "CYCLES"
    actual_samples = int(RENDER_SPEC.get("cycles_samples", 64)) if is_cycles else int(RENDER_SPEC["samples_render"])
    routing = decide_render_backend(
        num_frames=len(unique_frames),
        blend_size_mb=blend_size_mb,
        render_backend=render_backend,
        colab_gpu=colab_gpu,
        local_workers=local_workers,
        samples=actual_samples,
    )

    t0 = time.perf_counter()
    backend_used = "local_parallel"
    colab_meta: dict | None = None
    fallback_reason: str | None = None
    log_dir = episode_dir / "build" / "render_logs"
    backend_choice = (render_backend or DEFAULT_RENDER_BACKEND).strip().lower()
    _write_render_routing_status(
        log_dir,
        {
            "stage": "lookdev",
            "status": "DISPATCHING_COLAB" if routing["use_colab"] else "RUNNING_LOCAL",
            "frames_missing": len(unique_frames),
            "routing_decision": routing,
            "colab_fallback_reason": None,
        },
    )
    print(
        f"[render_router] lookdev ({len(unique_frames)} stills): "
        f"{'COLAB' if routing['use_colab'] else 'LOCAL'} — {routing['reason']}",
        file=sys.stderr,
        flush=True,
    )

    staging_dir = lookdev_dir / f".staging_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        remaining_frames = list(unique_frames)

        if routing["use_colab"]:
            from pipeline.colab_render_backend import render_episode_on_colab

            try:
                colab_meta = render_episode_on_colab(
                    blend_path=blend_path,
                    frames_dir=staging_dir,
                    total_frames=max(unique_frames),
                    missing_frames=unique_frames,
                    workers=(int(colab_workers) if int(colab_workers) > 0 else None),
                    batch_size=max(len(unique_frames), 1),
                    preferred_gpu=routing.get("effective_colab_gpu") or colab_gpu,
                    num_runtimes=1,
                    cleanup_runtime=cleanup_runtime,
                    interactive_auth=False,
                    samples=actual_samples,
                    est_local_s=routing["estimated_local_s"],
                    enforce_faster_than_local=(backend_choice == "auto"),
                    ignore_cooldown=(backend_choice == "colab-only"),
                )
                backend_used = "colab_mcp"
                _write_render_routing_status(
                    log_dir,
                    {
                        "stage": "lookdev",
                        "status": "COLAB_COMPLETE",
                        "backend": backend_used,
                        "routing_decision": routing,
                        "colab_accelerator": colab_meta.get("accelerator") if isinstance(colab_meta, dict) else None,
                        "colab_fallback_reason": None,
                    },
                )
                remaining_frames = [
                    fno for fno in unique_frames
                    if not _is_valid_1080x1920_png(staging_dir / f"frame_{fno:04d}.png")
                ]
            except Exception as exc:
                if backend_choice == "colab-only":
                    raise
                fallback_reason = f"{type(exc).__name__}: {exc}"
                print(
                    f"[render_router] lookdev Colab failed after troubleshooting -> falling back to local M2: {fallback_reason}",
                    file=sys.stderr,
                    flush=True,
                )
                _write_render_routing_status(
                    log_dir,
                    {
                        "stage": "lookdev",
                        "status": "FALLBACK_TO_LOCAL",
                        "backend": "local_parallel",
                        "routing_decision": routing,
                        "troubleshooting_attempted": True,
                        "colab_fallback_reason": fallback_reason,
                    },
                )
                remaining_frames = [
                    fno for fno in unique_frames
                    if not _is_valid_1080x1920_png(staging_dir / f"frame_{fno:04d}.png")
                ]

        if remaining_frames:
            eff_w = resolve_local_worker_count(local_workers, len(remaining_frames))
            _run_local_blender_workers(
                blend_path=blend_path,
                frames_dir=staging_dir,
                missing_frames=remaining_frames,
                eff_workers=eff_w,
                log_dir=log_dir,
                log_prefix="lookdev_worker",
            )

        targets_by_fno: dict[int, list[Path]] = {}
        for dst, fno in needed_targets:
            targets_by_fno.setdefault(fno, []).append(dst)
        for fno, dsts in targets_by_fno.items():
            src = staging_dir / f"frame_{fno:04d}.png"
            if not _is_valid_1080x1920_png(src):
                raise RuntimeError(f"Missing/corrupt rendered lookdev frame {fno} for {dsts[0].name}")
            for dst in dsts[:-1]:
                shutil.copy2(src, dst)
            os.replace(src, dsts[-1])
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    dt = round(time.perf_counter() - t0, 2)
    return {
        "status": "LOOKDEV_RENDERED",
        "backend": backend_used,
        "routing_decision": routing,
        "colab": colab_meta,
        "colab_fallback_reason": fallback_reason,
        "lookdev_dir": str(lookdev_dir),
        "stills_total": len(target_map),
        "stills_rendered": len(needed_targets),
        "render_seconds": dt,
    }


_STANDALONE_SHARD_SCRIPT = '''#!/usr/bin/env python3
"""Standalone zero-dependency distributed Blender shard renderer (macOS / Linux / Colab / Kaggle)."""

import argparse
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path


def is_valid_png(p: Path, width: int, height: int) -> bool:
    try:
        if p.stat().st_size < 4096:
            return False
        with p.open("rb") as fh:
            hdr = fh.read(24)
            if len(hdr) < 24 or hdr[:8] != b"\\x89PNG\\r\\n\\x1a\\n":
                return False
            w, h = struct.unpack(">II", hdr[16:24])
            if (w, h) != (width, height):
                return False
            fh.seek(-12, os.SEEK_END)
            return fh.read(12)[4:8] == b"IEND"
    except OSError:
        return False


def partition(s: int, e: int, parts: int):
    total = e - s + 1
    parts = max(1, min(parts, total))
    base, rem = divmod(total, parts)
    out, cur = [], s
    for i in range(parts):
        span = base + (1 if i < rem else 0)
        out.append((cur, cur + span - 1))
        cur += span
    return out


def main():
    ap = argparse.ArgumentParser(description="Render one shard of a packed ShortsFactory Blender bundle.")
    ap.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parent / "render_manifest.json")
    ap.add_argument("--blend", type=Path, default=None)
    ap.add_argument("--shard", type=int, required=True, help="1-based shard index from render_manifest.json")
    ap.add_argument("--workers", type=int, default=2, help="Local parallel Blender workers on this host")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for shard PNGs")
    ap.add_argument("--blender", type=str, default=shutil.which("blender") or "blender")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    shards = manifest["shards"]
    if args.shard < 1 or args.shard > len(shards):
        raise SystemExit(f"--shard must be between 1 and {len(shards)}")
    sh = shards[args.shard - 1]
    blend_p = args.blend or (args.manifest.parent / manifest["blend_filename"])
    out_dir = args.out or (args.manifest.parent / f"shard_{args.shard:02d}_frames")
    out_dir.mkdir(parents=True, exist_ok=True)

    w = int(manifest["render_spec"]["width"])
    h = int(manifest["render_spec"]["height"])
    engine = str(manifest.get("render_spec", {}).get("engine", "CYCLES")).upper()
    s0, s1 = int(sh["frame_start"]), int(sh["frame_end"])
    subranges = partition(s0, s1, max(1, args.workers))

    gpu_expr = (
        "import bpy\\n"
        "s=bpy.context.scene\\n"
        "if hasattr(s,'cycles') and s.render.engine=='CYCLES':\\n"
        " p=bpy.context.preferences.addons['cycles'].preferences\\n"
        " for t in ('OPTIX','CUDA','METAL'):\\n"
        "  try:\\n"
        "   p.compute_device_type=t; p.get_devices()\\n"
        "   if any(d.type==t for d in p.devices):\\n"
        "    for d in p.devices: d.use=(d.type==t)\\n"
        "    s.cycles.device='GPU'; break\\n"
        "  except Exception: pass\\n"
    )
    cmd_base = [args.blender, "-b", "--python-exit-code", "1", str(blend_p)]
    if engine == "CYCLES":
        cmd_base += ["--python-expr", gpu_expr]

    t0 = time.perf_counter()
    procs = [
        subprocess.Popen(cmd_base + ["-o", str(out_dir / "frame_"), "-s", str(a), "-e", str(b), "-a"])
        for a, b in subranges
    ]
    try:
        for p in procs:
            if p.wait() != 0:
                raise SystemExit(f"Blender worker failed with exit code {p.returncode}")
    finally:
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=5)
                except Exception:
                    try:
                        p.kill()
                        p.wait(timeout=5)
                    except Exception:
                        pass

    bad = [f for f in range(s0, s1 + 1) if not is_valid_png(out_dir / f"frame_{f:04d}.png", w, h)]
    if bad:
        raise SystemExit(f"Shard {args.shard} incomplete/corrupt frames: {bad[:10]}")
    dt = round(time.perf_counter() - t0, 2)
    print(json.dumps({"shard": args.shard, "frames": s1 - s0 + 1, "seconds": dt, "out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
'''


def export_distributed_render_bundle(
    episode_dir: Path,
    num_shards: int = 4,
    png_compression: int = DEFAULT_PNG_COMPRESSION,
    force_recompile: bool = False,
) -> dict:
    """Export a self-contained portable bundle (packed .blend + manifest + shard runner) for multi-GPU rendering."""
    scene_cands = sorted(episode_dir.glob("scene_*.py"))
    if not scene_cands:
        raise FileNotFoundError(f"No scene_*.py found in {episode_dir}")
    timings_p = episode_dir / "build" / "beat_timings.json"
    if not timings_p.exists():
        raise FileNotFoundError(f"Missing {timings_p} — run --audio-only before exporting render bundle.")

    compile_meta = compile_episode_blend(
        scene_py=scene_cands[0],
        beat_timings_json=timings_p,
        png_compression=png_compression,
        force=force_recompile,
    )
    blend_src = Path(compile_meta["blend_path"])
    total_frames = int(compile_meta["total_frames"])
    ranges = partition_frame_ranges(1, total_frames, max(1, int(num_shards)))

    bundle_dir = episode_dir / "build" / "render_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    bundle_blend = bundle_dir / "scene_compiled.blend"
    shutil.copy2(blend_src, bundle_blend)

    shard_script = bundle_dir / "render_shard.py"
    shard_script.write_text(_STANDALONE_SHARD_SCRIPT, encoding="utf-8")
    try:
        shard_script.chmod(0o755)
    except OSError:
        pass

    script_meta = {}
    if (episode_dir / "script.json").exists():
        script_meta = json.loads((episode_dir / "script.json").read_text(encoding="utf-8"))

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "episode_id": script_meta.get("episode_id", episode_dir.name),
        "title": script_meta.get("title", episode_dir.name),
        "blend_filename": bundle_blend.name,
        "blend_size_mb": round(bundle_blend.stat().st_size / (1024 * 1024), 3),
        "fingerprint": compile_meta["fingerprint"],
        "total_frames": total_frames,
        "png_compression": compile_meta["png_compression"],
        "render_spec": dict(RENDER_SPEC),
        "shards": [
            {
                "shard_index": idx + 1,
                "frame_start": s0,
                "frame_end": s1,
                "frame_count": s1 - s0 + 1,
                "command": f"python3 render_shard.py --shard {idx + 1} --workers 2",
            }
            for idx, (s0, s1) in enumerate(ranges)
        ],
        "merge_command": (
            f".venv/bin/python run_daily.py --episode-dir {episode_dir} --import-render-shards <dir_with_shards>"
        ),
    }
    manifest_p = bundle_dir / "render_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "bundle_dir": str(bundle_dir),
        "blend_path": str(bundle_blend),
        "manifest_path": str(manifest_p),
        "shard_script": str(shard_script),
        "shard_count": len(ranges),
        "total_frames": total_frames,
        "blend_size_mb": manifest["blend_size_mb"],
        "shards": manifest["shards"],
    }


def import_rendered_shards(
    episode_dir: Path,
    shards_dir: Path,
    overwrite: bool = False,
) -> dict:
    """Validate and merge externally rendered ``frame_XXXX.png`` shards into ``episode_dir/frames/``."""
    timings_p = episode_dir / "build" / "beat_timings.json"
    if not timings_p.exists():
        raise FileNotFoundError(f"Missing {timings_p}")
    timings = json.loads(timings_p.read_text(encoding="utf-8"))
    total_frames = int(timings.get("total_frames", 850))

    frames_dir = episode_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    imported = 0
    skipped_existing = 0
    corrupt_skipped: list[str] = []
    frame_re = re.compile(r"^frame_(\d{4})\.png$")

    for src in sorted(shards_dir.rglob("frame_*.png")):
        m = frame_re.match(src.name)
        if not m:
            continue
        fno = int(m.group(1))
        if fno < 1 or fno > total_frames:
            continue
        if not _is_valid_1080x1920_png(src):
            corrupt_skipped.append(str(src))
            continue
        dest = frames_dir / src.name
        if dest.exists() and not overwrite and _is_valid_1080x1920_png(dest):
            skipped_existing += 1
            continue
        shutil.copy2(src, dest)
        imported += 1

    missing = [
        fno for fno in range(1, total_frames + 1) if not _is_valid_1080x1920_png(frames_dir / f"frame_{fno:04d}.png")
    ]
    return {
        "episode_dir": str(episode_dir),
        "frames_dir": str(frames_dir),
        "total_expected": total_frames,
        "imported_count": imported,
        "skipped_existing": skipped_existing,
        "corrupt_skipped_count": len(corrupt_skipped),
        "corrupt_skipped": corrupt_skipped[:10],
        "missing_count": len(missing),
        "missing_frames_sample": missing[:20],
        "complete": len(missing) == 0,
        "next_step": (
            f"Run: .venv/bin/python run_daily.py --episode-dir {episode_dir} --skip-render"
            if len(missing) == 0
            else f"Render remaining {len(missing)} frames (run_daily.py automatically resumes only missing frames)."
        ),
    }


def _blender_compile_main() -> None:
    """Headless Blender entrypoint: build + animate scene_py once, enforce locked RENDER_SPEC, pack & save .blend."""
    import bpy

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 5 or argv[0] != "--compile":
        raise SystemExit("Usage: blender -b --python render_engine.py -- --compile <scene_py> <timings> <out_blend> <png_comp>")

    scene_py = Path(argv[1])
    timings_json = Path(argv[2])
    out_blend = Path(argv[3])
    png_comp = max(0, min(100, int(argv[4])))

    with tempfile.TemporaryDirectory() as tmp_frames:
        src = scene_py.read_text(encoding="utf-8")
        mode = "full_animation" if "full_animation" in src else "render"
        patched_src = re.sub(r"\bbpy\.ops\.render\.render\b", "_compiler_noop_render", src)
        sys.argv = [str(scene_py), "--", str(timings_json), tmp_frames, mode]
        if str(scene_py.parent) not in sys.path:
            sys.path.insert(0, str(scene_py.parent))
        ns = {
            "__name__": "__main__",
            "__file__": str(scene_py),
            "_compiler_noop_render": lambda *a, **k: {"FINISHED"},
        }
        exec(compile(patched_src, str(scene_py), "exec"), ns, ns)

    scene = bpy.context.scene
    # Enforce RENDER_SPEC invariants (supports both CYCLES OptiX/Metal GPU & BLENDER_EEVEE)
    target_engine = str(RENDER_SPEC.get("engine", "BLENDER_EEVEE"))
    scene.render.engine = target_engine
    scene.render.resolution_x = int(RENDER_SPEC["width"])
    scene.render.resolution_y = int(RENDER_SPEC["height"])
    scene.render.resolution_percentage = 100
    scene.render.fps = int(RENDER_SPEC["fps"])
    scene.eevee.taa_render_samples = int(RENDER_SPEC["samples_render"])
    scene.eevee.use_raytracing = bool(RENDER_SPEC["use_raytracing"])
    scene.eevee.use_fast_gi = bool(RENDER_SPEC["use_fast_gi"])
    if hasattr(scene, "cycles"):
        scene.cycles.samples = int(RENDER_SPEC.get("cycles_samples", 64))
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = float(RENDER_SPEC.get("cycles_adaptive_threshold", 0.02))
        scene.cycles.use_denoising = True
        if hasattr(scene.cycles, "denoiser"):
            try:
                scene.cycles.denoiser = "OPENIMAGEDENOISE"
            except Exception:
                pass
        if hasattr(scene.cycles, "denoising_use_gpu"):
            try:
                scene.cycles.denoising_use_gpu = True
            except Exception:
                pass
        if hasattr(scene.cycles, "denoising_prefilter"):
            try:
                scene.cycles.denoising_prefilter = "ACCURATE"
            except Exception:
                pass
        if hasattr(scene.cycles, "use_auto_tile"):
            scene.cycles.use_auto_tile = True
        if hasattr(scene.cycles, "tile_size"):
            scene.cycles.tile_size = 2048
        scene.cycles.max_bounces = int(RENDER_SPEC.get("cycles_max_bounces", 6))
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 6
        scene.cycles.transparent_max_bounces = 6
        # Activate Apple Metal GPU locally if rendering Cycles on macOS
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for dev_type in ("METAL", "OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = dev_type
                    if dev_type == "METAL" and hasattr(prefs, "metalrt"):
                        try:
                            prefs.metalrt = "AUTO"
                        except Exception:
                            pass
                    prefs.get_devices()
                    matched = [d for d in prefs.devices if d.type == dev_type]
                    if matched:
                        for d in prefs.devices:
                            d.use = (d.type == dev_type)
                        scene.cycles.device = "GPU"
                        break
                except Exception:
                    continue
        except Exception:
            pass
    if hasattr(scene.render, "use_motion_blur"):
        scene.render.use_motion_blur = bool(RENDER_SPEC["use_motion_blur"])
        scene.render.motion_blur_shutter = float(RENDER_SPEC["motion_blur_shutter"])

    # Strictly lossless PNG output + parallel-safe resume flags + GPU buffer persistence
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = png_comp
    scene.render.use_overwrite = False
    scene.render.use_placeholder = True
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True

    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass

    bpy.ops.file.pack_all()
    unpacked = [
        img.name
        for img in bpy.data.images
        if img.source == "FILE" and not img.packed_file
    ]
    if unpacked:
        raise RuntimeError(f"UNPACKED external image(s) remain after pack_all(): {unpacked}")
    print("UNPACKED []")

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f"COMPILED_BLEND_OK: {out_blend}")


def _blender_local_worker_main(argv: list[str]) -> None:
    """Persistent headless Blender work-stealing worker: loads .blend once and claims micro-batches."""
    import bpy

    if len(argv) < 8:
        raise SystemExit(
            "Usage: blender -b <blend> --python render_engine.py -- --local-worker "
            "<queue_json> <lock_path> <frames_dir> <max_batch> <num_workers> <worker_id> <threads>"
        )
    queue_path = Path(argv[1])
    lock_path = Path(argv[2])
    frames_dir = Path(argv[3])
    max_batch = max(1, int(argv[4]))
    num_workers = max(1, int(argv[5]))
    worker_id = max(1, int(argv[6]))
    threads_per_worker = max(2, int(argv[7]))

    scene = bpy.context.scene
    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads_per_worker
    is_mac = sys.platform == "darwin"
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = not is_mac
    scene.render.use_overwrite = True
    scene.render.use_placeholder = False

    if scene.render.engine == "CYCLES" and hasattr(scene, "cycles"):
        if hasattr(scene.cycles, "denoising_use_gpu"):
            try:
                scene.cycles.denoising_use_gpu = not is_mac
            except Exception:
                pass
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for dev_type in ("METAL", "OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = dev_type
                    if dev_type == "METAL" and hasattr(prefs, "metalrt"):
                        try:
                            prefs.metalrt = "OFF"
                        except Exception:
                            pass
                    prefs.get_devices()
                    matched = [d for d in prefs.devices if d.type == dev_type]
                    if matched:
                        for d in prefs.devices:
                            d.use = (d.type == dev_type)
                        scene.cycles.device = "GPU"
                        break
                except Exception:
                    continue
        except Exception:
            pass

    while True:
        batch = _claim_next_micro_batch(queue_path, lock_path, max_batch, num_workers, worker_id)
        if not batch:
            break
        scene.frame_start = min(batch)
        scene.frame_end = max(batch)
        scene.render.filepath = str(frames_dir / "frame_")
        bpy.ops.render.render(animation=True)
        bad = [f for f in batch if not _is_valid_1080x1920_png(frames_dir / f"frame_{f:04d}.png")]
        if bad:
            raise RuntimeError(f"Local worker #{worker_id} produced missing/corrupt PNGs for frames {bad}")
        _record_completed_batch(queue_path, lock_path, worker_id, batch)


def _blender_workbench_preview_main(argv: list[str]) -> None:
    """Render fast low-res Workbench motion preview frames (falls back to 1-sample EEVEE if headless Workbench fails)."""
    import bpy

    if len(argv) < 6:
        raise SystemExit(
            "Usage: blender -b <blend> --python render_engine.py -- --workbench-preview "
            "<out_dir> <width> <height> <frame_start> <frame_end>"
        )
    out_dir = Path(argv[1])
    width = max(64, int(argv[2]))
    height = max(64, int(argv[3]))
    frame_start = max(1, int(argv[4]))
    frame_end = max(frame_start, int(argv[5]))
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.use_motion_blur = False
    scene.render.use_compositing = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 0
    scene.render.use_overwrite = True
    scene.render.use_placeholder = False
    scene.frame_start = frame_start
    scene.frame_end = frame_end
    scene.render.filepath = str(out_dir / "wb_")

    used_engine = "BLENDER_WORKBENCH"
    try:
        scene.render.engine = "BLENDER_WORKBENCH"
        if hasattr(scene, "display") and hasattr(scene.display, "shading"):
            scene.display.shading.light = "STUDIO"
            scene.display.shading.color_type = "MATERIAL"
        bpy.ops.render.render(animation=True)
    except Exception as exc:
        print(f"[workbench-preview] BLENDER_WORKBENCH unavailable ({exc}); falling back to 1-sample BLENDER_EEVEE")
        used_engine = "BLENDER_EEVEE"
        scene.render.engine = "BLENDER_EEVEE"
        if hasattr(scene, "eevee"):
            if hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = 1
            if hasattr(scene.eevee, "use_raytracing"):
                scene.eevee.use_raytracing = False
        bpy.ops.render.render(animation=True)

    count = len(list(out_dir.glob("wb_*.png")))
    print(f"WORKBENCH_PREVIEW_OK: {count} engine={used_engine}")


def analyze_workbench_sequence(
    frames_dir: Path,
    cut_frames: set[int] | None = None,
    fps: float = 30.0,
    max_anomaly_tiles: int = 16,
    out_sheet_jpg: Path | None = None,
) -> dict:
    """Zero-token math scan over Workbench PNG frames (blank/occluded, flicker spike, motion teleport) + compact anomaly sheet."""
    import numpy as np
    from PIL import Image, ImageDraw

    frame_paths = sorted(frames_dir.glob("wb_*.png"))
    if not frame_paths:
        return {
            "passed": False,
            "total_frames": 0,
            "anomaly_count": 1,
            "anomalies": [{"frame": 0, "time_s": 0.0, "kind": "no_frames", "detail": "No wb_*.png rendered"}],
            "sheet_path": None,
        }

    cuts = {int(c) for c in (cut_frames or set())}

    def _frame_num(p: Path) -> int:
        m = re.search(r"(\d+)$", p.stem)
        return int(m.group(1)) if m else 0

    def _near_cut(fno: int) -> bool:
        return any(abs(fno - c) <= 2 for c in cuts)

    anomalies: list[dict] = []
    prev_arr = None
    prev_mean = None
    means: list[float] = []
    frame_nums: list[int] = []
    diffs: list[float] = []
    mads: list[float] = []
    stds: list[float] = []

    for p in frame_paths:
        fno = _frame_num(p)
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
        m = float(arr.mean())
        s = float(arr.std())
        means.append(m)
        stds.append(s)
        frame_nums.append(fno)

        if s < 4.0:
            anomalies.append(
                {
                    "frame": fno,
                    "time_s": round(fno / max(1.0, fps), 3),
                    "kind": "blank_or_occluded",
                    "std": round(s, 2),
                    "mean": round(m, 2),
                }
            )
        if prev_arr is not None and prev_mean is not None:
            d = m - prev_mean
            mad = float(np.mean(np.abs(arr - prev_arr)))
            diffs.append(d)
            mads.append(mad)
        else:
            diffs.append(0.0)
            mads.append(0.0)
        prev_arr = arr
        prev_mean = m

    for i in range(1, len(frame_nums)):
        fno = frame_nums[i]
        if _near_cut(fno):
            continue
        d = diffs[i]
        ad = abs(d)
        mad = mads[i]
        is_hard_flicker = ad > 12.0
        is_osc_flicker = (
            ad > 6.0
            and (i + 1) < len(diffs)
            and (d * diffs[i + 1] < 0.0)
            and abs(diffs[i + 1]) > 3.6
        )
        if is_hard_flicker or is_osc_flicker:
            anomalies.append(
                {
                    "frame": fno,
                    "time_s": round(fno / max(1.0, fps), 3),
                    "kind": "flicker_spike",
                    "luma_delta": round(d, 2),
                    "mad": round(mad, 2),
                }
            )
        if mad > 42.0:
            anomalies.append(
                {
                    "frame": fno,
                    "time_s": round(fno / max(1.0, fps), 3),
                    "kind": "motion_teleport",
                    "mad": round(mad, 2),
                    "luma_delta": round(d, 2),
                }
            )

    sheet_path_str: str | None = None
    if out_sheet_jpg is not None:
        out_sheet_jpg.parent.mkdir(parents=True, exist_ok=True)
        path_by_f = {_frame_num(p): p for p in frame_paths}
        anom_by_f: dict[int, str] = {}
        for a in anomalies:
            af = int(a["frame"])
            if af in path_by_f and af not in anom_by_f:
                anom_by_f[af] = str(a["kind"])

        selected_frames: list[int] = list(anom_by_f.keys())[:max_anomaly_tiles]
        if len(selected_frames) < max_anomaly_tiles:
            need = max_anomaly_tiles - len(selected_frames)
            idxs = np.linspace(0, len(frame_nums) - 1, num=min(len(frame_nums), need + len(selected_frames)), dtype=int)
            for idx in idxs:
                fn = frame_nums[int(idx)]
                if fn not in selected_frames:
                    selected_frames.append(fn)
                if len(selected_frames) >= max_anomaly_tiles:
                    break
        selected_frames = sorted(selected_frames)

        cols = 4
        rows = max(1, (len(selected_frames) + cols - 1) // cols)
        tw, th = 220, 391
        header_h = 26
        canvas = Image.new("RGB", (cols * tw, rows * (th + header_h)), (14, 18, 24))
        draw = ImageDraw.Draw(canvas)
        for ti, fn in enumerate(selected_frames):
            r, c = divmod(ti, cols)
            x0, y0 = c * tw, r * (th + header_h)
            im = Image.open(path_by_f[fn]).convert("RGB").resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(im, (x0, y0 + header_h))
            label = f"f{fn:04d} ({fn / max(1.0, fps):.1f}s)"
            color = (235, 240, 245)
            if fn in anom_by_f:
                label += f" [{anom_by_f[fn]}]"
                color = (255, 110, 110)
            draw.text((x0 + 6, y0 + 6), label, fill=color)
        canvas.save(out_sheet_jpg, quality=88)
        sheet_path_str = str(out_sheet_jpg)

    return {
        "passed": len(anomalies) == 0,
        "total_frames": len(frame_nums),
        "anomaly_count": len(anomalies),
        "anomalies": anomalies[:25],
        "sheet_path": sheet_path_str,
    }


def render_workbench_motion_preview(
    compiled_blend: Path,
    beat_timings_json: Path,
    out_dir: Path,
    width: int = 270,
    height: int = 480,
    max_anomaly_tiles: int = 16,
) -> dict:
    """Render every frame at low-res Workbench into a temp dir, run math scan, emit 1 compact anomaly sheet, and auto-prune."""
    timings = json.loads(beat_timings_json.read_text(encoding="utf-8")) if beat_timings_json.exists() else {}
    total_frames = max(1, int(timings.get("total_frames", 900)))
    fps = float(timings.get("fps", 30.0))
    cut_frames: set[int] = set()
    for b in timings.get("beats", []):
        if b.get("start_frame"):
            cut_frames.add(int(b["start_frame"]))
    for s in timings.get("beat_spans", []):
        if s.get("start_s") is not None:
            cut_frames.add(max(1, int(round(float(s["start_s"]) * fps)) + 1))

    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_p = out_dir / "motion_preview_sheet.jpg"
    audit_p = out_dir / "motion_preview_audit.json"

    with tempfile.TemporaryDirectory() as td:
        wb_dir = Path(td)
        cmd = [
            _blender_bin(),
            "-b",
            str(compiled_blend.resolve()),
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--workbench-preview",
            str(wb_dir),
            str(int(width)),
            str(int(height)),
            "1",
            str(total_frames),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode != 0 or "WORKBENCH_PREVIEW_OK:" not in (res.stdout or ""):
            raise RuntimeError(
                f"Workbench motion preview failed (rc={res.returncode}): "
                f"{(res.stderr or res.stdout)[-800:]}"
            )
        audit = analyze_workbench_sequence(
            wb_dir,
            cut_frames=cut_frames,
            fps=fps,
            max_anomaly_tiles=max_anomaly_tiles,
            out_sheet_jpg=sheet_p,
        )

    audit_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    _cli_argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if _cli_argv and _cli_argv[0] == "--local-worker":
        _blender_local_worker_main(_cli_argv)
    elif _cli_argv and _cli_argv[0] == "--workbench-preview":
        _blender_workbench_preview_main(_cli_argv)
    else:
        _blender_compile_main()
