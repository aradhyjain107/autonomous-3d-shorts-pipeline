#!/usr/bin/env python3
"""Standalone non-interactive machine & pipeline health preflight (PASS / WARN / FAIL + RESULT: READY)."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.config import (
    COMPOSIO_TARGETS_FILE,
    CREDS_DIR,
    CURATED_ASSETS_DIR,
    MIN_FREE_DISK_GB,
    VOICE_ANCHOR_WAV,
    VOICE_STUDIO_PACK,
    WHISPER_CLI,
)


def _add(checks: list[dict], name: str, status: str, detail: str, fix: str = "") -> None:
    checks.append({"name": name, "status": status, "detail": detail, "fix": fix})


def _check_python_pkgs(checks: list[dict]) -> None:
    for pkg in ("numpy", "PIL", "soundfile", "scipy", "requests"):
        try:
            __import__(pkg)
            _add(checks, f"python:{pkg}", "PASS", "installed")
        except Exception as exc:
            _add(checks, f"python:{pkg}", "FAIL", str(exc), f"pip install {pkg}")


def _check_blender(checks: list[dict]) -> str | None:
    b_bin = shutil.which("blender") or "/opt/homebrew/bin/blender"
    if not Path(b_bin).exists():
        _add(checks, "blender", "FAIL", f"not found ({b_bin})", "Install Blender 5.x via Homebrew or blender.org")
        return None
    try:
        res = subprocess.run([b_bin, "--version"], capture_output=True, text=True, timeout=15)
        first = (res.stdout or "").splitlines()[0] if res.stdout else ""
        m = re.search(r"(\d+)\.(\d+)", first)
        maj = int(m.group(1)) if m else 0
        if maj >= 5:
            _add(checks, "blender", "PASS", first)
        else:
            _add(checks, "blender", "FAIL", f"version < 5.0: {first}", "Upgrade Blender to 5.x")
        return b_bin
    except Exception as exc:
        _add(checks, "blender", "FAIL", str(exc), "Verify Blender executable permissions")
        return None


def _check_cli(checks: list[dict], name: str, path_hint: str | None = None, fix: str = "") -> None:
    found = shutil.which(name) or (path_hint if path_hint and Path(path_hint).exists() else None)
    if found:
        _add(checks, f"tool:{name}", "PASS", str(found))
    else:
        _add(checks, f"tool:{name}", "FAIL", "not found", fix or f"Install {name}")


def _check_render_smoke(checks: list[dict], blender_bin: str | None) -> None:
    if not blender_bin:
        _add(checks, "render_smoke", "FAIL", "skipped (blender missing)")
        return
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / "setup_test.png"
        expr = (
            f"import sys; sys.path.insert(0, {str(ROOT_DIR)!r}); "
            "import bpy; "
            "from pipeline.blender_lib.stage import clear_scene, configure_render_cycles_gpu; "
            "from pipeline.blender_lib.materials import make_stylized_skin_material, make_matte_black_material; "
            "from pipeline.blender_lib.camera_rig import create_tracked_camera, attach_catchlight_to_camera, enforce_constant_cut_key, park_object_off_set; "
            "clear_scene(); configure_render_cycles_gpu(); "
            "s = bpy.context.scene; "
            "assert s.view_settings.look == 'AgX - Punchy', s.view_settings.look; "
            "skin = make_stylized_skin_material('TestSkin'); "
            "mb = make_matte_black_material('TestMatteBlack'); "
            "bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(0, 0, 0)); "
            "sph = bpy.context.active_object; sph.data.materials.append(skin); "
            "bpy.ops.mesh.primitive_cube_add(size=0.12, location=(0, -0.35, 0)); "
            "dot = bpy.context.active_object; dot.data.materials.append(mb); "
            "cam, tgt = create_tracked_camera('TestCam', (0, -2.0, 0.2), (0, 0, 0), lens=50.0); "
            "attach_catchlight_to_camera(cam); "
            "park_object_off_set(dot, 1); "
            "assert enforce_constant_cut_key(dot, 1) >= 1; "
            "s.render.resolution_x = 256; s.render.resolution_y = 256; s.render.resolution_percentage = 100; "
            "s.cycles.samples = 8; s.cycles.use_denoising = False; "
            "s.render.image_settings.file_format = 'PNG'; "
            f"s.render.filepath = {str(out_png)!r}; "
            "bpy.ops.render.render(write_still=True); "
            "print('CHECK_SETUP_RENDER_OK')"
        )
        try:
            res = subprocess.run(
                [blender_bin, "-b", "-Y", "--python-exit-code", "1", "--python-expr", expr],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if res.returncode == 0 and out_png.exists() and out_png.stat().st_size > 1000:
                _add(checks, "render_smoke", "PASS", f"rendered {out_png.stat().st_size} bytes (256x256, AgX Punchy)")
            else:
                tail = (res.stderr or res.stdout or "")[-400:].strip()
                _add(checks, "render_smoke", "FAIL", f"rc={res.returncode}: {tail}", "Check Blender 5.3 GPU/Cycles setup")
        except Exception as exc:
            _add(checks, "render_smoke", "FAIL", str(exc), "Verify headless Blender execution")


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-interactive ShortsFactory environment health doctor.")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    ap.add_argument("--render", action="store_true", help="Run a headless 1-frame Blender 5.x smoke render")
    args = ap.parse_args()

    checks: list[dict] = []
    _check_python_pkgs(checks)
    blender_bin = _check_blender(checks)
    _check_cli(checks, "ffmpeg", fix="brew install ffmpeg")
    _check_cli(checks, "ffprobe", fix="brew install ffmpeg")
    _check_cli(checks, "whisper", str(WHISPER_CLI), fix="pip install openai-whisper")

    # Local voice assets
    if VOICE_STUDIO_PACK.exists() or VOICE_ANCHOR_WAV.exists():
        detail = f"studio_pack={VOICE_STUDIO_PACK.exists()}, anchor={VOICE_ANCHOR_WAV.exists()}"
        _add(checks, "voice_assets", "PASS", detail)
    else:
        _add(checks, "voice_assets", "WARN", "no local voice pack/anchor found", "Check assets/voice/")

    # Disk space
    free_gb = shutil.disk_usage(str(ROOT_DIR)).free / (1024**3)
    if free_gb >= MIN_FREE_DISK_GB:
        _add(checks, "disk_headroom", "PASS", f"{free_gb:.2f} GB free (>= {MIN_FREE_DISK_GB:.1f} GB)")
    else:
        _add(checks, "disk_headroom", "FAIL", f"{free_gb:.2f} GB free (< {MIN_FREE_DISK_GB:.1f} GB)", "Free disk space or run drive_archiver")

    # Curated assets & global benchmark sheet
    manifest_p = CURATED_ASSETS_DIR / "manifest.json"
    bench_p = ROOT_DIR / "research" / "frames" / "judge_benchmark_sheet.jpg"
    _add(
        checks,
        "assets_library_manifest",
        "PASS" if manifest_p.exists() else "WARN",
        str(manifest_p) if manifest_p.exists() else "missing",
        "" if manifest_p.exists() else "Run pipeline.asset_harvester",
    )
    _add(
        checks,
        "global_benchmark_sheet",
        "PASS" if bench_p.exists() else "WARN",
        str(bench_p) if bench_p.exists() else "missing",
        "" if bench_p.exists() else "Restore research/frames/judge_benchmark_sheet.jpg",
    )

    # Auth files (existence only — never print secrets)
    colab_tok = CREDS_DIR / "colab_token.json"
    _add(
        checks,
        "auth:colab_token",
        "PASS" if colab_tok.exists() else "WARN",
        "present" if colab_tok.exists() else "missing (local fallback only)",
    )
    _add(
        checks,
        "auth:composio_targets",
        "PASS" if COMPOSIO_TARGETS_FILE.exists() else "WARN",
        "present" if COMPOSIO_TARGETS_FILE.exists() else "missing",
    )

    if args.render:
        _check_render_smoke(checks, blender_bin)

    fails = [c for c in checks if c["status"] == "FAIL"]
    warns = [c for c in checks if c["status"] == "WARN"]
    ready = len(fails) == 0
    payload = {
        "result": "READY" if ready else "NOT_READY",
        "pass_count": sum(1 for c in checks if c["status"] == "PASS"),
        "warn_count": len(warns),
        "fail_count": len(fails),
        "checks": checks,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        for c in checks:
            line = f"[{c['status']}] {c['name']}: {c['detail']}"
            if c["fix"] and c["status"] != "PASS":
                line += f" | FIX: {c['fix']}"
            print(line)
        print(f"RESULT: {payload['result']} ({payload['pass_count']} PASS, {payload['warn_count']} WARN, {payload['fail_count']} FAIL)")

    sys.exit(0 if ready else 1)


if __name__ == "__main__":
    main()
