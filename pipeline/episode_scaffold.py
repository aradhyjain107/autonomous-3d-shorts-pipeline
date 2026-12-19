"""Deterministic zero-token episode Blender scaffold generator (`assets_<slug>.py` + `scene_<slug>.py`)."""

from __future__ import annotations

import json
from pathlib import Path


def _safe_theme_list(script: dict) -> list[str]:
    themes: list[str] = []
    for b in script.get("beats") or []:
        vs = b.get("visual_spec") or {}
        env = str(vs.get("environment") or "").strip()
        if env and env not in themes:
            themes.append(env)
    if not themes:
        themes = ["asphalt_street", "dark_macro_cyclorama"]
    elif len(themes) == 1:
        alt = "dark_macro_cyclorama" if themes[0] != "dark_macro_cyclorama" else "asphalt_street"
        themes.append(alt)
    return themes


def scaffold_episode_files(episode_dir: Path, force: bool = False) -> dict:
    """Generate runnable `assets_<slug>.py` and `scene_<slug>.py` boilerplate with zero LLM tokens."""
    episode_dir = Path(episode_dir)
    script_p = episode_dir / "script.json"
    if not script_p.exists():
        raise FileNotFoundError(f"Missing script.json in {episode_dir}")
    script = json.loads(script_p.read_text(encoding="utf-8"))
    slug = str(script.get("episode_id") or episode_dir.name).strip()
    title = str(script.get("title") or slug).strip()

    matched_p = episode_dir / "build" / "matched_3d_assets.json"
    matched_ids: list[str] = []
    if matched_p.exists():
        try:
            mdata = json.loads(matched_p.read_text(encoding="utf-8"))
            for item in mdata.get("matched_assets") or []:
                aid = str(item.get("asset_id") or "").strip()
                if aid and aid not in matched_ids:
                    matched_ids.append(aid)
        except Exception:
            pass

    themes = _safe_theme_list(script)
    assets_py = episode_dir / f"assets_{slug}.py"
    scene_py = episode_dir / f"scene_{slug}.py"
    created: list[str] = []
    skipped: list[str] = []

    if force or not assets_py.exists():
        matched_comments = (
            "\n".join(f"    # Matched CC0 asset: {aid}" for aid in matched_ids[:8])
            if matched_ids
            else "    # No pre-matched CC0 assets yet — run pipeline.asset_harvester search/fetch as needed"
        )
        assets_code = f'''"""3D Assets for {title!r} ({slug}).

Generated deterministically by pipeline.episode_scaffold. Fill in hero geometry
using curated CC0 assets, UV PBR shaders, and sculpted lofted meshes.
"""

from __future__ import annotations

import bpy
from mathutils import Vector

from pipeline.blender_lib.asset_library import load_curated_cc0_asset, load_scanned_pbr_material
from pipeline.blender_lib.geometry import build_profile_lofted_mesh, part_box, part_cyl
from pipeline.blender_lib.materials import (
    make_anisotropic_brushed_metal,
    make_matte_black_material,
    make_studio_matte_material,
    make_tinted_automotive_glass,
)
from pipeline.blender_lib.props_craft import make_literal_force_vectors
from pipeline.blender_lib.uv_pbr import make_clean_3d_callout_badge


def build_hero_assembly(name: str = "HeroAssembly", location: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
    """Create the root hero assembly (replace placeholder plinth/block with sculpted episode hero)."""
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    root.location = Vector(location)
{matched_comments}

    metal_mat = make_anisotropic_brushed_metal(f"{{name}}_Steel", "stainless")
    body = part_cyl(f"{{name}}_Body", radius=0.45, depth=0.90, loc=(0.0, 0.0, 0.45), mat=metal_mat, parent=root)
    return {{"root": root, "body": body}}
'''
        assets_py.write_text(assets_code, encoding="utf-8")
        created.append(assets_py.name)
    else:
        skipped.append(assets_py.name)

    if force or not scene_py.exists():
        themes_literal = repr(themes)
        scene_code = f'''"""Blender 5.3 Scene for {title!r} ({slug}).

Generated deterministically by pipeline.episode_scaffold. Delegates boilerplate
to `pipeline.blender_lib.episode_runtime`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import bpy

EP_DIR = Path(__file__).resolve().parent
if str(EP_DIR) not in sys.path:
    sys.path.insert(0, str(EP_DIR))

ROOT_DIR = Path(os.environ.get("SHORTS_ROOT_DIR") or Path(__file__).resolve().parents[2])
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from assets_{slug} import build_hero_assembly
from pipeline.blender_lib.camera_rig import keyframe_camera_shot
from pipeline.blender_lib.compositor import setup_zack_compositor
from pipeline.blender_lib.episode_runtime import (
    bind_shot_camera,
    keyframe_visibility,
    run_episode_scene_cli,
)
from pipeline.blender_lib.stage import (
    build_beat_environment_set,
    configure_render_cycles_gpu,
    setup_zack_daylight_sky_world,
)

STATION_THEMES = {themes_literal}


def build_and_animate(timings: dict) -> None:
    """Build multi-environment stations and bind per-beat cameras from beat_timings.json."""
    configure_render_cycles_gpu(exposure=0.18)
    setup_zack_daylight_sky_world()
    setup_zack_compositor()

    station_origins: dict[str, tuple[float, float, float]] = {{}}
    for idx, theme in enumerate(STATION_THEMES):
        orig = (float(idx * 48.0), 0.0, 0.0)
        build_beat_environment_set(f"Station_{{idx:02d}}_{{theme}}", theme=theme, origin=orig)
        build_hero_assembly(f"Hero_{{idx:02d}}", location=orig)
        station_origins[theme] = orig

    script_p = EP_DIR / "script.json"
    script = json.loads(script_p.read_text(encoding="utf-8")) if script_p.exists() else {{}}
    beats = script.get("beats") or []
    spans = timings.get("beat_spans") or []
    fps = float(timings.get("fps", 30.0))
    total_frames = int(timings.get("total_frames", 900))
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = total_frames

    for bi, b in enumerate(beats):
        bid = str(b.get("id") or f"beat_{{bi + 1:02d}}")
        sp = spans[bi] if bi < len(spans) else {{}}
        f_start = max(1, int(round(float(sp.get("start_s", bi * 3.0)) * fps)) + 1)
        f_end = min(total_frames, max(f_start + 12, int(round(float(sp.get("end_s", (bi + 1) * 3.0)) * fps))))
        theme = str((b.get("visual_spec") or {{}}).get("environment") or STATION_THEMES[bi % len(STATION_THEMES)])
        ox, oy, oz = station_origins.get(theme, station_origins[STATION_THEMES[0]])
        cam, tgt = bind_shot_camera(
            f"Shot_{{bi + 1:02d}}_{{bid}}",
            frame_cut=f_start,
            location=(ox + 2.2, oy - 3.6, oz + 1.15),
            target=(ox, oy, oz + 0.45),
            lens=38.0,
            fstop=5.0,
        )
        keyframe_camera_shot(
            cam,
            tgt,
            f_start,
            f_end,
            (ox + 2.2, oy - 3.6, oz + 1.15),
            (ox + 1.6, oy - 2.9, oz + 1.00),
            (ox, oy, oz + 0.45),
            (ox, oy, oz + 0.48),
            lens_start=38.0,
            lens_end=42.0,
            constant_cut_in=(bi > 0),
        )


def main() -> None:
    run_episode_scene_cli(
        build_and_animate_fn=build_and_animate,
        default_out_dir=EP_DIR / "build" / "lookdev",
        script_path=EP_DIR / "script.json",
    )


if __name__ == "__main__":
    main()
'''
        scene_py.write_text(scene_code, encoding="utf-8")
        created.append(scene_py.name)
    else:
        skipped.append(scene_py.name)

    return {
        "episode_id": slug,
        "created": created,
        "skipped": skipped,
        "themes": themes,
        "matched_asset_ids": matched_ids[:8],
    }
