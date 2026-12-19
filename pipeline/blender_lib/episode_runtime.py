"""Shared Blender 5.3 episode runtime helpers (eliminates ~300 lines of repeated scene_<slug>.py boilerplate)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import bpy
from mathutils import Vector

from pipeline.blender_lib.camera_rig import create_tracked_camera, enforce_constant_cut_key
from pipeline.blender_lib.stage import configure_camera_dof
from pipeline.config import RENDER_SPEC
from pipeline.qa_auditor import _collect_beat_probe_specs


def collect_hierarchy(objs) -> list:
    """Flatten an object or sequence of objects with all recursive children (deduplicated by name)."""
    if objs is None:
        return []
    seq = objs if isinstance(objs, (list, tuple)) else [objs]
    out: list = []
    seen: set[str] = set()
    for o in seq:
        if o is None:
            continue
        for item in [o, *list(getattr(o, "children_recursive", ()))]:
            if item.name not in seen:
                seen.add(item.name)
                out.append(item)
    return out


def keyframe_visibility(objs, hidden: bool, frame: int) -> None:
    """Keyframe viewport+render visibility for a hierarchy with strict CONSTANT cut interpolation."""
    fno = int(frame)
    for o in collect_hierarchy(objs):
        o.hide_viewport = bool(hidden)
        o.hide_render = bool(hidden)
        o.keyframe_insert(data_path="hide_viewport", frame=fno)
        o.keyframe_insert(data_path="hide_render", frame=fno)
        enforce_constant_cut_key(o, fno, ("hide_viewport", "hide_render"))


def aim_badge_at_camera(
    badge_obj,
    badge_world_pos: tuple[float, float, float],
    cam_world_pos: tuple[float, float, float],
) -> None:
    """Orient a -Y-front / +Z-up callout badge perpendicular to the camera sightline."""
    bpos = Vector(badge_world_pos)
    cpos = Vector(cam_world_pos)
    to_cam = (cpos - bpos).normalized()
    badge_obj.location = bpos
    badge_obj.rotation_euler = to_cam.to_track_quat("-Y", "Z").to_euler()


def lerp_knots(frame: int, knots: list[tuple[int, float]]) -> float:
    """Piecewise-linear interpolation over sorted (frame, value) knots."""
    if not knots:
        return 0.0
    if frame <= knots[0][0]:
        return float(knots[0][1])
    if frame >= knots[-1][0]:
        return float(knots[-1][1])
    for (f0, v0), (f1, v1) in zip(knots, knots[1:]):
        if f0 <= frame <= f1:
            t = (frame - f0) / max(1, f1 - f0)
            return float(v0 + (v1 - v0) * t)
    return float(knots[-1][1])


def bind_shot_camera(
    name: str,
    frame_cut: int,
    location: tuple[float, float, float] = (0.0, -5.0, 1.0),
    target: tuple[float, float, float] = (0.0, 0.0, 0.0),
    lens: float = 40.0,
    fstop: float = 5.0,
):
    """Create a tracked camera with DOF and bind it to a Blender timeline marker at `frame_cut`."""
    cam, tgt = create_tracked_camera(name=name, location=location, target_location=target, lens=lens, fstop=fstop)
    configure_camera_dof(cam, tgt, fstop=fstop)
    scene = bpy.context.scene
    marker = scene.timeline_markers.new(name, frame=int(frame_cut))
    marker.camera = cam
    return cam, tgt


def get_camera_for_frame(scene, fno: int):
    """Return the active timeline-marker camera at frame `fno` (falls back to `scene.camera`)."""
    markers = sorted(scene.timeline_markers, key=lambda m: m.frame)
    chosen = scene.camera
    for m in markers:
        if m.frame <= int(fno) and m.camera is not None:
            chosen = m.camera
    return chosen


def render_lookdev_stills_from_scene(
    out_dir: Path,
    timings: dict,
    script_path: Path | None = None,
    width: int = 1080,
    height: int = 1920,
) -> dict:
    """Render frame_00_hook.png (f3) plus one lookdev still per spoken beat probe spec."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    rendered: list[dict] = []
    # Frame 0 hook check
    f0 = 3
    scene.frame_set(f0)
    cam0 = get_camera_for_frame(scene, f0)
    if cam0 is not None:
        scene.camera = cam0
    f0_path = out_dir / "frame_00_hook.png"
    scene.render.filepath = str(f0_path)
    bpy.ops.render.render(write_still=True)
    rendered.append({"beat": "frame_00_hook", "frame": f0, "path": str(f0_path)})

    script_data: dict = {}
    if script_path is not None and Path(script_path).exists():
        script_data = json.loads(Path(script_path).read_text(encoding="utf-8"))
    specs = _collect_beat_probe_specs(script_data, timings) if script_data else []
    if not specs:
        fps = float(timings.get("fps", 30.0))
        for bi, sp in enumerate(timings.get("beat_spans") or [], start=1):
            mid_s = 0.5 * (float(sp.get("start_s", 0.0)) + float(sp.get("end_s", 1.0)))
            specs.append({"beat_idx": bi, "id": sp.get("id", f"beat_{bi:02d}"), "probe_frame": max(1, int(round(mid_s * fps)) + 1)})

    for bi, sp in enumerate(specs, start=1):
        bid = str(sp.get("id") or f"beat_{bi:02d}")
        fno = int(sp.get("probe_frame") or max(1, int(sp.get("start_frame", 1))))
        scene.frame_set(fno)
        cam = get_camera_for_frame(scene, fno)
        if cam is not None:
            scene.camera = cam
        out_p = out_dir / f"beat_{bi:02d}_{bid}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        rendered.append({"beat": bid, "frame": fno, "path": str(out_p)})

    return {"count": len(rendered), "out_dir": str(out_dir), "stills": rendered}


def run_episode_scene_cli(
    build_and_animate_fn: Callable[[dict], None],
    default_out_dir: Path,
    script_path: Path | None = None,
    argv: list[str] | None = None,
) -> None:
    """Standard headless Blender CLI handler for `lookdev_stills`, `full_animation`, and `render`."""
    raw_argv = list(argv) if argv is not None else (sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    timings_path = Path(raw_argv[0]) if len(raw_argv) > 0 else (Path(default_out_dir).parent / "beat_timings.json")
    out_dir = Path(raw_argv[1]) if len(raw_argv) > 1 else Path(default_out_dir)
    action = str(raw_argv[2]) if len(raw_argv) > 2 else "lookdev_stills"
    timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else {}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    build_and_animate_fn(timings)

    scene = bpy.context.scene
    total_frames = int(timings.get("total_frames", 900))
    if action == "lookdev_stills":
        print(json.dumps(render_lookdev_stills_from_scene(out_dir, timings, script_path=script_path), indent=2))
    elif action == "full_animation":
        print(f"Full animation configured for {total_frames} frames.")
    else:
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = int(RENDER_SPEC.get("samples_render", 24))
        out_dir.mkdir(parents=True, exist_ok=True)
        scene.frame_start = int(raw_argv[3]) if len(raw_argv) > 3 else 1
        scene.frame_end = int(raw_argv[4]) if len(raw_argv) > 4 else total_frames
        scene.render.filepath = str(out_dir / "frame_")
        bpy.ops.render.render(animation=True)
