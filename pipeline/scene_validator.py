"""Deterministic Blender-side geometry, camera raycast, frustum clipping, and asset-craft validator."""

from __future__ import annotations

import json
import math
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(os.environ.get("SHORTS_ROOT_DIR") or Path(__file__).resolve().parents[1])
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

EXCLUDED_ENV_TOKENS = (
    "stage",
    "backdrop",
    "floor",
    "wall",
    "ground",
    "ceiling",
    "sky",
    "skybox",
    "horizon",
    "water",
    "ocean",
    "seafloor",
    "river",
    "terrain",
    "mountain",
    "ballast",
    "tunnel",
    "deck",
    "beamcone",
    "cyclorama",
    "environment",
    "studio",
    "room",
    "platform",
    "road",
    "street",
    "sidewalk",
    "track",
    "rail",
    "bridge",
    "plinth",
    "pedestal",
    "baseplate",
    "slab",
)


def _is_env_name(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in EXCLUDED_ENV_TOKENS)


def _is_env_obj(obj) -> bool:
    cur = obj
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if _is_env_name(getattr(cur, "name", "")):
            return True
        cur = getattr(cur, "parent", None)
    return False


def _ray_cast_render_visible(
    scene,
    depsgraph,
    origin,
    direction,
    distance: float = 90.0,
    ignore_objs: tuple = (),
    max_steps: int = 8,
):
    """Raycast skipping ``hide_render=True`` objects and self/parent hits."""
    d = direction.normalized()
    cur_origin = origin
    remaining = float(distance)
    ignore_set = set()
    for ig in ignore_objs:
        if ig is None:
            continue
        ignore_set.add(ig)
        if getattr(ig, "parent", None) is not None:
            ignore_set.add(ig.parent)

    for _ in range(max_steps):
        if remaining <= 1e-4:
            break
        hit, loc, norm, idx, hit_obj, mat = scene.ray_cast(depsgraph, cur_origin, d, distance=remaining)
        if not hit:
            return False, loc, norm, idx, hit_obj, mat
        skip = False
        if hit_obj is not None:
            if getattr(hit_obj, "hide_render", False):
                skip = True
            elif hit_obj in ignore_set or getattr(hit_obj, "parent", None) in ignore_set:
                skip = True
        if not skip:
            return True, loc, norm, idx, hit_obj, mat
        step = (loc - cur_origin).length + 1e-3
        remaining -= step
        cur_origin = loc + d * 1e-3
    return False, origin, d, -1, None, None


def _world_bbox_corners(obj) -> list:
    from mathutils import Vector

    return [obj.matrix_world @ Vector(c) for c in obj.bound_box]


def _world_bbox_dims(obj) -> tuple[float, float, float, float]:
    corners = _world_bbox_corners(obj)
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    dx = max(xs) - min(xs)
    dy = max(ys) - min(ys)
    dz = max(zs) - min(zs)
    diag = (dx * dx + dy * dy + dz * dz) ** 0.5
    return dx, dy, dz, diag


def _world_surface_area(obj) -> float:
    if obj.type != "MESH" or not obj.data.polygons:
        return 0.0
    mw = obj.matrix_world.to_3x3()
    verts = obj.data.vertices
    total_area = 0.0
    if len(obj.data.polygons) <= 2500:
        for poly in obj.data.polygons:
            v_idx = poly.vertices
            if len(v_idx) < 3:
                continue
            v0 = mw @ verts[v_idx[0]].co
            for k in range(1, len(v_idx) - 1):
                e1 = (mw @ verts[v_idx[k]].co) - v0
                e2 = (mw @ verts[v_idx[k + 1]].co) - v0
                total_area += 0.5 * e1.cross(e2).length
        return total_area
    sx, sy, sz = (abs(v) for v in obj.matrix_world.to_scale())
    pair_areas = [a for a in (sx * sy, sy * sz, sx * sz) if a > 1e-8]
    scale_area = (sum(pair_areas) / len(pair_areas)) if pair_areas else 1e-6
    return sum(p.area for p in obj.data.polygons) * scale_area


def _max_emission_strength(mat) -> float:
    if not mat or not mat.node_tree:
        return 0.0
    max_s = 0.0
    for node in mat.node_tree.nodes:
        if node.type == "EMISSION":
            s = float(node.inputs["Strength"].default_value)
            if s > max_s:
                max_s = s
        elif node.type == "BSDF_PRINCIPLED":
            em_s = node.inputs.get("Emission Strength")
            em_c = node.inputs.get("Emission Color") or node.inputs.get("Emission")
            if em_s is not None and float(em_s.default_value) > 0.0:
                bright = True
                if em_c is not None and not em_c.is_linked:
                    col = em_c.default_value
                    bright = (col[0] + col[1] + col[2]) > 0.05
                if bright:
                    max_s = max(max_s, float(em_s.default_value))
    return max_s


def _audit_camera_shot(
    scene,
    depsgraph,
    cam_obj,
    label: str,
    enforce_frame0_hero_area: bool = False,
) -> tuple[list[str], list[str], dict]:
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    import bpy

    fails: list[str] = []
    warns: list[str] = []

    cam_eval = cam_obj.evaluated_get(depsgraph) if hasattr(cam_obj, "evaluated_get") else cam_obj
    frame_local = cam_eval.data.view_frame(scene=scene)
    # view_frame order: [top_right, bottom_right, bottom_left, top_left] in camera local coords
    tr, br, bl, tl = [cam_eval.matrix_world @ v for v in frame_local]
    origin = cam_eval.matrix_world.translation

    hits = 0
    hero_hits = 0
    distances: list[float] = []
    near_blocks = 0
    hit_objs: dict[str, list[float]] = {}
    hit_obj_refs: dict[str, object] = {}

    for v in (0.18, 0.36, 0.54, 0.72, 0.88):
        left = bl.lerp(tl, v)
        right = br.lerp(tr, v)
        for u in (0.12, 0.30, 0.50, 0.70, 0.88):
            pt = left.lerp(right, u)
            direction = (pt - origin).normalized()
            hit, loc, _norm, _idx, obj, _mat = _ray_cast_render_visible(scene, depsgraph, origin, direction, distance=90.0)
            if hit:
                hits += 1
                dist = (loc - origin).length
                distances.append(dist)
                oname = obj.name if obj else "unknown"
                hit_objs.setdefault(oname, []).append(dist)
                if obj is not None:
                    hit_obj_refs[oname] = obj
                if dist < 0.08:
                    near_blocks += 1
                if (obj is None or not _is_env_obj(obj)) and not _is_env_name(oname) and 0.08 <= dist <= 6.5:
                    hero_hits += 1

    hero_area_pct = round((hero_hits / 25.0) * 100.0, 1)
    if enforce_frame0_hero_area and hero_area_pct < 35.0:
        fails.append(
            f"[{label}] Muted Titleless Frame-0 Test FAILED: foreground hero occupies {hero_area_pct:.1f}% "
            f"(<35.0% required; {hero_hits}/25 rays <=6.5m) — frame hero closer so titleless Instagram Reels scrollers grasp the action in <0.5s"
        )

    is_macro_cam = any(k in label.lower() or k in cam_obj.name.lower() for k in ("macro", "closeup", "cutaway", "xray", "push"))
    near_floor = 0.08 if is_macro_cam else 0.22

    if hits == 0:
        w_strength = float(scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value) if (scene.world and scene.world.use_nodes and "Background" in scene.world.node_tree.nodes) else 0.0
        if w_strength < 0.7:
            fails.append(f"[{label}] Empty void shot (0/25 ray hits on dark background)")
        else:
            warns.append(f"[{label}] Sparse framing (0/25 ray hits)")
    elif distances:
        sorted_d = sorted(distances)
        med_d = sorted_d[len(sorted_d) // 2]
        dom_obj, dom_dists = max(hit_objs.items(), key=lambda kv: len(kv[1]))
        dom_count = len(dom_dists)
        dom_is_env = _is_env_obj(hit_obj_refs.get(dom_obj)) or _is_env_name(dom_obj)
        if med_d < near_floor or near_blocks >= 8:
            fails.append(f"[{label}] Camera clipped into geometry ({near_blocks}/25 rays <0.08m; median={med_d:.2f}m; blocker={dom_obj})")
        elif dom_count == 25 and med_d < 0.35 and dom_is_env:
            fails.append(f"[{label}] Environment wall '{dom_obj}' fills all 25/25 rays at {med_d:.2f}m (<0.35m)")
        elif dom_count >= 18 and med_d < 0.75 and dom_is_env:
            fails.append(f"[{label}] Environment wall/blocker '{dom_obj}' occludes 72%+ of frame at {med_d:.2f}m")

        blocker_tokens = ("seat", "chair", "backrest", "arm", "lava", "blob", "placard", "hud", "sign", "catenarymast", "dialpost", "_stand", "house", "walls", "roof", "tree", "trunk", "branch")
        for obj_name, o_dists in hit_objs.items():
            low_on = obj_name.lower()
            if len(o_dists) >= 6 and any(tok in low_on for tok in blocker_tokens):
                med_obj_d = sorted(o_dists)[len(o_dists) // 2]
                if med_obj_d < 1.80:
                    fails.append(f"[{label}] Non-target blocker '{obj_name}' intercepts {len(o_dists)}/25 rays at {med_obj_d:.2f}m (<1.80m)")
            if any(tok in low_on for tok in ("catenarymast", "dialpost", "_stand")) and len(o_dists) >= 3:
                med_obj_d = sorted(o_dists)[len(o_dists) // 2]
                if med_obj_d < 3.50:
                    fails.append(f"[{label}] Vertical pole '{obj_name}' obstructs shot ({len(o_dists)}/25 rays at {med_obj_d:.2f}m < 3.50m)")
            if any(tok in low_on for tok in ("house", "walls", "roof")) and len(o_dists) >= 5:
                med_obj_d = sorted(o_dists)[len(o_dists) // 2]
                if med_obj_d < 5.00:
                    fails.append(f"[{label}] Building blocker '{obj_name}' occludes shot ({len(o_dists)}/25 rays at {med_obj_d:.2f}m < 5.00m)")
            if "tunnelvault" in low_on and len(o_dists) >= 10:
                med_obj_d = sorted(o_dists)[len(o_dists) // 2]
                if med_obj_d < 2.55:
                    fails.append(f"[{label}] FOREGROUND_TUNNEL_OCCLUSION: '{obj_name}' blocks {len(o_dists)}/25 rays at {med_obj_d:.2f}m (<2.55m)")

        # Callout DOF Blur Gate: callout/badge objects visible in shot require fstop >= 4.5 so text stays sharp
        cam_dof = getattr(getattr(cam_obj, "data", None), "dof", None)
        if cam_dof is not None and bool(getattr(cam_dof, "use_dof", False)):
            fstop_val = float(getattr(cam_dof, "aperture_fstop", 5.6))
            if fstop_val < 4.5:
                for obj_name in hit_objs.keys():
                    low_on = obj_name.lower()
                    if "callout" in low_on or "badge" in low_on:
                        fails.append(
                            f"Callout DOF Blur Gate [{label}]: camera '{cam_obj.name}' uses f/{fstop_val:.1f} (<4.5) "
                            f"while callout '{obj_name}' is visible in frame (use fstop >= 5.0)."
                        )
                        break

    # Check 3D FONT objects near active station
    cam_x = origin.x
    for obj in bpy.data.objects:
        if obj.type != "FONT" or obj.hide_render:
            continue
        t_pos = obj.matrix_world.translation
        if abs(t_pos.x - cam_x) > 16.0 or (t_pos - origin).length > 30.0:
            continue
        proj_c = world_to_camera_view(scene, cam_obj, t_pos)
        if proj_c.z <= 0.1:
            continue
        corners = _world_bbox_corners(obj)
        projs = [world_to_camera_view(scene, cam_obj, c) for c in corners]
        xs = [p.x for p in projs]
        ys = [p.y for p in projs]
        zs = [p.z for p in projs]
        # Only inspect text plausibly aimed for this camera view (or overlapping frame)
        if max(xs) < -0.15 or min(xs) > 1.15 or max(ys) < -0.10 or min(ys) > 1.15:
            continue
        # Skip text that is physically occluded behind an opaque wall/shell in this camera shot
        to_txt = t_pos - origin
        txt_dist = to_txt.length
        if txt_dist > 0.25:
            hit_t, hit_loc_t, _, _, hit_obj_t, _ = _ray_cast_render_visible(
                scene, depsgraph, origin, to_txt / txt_dist, distance=txt_dist - 0.10, ignore_objs=(obj,)
            )
            if hit_t and hit_obj_t is not None and hit_obj_t != obj:
                base_pref = obj.name.split("_DialReadout")[0]
                if not hit_obj_t.name.startswith(base_pref) and (hit_loc_t - origin).length < txt_dist - 0.14:
                    continue
        _dx, _dy, _dz, f_diag = _world_bbox_dims(obj)
        if f_diag > 0.20:
            fails.append(
                f"[{label}] Freestanding 3D text plaque '{obj.name}' ('{obj.data.body[:28]}') exceeds max diag {f_diag:.2f}m > 0.20m"
            )
        text_right = (obj.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
        cam_right = (cam_obj.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
        right_dot = text_right.dot(cam_right)
        if right_dot <= 0.15:
            fails.append(
                f"[{label}] 3D text '{obj.name}' ('{obj.data.body[:28]}') mirrored or orthogonal reading axis (right_dot={right_dot:.2f} <= 0.15)"
            )
        if min(zs) <= 0.05 or min(xs) < 0.03 or max(xs) > 0.97 or max(ys) > 0.96:
            fails.append(
                f"[{label}] 3D text '{obj.name}' ('{obj.data.body[:28]}') clipped out of frame "
                f"(x=[{min(xs):.2f},{max(xs):.2f}], y=[{min(ys):.2f},{max(ys):.2f}])"
            )
        elif min(ys) < 0.30 and max(ys) > 0.18:
            fails.append(
                f"[{label}] 3D text '{obj.name}' overlaps 72.5% Y caption zone (y_min={min(ys):.2f} < 0.30)"
            )
        fwd = (obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
        to_cam = (origin - t_pos).normalized()
        if fwd.dot(to_cam) < 0.12:
            fails.append(
                f"[{label}] 3D text '{obj.name}' ('{obj.data.body[:28]}') backwards/edge-on (dot={fwd.dot(to_cam):.2f})"
            )

    # Check character heads & armatures inside shot bounds (catch Beat 8/9 cropped/headless characters)
    for obj in bpy.data.objects:
        if obj.hide_render:
            continue
        if obj.type == "ARMATURE":
            pos = obj.matrix_world.translation
            if abs(pos.x - cam_x) <= 12.0 and (pos - origin).length <= 20.0:
                head_b = next((b for b in obj.pose.bones if b.name.lower() == "head"), None)
                chest_b = next((b for b in obj.pose.bones if b.name.lower() in ("chest", "spine", "torso")), None)
                if head_b and chest_b:
                    p_chest = world_to_camera_view(scene, cam_obj, obj.matrix_world @ chest_b.head)
                    p_crown = world_to_camera_view(scene, cam_obj, obj.matrix_world @ (head_b.tail + Vector((0.0, 0.0, 0.12))))
                    if p_chest.z > 0.1 and p_crown.z > 0.1 and 0.02 <= p_chest.x <= 0.98 and ((-0.05 <= p_chest.y <= 1.05) or (-0.05 <= p_crown.y <= 1.05)):
                        if p_crown.y > 0.96 or p_crown.y < 0.05 or p_crown.x < 0.02 or p_crown.x > 0.98:
                            fails.append(
                                f"[{label}] Armature '{obj.name}' head cropped out of frame (crown_y={p_crown.y:.2f})"
                            )
                        if (pos - origin).length <= 16.0 and (p_chest.x < 0.07 or p_chest.x > 0.93):
                            fails.append(
                                f"[{label}] Armature '{obj.name}' torso sliced at frame edge (chest_x={p_chest.x:.2f})"
                            )
                        if (pos - origin).length <= 12.0:
                            for bname in ("hand.L", "hand.R", "foot.L", "foot.R"):
                                lb = next((b for b in obj.pose.bones if b.name == bname), None)
                                if lb:
                                    p_limb = world_to_camera_view(scene, cam_obj, obj.matrix_world @ lb.tail)
                                    if p_limb.z > 0.1 and (p_limb.x < 0.015 or p_limb.x > 0.985):
                                        fails.append(
                                            f"[{label}] Armature '{obj.name}' limb '{bname}' cropped at frame edge (x={p_limb.x:.2f})"
                                        )
            continue
        low = obj.name.lower()
        if not any(tok in low for tok in ("haircrown", "crew_head", "headmesh", "helmetdome", "diamondbeak")):
            continue
        pos = obj.matrix_world.translation
        if abs(pos.x - cam_x) > 12.0 or (pos - origin).length > 20.0:
            continue
        corners = _world_bbox_corners(obj)
        projs = [world_to_camera_view(scene, cam_obj, c) for c in corners]
        zs = [p.z for p in projs]
        if min(zs) <= 0.05:
            continue
        xs = [p.x for p in projs]
        ys = [p.y for p in projs]
        if max(xs) < 0.02 or min(xs) > 0.98 or max(ys) < 0.15 or min(ys) > 1.15:
            continue
        if max(ys) > 0.97:
            fails.append(
                f"[{label}] Hero extremity '{obj.name}' cropped at top of frame (y_max={max(ys):.2f})"
            )
        if "diamondbeak" in low and (min(xs) < 0.03 or max(xs) > 0.97):
            fails.append(
                f"[{label}] Bird beak '{obj.name}' clipped at horizontal frame edge (x=[{min(xs):.2f},{max(xs):.2f}])"
            )

    return (
        fails,
        warns,
        {
            "hits": hits,
            "hero_hits": hero_hits,
            "hero_area_pct": hero_area_pct,
            "near_blocks": near_blocks,
            "median_dist_m": round(sorted(distances)[len(distances) // 2], 2) if distances else None,
        },
    )


def validate_built_blender_scene(
    script_path: Path,
    timings_path: Path,
    out_report_path: Path | None = None,
    require_references: bool = True,
) -> dict:
    """Validate built Blender 5.3 scene across timeline cuts, bounds, occlusion, emission, anti-copy refs, benchmarks, and object craft."""
    import math
    from mathutils import Vector
    import bpy
    from pipeline.benchmark_curator import validate_episode_benchmarks
    from pipeline.reference_engine import validate_episode_references

    scene = bpy.context.scene
    script = json.loads(script_path.read_text(encoding="utf-8")) if script_path.exists() else {}
    timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else {}

    critical_failures: list[str] = []
    warnings: list[str] = []

    # 0. Anti-copy, style-safe internet reference & per-episode benchmark verification
    for img in bpy.data.images:
        fpath = str(getattr(img, "filepath", "") or "")
        low_f = fpath.lower()
        if (
            "build/references" in low_f
            or "/references/" in low_f
            or "build/benchmarks" in low_f
            or "/benchmarks/" in low_f
            or low_f.startswith(("http://", "https://"))
        ):
            critical_failures.append(
                f"Anti-copy violation: Blender scene loads internet/benchmark image '{fpath}' directly into bpy.data.images"
            )
    ref_audit = validate_episode_references(script_path.parent, require_approved_brief=require_references)
    if not ref_audit.get("passed"):
        for err in ref_audit.get("errors", []):
            critical_failures.append(f"Reference/Anti-Copy Gate: {err}")

    if require_references:
        bench_audit = validate_episode_benchmarks(script_path.parent)
        if not bench_audit.get("passed"):
            for err in bench_audit.get("errors", []):
                critical_failures.append(f"Episode Benchmark Gate: {err}")
    else:
        bench_audit = {"passed": True, "skipped": True, "errors": [], "warnings": []}

    # 0b. Dual-Engine Packaging, Originality & Anti-Bait Payoff Gate
    from pipeline.topic_engine import LEGACY_PACKAGING_EPISODES, PRE_OVERHAUL_EPISODES, validate_dual_platform_script

    ep_slug_check = str(script.get("episode_id") or script_path.parent.name).strip()
    is_post_overhaul = bool(ep_slug_check and ep_slug_check not in PRE_OVERHAUL_EPISODES)

    dp_audit = validate_dual_platform_script(script, beat_timings=timings, episode_dir=script_path.parent)
    for c_err in dp_audit.get("errors", []):
        critical_failures.append(f"Dual-Platform Packaging Gate: {c_err}")

    # 0c. Script-Matched Multi-Environment, Hand-Free Close-Up & Anti-Spaghetti Gates (enforced on ep008+)
    if is_post_overhaul:
        env_themes = {
            str(o.get("environment_theme")).strip().lower()
            for o in bpy.data.objects
            if o.get("environment_theme")
        }
        if len(env_themes) < 2:
            critical_failures.append(
                f"Multi-Environment Variety Gate: scene builds only {len(env_themes)} distinct environment theme(s) "
                f"({sorted(env_themes)}) — ep008+ requires >=2 script-motivated `build_beat_environment_set(...)` worlds "
                "(e.g. 1 real-world operating context + `dark_macro_cyclorama` cutaway studio; do not force unrelated rooms)."
            )

        # Guardrail 1: Block procedural bmesh hands (`is_procedural_hand`) until a real CC0 rigged hand mesh is imported
        proc_hands = [
            o.name for o in bpy.data.objects
            if o.get("is_procedural_hand") and not o.hide_render
        ]
        if proc_hands:
            critical_failures.append(
                f"Procedural Hand Close-Up Gate: found procedural bmesh hand(s) {proc_hands} — "
                "use pure object/mechanical/tool motion until a real CC0 rigged hand mesh is imported."
            )

        # Block global flat baby-blue camera-ray override (`Is Camera Ray` -> MixShader >= 0.4),
        # while allowing calibrated vertical atmospheric Zack daylight sky gradients.
        if scene.world and scene.world.use_nodes and not bool(scene.world.get("is_zack_daylight_sky")):
            w_nodes = scene.world.node_tree.nodes
            has_cam_ray = any(n.type == "LIGHT_PATH" for n in w_nodes)
            has_grad = any(n.type in ("VALTORGB", "TEX_SKY") for n in w_nodes)
            if has_cam_ray and not has_grad:
                for wn in w_nodes:
                    if wn.type == "MATH" and wn.operation == "MULTIPLY" and float(wn.inputs[1].default_value) > 0.25:
                        critical_failures.append(
                            "Flat Backdrop Override Gate: `setup_hdri_world` has camera_backdrop_mix > 0.25 — "
                            "leave camera_backdrop_color=None so 3D diorama environments & lighting variations actually appear on camera."
                        )

        # Ban wiggling Bezier/NURBS spaghetti force curves
        for c_obj in bpy.data.objects:
            if c_obj.type == "CURVE" and not c_obj.hide_render and getattr(c_obj.data, "bevel_depth", 0.0) > 0.0:
                bad_mods = [m.type for m in c_obj.modifiers if m.type in ("WAVE", "SIMPLE_DEFORM", "HOOK", "NOISE")]
                if bad_mods:
                    critical_failures.append(
                        f"Spaghetti Force-Noodle Gate: curve '{c_obj.name}' uses {bad_mods} wiggle deformers — "
                        "use rigid `make_literal_force_vectors` or `sim_fx.add_advected_particle_stream` instead."
                    )

        # Ban unscripted desktop pressure gauges unless the episode is explicitly about a gauge/barometer
        t_low = f"{script.get('title', '')} {script.get('topic', '')}".lower()
        if not any(g_tok in t_low for g_tok in ("gauge", "barometer", "manometer", "speedometer", "altimeter")):
            unscripted_dials = [
                o.name for o in bpy.data.objects
                if not o.hide_render and any(k in o.name.lower() for k in ("calibrationarc", "pointerneedle", "dialpost"))
            ]
            if unscripted_dials:
                critical_failures.append(
                    f"Unreadable Desktop Gauge Gate: found {len(unscripted_dials)} unscripted dial/gauge parts ({unscripted_dials[:4]}) — "
                    "communicate forces/pressures via literal physical deformation and `make_clean_3d_callout_badge` instead of tiny gauges."
                )

        # Ensure every procedural hand has a clothed sleeve cuff (never a severed floating forearm stump)
        for h_obj in bpy.data.objects:
            if h_obj.get("is_procedural_hand") and not h_obj.hide_render:
                expected_sleeve = f"{h_obj.name}_ForearmSleeve"
                if expected_sleeve not in bpy.data.objects or bpy.data.objects[expected_sleeve].hide_render:
                    critical_failures.append(
                        f"Severed Forearm Gate: procedural hand '{h_obj.name}' is missing visible '{expected_sleeve}'."
                    )

    # 1. Domain coherence check (catch submarine props cargo-culted into aerospace/rail/aviation topics)
    topic_blob = f"{script.get('title', '')} {script.get('topic', '')}".lower()
    is_nautical = any(k in topic_blob for k in ("sea", "ocean", "sub", "trieste", "dive", "underwater", "trench", "navy", "ship"))

    # 2. Material emission blob check + hero proxy check
    emissive_violations: list[dict] = []
    low_detail_proxies: list[dict] = []
    assembly_stats: dict[str, dict] = {}

    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        dx, dy, dz, diag = _world_bbox_dims(obj)
        w_area = _world_surface_area(obj)
        for mat in obj.data.materials:
            em_s = _max_emission_strength(mat)
            dims_sorted = sorted((dx, dy, dz))
            is_thin_hairline = dims_sorted[0] < 0.04 and w_area < 0.12
            if em_s > 1.8 and (w_area >= 0.16 or (diag > 0.60 and not is_thin_hairline)):
                emissive_violations.append(
                    {"object": obj.name, "material": mat.name if mat else "", "strength": round(em_s, 2), "diag_m": round(diag, 2), "area_m2": round(w_area, 3)}
                )
        if not is_nautical and ("submarine" in obj.name.lower() or "submarine" in " ".join(m.name.lower() for m in obj.data.materials if m)):
            critical_failures.append(f"Off-domain submarine asset leakage in non-nautical topic: '{obj.name}'")

        if _is_env_obj(obj) or diag > 35.0 or diag < 0.04:
            continue
        root = obj
        while root.parent is not None and not root.name.endswith("_Root"):
            root = root.parent
        r_name = root.name
        st = assembly_stats.setdefault(r_name, {"parts": 0, "verts": 0, "mods": 0, "box8_parts": 0, "max_diag": 0.0})
        st["parts"] += 1
        st["verts"] += len(obj.data.vertices)
        st["mods"] += len(obj.modifiers)
        if len(obj.data.vertices) == 8:
            st["box8_parts"] += 1
        st["max_diag"] = max(st["max_diag"], diag)

    for ev in emissive_violations:
        critical_failures.append(
            f"Oversized emissive blob '{ev['object']}' (mat={ev['material']}, strength={ev['strength']}, diag={ev['diag_m']}m, area={ev['area_m2']}m2)"
        )

    # Check gauge stanchions/posts have solid ground/deck footing underneath bottom vertex (prevent mid-air floating poles)
    deps_g = bpy.context.evaluated_depsgraph_get()
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.hide_render:
            continue
        low_p = obj.name.lower()
        if not any(tok in low_p for tok in ("dialpost", "_stand", "dialmountarm")):
            continue
        corners_w = _world_bbox_corners(obj)
        min_z = min(c.z for c in corners_w)
        cx = 0.5 * (min(c.x for c in corners_w) + max(c.x for c in corners_w))
        cy = 0.5 * (min(c.y for c in corners_w) + max(c.y for c in corners_w))
        # Cast downward from 0.25m above pole base through any pad/deck immediately underneath
        probe_from = Vector((cx, cy, min_z + 0.25))
        hit_g = False
        cur_start = probe_from
        for _step in range(4):
            h_ok, h_loc, _, _, h_obj, _ = _ray_cast_render_visible(
                scene, deps_g, cur_start, Vector((0.0, 0.0, -1.0)), distance=0.60, ignore_objs=(obj,)
            )
            if not h_ok or h_obj is None:
                break
            if h_obj == obj:
                cur_start = h_loc + Vector((0.0, 0.0, -0.02))
                continue
            if h_loc.z <= min_z + 0.16:
                hit_g = True
                break
            cur_start = h_loc + Vector((0.0, 0.0, -0.02))
        if not hit_g:
            critical_failures.append(
                f"Floating gauge pole '{obj.name}' at ({cx:.2f},{cy:.2f},z_bot={min_z:.2f}) has no supporting deck/pad within 0.24m below bottom"
            )

    # Check standing characters have boots pressed onto ground (prevent hovering boots) & block speed/percent HUD poles
    for obj in bpy.data.objects:
        if obj.hide_render:
            continue
        if obj.type == "FONT" and "dialreadout" not in obj.name.lower():
            body_l = (obj.data.body or "").strip().lower()
            if any(tok in body_l for tok in ("mph", "km/h", "%")):
                critical_failures.append(
                    f"Disguised 3D HUD metric text '{obj.name}' ('{obj.data.body}') violates spoken/caption-only metric guardrail"
                )
        elif obj.type == "ARMATURE":
            pb_p = obj.pose.bones.get("pelvis")
            f_l = obj.pose.bones.get("foot.L")
            if pb_p and f_l and abs(pb_p.location.y) < 0.12 and abs(pb_p.location.z) < 0.12:
                foot_w = obj.matrix_world @ f_l.tail
                h_f, h_loc_f, _, _, h_obj_f, _ = _ray_cast_render_visible(
                    scene, deps_g, foot_w + Vector((0.0, 0.0, 0.18)), Vector((0.0, 0.0, -1.0)), distance=0.45, ignore_objs=(obj,)
                )
                if not h_f or (foot_w.z - h_loc_f.z) > 0.09:
                    critical_failures.append(
                        f"Hovering standing character '{obj.name}' boot at z={foot_w.z:.2f} (ground={(h_loc_f.z if h_f else -999):.2f})"
                    )

    hero_proxy_tokens = (
        "train", "nose", "plane", "cabin", "seat", "bird", "kingfisher", "piano",
        "capsule", "volcano", "syringe", "hero", "lava", "arrow", "peg", "shield",
        "window", "pane", "sphere"
    )
    for r_name, st in assembly_stats.items():
        if _is_env_name(r_name):
            continue
        if st["max_diag"] >= 0.30 and ((st["parts"] == 1 and st["verts"] <= 24 and st["mods"] == 0) or (st["parts"] <= 2 and st["verts"] <= 160 and st["mods"] == 0 and any(k in r_name.lower() for k in hero_proxy_tokens))):
            low_detail_proxies.append({"assembly": r_name, **st})
            warnings.append(f"Low-detail proxy hero object '{r_name}' ({st['verts']} verts, {st['parts']} parts, 0 modifiers, {st['max_diag']:.2f}m)")

    if len(low_detail_proxies) >= 1:
        critical_failures.append(
            f"{len(low_detail_proxies)} bare single-primitive hero objects without sub-parts/bevel/subsurf: {[x['assembly'] for x in low_detail_proxies[:5]]}"
        )

    if is_post_overhaul:
        vehicle_tokens = ("semi", "truck", "car", "train", "plane", "aircraft", "engine", "tractor")
        for r_name, st in assembly_stats.items():
            if _is_env_name(r_name):
                continue
            if st["max_diag"] >= 1.5 and any(k in r_name.lower() for k in vehicle_tokens):
                box_ratio = st["box8_parts"] / max(1, st["parts"])
                if st["verts"] < 1200 or box_ratio > 0.65:
                    critical_failures.append(
                        f"Boxy Toy-Block Vehicle Gate: hero assembly '{r_name}' has only {st['verts']} verts "
                        f"({st['box8_parts']}/{st['parts']} = {box_ratio:.0%} raw 8-vert boxes) — use lofted/subsurf multi-part sculpting."
                    )

        for obj in bpy.data.objects:
            if obj.type != "MESH" or obj.hide_render:
                continue
            low_n = obj.name.lower()
            if any(wt in low_n for wt in ("windshield", "cabglass", "doorwindow")) and not any(
                ex in low_n for ex in ("post", "frame", "wiper", "trim", "pillar", "seal")
            ):
                has_trans = False
                for mat in obj.data.materials:
                    if not mat or not mat.use_nodes:
                        continue
                    for node in mat.node_tree.nodes:
                        if node.type == "BSDF_PRINCIPLED":
                            tr = float(node.inputs["Transmission Weight"].default_value) if "Transmission Weight" in node.inputs else 0.0
                            al = float(node.inputs["Alpha"].default_value) if "Alpha" in node.inputs else 1.0
                            al_linked = "Alpha" in node.inputs and node.inputs["Alpha"].is_linked
                            if tr >= 0.2 or al < 0.98 or al_linked:
                                has_trans = True
                if not has_trans:
                    critical_failures.append(
                        f"Opaque Window Gate: vehicle/cabin glass '{obj.name}' uses an opaque material — use make_tinted_automotive_glass()."
                    )

    # 3. Evaluate every bound timeline marker camera or beat probe frame
    shot_reports: list[dict] = []
    probe_frames: list[tuple[str, int, object]] = []
    fps = float(scene.render.fps) / float(scene.render.fps_base) if (scene.render.fps and scene.render.fps_base) else 30.0
    markers = sorted(scene.timeline_markers, key=lambda m: m.frame)
    if markers:
        total_f = int(timings.get("total_frames") or scene.frame_end or 900)
        first_cut_f = markers[1].frame if len(markers) > 1 else (markers[0].frame if markers[0].frame > 0 else total_f)
        first_cut_s = first_cut_f / fps
        if first_cut_s > 3.2:
            critical_failures.append(f"First scene cut at {first_cut_s:.2f}s exceeds max 3.2s limit")

        for i, m in enumerate(markers):
            next_f = markers[i + 1].frame if i + 1 < len(markers) else total_f
            shot_dur_s = (next_f - m.frame) / fps
            if shot_dur_s > 6.0:
                critical_failures.append(f"Shot '{m.name}' duration {shot_dur_s:.2f}s exceeds max 6.0s limit")

            if m.camera:
                f_start = min(next_f - 1, m.frame + 2)
                f_mid = max(1, (m.frame + next_f) // 2)
                f_end = max(m.frame + 1, next_f - 2)
                for fno in sorted(set([f_start, f_mid, f_end])):
                    probe_frames.append((f"{m.name}@f{fno}", fno, m.camera))

        def _focal_subject_distance(cam_eval_obj, dg) -> float:
            """Measure actual camera-to-subject raycast distance (fixes world-origin p.length station bug)."""
            orig = cam_eval_obj.matrix_world.translation
            fwd = (cam_eval_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
            if getattr(cam_eval_obj.data, "dof", None) and getattr(cam_eval_obj.data.dof, "focus_object", None):
                f_obj = cam_eval_obj.data.dof.focus_object
                f_ev = f_obj.evaluated_get(dg) if hasattr(f_obj, "evaluated_get") else f_obj
                return max(0.05, (f_ev.matrix_world.translation - orig).length)
            for cns in getattr(cam_eval_obj, "constraints", ()):
                if getattr(cns, "target", None) is not None:
                    t_ev = cns.target.evaluated_get(dg) if hasattr(cns.target, "evaluated_get") else cns.target
                    return max(0.05, (t_ev.matrix_world.translation - orig).length)
            hit_c, loc_c, *_ = _ray_cast_render_visible(
                scene, dg, orig, fwd, distance=90.0, ignore_objs=(cam_eval_obj,)
            )
            if hit_c:
                return max(0.05, (loc_c - orig).length)
            return max(0.1, float(getattr(cam_eval_obj.data.dof, "focus_distance", 2.5) or 2.5))

        # Check viewing vector shifts across consecutive cuts (evaluating outgoing shot at m2.frame - 1)
        for i in range(len(markers) - 1):
            m1 = markers[i]
            m2 = markers[i + 1]
            if m1.camera and m2.camera:
                # Allow intentional Zack-style coaxial X-ray / cutaway push-through transitions
                combined_names = f"{m1.name} {m2.name} {m1.camera.name} {m2.camera.name}".lower()
                if (
                    any(k in combined_names for k in ("push", "xray", "thru", "through", "zoom_in"))
                    or bool(m1.camera.get("allow_coaxial_push"))
                    or bool(m2.camera.get("allow_coaxial_push"))
                ):
                    continue

                out_frame = max(m1.frame, m2.frame - 1)
                scene.frame_set(out_frame)
                dg1 = bpy.context.evaluated_depsgraph_get()
                cam1_eval = m1.camera.evaluated_get(dg1) if hasattr(m1.camera, "evaluated_get") else m1.camera
                fwd1 = (cam1_eval.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
                d1 = _focal_subject_distance(cam1_eval, dg1)

                scene.frame_set(m2.frame)
                dg2 = bpy.context.evaluated_depsgraph_get()
                cam2_eval = m2.camera.evaluated_get(dg2) if hasattr(m2.camera, "evaluated_get") else m2.camera
                fwd2 = (cam2_eval.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
                d2 = _focal_subject_distance(cam2_eval, dg2)

                dot_val = max(-1.0, min(1.0, fwd1.dot(fwd2)))
                angle_deg = math.degrees(math.acos(dot_val))
                dist_jump = max(d1 / d2, d2 / d1)

                lens1 = getattr(cam1_eval.data, "lens", 50.0)
                lens2 = getattr(cam2_eval.data, "lens", 50.0)
                focal_jump = max(lens1 / max(0.1, lens2), lens2 / max(0.1, lens1))

                if angle_deg < 35.0 and dist_jump < 1.85 and focal_jump < 1.85:
                    critical_failures.append(
                        f"Coaxial cut between '{m1.name}' and '{m2.name}': viewing angle shifted by only {angle_deg:.1f}° (<35.0°) without a >=1.85x subject-distance ({dist_jump:.2f}x) or focal jump"
                    )

        # Check A-B-A ping-pong camera returns across i -> i+2
        for i in range(len(markers) - 2):
            m1 = markers[i]
            m2 = markers[i + 1]
            m3 = markers[i + 2]
            if m1.camera and m3.camera:
                out_f1 = max(m1.frame, m2.frame - 1)
                scene.frame_set(out_f1)
                dg1 = bpy.context.evaluated_depsgraph_get()
                c1_e = m1.camera.evaluated_get(dg1) if hasattr(m1.camera, "evaluated_get") else m1.camera
                fwd1 = (c1_e.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
                d1 = _focal_subject_distance(c1_e, dg1)

                scene.frame_set(m3.frame)
                dg3 = bpy.context.evaluated_depsgraph_get()
                c3_e = m3.camera.evaluated_get(dg3) if hasattr(m3.camera, "evaluated_get") else m3.camera
                fwd3 = (c3_e.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
                d3 = _focal_subject_distance(c3_e, dg3)

                dot_13 = max(-1.0, min(1.0, fwd1.dot(fwd3)))
                ang_13 = math.degrees(math.acos(dot_13))
                d_jump = max(d1 / d3, d3 / d1)
                f_jump = max(getattr(c1_e.data, "lens", 50.0) / max(0.1, getattr(c3_e.data, "lens", 50.0)),
                             getattr(c3_e.data, "lens", 50.0) / max(0.1, getattr(c1_e.data, "lens", 50.0)))
                if ang_13 < 25.0 and d_jump < 1.85 and f_jump < 1.85:
                    critical_failures.append(
                        f"Ping-pong A-B-A cut between '{m1.name}' and '{m3.name}' via '{m2.name}': angle returned within {ang_13:.1f}° (<25.0°) without >=1.85x scale jump ({d_jump:.2f}x)"
                    )

        # Floating Rig Cut Gate: catch >20m location teleports missing CONSTANT interpolation (Blender 5.x layered Actions)
        def _iter_obj_fcurves(obj_in):
            ad = getattr(obj_in, "animation_data", None)
            if not ad or not ad.action:
                return
            act = ad.action
            if hasattr(act, "fcurves"):
                yield from act.fcurves
                return
            for layer in getattr(act, "layers", ()):
                for strip in getattr(layer, "strips", ()):
                    for cb in getattr(strip, "channelbags", ()):
                        yield from cb.fcurves

        use_mb = bool(getattr(scene.render, "use_motion_blur", False))
        for obj_a in scene.objects:
            loc_tracks: dict[int, list[tuple[int, float, str]]] = {}
            for fc in _iter_obj_fcurves(obj_a):
                if fc.data_path == "location":
                    pts = sorted(
                        ((int(round(kp.co.x)), float(kp.co.y), str(kp.interpolation)) for kp in fc.keyframe_points),
                        key=lambda t: t[0],
                    )
                    if len(pts) >= 2:
                        loc_tracks[int(fc.array_index)] = pts
            if not loc_tracks:
                continue
            frame_set = sorted({f for pts in loc_tracks.values() for f, _v, _i in pts})
            if len(frame_set) < 2:
                continue
            reported_obj = False
            for idx_f in range(len(frame_set) - 1):
                f0, f1 = frame_set[idx_f], frame_set[idx_f + 1]
                # Compare location delta across [f0, f1] using per-axis keyframes present at both frames
                dx2 = 0.0
                has_non_const = False
                for ax, pts in loc_tracks.items():
                    by_f = {f: (v, interp) for f, v, interp in pts}
                    if f0 in by_f and f1 in by_f:
                        v0, interp0 = by_f[f0]
                        v1, _ = by_f[f1]
                        dx2 += (v1 - v0) ** 2
                        if interp0 != "CONSTANT":
                            has_non_const = True
                dist = math.sqrt(dx2)
                if dist > 20.0 and has_non_const and (f1 - f0 > 1 or use_mb):
                    critical_failures.append(
                        f"Floating Rig Cut Gate: '{obj_a.name}' jumps {dist:.1f}m between f{f0} and f{f1} without CONSTANT keyframe interpolation"
                    )
                    reported_obj = True
                    break
            if reported_obj:
                continue

    elif scene.camera:
        for b in timings.get("beats", []):
            f_start = int(b.get("start_frame", 1))
            f_end = int(b.get("end_frame", 90))
            f_mid = max(1, (f_start + f_end) // 2)
            f_s = min(f_end - 1, f_start + 2)
            f_e = max(f_start + 1, f_end - 2)
            for fno in sorted(set([f_s, f_mid, f_e])):
                probe_frames.append((f"{b['id']}@f{fno}", fno, scene.camera))

    if not probe_frames:
        critical_failures.append("No timeline_markers or active scene camera found to audit")
    else:
        ep_slug = str(script.get("episode_id") or script_path.parent.name).strip()
        strict_f0 = ep_slug not in LEGACY_PACKAGING_EPISODES
        for idx_p, (label, fno, cam) in enumerate(probe_frames):
            scene.frame_set(fno)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            f_list, w_list, s_meta = _audit_camera_shot(
                scene,
                depsgraph,
                cam,
                label,
                enforce_frame0_hero_area=(idx_p == 0 and strict_f0),
            )
            critical_failures.extend(f_list)
            warnings.extend(w_list)
            shot_reports.append({"shot": label, "frame": fno, "camera": cam.name, **s_meta, "failures": f_list, "warnings": w_list})

    # Build compact animation_event_summary for judge_packet.json (eliminates raw scene_*.py reads)
    def _iter_fcurves_summary(obj_in):
        ad = getattr(obj_in, "animation_data", None)
        if not ad or not ad.action:
            return
        act = ad.action
        if hasattr(act, "fcurves"):
            yield from act.fcurves
            return
        for layer in getattr(act, "layers", ()):
            for strip in getattr(layer, "strips", ()):
                for cb in getattr(strip, "channelbags", ()):
                    yield from cb.fcurves

    shot_cuts = [
        {"name": m.name, "frame": int(m.frame), "camera": m.camera.name if m.camera else None}
        for m in markers
    ]

    # Collect ALL animated non-environment objects, dedup identical hierarchy signatures, and stratify full timeline
    raw_anim_entries: list[dict] = []
    for obj_s in scene.objects:
        if _is_env_obj(obj_s) or _is_env_name(obj_s.name):
            continue
        f_nums: list[int] = []
        vis_on: list[int] = []
        hid_on: list[int] = []
        for fc in _iter_fcurves_summary(obj_s):
            kps = sorted(((int(round(kp.co.x)), float(kp.co.y)) for kp in fc.keyframe_points), key=lambda t: t[0])
            if not kps:
                continue
            f_nums.extend(fn for fn, _v in kps)
            if fc.data_path == "hide_render":
                prev_v: float | None = None
                for fn, val in kps:
                    if prev_v is not None:
                        if prev_v >= 0.5 and val < 0.5:
                            vis_on.append(fn)
                        elif prev_v < 0.5 and val >= 0.5:
                            hid_on.append(fn)
                    prev_v = val
        if f_nums:
            entry = {
                "name": obj_s.name,
                "first_frame": min(f_nums),
                "last_frame": max(f_nums),
            }
            if vis_on:
                entry["visible_on_frames"] = sorted(set(vis_on))[:8]
            if hid_on:
                entry["hidden_on_frames"] = sorted(set(hid_on))[:8]
            raw_anim_entries.append(entry)

    # Deduplicate identical timing signatures (keep shortest / root-most name so sub-parts never crowd out later beats)
    dedup_by_sig: dict[tuple, dict] = {}
    for ent in raw_anim_entries:
        sig = (
            ent["first_frame"],
            ent["last_frame"],
            tuple(ent.get("visible_on_frames") or ()),
            tuple(ent.get("hidden_on_frames") or ()),
        )
        prev = dedup_by_sig.get(sig)
        if prev is None or len(ent["name"]) < len(prev["name"]):
            dedup_by_sig[sig] = ent

    dedup_entries = sorted(dedup_by_sig.values(), key=lambda e: (e["first_frame"], e["name"]))
    max_summary = 60
    if len(dedup_entries) > max_summary:
        step = len(dedup_entries) / float(max_summary)
        animation_event_summary = [dedup_entries[int(i * step)] for i in range(max_summary)]
    else:
        animation_event_summary = dedup_entries

    report = {
        "episode_id": script.get("episode_id", script_path.parent.name),
        "passed": len(critical_failures) == 0,
        "critical_failure_count": len(critical_failures),
        "critical_failures": critical_failures,
        "warning_count": len(warnings),
        "warnings": warnings,
        "reference_audit": ref_audit,
        "benchmark_audit": bench_audit,
        "emissive_violations": emissive_violations,
        "low_detail_proxies": low_detail_proxies,
        "shot_cuts": shot_cuts,
        "animation_event_summary": animation_event_summary,
        "shots_audited": len(shot_reports),
        "shot_reports": shot_reports,
    }
    if out_report_path:
        out_report_path.parent.mkdir(parents=True, exist_ok=True)
        out_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_blender_scene_validation(
    scene_py: Path,
    beat_timings_json: Path,
    script_json: Path,
    out_json: Path,
    compiled_blend: Path | None = None,
) -> dict:
    """Execute Blender headlessly to validate `scene_py` (reusing `compiled_blend` when fresh to skip rebuilds)."""
    out_json.unlink(missing_ok=True)
    blender_bin = shutil.which("blender") or "/opt/homebrew/bin/blender"
    if compiled_blend is not None and compiled_blend.exists():
        cmd = [
            blender_bin,
            "-b",
            "-Y",
            str(compiled_blend.resolve()),
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--use-loaded-blend",
            str(scene_py.resolve()),
            str(beat_timings_json.resolve()),
            str(script_json.resolve()),
            str(out_json.resolve()),
        ]
    else:
        cmd = [
            blender_bin,
            "-b",
            "-Y",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            str(scene_py.resolve()),
            str(beat_timings_json.resolve()),
            str(script_json.resolve()),
            str(out_json.resolve()),
        ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if out_json.exists():
        data = json.loads(out_json.read_text(encoding="utf-8"))
    else:
        raise RuntimeError(f"Scene validator produced no report (rc={res.returncode}): {res.stderr[-600:] or res.stdout[-600:]}")
    if res.returncode != 0 or not data.get("passed"):
        raise RuntimeError(
            f"Pre-render Blender Scene Validation FAILED ({data.get('critical_failure_count')} critical): "
            f"{data.get('critical_failures')[:6]}"
        )
    return data


def _blender_main() -> None:
    import bpy

    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    use_loaded_blend = False
    if argv and argv[0] == "--use-loaded-blend":
        use_loaded_blend = True
        argv = argv[1:]
    if len(argv) < 4:
        raise SystemExit(
            "Usage: blender -b [compiled.blend] --python scene_validator.py -- [--use-loaded-blend] <scene_py> <beat_timings> <script_json> <out_json>"
        )
    scene_py = Path(argv[0])
    timings_json = Path(argv[1])
    script_json = Path(argv[2])
    out_json = Path(argv[3])

    if not use_loaded_blend:
        with tempfile.TemporaryDirectory() as tmp_frames:
            src = scene_py.read_text(encoding="utf-8")
            mode = "full_animation" if "full_animation" in src else "render"
            # Preserve top-of-file `from __future__ import ...` compatibility by passing shim via exec globals
            patched_src = re.sub(r"\bbpy\.ops\.render\.render\b", "_validator_noop_render", src)
            sys.argv = [str(scene_py), "--", str(timings_json), tmp_frames, mode]
            if str(scene_py.parent) not in sys.path:
                sys.path.insert(0, str(scene_py.parent))
            ns = {
                "__name__": "__main__",
                "__file__": str(scene_py),
                "_validator_noop_render": lambda *a, **k: {"FINISHED"},
            }
            exec(compile(patched_src, str(scene_py), "exec"), ns, ns)

    rep = validate_built_blender_scene(script_json, timings_json, out_report_path=out_json)
    print(json.dumps({"passed": rep["passed"], "critical": rep["critical_failure_count"], "warnings": rep["warning_count"]}, indent=2))
    if not rep["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    _blender_main()
