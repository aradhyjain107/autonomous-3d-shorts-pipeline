"""Blender 5.3 EEVEE-Next Scene Generator for Episode 007:
"Why Soda Cans Have A Curved Bottom 🤔" (ep007_soda_can_curved_bottom)

Modular build importing sculpted Subsurf/Bevel props from assets_ep007_soda_can_curved_bottom.py.
Structures 5 non-overlapping studio lab stations spaced 45m apart (x = 0, 45, 90, 135, 180)
matching all 9 beats and trigger frames in build/beat_timings.json across 14 distinct shots (13 cuts).
"""

import json
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

EP_DIR = Path(__file__).resolve().parent
if str(EP_DIR) not in sys.path:
    sys.path.insert(0, str(EP_DIR))

ROOT_DIR = Path(os.environ.get("SHORTS_ROOT_DIR") or Path(__file__).resolve().parents[2])
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from assets_ep007_soda_can_curved_bottom import (
    make_braided_pressure_hose,
    make_car_tire_assembly,
    make_open_c_micrometer,
    make_pressure_gauge_pedestal,
    make_sculpted_fingertip,
    make_soda_can,
    make_steel_forming_die,
    make_studio_lab_bench,
)
try:
    from assets_ep007_soda_can_curved_bottom import make_aluminum_billet_stack
except ImportError:
    make_aluminum_billet_stack = None

from pipeline.blender_lib.asset_library import (
    build_articulated_human_hand,
    build_everyday_tabletop_stage,
    pose_hand_fingers,
)
from pipeline.blender_lib.camera_rig import (
    add_impact_camera_shake,
    create_tracked_camera,
    keyframe_camera_shot as _kf_shot,
    set_interpolation_for_range,
)
from pipeline.blender_lib.compositor import setup_zack_compositor
from pipeline.blender_lib.geometry import link_obj
from pipeline.blender_lib.sim_fx import (
    add_advected_particle_stream,
    add_cloth_pressure_deformation,
    animate_continuous_xray_journey,
)
from pipeline.blender_lib.stage import (
    add_targeted_light,
    build_zack_highkey_cyclorama,
    configure_render_cycles_gpu,
    setup_hdri_world,
)
from pipeline.config import RENDER_SPEC
from pipeline.qa_auditor import _collect_beat_probe_specs


# ---------------------------------------------------------------------------
# Camera, Hierarchy, Visibility & Streamline Helpers
# ---------------------------------------------------------------------------


def keyframe_camera_shot(cam_obj, target_obj, f0, f1, cs, ce, ts, te, *a, **k):
    return _kf_shot(cam_obj, target_obj, f0, f1, Vector(cs), Vector(ce), Vector(ts), Vector(te), *a, **k)


def _collect_hierarchy(objs) -> list:
    if objs is None:
        return []
    seq = objs if isinstance(objs, (list, tuple)) else [objs]
    out = []
    seen = set()
    for o in seq:
        if o is None:
            continue
        for item in [o, *list(getattr(o, "children_recursive", ()))]:
            if item.name not in seen:
                seen.add(item.name)
                out.append(item)
    return out


def _keyframe_visibility(objs, hidden: bool, frame: int) -> None:
    """Keyframe hide_viewport & hide_render cleanly with CONSTANT interpolation."""
    for o in _collect_hierarchy(objs):
        o.hide_viewport = hidden
        o.hide_render = hidden
        o.keyframe_insert(data_path="hide_viewport", frame=frame)
        o.keyframe_insert(data_path="hide_render", frame=frame)
        set_interpolation_for_range(o, frame, frame, interp="CONSTANT")


def _find_child_by_suffix(parent_obj, suffix: str):
    """Find a child object by exact suffix or case-insensitive token fallback."""
    if parent_obj is None:
        return None
    exact_name = f"{parent_obj.name}_{suffix}"
    for c in parent_obj.children_recursive:
        if c.name == exact_name:
            return c
    low_suf = suffix.lower()
    for c in parent_obj.children_recursive:
        if c.name.lower().endswith(low_suf) or low_suf in c.name.lower():
            return c
    return None


def _make_flow_material(name: str, color: tuple, emission_strength: float = 0.76):
    """Create a clamped-emission force streamline material (Emission strictly <= 0.78)."""
    em = min(0.78, max(0.0, float(emission_strength)))
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = 0.26
        bsdf.inputs["Metallic"].default_value = 0.08
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = color
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = em
    return mat


def _build_nurbs_curve(
    name: str,
    local_pts: list[tuple[float, float, float]],
    origin: tuple[float, float, float],
    mat,
    bevel_depth: float = 0.0072,
    resolution_u: int = 24,
    parent=None,
):
    curve_data = bpy.data.curves.new(name=name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = resolution_u
    curve_data.bevel_depth = bevel_depth
    curve_data.bevel_resolution = 4

    spline = curve_data.splines.new("NURBS")
    spline.points.add(len(local_pts) - 1)
    for idx, (px, py, pz) in enumerate(local_pts):
        spline.points[idx].co = (px, py, pz, 1.0)
    spline.use_endpoint_u = True
    spline.order_u = min(4, len(local_pts))

    obj = bpy.data.objects.new(name, curve_data)
    obj.location = Vector(origin)
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    link_obj(obj)
    return obj


def _add_downstream_arrowhead(
    name: str,
    p_prev: tuple[float, float, float],
    p_end: tuple[float, float, float],
    bevel_depth: float,
    mat,
    parent,
):
    v_prev = Vector(p_prev)
    v_end = Vector(p_end)
    fwd = v_end - v_prev
    if fwd.length < 1e-5:
        return None
    fwd.normalize()
    bpy.ops.mesh.primitive_cone_add(
        vertices=16,
        radius1=bevel_depth * 2.25,
        radius2=0.0008,
        depth=bevel_depth * 5.2,
    )
    tip = bpy.context.active_object
    tip.name = name
    tip.parent = parent
    tip.location = v_end + fwd * (bevel_depth * 1.4)
    tip.rotation_euler = Vector((0.0, 0.0, 1.0)).rotation_difference(fwd).to_euler()
    tip.data.materials.append(mat)
    for poly in tip.data.polygons:
        poly.use_smooth = True
    return tip


def make_flat_pressure_arrows(
    name: str,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 0.22,
    parent=None,
) -> tuple:
    """Build 6 dynamic S-sweeping crimson internal pressure ribbons pressing onto the flat base."""
    rig = bpy.data.objects.new(name, None)
    rig.location = Vector(origin)
    if parent is not None:
        rig.parent = parent
    link_obj(rig)

    mat = _make_flow_material(f"{name}_CrimsonFlowMat", color=(0.96, 0.16, 0.10, 1.0), emission_strength=0.76)
    parts = [rig]

    # 6 symmetric S-sweeping ribbons strictly inside the open 180-deg front cutaway sector (y < 0)
    lanes = [
        (-0.096, -0.022),
        (-0.058, -0.044),
        (-0.020, -0.026),
        (0.020, -0.026),
        (0.058, -0.044),
        (0.096, -0.022),
    ]
    for idx, (x_end, y_off) in enumerate(lanes):
        sgn = -1.0 if x_end < 0.0 else 1.0
        ax = abs(x_end)
        z_top = 0.56 - 0.02 * (ax / max(0.05, radius))
        pts = [
            (sgn * (ax * 0.45), y_off + 0.010, z_top),
            (sgn * (ax * 1.18 + 0.018), y_off - 0.014, 0.43),
            (sgn * (ax * 0.62), y_off + 0.006, 0.29),
            (sgn * (ax * 1.08 + 0.010), y_off - 0.010, 0.16),
            (x_end, y_off, 0.052),
        ]
        curve_obj = _build_nurbs_curve(
            f"{name}_Stream_{idx:02d}",
            pts,
            origin=(0.0, 0.0, 0.0),
            mat=mat,
            bevel_depth=0.0045,
            resolution_u=24,
            parent=rig,
        )
        curve_obj.data.bevel_factor_mapping_start = "SPLINE"
        curve_obj.data.bevel_factor_mapping_end = "SPLINE"
        parts.append(curve_obj)
        tip = _add_downstream_arrowhead(
            f"{name}_Tip_{idx:02d}",
            pts[-2],
            pts[-1],
            bevel_depth=0.0045,
            mat=mat,
            parent=curve_obj,
        )
        if tip is not None:
            parts.append(tip)
    return rig, parts


def make_arch_compression_streamlines(
    name: str,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 0.22,
    parent=None,
) -> tuple:
    """Build 3 continuous symmetric cyan arch-compression streamlines (6 arrowheads) over the concave dome.

    Each spline crosses x=0 continuously at (0.0, y_off, z_top) with C2 symmetry (zero apex V-kink)
    and terminates cleanly just above/along the inner chime pocket (x ~ +-0.132..0.144, z ~ 0.050..0.064).
    """
    rig = bpy.data.objects.new(name, None)
    rig.location = Vector(origin)
    if parent is not None:
        rig.parent = parent
    link_obj(rig)

    mat = _make_flow_material(f"{name}_CyanArchMat", color=(0.10, 0.88, 0.98, 1.0), emission_strength=0.74)
    parts = [rig]

    # 3 continuous inner/mid/outer U-arches symmetric across x=0 with both left & right chime arrowheads
    arch_specs = [
        # (y_off, z_top, x_mid, z_mid, x_prev, z_prev, x_end, z_end)
        (-0.004, 0.168, 0.076, 0.120, 0.108, 0.080, 0.129, 0.055),
        (-0.006, 0.188, 0.084, 0.136, 0.114, 0.090, 0.135, 0.061),
        (-0.008, 0.208, 0.092, 0.152, 0.120, 0.100, 0.141, 0.067),
    ]
    for idx, (y_off, z_top, x_mid, z_mid, x_prev, z_prev, x_end, z_end) in enumerate(arch_specs):
        pts = [
            (-x_end, y_off, z_end),
            (-x_prev, y_off, z_prev),
            (-x_mid, y_off, z_mid),
            (-0.034, y_off, z_top - 0.003),
            (0.0, y_off, z_top),
            (0.034, y_off, z_top - 0.003),
            (x_mid, y_off, z_mid),
            (x_prev, y_off, z_prev),
            (x_end, y_off, z_end),
        ]
        curve_obj = _build_nurbs_curve(
            f"{name}_Arch_{idx:02d}",
            pts,
            origin=(0.0, 0.0, 0.0),
            mat=mat,
            bevel_depth=0.0046,
            resolution_u=32,
            parent=rig,
        )
        curve_obj.data.bevel_factor_mapping_start = "SPLINE"
        curve_obj.data.bevel_factor_mapping_end = "SPLINE"
        parts.append(curve_obj)
        for side_tag, p_a, p_b in [("L", pts[1], pts[0]), ("R", pts[-2], pts[-1])]:
            tip = _add_downstream_arrowhead(
                f"{name}_Tip_{idx:02d}_{side_tag}",
                p_a,
                p_b,
                bevel_depth=0.0032,
                mat=mat,
                parent=curve_obj,
            )
            if tip is not None:
                parts.append(tip)
    return rig, parts


def make_split_comparison_plinth(
    name: str,
    center_x: float,
    oy: float,
    oz: float,
    parent=None,
) -> list:
    """Create a multi-part beveled dark-steel split comparison plinth with brass center divider & twin seating pads."""
    root = bpy.data.objects.new(name, None)
    root.location = Vector((center_x, oy, oz))
    if parent is not None:
        root.parent = parent
    link_obj(root)

    steel_mat = bpy.data.materials.new(name=f"{name}_BrushedAluminumTray")
    steel_mat.use_nodes = True
    s_bsdf = steel_mat.node_tree.nodes.get("Principled BSDF")
    if s_bsdf is not None:
        s_bsdf.inputs["Base Color"].default_value = (0.56, 0.59, 0.63, 1.0)
        s_bsdf.inputs["Metallic"].default_value = 0.74
        s_bsdf.inputs["Roughness"].default_value = 0.34

    brass_mat = bpy.data.materials.new(name=f"{name}_BrassDividerMat")
    brass_mat.use_nodes = True
    b_bsdf = brass_mat.node_tree.nodes.get("Principled BSDF")
    if b_bsdf is not None:
        b_bsdf.inputs["Base Color"].default_value = (0.72, 0.56, 0.24, 1.0)
        b_bsdf.inputs["Metallic"].default_value = 0.90
        b_bsdf.inputs["Roughness"].default_value = 0.26

    pad_mat = bpy.data.materials.new(name=f"{name}_PadMat")
    pad_mat.use_nodes = True
    p_bsdf = pad_mat.node_tree.nodes.get("Principled BSDF")
    if p_bsdf is not None:
        p_bsdf.inputs["Base Color"].default_value = (0.28, 0.31, 0.36, 1.0)
        p_bsdf.inputs["Metallic"].default_value = 0.88
        p_bsdf.inputs["Roughness"].default_value = 0.42

    parts = [root]

    # Chamfered main steel deck (top flush at z = 0.04m, deepened to clear front billet stacks)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.08, 0.02))
    deck = bpy.context.active_object
    deck.name = f"{name}_Deck"
    deck.scale = (1.42, 0.88, 0.04)
    bpy.ops.object.transform_apply(scale=True)
    deck.parent = root
    deck.data.materials.append(steel_mat)
    bev = deck.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.008
    bev.segments = 3
    for poly in deck.data.polygons:
        poly.use_smooth = True
    parts.append(deck)

    # Central machined brass split divider bar
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.08, 0.048))
    div = bpy.context.active_object
    div.name = f"{name}_BrassDivider"
    div.scale = (0.026, 0.78, 0.018)
    bpy.ops.object.transform_apply(scale=True)
    div.parent = root
    div.data.materials.append(brass_mat)
    bev_d = div.modifiers.new("Bevel", "BEVEL")
    bev_d.width = 0.004
    bev_d.segments = 2
    for poly in div.data.polygons:
        poly.use_smooth = True
    parts.append(div)

    # Twin circular machined seating pads (top flush at z = 0.050m matching can placement)
    for suf, dx in [("LeftPad", -0.40), ("RightPad", 0.40)]:
        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.255, depth=0.014, location=(dx, -0.04, 0.043))
        pad = bpy.context.active_object
        pad.name = f"{name}_{suf}"
        pad.parent = root
        pad.data.materials.append(pad_mat)
        bev_p = pad.modifiers.new("Bevel", "BEVEL")
        bev_p.width = 0.003
        bev_p.segments = 2
        for poly in pad.data.polygons:
            poly.use_smooth = True
        parts.append(pad)

    return parts


def _make_particle_emitter_disc(
    name: str,
    location: tuple[float, float, float],
    radius: float = 0.14,
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent=None,
) -> bpy.types.Object:
    """Create a hidden-from-render emitter disc for sim_fx particle streams."""
    bpy.ops.mesh.primitive_circle_add(
        vertices=28,
        radius=radius,
        fill_type="NGON",
        location=location,
        rotation=rotation_euler,
    )
    disc = bpy.context.active_object
    disc.name = name
    if parent is not None:
        disc.parent = parent
    disc.show_instancer_for_render = False
    disc.show_instancer_for_viewport = False
    return disc


# ---------------------------------------------------------------------------
# Global World & Render Configuration
# ---------------------------------------------------------------------------


def setup_ep007_world(action: str = "lookdev_stills") -> None:
    samples = (
        RENDER_SPEC["cycles_lookdev_samples"]
        if action in ("lookdev_stills", "asset_views_only")
        else RENDER_SPEC["cycles_samples"]
    )
    configure_render_cycles_gpu(
        width=RENDER_SPEC["width"],
        height=RENDER_SPEC["height"],
        fps=RENDER_SPEC["fps"],
        samples=samples,
        motion_blur=RENDER_SPEC["use_motion_blur"],
        exposure=-0.38,
    )
    bpy.context.scene.render.use_persistent_data = False
    try:
        setup_hdri_world(
            "hdri_photo_studio_loft",
            strength=0.62,
            camera_backdrop_color=(0.14, 0.44, 0.56, 1.0),
            camera_backdrop_mix=0.84,
        )
    except Exception:
        build_zack_highkey_cyclorama(
            name="EP007_HighKeyStudioWorld",
            sky_color=(0.14, 0.44, 0.56, 1.0),
            horizon_color=(0.34, 0.64, 0.74, 1.0),
            world_strength=0.62,
        )
    setup_zack_compositor()
    bpy.context.scene.view_settings.exposure = -0.38


# ---------------------------------------------------------------------------
# 5 Isolated Studio Lab Stations (x = 0, 45, 90, 135, 180)
# ---------------------------------------------------------------------------


def build_station_0_pressure_hook(origin=(0.0, 0.0, 0.0)) -> dict:
    """Station 0 (x=0 & x=4.5): Everyday FIZZ COLA can + hand + 90 PSI clamp rig (beat 1a) & 1:4.8 tire vs can (beat 1b)."""
    ox, oy, oz = origin
    root = bpy.data.objects.new("Station0_Root", None)
    root.location = Vector((0.0, 0.0, 0.0))
    link_obj(root)

    make_studio_lab_bench("Station0_LabBench", location=(ox + 2.4, oy, oz), width=14.0, depth=6.5, parent=root)

    # --- Sub-scene 0A (x=0.0): Beat 1a Oak Lab Bench + Everyday Hand + Pressurized FIZZ COLA Can ---
    hero_can = make_soda_can(
        "Station0_HeroCan",
        location=(ox + 0.16, oy, oz),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=False,
        sleeve_color=(0.68, 0.06, 0.08, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="FIZZ COLA",
        sub_label="355 ML 90 PSI",
        parent=root,
    )
    hero_can.rotation_euler = Euler((0.0, 0.0, math.radians(-16.0)))
    gauge_90 = make_pressure_gauge_pedestal(
        "Station0_Gauge90",
        location=(ox - 0.50, oy + 0.24, oz),
        needle_deg=-120.0,
        high_zone_red=True,
        radius=0.20,
        stand_height=0.68,
        parent=root,
    )
    hook_hose = make_braided_pressure_hose(
        "Station0_HookHose90",
        start_pt=(ox - 0.445, oy + 0.266, oz + 0.12),
        end_pt=(ox - 0.02, oy + 0.12, oz + 0.03),
        slack_vec=(-0.04, 0.08, -0.04),
        parent=root,
    )
    hand_0a_rig, hand_0a_mesh = build_articulated_human_hand(
        "Station0_EverydayHand",
        location=(ox + 0.600, oy - 0.130, oz + 0.250),
        rotation_euler=(math.radians(-4.0), math.radians(-86.0), math.radians(146.0)),
        scale=4.25,
        skin_tone=(0.64, 0.36, 0.24, 1.0),
        finger_curls_deg={
            "thumb": (14.0, 22.0, 16.0),
            "index": (54.0, 65.0, 50.0),
            "middle": (49.0, 60.0, 45.0),
            "ring": (52.0, 63.0, 48.0),
            "pinky": (53.0, 63.0, 49.0),
        },
    )
    hand_0a_rig.parent = root
    # Mirror right-hand rig along local X into a natural left-hand grip wrapping the front-right barrel,
    # and sweep the forearm smoothly off the right edge of Shot_01a / AssetCloseupCam (zero stump in frame).
    hand_0a_rig.scale = (-4.25, 4.25, 4.25)
    _inv3_0a = (
        Matrix.Rotation(math.radians(146.0), 3, "Z")
        @ Matrix.Rotation(math.radians(-86.0), 3, "Y")
        @ Matrix.Rotation(math.radians(-4.0), 3, "X")
        @ Matrix.Diagonal((-4.25, 4.25, 4.25))
    ).inverted()
    _right_loc_0a = (_inv3_0a @ Vector((0.92, -0.35, -0.04))).normalized()
    for _v in hand_0a_mesh.data.vertices:
        if _v.co.y < -0.02:
            _t = min(1.0, (-0.02 - _v.co.y) / 0.22)
            _w = _t ** 1.25
            _v.co = _v.co + _right_loc_0a * (0.28 * _w) + Vector((0.0, 0.14 * _w, 0.0))
    _bm_h0 = bmesh.new()
    _bm_h0.from_mesh(hand_0a_mesh.data)
    bmesh.ops.recalc_face_normals(_bm_h0, faces=_bm_h0.faces)
    _bm_h0.to_mesh(hand_0a_mesh.data)
    _bm_h0.free()
    hand_0a_mesh.data.flip_normals()
    hand_0a_mesh.data.update()
    pb_palm_0a = hand_0a_rig.pose.bones.get("palm")
    if pb_palm_0a is not None:
        pb_palm_0a.rotation_mode = "XYZ"
        pb_palm_0a.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
    pb_t1_0a = hand_0a_rig.pose.bones.get("thumb.1")
    if pb_t1_0a is not None:
        pb_t1_0a.rotation_mode = "XYZ"
        pb_t1_0a.rotation_euler = Euler((-math.radians(18.0), -math.radians(4.0), math.radians(8.0)), "XYZ")

    # High-key Cycles studio 3-point lighting for Sub-scene 0A (luma 0.36..0.55, <3% clip)
    add_targeted_light(
        "Station0A_Key", "AREA", (ox - 1.6, oy - 2.2, oz + 2.2), (ox - 0.05, oy, oz + 0.45),
        energy=85.0, color=(1.0, 0.96, 0.91), size=1.8,
    )
    add_targeted_light(
        "Station0A_Fill", "AREA", (ox + 2.0, oy - 1.8, oz + 1.4), (ox - 0.05, oy, oz + 0.45),
        energy=38.0, color=(0.82, 0.92, 1.0), size=2.4,
    )
    add_targeted_light(
        "Station0A_Rim", "AREA", (ox + 0.4, oy + 2.2, oz + 1.9), (ox - 0.05, oy, oz + 0.48),
        energy=62.0, color=(0.88, 0.95, 1.0), size=1.6,
    )

    # --- Sub-scene 0B (x=4.5): Beat 1b Car Tire (32 PSI, 1.00m) vs True 1:4.8 Soda Can (90 PSI, 0.22m) ---
    car_tire = make_car_tire_assembly(
        "Station0_CarTire",
        location=(ox + 4.28, oy + 0.14, oz),
        radius=0.50,
        width=0.28,
        parent=root,
    )
    tire_gauge_32 = make_pressure_gauge_pedestal(
        "Station0_TireGauge32",
        location=(ox + 3.48, oy - 0.14, oz),
        needle_deg=40.0,
        high_zone_red=False,
        radius=0.145,
        stand_height=0.46,
        parent=root,
    )
    v_tip_local = car_tire.get("valve_tip_local", (-0.18, -0.08, 0.34))
    valve_world = (
        car_tire.location[0] + v_tip_local[0],
        car_tire.location[1] + v_tip_local[1],
        car_tire.location[2] + v_tip_local[2],
    )
    tire_hose = make_braided_pressure_hose(
        "Station0_TireHose32",
        start_pt=valve_world,
        end_pt=(ox + 3.52, oy - 0.10, oz + 0.09),
        slack_vec=(-0.05, -0.06, -0.07),
        parent=root,
    )
    compare_can = make_soda_can(
        "Station0_CompareCan",
        location=(ox + 4.62, oy - 0.32, oz),
        radius=0.072,
        height=0.25,
        bottom_style="domed",
        cutaway=False,
        sleeve_color=(0.68, 0.06, 0.08, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="FIZZ COLA",
        sub_label="90 PSI",
        parent=root,
    )
    compare_gauge_90 = make_pressure_gauge_pedestal(
        "Station0_CompareGauge90",
        location=(ox + 4.96, oy + 0.02, oz),
        needle_deg=120.0,
        high_zone_red=True,
        radius=0.145,
        stand_height=0.46,
        parent=root,
    )
    compare_hose = make_braided_pressure_hose(
        "Station0_CompareHose90",
        start_pt=(ox + 4.68, oy - 0.29, oz + 0.03),
        end_pt=(ox + 4.95, oy + 0.00, oz + 0.045),
        slack_vec=(0.06, -0.02, -0.010),
        parent=root,
    )

    add_targeted_light(
        "Station0B_Key", "AREA", (ox + 3.2, oy - 2.6, oz + 2.6), (ox + 4.46, oy + 0.10, oz + 0.50),
        energy=92.0, color=(1.0, 0.96, 0.92), size=2.0,
    )
    add_targeted_light(
        "Station0B_Fill", "AREA", (ox + 6.5, oy - 2.0, oz + 1.6), (ox + 4.46, oy + 0.10, oz + 0.50),
        energy=45.0, color=(0.82, 0.92, 1.0), size=2.4,
    )
    add_targeted_light(
        "Station0B_Rim", "AREA", (ox + 4.7, oy + 2.6, oz + 2.2), (ox + 4.46, oy + 0.10, oz + 0.55),
        energy=65.0, color=(0.88, 0.95, 1.0), size=1.8,
    )

    return {
        "root": root,
        "beat1a_objs": [hero_can, gauge_90, hook_hose, hand_0a_rig, hand_0a_mesh],
        "beat1b_objs": [car_tire, tire_gauge_32, tire_hose, compare_can, compare_gauge_90, compare_hose],
        "hero_can": hero_can,
        "hand_0a_rig": hand_0a_rig,
        "gauge_90": gauge_90,
        "hook_hose": hook_hose,
        "gauge_90_needle": _find_child_by_suffix(gauge_90, "NeedlePivot"),
        "car_tire": car_tire,
        "tire_gauge_32": tire_gauge_32,
        "tire_gauge_32_needle": _find_child_by_suffix(tire_gauge_32, "NeedlePivot"),
        "compare_can": compare_can,
        "compare_gauge_90": compare_gauge_90,
        "compare_gauge_90_needle": _find_child_by_suffix(compare_gauge_90, "NeedlePivot"),
    }


def build_station_1_flat_bulge(origin=(45.0, 0.0, 0.0)) -> dict:
    """Station 1 (x=45): Cutaway flat-bottom FIZZ COLA can on oak tabletop, sim_fx bubbles + cloth bulge & tip-over."""
    ox, oy, oz = origin
    root = bpy.data.objects.new("Station1_Root", None)
    root.location = Vector((0.0, 0.0, 0.0))
    link_obj(root)

    make_studio_lab_bench("Station1_LabBench", location=(ox, oy, oz), width=14.0, depth=6.5, parent=root)

    tip_rig = bpy.data.objects.new("Station1_TipRig", None)
    tip_rig.location = Vector((ox, oy, oz))
    tip_rig.parent = root
    link_obj(tip_rig)

    flat_can = make_soda_can(
        "Station1_FlatCan",
        location=(0.0, 0.0, 0.0),
        radius=0.22,
        height=0.76,
        bottom_style="flat",
        cutaway=True,
        cut_start_deg=0.0,
        cut_span_deg=180.0,
        sleeve_color=(0.68, 0.06, 0.08, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=True,
        brand_label="FIZZ COLA",
        sub_label="FLAT BASE",
        parent=tip_rig,
    )
    bubble_emitter = _make_particle_emitter_disc(
        "Station1_BubbleEmitter",
        location=(0.0, 0.03, 0.08),
        radius=0.14,
        parent=tip_rig,
    )
    pressure_flow_emitter = _make_particle_emitter_disc(
        "Station1_PressureFlowEmitter",
        location=(0.0, -0.048, 0.50),
        radius=0.11,
        rotation_euler=(math.radians(180.0), 0.0, 0.0),
        parent=tip_rig,
    )
    arrows_rig, arrow_parts = make_flat_pressure_arrows(
        "Station1_FlatPressureArrows",
        origin=(0.0, 0.0, 0.0),
        radius=0.22,
        parent=tip_rig,
    )

    add_targeted_light(
        "Station1_Key", "AREA", (ox - 1.5, oy - 2.1, oz + 2.2), (ox, oy, oz + 0.38),
        energy=80.0, color=(1.0, 0.96, 0.91), size=1.8,
    )
    add_targeted_light(
        "Station1_CutawayFill", "AREA", (ox + 1.7, oy - 1.8, oz + 1.1), (ox, oy, oz + 0.34),
        energy=42.0, color=(0.84, 0.92, 1.0), size=2.2,
    )
    add_targeted_light(
        "Station1_Rim", "AREA", (ox + 0.3, oy + 2.2, oz + 1.9), (ox, oy, oz + 0.42),
        energy=60.0, color=(0.88, 0.95, 1.0), size=1.6,
    )

    return {
        "root": root,
        "tip_rig": tip_rig,
        "flat_can": flat_can,
        "bulge_base": _find_child_by_suffix(flat_can, "BulgeBase"),
        "bubble_emitter": bubble_emitter,
        "pressure_flow_emitter": pressure_flow_emitter,
        "arrows_rig": arrows_rig,
        "arrow_parts": arrow_parts,
    }


def build_station_2_wall_and_dome(origin=(90.0, 0.0, 0.0)) -> dict:
    """Station 2 (x=90 & x=95): 0.1 mm cutaway wall + open C-frame brass micrometer (beat 3) & inverted concave dome over steel forming die (beat 4)."""
    ox, oy, oz = origin
    root = bpy.data.objects.new("Station2_Root", None)
    root.location = Vector((0.0, 0.0, 0.0))
    link_obj(root)

    make_studio_lab_bench("Station2_LabBench", location=(ox + 2.5, oy, oz), width=14.0, depth=6.5, parent=root)

    # --- Sub-scene 2A (x=90.0): Beat 3 Paper-Thin 0.1 mm Wall + Open C-Frame Brass Micrometer ---
    thin_can = make_soda_can(
        "Station2_ThinWallCan",
        location=(ox, oy, oz),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=True,
        cut_start_deg=0.0,
        cut_span_deg=180.0,
        sleeve_color=(0.68, 0.06, 0.08, 1.0),
        wall_thickness_scale=0.38,
        show_liquid=False,
        brand_label="FIZZ COLA",
        sub_label="0.1 MM WALL",
        parent=root,
    )
    micrometer = make_open_c_micrometer(
        "Station2_Micrometer",
        location=(ox + 0.2175, oy, oz),
        probe_z=0.38,
        parent=root,
    )

    add_targeted_light(
        "Station2A_Key", "AREA", (ox + 1.8, oy - 1.9, oz + 2.0), (ox + 0.36, oy, oz + 0.38),
        energy=76.0, color=(1.0, 0.95, 0.88), size=1.7,
    )
    add_targeted_light(
        "Station2A_Fill", "AREA", (ox - 1.6, oy - 1.8, oz + 1.4), (ox + 0.36, oy, oz + 0.38),
        energy=38.0, color=(0.82, 0.92, 1.0), size=2.2,
    )
    add_targeted_light(
        "Station2A_Rim", "AREA", (ox + 0.2, oy + 2.2, oz + 1.8), (ox + 0.36, oy, oz + 0.40),
        energy=58.0, color=(0.88, 0.95, 1.0), size=1.6,
    )

    # --- Sub-scene 2B (x=95.0): Beat 4 Inverted Forming Stamping Dome Above Machined Steel Die ---
    die_x = ox + 5.0
    forming_die = make_steel_forming_die(
        "Station2_FormingDie",
        location=(die_x, oy, oz),
        parent=root,
    )
    dome_flip_pivot = bpy.data.objects.new("Station2_DomeFlipPivot", None)
    dome_flip_pivot.location = Vector((die_x, oy, oz + 0.84))
    dome_flip_pivot.parent = root
    link_obj(dome_flip_pivot)

    trunnion_clamp = _find_child_by_suffix(forming_die, "TrunnionClamp")
    if trunnion_clamp is not None:
        trunnion_clamp.parent = dome_flip_pivot
        trunnion_clamp.location = Vector((0.0, 0.0, 0.0))

    inverted_can = make_soda_can(
        "Station2_InvertedCan",
        location=(0.0, 0.0, -0.38),
        radius=0.22,
        height=0.76,
        bottom_style="stamping",
        cutaway=False,
        sleeve_color=(0.68, 0.06, 0.08, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="FIZZ COLA",
        sub_label="90 PSI",
        parent=dome_flip_pivot,
    )

    add_targeted_light(
        "Station2B_Key", "AREA", (die_x + 1.4, oy - 2.0, oz + 1.9), (die_x, oy, oz + 0.72),
        energy=74.0, color=(1.0, 0.96, 0.91), size=1.6,
    )
    add_targeted_light(
        "Station2B_DomeUnderFill", "AREA", (die_x - 1.2, oy - 1.6, oz + 0.45), (die_x, oy, oz + 0.84),
        energy=44.0, color=(0.82, 0.92, 1.0), size=1.8,
    )
    add_targeted_light(
        "Station2B_Rim", "AREA", (die_x - 0.4, oy + 2.2, oz + 2.0), (die_x, oy, oz + 0.72),
        energy=52.0, color=(0.88, 0.95, 1.0), size=1.6,
    )

    return {
        "root": root,
        "beat3_objs": [thin_can, micrometer],
        "beat4_objs": [forming_die, dome_flip_pivot, inverted_can],
        "thin_can": thin_can,
        "micrometer": micrometer,
        "micrometer_spindle": _find_child_by_suffix(micrometer, "MovingSpindle"),
        "forming_die": forming_die,
        "punch_head": _find_child_by_suffix(forming_die, "PunchHead"),
        "upper_crosshead": _find_child_by_suffix(forming_die, "UpperCrosshead"),
        "trunnion_slide": _find_child_by_suffix(forming_die, "TrunnionSlide"),
        "dome_flip_pivot": dome_flip_pivot,
        "inverted_can": inverted_can,
    }


def build_station_3_arch_and_savings(origin=(135.0, 0.0, 0.0)) -> dict:
    """Station 3 (x=135 & x=140.5): Cutaway domed can + 8 cyan arch streamlines (beat 5) & thick vs slim 30% savings comparison (beat 6)."""
    ox, oy, oz = origin
    root = bpy.data.objects.new("Station3_Root", None)
    root.location = Vector((0.0, 0.0, 0.0))
    link_obj(root)

    make_studio_lab_bench("Station3_LabBench", location=(ox + 2.8, oy, oz), width=14.0, depth=6.5, parent=root)

    # --- Sub-scene 3A (x=135.0): Beat 5 Arch Redirects Pressure Into Thick Rolled Outer Rim ---
    arch_rig = bpy.data.objects.new("Station3_ArchRig", None)
    arch_rig.location = Vector((ox, oy, oz))
    arch_rig.parent = root
    link_obj(arch_rig)

    domed_can = make_soda_can(
        "Station3_DomedCutawayCan",
        location=(0.0, 0.0, 0.0),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=True,
        cut_start_deg=0.0,
        cut_span_deg=180.0,
        sleeve_color=(0.07, 0.26, 0.56, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=True,
        brand_label="FIZZ COLA",
        sub_label="ARCH 90 PSI",
        parent=arch_rig,
    )
    bubble_emitter_3a = _make_particle_emitter_disc(
        "Station3_BubbleEmitter",
        location=(0.0, 0.03, 0.16),
        radius=0.14,
        parent=arch_rig,
    )
    arch_flow_emitter_3a = _make_particle_emitter_disc(
        "Station3_ArchFlowEmitter",
        location=(0.0, -0.046, 0.190),
        radius=0.075,
        parent=arch_rig,
    )
    arch_streams_rig, arch_stream_parts = make_arch_compression_streamlines(
        "Station3_ArchStreamlines",
        origin=(0.0, 0.0, 0.0),
        radius=0.22,
        parent=arch_rig,
    )

    add_targeted_light(
        "Station3A_Key", "AREA", (ox - 1.5, oy - 2.0, oz + 2.0), (ox, oy, oz + 0.36),
        energy=76.0, color=(1.0, 0.96, 0.91), size=1.8,
    )
    add_targeted_light(
        "Station3A_CutawayFill", "AREA", (ox + 1.6, oy - 1.8, oz + 1.0), (ox, oy, oz + 0.32),
        energy=40.0, color=(0.82, 0.92, 1.0), size=2.0,
    )
    add_targeted_light(
        "Station3A_Rim", "AREA", (ox, oy + 2.2, oz + 1.9), (ox, oy, oz + 0.38),
        energy=62.0, color=(0.88, 0.95, 1.0), size=1.6,
    )

    # --- Sub-scene 3B (x=140.45): Beat 6 Thick Flat Can (3.2x) vs Slim Domed Can (1.0x) + 10 vs 7 Billet Stacks ---
    comp_x = ox + 5.45
    split_plinth_parts = make_split_comparison_plinth(
        "Station3_SplitPlinth",
        center_x=comp_x,
        oy=oy,
        oz=oz,
        parent=root,
    )
    thick_flat_can = make_soda_can(
        "Station3_ThickFlatCan",
        location=(comp_x - 0.40, oy - 0.04, oz + 0.05),
        radius=0.22,
        height=0.76,
        bottom_style="solid_flat",
        cutaway=True,
        cut_start_deg=105.0,
        cut_span_deg=195.0,
        sleeve_color=(0.56, 0.12, 0.09, 1.0),
        wall_thickness_scale=3.2,
        show_liquid=False,
        brand_label="FIZZ COLA",
        sub_label="THICK FLAT",
        parent=root,
    )
    slim_domed_can = make_soda_can(
        "Station3_SlimDomedCan",
        location=(comp_x + 0.40, oy - 0.04, oz + 0.05),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=True,
        cut_start_deg=240.0,
        cut_span_deg=190.0,
        sleeve_color=(0.07, 0.34, 0.56, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="LITE 30%",
        sub_label="30% LESS",
        parent=root,
    )
    billet_objs = []
    if make_aluminum_billet_stack is not None:
        left_billets = make_aluminum_billet_stack(
            "Station3_LeftBilletStack",
            location=(comp_x - 0.14, oy - 0.36, oz + 0.040),
            disc_count=10,
            parent=root,
        )
        right_billets = make_aluminum_billet_stack(
            "Station3_RightBilletStack",
            location=(comp_x + 0.14, oy - 0.36, oz + 0.040),
            disc_count=7,
            parent=root,
        )
        billet_objs = [left_billets, right_billets]

    nominal_gauge = make_pressure_gauge_pedestal(
        "Station3_NominalGauge90",
        location=(comp_x + 0.72, oy + 0.18, oz),
        needle_deg=120.0,
        high_zone_red=True,
        radius=0.145,
        stand_height=0.52,
        parent=root,
    )
    plinth_hose_left = make_braided_pressure_hose(
        "Station3_PlinthHoseLeft",
        start_pt=(comp_x - 0.40, oy + 0.24, oz + 0.052),
        end_pt=(comp_x + 0.66, oy + 0.16, oz + 0.058),
        slack_vec=(-0.02, 0.08, 0.010),
        parent=root,
    )
    plinth_hose_right = make_braided_pressure_hose(
        "Station3_PlinthHoseRight",
        start_pt=(comp_x + 0.40, oy + 0.24, oz + 0.052),
        end_pt=(comp_x + 0.66, oy + 0.14, oz + 0.058),
        slack_vec=(0.04, 0.02, 0.010),
        parent=root,
    )

    add_targeted_light(
        "Station3B_Key", "AREA", (comp_x - 1.3, oy - 2.2, oz + 2.8), (comp_x, oy + 0.08, oz + 0.52),
        energy=80.0, color=(1.0, 0.96, 0.92), size=1.9,
    )
    add_targeted_light(
        "Station3B_CutawayFill", "AREA", (comp_x + 1.4, oy - 1.9, oz + 0.85), (comp_x, oy - 0.04, oz + 0.32),
        energy=52.0, color=(0.82, 0.92, 1.0), size=2.1,
    )
    add_targeted_light(
        "Station3B_Rim", "AREA", (comp_x, oy + 2.5, oz + 2.2), (comp_x, oy + 0.08, oz + 0.55),
        energy=60.0, color=(0.88, 0.95, 1.0), size=1.7,
    )

    return {
        "root": root,
        "beat5_objs": [arch_rig, domed_can, bubble_emitter_3a, arch_flow_emitter_3a, *arch_stream_parts],
        "beat6_objs": [*split_plinth_parts, thick_flat_can, slim_domed_can, *billet_objs, nominal_gauge, plinth_hose_left, plinth_hose_right],
        "arch_rig": arch_rig,
        "domed_can": domed_can,
        "bubble_emitter_3a": bubble_emitter_3a,
        "arch_flow_emitter_3a": arch_flow_emitter_3a,
        "arch_streams_rig": arch_streams_rig,
        "thick_flat_can": thick_flat_can,
        "slim_domed_can": slim_domed_can,
        "nominal_gauge": nominal_gauge,
        "nominal_gauge_needle": _find_child_by_suffix(nominal_gauge, "NeedlePivot"),
    }


def build_station_4_stack_and_pulltab(origin=(180.0, 0.0, 0.0)) -> dict:
    """Station 4 (x=180 & x=185.5): Interlocking stacked cans (beat 7) & macro stay-on pull-tab curiosity hook (beat 8)."""
    ox, oy, oz = origin
    root = bpy.data.objects.new("Station4_Root", None)
    root.location = Vector((0.0, 0.0, 0.0))
    link_obj(root)

    make_studio_lab_bench("Station4_LabBench", location=(ox + 2.8, oy, oz), width=14.0, depth=6.5, parent=root)

    # --- Sub-scene 4A (x=180.0): Beat 7 Nested Stack Payoff ---
    lower_can = make_soda_can(
        "Station4_LowerCan",
        location=(ox, oy, oz),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=True,
        cut_start_deg=0.0,
        cut_span_deg=180.0,
        sleeve_color=(0.68, 0.06, 0.08, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="FIZZ COLA",
        sub_label="90 PSI",
        parent=root,
    )
    upper_can = make_soda_can(
        "Station4_UpperCan",
        location=(ox, oy, oz + 1.15),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=True,
        cut_start_deg=0.0,
        cut_span_deg=180.0,
        sleeve_color=(0.74, 0.78, 0.83, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="LITE 30%",
        sub_label="NESTED",
        parent=root,
    )
    bg_lower = make_soda_can(
        "Station4_BgLowerCan",
        location=(ox + 1.05, oy + 0.65, oz),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=False,
        sleeve_color=(0.07, 0.26, 0.56, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="FIZZ COLA",
        parent=root,
    )
    bg_upper = make_soda_can(
        "Station4_BgUpperCan",
        location=(ox + 1.05, oy + 0.65, oz + 0.741),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=False,
        sleeve_color=(0.68, 0.06, 0.08, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="FIZZ COLA",
        parent=root,
    )

    add_targeted_light(
        "Station4A_Key", "AREA", (ox - 1.6, oy - 2.2, oz + 2.2), (ox + 0.10, oy, oz + 0.75),
        energy=78.0, color=(1.0, 0.96, 0.91), size=1.8,
    )
    add_targeted_light(
        "Station4A_Fill", "AREA", (ox + 1.8, oy - 1.8, oz + 1.3), (ox + 0.10, oy, oz + 0.75),
        energy=36.0, color=(0.82, 0.92, 1.0), size=2.2,
    )
    add_targeted_light(
        "Station4A_Rim", "AREA", (ox + 0.2, oy + 2.4, oz + 2.2), (ox + 0.10, oy, oz + 0.78),
        energy=60.0, color=(0.88, 0.95, 1.0), size=1.6,
    )

    # --- Sub-scene 4B (x=185.5): Beat 8 Macro Stay-On Pull-Tab Curiosity Hook + Articulated Hand ---
    tab_x = ox + 5.5
    pull_tab_can = make_soda_can(
        "Station4_HeroPullTabCan",
        location=(tab_x, oy, oz),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=False,
        sleeve_color=(0.68, 0.06, 0.08, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="FIZZ COLA",
        sub_label="355 ML",
        parent=root,
    )
    hand_4b_rig, hand_4b_mesh = build_articulated_human_hand(
        "Station4_PullTabHand",
        location=(tab_x - 0.038, oy + 0.788, oz + 0.798),
        rotation_euler=(math.radians(32.0), math.radians(-45.0), math.radians(166.0)),
        scale=3.8,
        skin_tone=(0.64, 0.36, 0.24, 1.0),
        finger_curls_deg={
            "thumb": (42.0, 48.0, 36.0),
            "index": (22.0, 32.0, 18.0),
            "middle": (46.0, 62.0, 46.0),
            "ring": (48.0, 64.0, 48.0),
            "pinky": (50.0, 66.0, 50.0),
        },
    )
    hand_4b_rig.parent = root
    # Soft out-of-focus studio background cans adding rich metallic bokeh depth
    tab_bg_left = make_soda_can(
        "Station4_TabBgLeftCan",
        location=(tab_x - 0.68, oy + 0.62, oz),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=False,
        sleeve_color=(0.07, 0.26, 0.56, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="LITE 30%",
        parent=root,
    )
    tab_bg_right = make_soda_can(
        "Station4_TabBgRightCan",
        location=(tab_x + 0.68, oy + 0.60, oz),
        radius=0.22,
        height=0.76,
        bottom_style="domed",
        cutaway=False,
        sleeve_color=(0.74, 0.78, 0.83, 1.0),
        wall_thickness_scale=1.0,
        show_liquid=False,
        brand_label="FIZZ COLA",
        parent=root,
    )

    # Crisp raking 3/4 key light emphasizing double-seamed lid, oval score groove & central rivet without clipping
    add_targeted_light(
        "Station4B_RakingKey", "AREA", (tab_x - 1.4, oy - 1.5, oz + 1.55), (tab_x, oy, oz + 0.76),
        energy=62.0, color=(1.0, 0.96, 0.90), size=1.4,
    )
    add_targeted_light(
        "Station4B_CoolFill", "AREA", (tab_x + 1.5, oy - 1.4, oz + 1.35), (tab_x, oy, oz + 0.76),
        energy=32.0, color=(0.82, 0.92, 1.0), size=2.0,
    )
    add_targeted_light(
        "Station4B_Rim", "AREA", (tab_x + 0.2, oy + 1.8, oz + 1.65), (tab_x, oy, oz + 0.76),
        energy=50.0, color=(0.88, 0.95, 1.0), size=1.5,
    )

    return {
        "root": root,
        "beat7_objs": [lower_can, upper_can, bg_lower, bg_upper],
        "beat8_objs": [pull_tab_can, tab_bg_left, tab_bg_right, hand_4b_rig, hand_4b_mesh],
        "lower_can": lower_can,
        "upper_can": upper_can,
        "pull_tab_can": pull_tab_can,
        "pull_tab_pivot": _find_child_by_suffix(pull_tab_can, "PullTabPivot"),
        "drink_flap_pivot": _find_child_by_suffix(pull_tab_can, "DrinkFlapPivot"),
        "hand_4b_rig": hand_4b_rig,
    }


# ---------------------------------------------------------------------------
# Full Episode Animation & 14-Shot Camera Choreography
# ---------------------------------------------------------------------------


def _animate_full_episode(timings: dict, st0: dict, st1: dict, st2: dict, st3: dict, st4: dict) -> None:
    scene = bpy.context.scene
    total_frames = int(timings.get("total_frames", 1116))
    scene.frame_start = 1
    scene.frame_end = total_frames

    def span(key: str, default: tuple[int, int]) -> tuple[int, int]:
        v = timings.get(key, default)
        return int(v[0]), int(v[1])

    b1a_s, b1a_e = span("beat_1a_pressurized_can_hook", (3, 91))
    b1b_s, b1b_e = span("beat_1b_car_tire_scale", (92, 148))
    b2_s, b2_e = span("beat_2_flat_bottom_bulge", (155, 281))
    b3_s, b3_e = span("beat_3_paper_thin_wall", (295, 419))
    b4_s, b4_e = span("beat_4_inward_curved_dome", (426, 532))
    b5_s, b5_e = span("beat_5_arch_redirects_rim", (533, 676))
    b6_s, b6_e = span("beat_6_thirty_percent_less_metal", (690, 781))
    b7_s, b7_e = span("beat_7_nested_stack_payoff", (782, 888))
    b8_s, b8_e = span("beat_8_curiosity_pull_tab_hook", (902, 1114))

    f_sealed = int(timings.get("sealed_frame", 6))
    f_three = int(timings.get("three_frame", 104))
    f_bulge = int(timings.get("bulge_frame", 220))
    f_01 = int(timings.get("0.1_frame", 357))
    f_dome = int(timings.get("dome_frame", 499))
    f_rim = int(timings.get("rim_frame", 662))
    f_30 = int(timings.get("30%_frame", 733))
    f_locks = int(timings.get("locks_frame", 815))
    f_pop = int(timings.get("pops_frame") or timings.get("pop_frame") or min(total_frames - 14, b8_s + 26))
    f_pop = max(b8_s + 14, min(total_frames - 12, f_pop))

    # ------------------------------------------------------------------
    # Sub-scene visibility isolation (zero photobombing between sibling rigs)
    # ------------------------------------------------------------------
    _keyframe_visibility(st0["beat1a_objs"], False, 1)
    _keyframe_visibility(st0["beat1a_objs"], True, b1b_s)
    _keyframe_visibility(st0["beat1b_objs"], True, 1)
    _keyframe_visibility(st0["beat1b_objs"], False, b1b_s)

    _keyframe_visibility(st2["beat3_objs"], False, 1)
    _keyframe_visibility(st2["beat3_objs"], True, b4_s)
    _keyframe_visibility(st2["beat4_objs"], True, 1)
    _keyframe_visibility(st2["beat4_objs"], False, b4_s)

    _keyframe_visibility(st3["beat5_objs"], False, 1)
    _keyframe_visibility(st3["beat5_objs"], True, b6_s)
    _keyframe_visibility(st3["beat6_objs"], True, 1)
    _keyframe_visibility(st3["beat6_objs"], False, b6_s)

    _keyframe_visibility(st4["beat7_objs"], False, 1)
    _keyframe_visibility(st4["beat7_objs"], True, b8_s)
    _keyframe_visibility(st4["beat8_objs"], True, 1)
    _keyframe_visibility(st4["beat8_objs"], False, b8_s)

    # ------------------------------------------------------------------
    # Station 0 (beat_1a & beat_1b): Everyday hand idle settle + recoil pulse + 90 PSI needle climb + 32 vs 90
    # ------------------------------------------------------------------
    hc = st0["hero_can"]
    for fno, scl in [
        (1, (1.0, 1.0, 1.0)),
        (3, (1.022, 1.022, 0.992)),
        (f_sealed, (1.012, 1.012, 0.996)),
        (12, (1.0, 1.0, 1.0)),
        (b1a_e, (1.0, 1.0, 1.0)),
    ]:
        hc.scale = Vector(scl)
        hc.keyframe_insert(data_path="scale", frame=fno)

    hand0 = st0.get("hand_0a_rig")
    if hand0 is not None:
        pb_palm = hand0.pose.bones.get("palm")
        if pb_palm is not None:
            pb_palm.rotation_mode = "XYZ"
            pb_palm.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
            pb_palm.keyframe_insert(data_path="rotation_euler", frame=1)
            pb_palm.keyframe_insert(data_path="rotation_euler", frame=b1a_e)
        pose_hand_fingers(
            hand0,
            {"thumb": (14.0, 22.0, 16.0), "index": (54.0, 65.0, 50.0), "middle": (49.0, 60.0, 45.0), "ring": (52.0, 63.0, 48.0), "pinky": (53.0, 63.0, 49.0)},
            frame=1,
        )
        pose_hand_fingers(
            hand0,
            {"thumb": (15.5, 23.5, 17.5), "index": (55.5, 66.5, 51.5), "middle": (50.5, 61.5, 46.5), "ring": (53.5, 64.5, 49.5), "pinky": (54.5, 64.5, 50.5)},
            frame=b1a_e,
        )
        pb_t1 = hand0.pose.bones.get("thumb.1")
        if pb_t1 is not None:
            pb_t1.rotation_mode = "XYZ"
            for fno, th_deg in [(1, 18.0), (b1a_e, 19.5)]:
                pb_t1.rotation_euler = Euler((-math.radians(th_deg), -math.radians(4.0), math.radians(8.0)), "XYZ")
                pb_t1.keyframe_insert(data_path="rotation_euler", frame=fno)

    n90 = st0["gauge_90_needle"]
    if n90 is not None:
        for fno, deg in [
            (1, -120.0),
            (f_sealed, -96.0),
            (26, -10.0),
            (47, 68.0),
            (63, 123.5),
            (68, 120.0),
            (b1a_e, 120.0),
        ]:
            n90.rotation_euler[1] = math.radians(deg)
            n90.keyframe_insert(data_path="rotation_euler", index=1, frame=fno)
        set_interpolation_for_range(n90, 1, 68, interp="BEZIER")

    n32 = st0["tire_gauge_32_needle"]
    if n32 is not None:
        for fno, deg in [(b1b_s, 40.0), (f_three, 40.8), (b2_s - 1, 40.0)]:
            n32.rotation_euler[1] = math.radians(deg)
            n32.keyframe_insert(data_path="rotation_euler", index=1, frame=fno)

    nc90 = st0["compare_gauge_90_needle"]
    if nc90 is not None:
        for fno, deg in [
            (b1b_s, 84.0),
            (f_three, 123.5),
            (f_three + 6, 120.0),
            (b2_s - 1, 120.0),
        ]:
            nc90.rotation_euler[1] = math.radians(deg)
            nc90.keyframe_insert(data_path="rotation_euler", index=1, frame=fno)
        set_interpolation_for_range(nc90, b1b_s, f_three + 6, interp="EASE_OUT")

    # ------------------------------------------------------------------
    # Station 1 (beat_2): sim_fx soda bubbles + pressure airflow + Cloth pressure bulge + flush tip-over
    # ------------------------------------------------------------------
    if st1.get("bubble_emitter") is not None:
        add_advected_particle_stream(
            st1["bubble_emitter"],
            name="Station1_SodaBubbles",
            start_frame=b2_s,
            end_frame=b3_s,
            lifetime=24,
            count=360,
            normal_velocity=0.55,
            gravity_weight=-0.35,
            particle_radius=0.009,
            mode="BUBBLES",
            color=(0.78, 0.94, 1.0, 1.0),
        )
    if st1.get("pressure_flow_emitter") is not None:
        add_advected_particle_stream(
            st1["pressure_flow_emitter"],
            name="Station1_PressureFlow",
            start_frame=b2_s,
            end_frame=b3_s,
            lifetime=22,
            count=360,
            normal_velocity=1.10,
            gravity_weight=0.55,
            particle_radius=0.011,
            mode="AIRFLOW",
            color=(1.0, 0.36, 0.22, 1.0),
        )

    tip_rig = st1["tip_rig"]
    _bulge_contact_z = {0.0: 0.000, 4.0: 0.018, 12.0: 0.034}
    for fno, rot_y_deg in [
        (b2_s, 0.0),
        (max(b2_s + 2, f_bulge - 14), 0.0),
        (max(b2_s + 4, f_bulge - 7), 4.0),
        (f_bulge, 12.0),
        (f_bulge + 14, 48.0),
        (min(b3_s - 8, f_bulge + 30), 72.0),
        (b3_s - 1, 84.0),
    ]:
        th = math.radians(rot_y_deg)
        shell_contact_z = max(
            0.0,
            0.1672 * math.sin(th),
            0.2010 * math.sin(th) - 0.024 * math.cos(th),
            0.2200 * math.sin(th) - 0.055 * math.cos(th),
        )
        z_pos = max(_bulge_contact_z.get(rot_y_deg, 0.0), shell_contact_z)
        tip_rig.location = Vector((45.0, 0.0, z_pos))
        tip_rig.rotation_euler = Euler((0.0, th, 0.0))
        tip_rig.keyframe_insert(data_path="location", frame=fno)
        tip_rig.keyframe_insert(data_path="rotation_euler", frame=fno)
    set_interpolation_for_range(tip_rig, f_bulge - 14, b3_s - 1, interp="BEZIER")

    bulge_base = st1["bulge_base"]
    if bulge_base is not None:
        solidify_idx = bulge_base.modifiers.find("BulgeSolidify")
        had_solidify = solidify_idx >= 0
        if had_solidify:
            bulge_base.modifiers.remove(bulge_base.modifiers[solidify_idx])
        add_cloth_pressure_deformation(
            bulge_base,
            start_frame=b2_s + 4,
            end_frame=f_bulge,
            pressure=13.5,
            tension_stiffness=14.0,
            bending_stiffness=1.0,
            pin_vertex_group="ChimePin",
            bake=True,
        )
        if had_solidify:
            s_mod = bulge_base.modifiers.new(name="BulgeSolidify", type="SOLIDIFY")
            s_mod.thickness = 0.014
            s_mod.offset = 1.0

    ar = st1["arrows_rig"]
    ar.scale = Vector((1.0, 1.0, 1.0))
    ar.location = Vector((0.0, 0.0, 0.0))
    flat_curves = sorted(
        [c for c in ar.children if c.type == "CURVE"],
        key=lambda o: o.name,
    )
    for idx, c_obj in enumerate(flat_curves):
        c_data = c_obj.data
        c_data.bevel_factor_mapping_start = "SPLINE"
        c_data.bevel_factor_mapping_end = "SPLINE"
        stagger = (idx % 3) * 4
        f0 = b2_s + stagger
        f_arr = min(f_bulge - 6, f0 + 36)
        for fno, bf_s, bf_e in [
            (b2_s, 0.0, 0.04),
            (f0, 0.0, 0.06),
            (f_arr, 0.0, 1.0),
            (f_bulge + 6, 0.0, 1.0),
            (f_bulge + 18, 0.16, 1.0),
            (f_bulge + 30, 0.0, 1.0),
            (b3_s - 1, 0.0, 1.0),
        ]:
            c_data.bevel_factor_start = bf_s
            c_data.bevel_factor_end = bf_e
            c_data.keyframe_insert(data_path="bevel_factor_start", frame=fno)
            c_data.keyframe_insert(data_path="bevel_factor_end", frame=fno)
        for tip in c_obj.children:
            for fno, ts in [
                (b2_s, (0.0, 0.0, 0.0)),
                (max(b2_s + 1, f_arr - 5), (0.0, 0.0, 0.0)),
                (f_arr, (1.0, 1.0, 1.0)),
                (b3_s - 1, (1.0, 1.0, 1.0)),
            ]:
                tip.scale = Vector(ts)
                tip.keyframe_insert(data_path="scale", frame=fno)

    # ------------------------------------------------------------------
    # Station 2 (beat_3 & beat_4): Micrometer pinch; press stamps DomePressed (0->1) then tilts dome
    # ------------------------------------------------------------------
    spindle = st2.get("micrometer_spindle")
    if spindle is not None:
        for fno, sx in [
            (b3_s, 0.025),
            (max(b3_s + 2, f_01 - 12), 0.012),
            (f_01, 0.000),
            (b4_s - 1, 0.000),
        ]:
            spindle.location[0] = sx
            spindle.keyframe_insert(data_path="location", index=0, frame=fno)
        set_interpolation_for_range(spindle, b3_s, f_01, interp="EASE_OUT")

    # Stamping deformation shape key ("DomePressed": 0.0 flat -> 1.0 concave dome at b4_s+26 before trunnion tilt)
    inv_can = st2["inverted_can"]
    for cand in _collect_hierarchy(inv_can):
        sk = getattr(getattr(cand, "data", None), "shape_keys", None)
        kb = sk.key_blocks.get("DomePressed") if sk is not None else None
        if kb is not None:
            for fno, val in [
                (b4_s, 0.0),
                (b4_s + 10, 0.0),
                (b4_s + 26, 1.0),
                (b4_e, 1.0),
            ]:
                kb.value = val
                kb.keyframe_insert(data_path="value", frame=fno)
            set_interpolation_for_range(sk, b4_s + 10, b4_s + 26, interp="EASE_OUT")

    dfp = st2["dome_flip_pivot"]
    # Press down onto rising PunchHead during b4_s..b4_s+26, then lift & tilt cleanly on trunnion axles
    for fno, z_pos, rx_deg in [
        (b4_s, 0.86, 0.0),
        (b4_s + 26, 0.74, 0.0),
        (b4_s + 38, 0.78, -14.0),
        (f_dome, 0.84, -52.0),
        (b4_e, 0.84, -54.0),
    ]:
        dfp.location = Vector((95.0, 0.0, z_pos))
        dfp.rotation_euler = Euler((math.radians(rx_deg), 0.0, 0.0))
        dfp.keyframe_insert(data_path="location", frame=fno)
        dfp.keyframe_insert(data_path="rotation_euler", frame=fno)
    set_interpolation_for_range(dfp, b4_s, b4_e, interp="BEZIER")

    t_slide = st2.get("trunnion_slide")
    if t_slide is not None:
        for fno, z_pos in [
            (b4_s, 0.86),
            (b4_s + 26, 0.74),
            (b4_s + 38, 0.78),
            (f_dome, 0.84),
            (b4_e, 0.84),
        ]:
            t_slide.location[2] = z_pos
            t_slide.keyframe_insert(data_path="location", index=2, frame=fno)
        set_interpolation_for_range(t_slide, b4_s, b4_e, interp="BEZIER")

    punch = st2["punch_head"]
    if punch is not None:
        base_pz = float(punch.location[2])
        for fno, dz in [
            (b4_s, 0.0),
            (b4_s + 26, 0.060),
            (b4_s + 38, 0.042),
            (f_dome, 0.015),
            (b4_e, 0.0),
        ]:
            punch.location[2] = base_pz + dz
            punch.keyframe_insert(data_path="location", index=2, frame=fno)

    uc_head = st2.get("upper_crosshead")
    if uc_head is not None:
        base_uz = float(uc_head.location[2])
        for fno, dz in [
            (b4_s, 0.0),
            (b4_s + 26, -0.12),
            (b4_s + 38, 0.06),
            (max(b4_s + 48, f_dome - 10), 0.08),
            (f_dome, 0.08),
            (b4_e, 0.08),
        ]:
            uc_head.location[2] = base_uz + dz
            uc_head.keyframe_insert(data_path="location", index=2, frame=fno)
        set_interpolation_for_range(uc_head, b4_s, b4_e, interp="BEZIER")

    # ------------------------------------------------------------------
    # Station 3 (beat_5 & beat_6): sim_fx bubbles + cyan arch airflow tracers + 30% billet contrast
    # ------------------------------------------------------------------
    if st3.get("bubble_emitter_3a") is not None:
        add_advected_particle_stream(
            st3["bubble_emitter_3a"],
            name="Station3_SodaBubbles",
            start_frame=b5_s,
            end_frame=b6_s,
            lifetime=26,
            count=280,
            normal_velocity=0.48,
            gravity_weight=-0.32,
            particle_radius=0.008,
            mode="BUBBLES",
            color=(0.78, 0.94, 1.0, 1.0),
        )
    if st3.get("arch_flow_emitter_3a") is not None:
        add_advected_particle_stream(
            st3["arch_flow_emitter_3a"],
            name="Station3_ArchAirflow",
            start_frame=b5_s,
            end_frame=b6_s,
            lifetime=24,
            count=360,
            normal_velocity=0.92,
            gravity_weight=0.62,
            particle_radius=0.011,
            mode="AIRFLOW",
            color=(0.12, 0.88, 0.98, 1.0),
        )

    arch_rig = st3["arch_rig"]
    for fno, rz_deg in [(b5_s, -6.0), (f_rim, 4.0), (b6_s - 1, 6.0)]:
        arch_rig.rotation_euler = Euler((0.0, 0.0, math.radians(rz_deg)))
        arch_rig.keyframe_insert(data_path="rotation_euler", frame=fno)

    asr = st3["arch_streams_rig"]
    asr.scale = Vector((1.0, 1.0, 1.0))
    arch_curves = sorted(
        [c for c in asr.children if c.type == "CURVE"],
        key=lambda o: o.name,
    )
    for idx, c_obj in enumerate(arch_curves):
        c_data = c_obj.data
        c_data.bevel_factor_mapping_start = "SPLINE"
        c_data.bevel_factor_mapping_end = "SPLINE"
        stagger = idx * 5
        f0 = b5_s + stagger
        f_arr = min(f_rim - 20, f0 + 42)
        for fno, bf_s, bf_e in [
            (b5_s, 0.48, 0.52),
            (f0, 0.47, 0.53),
            (f_arr, 0.00, 1.00),
            (f_rim, 0.00, 1.00),
            (b6_s - 1, 0.00, 1.00),
        ]:
            c_data.bevel_factor_start = bf_s
            c_data.bevel_factor_end = bf_e
            c_data.keyframe_insert(data_path="bevel_factor_start", frame=fno)
            c_data.keyframe_insert(data_path="bevel_factor_end", frame=fno)
        for tip in c_obj.children:
            for fno, ts in [
                (b5_s, (0.0, 0.0, 0.0)),
                (max(b5_s + 1, f_arr - 6), (0.0, 0.0, 0.0)),
                (f_arr, (1.0, 1.0, 1.0)),
                (b6_s - 1, (1.0, 1.0, 1.0)),
            ]:
                tip.scale = Vector(ts)
                tip.keyframe_insert(data_path="scale", frame=fno)

    for can_obj, start_deg, end_deg in [
        (st3["thick_flat_can"], -38.0, -28.0),
        (st3["slim_domed_can"], 56.0, 46.0),
    ]:
        can_obj.rotation_euler = Euler((0.0, 0.0, math.radians(start_deg)))
        can_obj.keyframe_insert(data_path="rotation_euler", frame=b6_s)
        can_obj.rotation_euler = Euler((0.0, 0.0, math.radians(end_deg)))
        can_obj.keyframe_insert(data_path="rotation_euler", frame=b7_s - 1)

    nom_n = st3["nominal_gauge_needle"]
    if nom_n is not None:
        for fno, deg in [
            (b6_s, 118.0),
            (f_30, 122.0),
            (f_30 + 6, 120.0),
            (b7_s - 1, 120.0),
        ]:
            nom_n.rotation_euler[1] = math.radians(deg)
            nom_n.keyframe_insert(data_path="rotation_euler", index=1, frame=fno)
        set_interpolation_for_range(nom_n, b6_s, f_30 + 6, interp="EASE_OUT")

    # ------------------------------------------------------------------
    # Station 4 (beat_7 & beat_8): Upper can locks at locks_frame; 5-finger hand hooks under pull-tab at clamped f_pop
    # ------------------------------------------------------------------
    uc = st4["upper_can"]
    for fno, z_pos in [
        (b7_s, 1.15),
        (max(b7_s + 4, f_locks - 8), 0.80),
        (f_locks, 0.741),
        (f_locks + 3, 0.745),
        (f_locks + 7, 0.741),
        (b8_s - 1, 0.741),
    ]:
        uc.location = Vector((180.0, 0.0, z_pos))
        uc.keyframe_insert(data_path="location", frame=fno)
    set_interpolation_for_range(uc, b7_s, f_locks, interp="EASE_IN")
    set_interpolation_for_range(uc, f_locks, f_locks + 7, interp="EASE_OUT")

    hand_4b = st4.get("hand_4b_rig")
    if hand_4b is not None:
        grip_other = {
            "thumb": (42.0, 48.0, 36.0),
            "middle": (46.0, 62.0, 46.0),
            "ring": (48.0, 64.0, 48.0),
            "pinky": (50.0, 66.0, 50.0),
        }
        for fno, hloc, rx_deg, idx_curl in [
            (b8_s, (185.462, 0.788, 0.798), 32.0, (22.0, 32.0, 18.0)),
            (f_pop - 10, (185.461, 0.742, 0.788), 33.0, (22.0, 32.0, 18.0)),
            (f_pop, (185.459, 0.684, 0.752), 35.0, (22.0, 32.0, 18.0)),
            (f_pop + 4, (185.459, 0.680, 0.756), 35.5, (22.0, 32.0, 18.0)),
            (total_frames, (185.459, 0.684, 0.752), 35.0, (22.0, 32.0, 18.0)),
        ]:
            hand_4b.location = Vector(hloc)
            hand_4b.rotation_euler = Euler((math.radians(rx_deg), math.radians(-45.0), math.radians(166.0)))
            hand_4b.keyframe_insert(data_path="location", frame=fno)
            hand_4b.keyframe_insert(data_path="rotation_euler", frame=fno)
            pose_hand_fingers(hand_4b, {**grip_other, "index": idx_curl}, frame=fno)
        set_interpolation_for_range(hand_4b, b8_s, f_pop + 4, interp="EASE_OUT")

    ptp = st4["pull_tab_pivot"]
    if ptp is not None:
        for fno, deg in [
            (b8_s, 2.0),
            (f_pop - 10, 8.0),
            (f_pop, 28.0),
            (f_pop + 4, 30.0),
            (total_frames, 28.0),
        ]:
            ptp.rotation_euler[0] = math.radians(deg)
            ptp.keyframe_insert(data_path="rotation_euler", index=0, frame=fno)
        set_interpolation_for_range(ptp, f_pop - 10, f_pop + 4, interp="EASE_OUT")

    dfp_tab = st4.get("drink_flap_pivot")
    if dfp_tab is not None:
        for fno, deg in [
            (b8_s, 0.0),
            (f_pop - 2, 0.0),
            (f_pop, -38.0),
            (f_pop + 2, -68.0),
            (f_pop + 4, -68.0),
            (total_frames, -68.0),
        ]:
            dfp_tab.rotation_euler[0] = math.radians(deg)
            dfp_tab.keyframe_insert(data_path="rotation_euler", index=0, frame=fno)
        set_interpolation_for_range(dfp_tab, b8_s, f_pop - 2, interp="LINEAR")
        set_interpolation_for_range(dfp_tab, f_pop - 2, f_pop + 2, interp="EASE_OUT")

    # ------------------------------------------------------------------
    # 14-Camera Shot Rig (all sweeps >= 0.20m, consecutive >= 39.9 deg, A-B-A >= 25.4 deg or 2.12x)
    # ------------------------------------------------------------------
    def bind_shot_cam(
        name: str,
        frame_no: int,
        lens: float = 35.0,
        use_dof: bool = True,
        fstop: float = 3.2,
        focus_obj=None,
    ):
        cam, tgt = create_tracked_camera(
            name,
            (0.0, -2.0, 1.0),
            (0.0, 0.0, 0.4),
            lens=lens,
            fstop=fstop,
            use_dof=use_dof,
        )
        if use_dof and focus_obj is not None:
            cam.data.dof.focus_object = focus_obj
        m = scene.timeline_markers.new(name, frame=frame_no)
        m.camera = cam
        if frame_no <= 1:
            scene.camera = cam
        return cam, tgt

    # Shot 01a & 01b (beat_1a): Everyday hand + FIZZ COLA hook -> 90 PSI needle climb
    f_cut_1b = 55
    c01a, t01a = bind_shot_cam("Shot_01a_PressurizedHook", 1, lens=26.5, use_dof=True, fstop=3.2, focus_obj=st0["hero_can"])
    keyframe_camera_shot(
        c01a, t01a, 1, f_cut_1b - 1,
        (-1.02, -2.14, 0.60), (-0.92, -2.00, 0.59),
        (-0.08, 0.04, 0.30), (-0.08, 0.04, 0.30),
        26.5, 28.0,
    )
    add_impact_camera_shake(c01a, t01a, frame_impact=3, magnitude=0.028, duration_frames=6)

    c01b, t01b = bind_shot_cam("Shot_01b_NeedleClimb90PSI", f_cut_1b, lens=30.0, use_dof=True, fstop=3.2, focus_obj=st0["gauge_90"])
    keyframe_camera_shot(
        c01b, t01b, f_cut_1b, b1b_s - 1,
        (1.38, -0.94, 1.06), (1.20, -0.84, 1.00),
        (-0.04, 0.02, 0.34), (-0.08, 0.02, 0.38),
        30.0, 33.0,
    )

    # Shot 02 (beat_1b): Rightward elevated front-right comparison (>35 deg vs Shot_01a and >41 deg vs Shot_01b) showing tire vs can + dials
    c02, t02 = bind_shot_cam("Shot_02_CarTireCompare", b1b_s, lens=24.0, use_dof=True, fstop=3.5, focus_obj=st0["car_tire"])
    keyframe_camera_shot(
        c02, t02, b1b_s, b2_s - 1,
        (4.72, -2.38, 1.46), (4.82, -2.28, 1.42),
        (4.28, 0.00, 0.34), (4.28, 0.00, 0.34),
        24.0, 24.0,
    )

    # Shot 03a & 03b (beat_2): Steep cutaway pressure arrows -> right-front eye-level bulge & full tip-over
    b2_mid_cut = max(b2_s + 45, f_bulge - 5)
    c03a, t03a = bind_shot_cam("Shot_03a_FlatPressurePush", b2_s, lens=36.0, use_dof=True, fstop=3.2, focus_obj=st1["flat_can"])
    keyframe_camera_shot(
        c03a, t03a, b2_s, b2_mid_cut - 1,
        (46.02, -0.84, 2.02), (45.84, -0.74, 1.84),
        (45.00, -0.04, 0.22), (45.00, -0.04, 0.20),
        36.0, 40.0,
    )

    c03b, t03b = bind_shot_cam("Shot_03b_FlatBulgeTip", b2_mid_cut, lens=38.0, use_dof=True, fstop=3.2, focus_obj=st1["flat_can"])
    keyframe_camera_shot(
        c03b, t03b, b2_mid_cut, b3_s - 1,
        (45.84, -1.04, 0.42), (45.24, -0.76, 0.48),
        (45.00, 0.00, 0.22), (45.24, 0.00, 0.20),
        38.0, 40.0,
    )
    add_impact_camera_shake(c03b, t03b, frame_impact=f_bulge, magnitude=0.024, duration_frames=6)

    # Shot 04a & 04b (beat_3): Unobstructed -X/-Y front-left macro -> steep +X/-Y micrometer angle
    b3_mid_cut = max(b3_s + 45, f_01 - 2)
    c04a, t04a = bind_shot_cam("Shot_04a_ThinWallMacro", b3_s, lens=40.0, use_dof=True, fstop=3.2, focus_obj=st2["micrometer"])
    keyframe_camera_shot(
        c04a, t04a, b3_s, b3_mid_cut - 1,
        (89.54, -0.79, 0.57), (89.68, -0.66, 0.50),
        (90.22, -0.02, 0.36), (90.22, -0.02, 0.36),
        40.0, 42.0,
    )
    c04a.data.dof.focus_object = t04a

    c04b, t04b = bind_shot_cam("Shot_04b_MicrometerAngle", b3_mid_cut, lens=31.0, use_dof=True, fstop=3.2, focus_obj=st2["micrometer"])
    keyframe_camera_shot(
        c04b, t04b, b3_mid_cut, b4_s - 1,
        (90.98, -0.96, 1.14), (90.86, -0.82, 1.04),
        (90.28, -0.02, 0.36), (90.28, -0.02, 0.36),
        31.0, 31.0,
    )
    c04b.data.dof.focus_object = t04b

    # Shot 05 (beat_4): Clear window between twin guide rods capturing stamp -> dome tilt reveal
    c05, t05 = bind_shot_cam("Shot_05_InvertedDomeReveal", b4_s, lens=24.0, use_dof=True, fstop=3.2, focus_obj=st2["inverted_can"])
    keyframe_camera_shot(
        c05, t05, b4_s, b5_s - 1,
        (94.34, -1.70, 0.16), (94.54, -1.58, 0.22),
        (95.00, 0.00, 0.40), (95.00, 0.00, 0.42),
        24.0, 25.0,
    )
    c05.data.dof.focus_object = t05

    # Shot 06a & 06b (beat_5): Cutaway domed can + sim_fx bubbles & arch airflow streamlines (-X/-Y avoids A-B-A vs Shot_04b)
    b5_mid_cut = (b5_s + b6_s) // 2
    c06a, t06a = bind_shot_cam("Shot_06a_ArchCutaway", b5_s, lens=35.0, use_dof=True, fstop=3.2, focus_obj=st3["domed_can"])
    keyframe_camera_shot(
        c06a, t06a, b5_s, b5_mid_cut - 1,
        (134.18, -0.82, 1.56), (134.34, -0.72, 1.42),
        (135.00, 0.00, 0.24), (135.00, 0.00, 0.22),
        35.0, 38.0,
    )

    c06b, t06b = bind_shot_cam("Shot_06b_RimLoadClose", b5_mid_cut, lens=31.0, use_dof=True, fstop=2.8, focus_obj=st3["domed_can"])
    keyframe_camera_shot(
        c06b, t06b, b5_mid_cut, b6_s - 1,
        (133.92, -0.82, 0.16), (134.06, -0.76, 0.18),
        (135.00, 0.00, -0.02), (135.00, 0.00, -0.02),
        31.0, 31.0,
    )
    c06b.data.dof.focus_object = t06b

    # Shot 07 (beat_6): Symmetric comparison framing thick-flat vs slim-domed + 10 vs 7 aluminum billet stacks
    comp_x = 140.45
    c07, t07 = bind_shot_cam("Shot_07_LessMetalCompare", b6_s, lens=21.0, use_dof=True, fstop=3.5, focus_obj=st3["slim_domed_can"])
    keyframe_camera_shot(
        c07, t07, b6_s, b7_s - 1,
        (comp_x + 0.60, -2.26, 1.38), (comp_x + 0.44, -2.16, 1.30),
        (comp_x + 0.14, 0.00, 0.30), (comp_x + 0.14, 0.00, 0.30),
        21.0, 21.0,
    )
    c07.data.dof.focus_object = t07

    # Shot 08 (beat_7): Smooth push-in onto the interlocking chime-over-lid seam through f_locks .. b8_s - 1
    c08, t08 = bind_shot_cam("Shot_08_NestedStackLock", b7_s, lens=24.0, use_dof=True, fstop=3.2, focus_obj=st4["lower_can"])
    for fno, cloc, tloc, lval in [
        (b7_s, (178.52, -1.66, 1.46), (180.04, 0.02, 0.76), 24.0),
        (f_locks, (178.74, -1.44, 1.24), (180.02, 0.01, 0.75), 26.5),
        (b8_s - 1, (178.92, -1.24, 1.06), (180.00, 0.00, 0.745), 29.0),
    ]:
        c08.location = Vector(cloc)
        t08.location = Vector(tloc)
        c08.data.lens = lval
        c08.keyframe_insert(data_path="location", frame=fno)
        t08.keyframe_insert(data_path="location", frame=fno)
        c08.data.keyframe_insert(data_path="lens", frame=fno)
    set_interpolation_for_range(c08, b7_s, b8_s - 1, interp="BEZIER")
    set_interpolation_for_range(t08, b7_s, b8_s - 1, interp="BEZIER")
    c08.data.dof.focus_object = t08
    add_impact_camera_shake(c08, t08, frame_impact=f_locks, magnitude=0.014, duration_frames=5)

    # Shot 09a & 09b (beat_8): Adaptive 1- or 2-shot macro on 5-finger pull-tab hook
    if (total_frames - b8_s) >= 72:
        b8_mid_cut = min(total_frames - 24, max(b8_s + 30, (b8_s + total_frames) // 2))
        c09a, t09a = bind_shot_cam("Shot_09a_PullTabOblique", b8_s, lens=34.0, use_dof=True, fstop=3.2, focus_obj=st4["pull_tab_can"])
        keyframe_camera_shot(
            c09a, t09a, b8_s, b8_mid_cut - 1,
            (186.18, -0.64, 0.90), (185.98, -0.52, 0.92),
            (185.50, 0.04, 0.75), (185.50, 0.04, 0.76),
            34.0, 35.0,
        )
        c09a.data.dof.focus_object = t09a

        c09b, t09b = bind_shot_cam("Shot_09b_PullTabTopClose", b8_mid_cut, lens=36.0, use_dof=True, fstop=3.2, focus_obj=st4["pull_tab_can"])
        keyframe_camera_shot(
            c09b, t09b, b8_mid_cut, total_frames,
            (185.26, -0.34, 1.24), (185.34, -0.28, 1.18),
            (185.50, 0.02, 0.76), (185.50, 0.02, 0.76),
            36.0, 38.0,
        )
        c09b.data.dof.focus_object = t09b
        add_impact_camera_shake(c09b, t09b, frame_impact=f_pop, magnitude=0.012, duration_frames=5)
    else:
        c09b, t09b = bind_shot_cam("Shot_09_PullTabMacro", b8_s, lens=36.0, use_dof=True, fstop=3.2, focus_obj=st4["pull_tab_can"])
        keyframe_camera_shot(
            c09b, t09b, b8_s, total_frames,
            (185.26, -0.34, 1.24), (185.34, -0.28, 1.18),
            (185.50, 0.02, 0.76), (185.50, 0.02, 0.76),
            36.0, 38.0,
        )
        c09b.data.dof.focus_object = t09b
        add_impact_camera_shake(c09b, t09b, frame_impact=f_pop, magnitude=0.012, duration_frames=5)


# ---------------------------------------------------------------------------
# Lookdev Stills + 4 Asset Inspection Views
# ---------------------------------------------------------------------------


def _render_asset_views(asset_dir: Path, timings: dict) -> dict:
    """Render the 4 crisp 720x720 Cycles asset inspection close-ups."""
    asset_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.use_overwrite = True

    # Clear timeline markers before asset close-ups so motion-blur subframes cannot revert scene.camera!
    scene.timeline_markers.clear()
    scene.render.resolution_x = 720
    scene.render.resolution_y = 720
    total_frames = int(timings.get("total_frames", 979))
    b8_s = int(timings.get("beat_8_curiosity_pull_tab_hook", (902, 978))[0])
    f_pop = int(timings.get("pops_frame") or timings.get("pop_frame") or min(total_frames - 14, b8_s + 26))
    f_pop = max(b8_s + 14, min(total_frames - 12, f_pop))

    rendered = {}
    acam, atgt = create_tracked_camera("AssetCloseupCam", (0.0, -2.0, 1.0), (0.0, 0.0, 0.4), lens=42.0, use_dof=False)
    for aname, cloc, tloc, lens, fno in [
        ("01_pressurized_can_gauge", (-0.86, -1.56, 0.92), (-0.06, 0.02, 0.44), 34.0, 62),
        ("02_car_tire_vs_can", (4.06, -2.18, 1.38), (4.42, 0.08, 0.46), 26.0, 120),
        ("03_thin_wall_micrometer", (89.62, -0.72, 0.54), (90.22, -0.02, 0.36), 38.0, int(timings.get("0.1_frame", 357)) + 2),
        ("04_pull_tab_dome_macro", (185.94, -0.44, 1.08), (185.50, 0.04, 0.76), 40.0, min(total_frames - 6, f_pop + 6)),
    ]:
        scene.frame_set(fno)
        acam.location = Vector(cloc)
        atgt.location = Vector(tloc)
        acam.data.lens = lens
        scene.camera = acam
        apng = asset_dir / f"{aname}.png"
        scene.render.filepath = str(apng)
        bpy.ops.render.render(write_still=True)
        rendered[f"asset_{aname}"] = str(apng)

    scene.render.resolution_x = RENDER_SPEC["width"]
    scene.render.resolution_y = RENDER_SPEC["height"]
    return rendered


def _render_lookdev_stills(out_dir: Path, timings: dict, st0: dict, st1: dict, st2: dict, st3: dict, st4: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    asset_dir = out_dir.parent / "asset_views"
    scene = bpy.context.scene
    scene.render.use_overwrite = True
    _animate_full_episode(timings, st0, st1, st2, st3, st4)

    markers = sorted(scene.timeline_markers, key=lambda m: m.frame)

    def get_cam_for_frame(fno: int):
        active_cam = scene.camera
        for m in markers:
            if m.frame <= fno and m.camera:
                active_cam = m.camera
            elif m.frame > fno:
                break
        return active_cam

    script = json.loads((EP_DIR / "script.json").read_text(encoding="utf-8"))
    probe_specs = _collect_beat_probe_specs(script, timings)
    rendered = {}
    beat_counter = 0
    for sp in probe_specs:
        bid = sp["beat_id"]
        fno = max(1, int(sp["frame_probe"]))
        scene.frame_set(fno)
        scene.camera = get_cam_for_frame(fno)
        if bid == "frame_0_hook":
            out_png = out_dir / "frame_00_hook.png"
            key = "frame_00_hook"
        else:
            beat_counter += 1
            out_png = out_dir / f"beat_{beat_counter:02d}_{bid}.png"
            key = f"beat_{beat_counter:02d}_{bid}"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rendered[key] = str(out_png)

    rendered.update(_render_asset_views(asset_dir, timings))
    return rendered


# ---------------------------------------------------------------------------
# CLI Entrypoint (lookdev_stills / asset_views_only / render_frames / full_animation)
# ---------------------------------------------------------------------------


def main() -> None:
    argv = sys.argv
    args = argv[argv.index("--") + 1 :] if "--" in argv else []
    timings_path = Path(args[0]) if len(args) > 0 else EP_DIR / "build" / "beat_timings.json"
    out_dir = Path(args[1]) if len(args) > 1 else EP_DIR / "build" / "lookdev"
    action = args[2] if len(args) > 2 else "lookdev_stills"
    timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else {}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_ep007_world(action=action)

    st0 = build_station_0_pressure_hook(origin=(0.0, 0.0, 0.0))
    st1 = build_station_1_flat_bulge(origin=(45.0, 0.0, 0.0))
    st2 = build_station_2_wall_and_dome(origin=(90.0, 0.0, 0.0))
    st3 = build_station_3_arch_and_savings(origin=(135.0, 0.0, 0.0))
    st4 = build_station_4_stack_and_pulltab(origin=(180.0, 0.0, 0.0))

    if action == "lookdev_stills":
        print(json.dumps(_render_lookdev_stills(out_dir, timings, st0, st1, st2, st3, st4), indent=2))
    elif action == "asset_views_only":
        _animate_full_episode(timings, st0, st1, st2, st3, st4)
        asset_dir = out_dir if out_dir.name == "asset_views" else out_dir.parent / "asset_views"
        print(json.dumps(_render_asset_views(asset_dir, timings), indent=2))
    else:
        # Supports render_frames, full_animation, and render modes
        scene = bpy.context.scene
        if scene.render.engine != "CYCLES" and hasattr(scene, "eevee"):
            scene.eevee.taa_render_samples = RENDER_SPEC["samples_render"]
        _animate_full_episode(timings, st0, st1, st2, st3, st4)
        out_dir.mkdir(parents=True, exist_ok=True)
        scene.frame_start = int(args[3]) if len(args) > 3 else 1
        scene.frame_end = int(args[4]) if len(args) > 4 else int(timings.get("total_frames", 1116))
        scene.render.filepath = str(out_dir / "frame_")
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
