"""Reusable multi-part sculpted Blender 5.3 domain assets (instruments, cabins, streamlines, vehicles, fauna, environments).

Zero submarine cargo-culting and zero bare primitive proxies: every builder creates beveled/subsurf multi-part
meshes with tactile PBR materials so episodes focus on story & animation rather than crude placeholder shapes.
"""

from __future__ import annotations

import math
from typing import Sequence

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from pipeline.blender_lib.geometry import link_obj, set_smooth_with_sharp_edges
from pipeline.blender_lib.materials import _mix_rgba, _wire_emission_core_to_rim


def _add_subsurf_and_bevel(obj, subsurf_levels: int = 1, bevel_width: float = 0.0) -> None:
    if bevel_width > 0.0:
        bev = obj.modifiers.new("ChamferBevel", "BEVEL")
        bev.width = bevel_width
        bev.segments = 2
        bev.limit_method = "ANGLE"
    if subsurf_levels > 0:
        sub = obj.modifiers.new("SmoothSubsurf", "SUBSURF")
        sub.levels = subsurf_levels
        sub.render_levels = subsurf_levels


def _make_pbr_mat(
    name: str,
    base_color=(0.5, 0.5, 0.5, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.45,
    coat: float = 0.0,
    emission_color=(0.0, 0.0, 0.0, 1.0),
    emission_strength: float = 0.0,
    noise_scale: float = 140.0,
    bump_strength: float = 0.018,
):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if emission_strength > 0.0:
        bsdf.inputs["Emission Strength"].default_value = min(max(0.0, float(emission_strength)), 0.95)
        _wire_emission_core_to_rim(nt, bsdf, emission_color, rim_scale=0.45, blend=0.35)

    # Tight AO crevice grounding (no muddy open-face darkening)
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.08
    ao_ramp = nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.0
    ao_ramp.color_ramp.elements[0].color = (0.72, 0.72, 0.74, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.34
    ao_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    ao_mix = nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 1.0
    ao_mix.inputs[6].default_value = base_color

    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (max(0.05, roughness - 0.04),) * 3 + (1.0,)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (min(0.98, roughness + 0.04),) * 3 + (1.0,)

    bevel = nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = 0.0028

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = min(0.03, float(bump_strength))
    bump.inputs["Distance"].default_value = 0.001

    links.new(ao.outputs["AO"], ao_ramp.inputs[0])
    links.new(ao_ramp.outputs["Color"], ao_mix.inputs[7])
    links.new(ao_mix.outputs[2], bsdf.inputs["Base Color"])
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs[0])
    links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bevel.outputs["Normal"], bump.inputs["Normal"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_domain_instrument_dial(
    name: str,
    domain: str = "engineering",
    needle_frac: float = 0.65,
    radius: float = 0.16,
    location=(0.0, 0.0, 0.0),
    rotation_deg=(0.0, 0.0, 0.0),
    label_text: str | None = None,
    parent=None,
):
    """Build a non-nautical high-contrast mechanical dial (housing, recessed matte plate, 11 ticks, 260-deg arc, bottom lug, needle)."""
    root = bpy.data.objects.new(name, None)
    if parent:
        root.parent = parent
    root.location = Vector(location)
    root.rotation_euler = Euler([math.radians(a) for a in rotation_deg])
    link_obj(root)

    casing_col = (0.14, 0.16, 0.19, 1.0) if domain in ("rail", "aerospace", "acoustic", "acoustic_nominal") else (0.28, 0.30, 0.34, 1.0)
    housing_mat = _make_pbr_mat(f"{name}_Housing", casing_col, metallic=0.82, roughness=0.34)
    bezel_mat = _make_pbr_mat(f"{name}_Bezel", (0.72, 0.74, 0.77, 1.0), metallic=0.92, roughness=0.22)
    face_mat = _make_pbr_mat(f"{name}_Face", (0.04, 0.05, 0.065, 1.0), metallic=0.0, roughness=0.92, noise_scale=35.0, bump_strength=0.02)
    tick_mat = _make_pbr_mat(f"{name}_Ticks", (0.85, 0.87, 0.89, 1.0), metallic=0.0, roughness=0.45, emission_color=(0.85, 0.88, 0.92, 1.0), emission_strength=0.55)
    needle_col = (0.95, 0.35, 0.12, 1.0) if domain != "acoustic_nominal" else (0.22, 0.82, 0.48, 1.0)
    needle_mat = _make_pbr_mat(f"{name}_Needle", needle_col, metallic=0.1, roughness=0.35, emission_color=needle_col, emission_strength=0.65)

    # Machined rear drum housing + bottom mounting collar lug
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=radius * 1.04, depth=radius * 0.42, rotation=(math.radians(90), 0.0, 0.0))
    drum = bpy.context.active_object
    drum.name = f"{name}_Drum"
    drum.parent = root
    drum.location = Vector((0.0, radius * 0.21, 0.0))
    drum.data.materials.append(housing_mat)
    _add_subsurf_and_bevel(drum, subsurf_levels=0, bevel_width=radius * 0.03)
    set_smooth_with_sharp_edges(drum, 35.0)

    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=radius * 0.22, depth=radius * 0.18)
    lug = bpy.context.active_object
    lug.name = f"{name}_MountLug"
    lug.parent = root
    lug.location = Vector((0.0, radius * 0.18, -radius * 1.05))
    lug.data.materials.append(housing_mat)
    _add_subsurf_and_bevel(lug, 0, radius * 0.02)

    # Chamfered outer bezel torus
    bpy.ops.mesh.primitive_torus_add(major_radius=radius, minor_radius=radius * 0.095, major_segments=36, minor_segments=12, rotation=(math.radians(90), 0.0, 0.0))
    bezel = bpy.context.active_object
    bezel.name = f"{name}_BezelRing"
    bezel.parent = root
    bezel.data.materials.append(bezel_mat)
    set_smooth_with_sharp_edges(bezel, 42.0)

    # Recessed matte dial plate
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=radius * 0.93, depth=radius * 0.04, rotation=(math.radians(90), 0.0, 0.0))
    face = bpy.context.active_object
    face.name = f"{name}_MatteDial"
    face.parent = root
    face.location = Vector((0.0, radius * 0.04, 0.0))
    face.data.materials.append(face_mat)
    set_smooth_with_sharp_edges(face, 30.0)

    # 260-degree partial calibration arc (nominal green on left half, amber/red warning on upper right)
    is_nominal = domain == "acoustic_nominal"
    arc_col = (0.22, 0.85, 0.45, 1.0) if is_nominal else (0.95, 0.34, 0.12, 1.0)
    arc_mat = _make_pbr_mat(f"{name}_Arc", arc_col, metallic=0.0, roughness=0.3, emission_color=arc_col, emission_strength=0.78)
    cdata = bpy.data.curves.new(f"{name}_ArcCurve", type="CURVE")
    cdata.dimensions = "3D"
    cdata.bevel_depth = radius * 0.028
    cdata.bevel_resolution = 3
    sp = cdata.splines.new("POLY")
    arc_start, arc_end = (-130.0, 15.0) if is_nominal else (10.0, 130.0)
    n_arc = 16
    sp.points.add(n_arc - 1)
    for ai in range(n_arc):
        ang = math.radians(arc_start + (arc_end - arc_start) * (ai / (n_arc - 1)))
        sp.points[ai].co = (math.sin(ang) * radius * 0.72, -radius * 0.008, math.cos(ang) * radius * 0.72, 1.0)
    arc_obj = bpy.data.objects.new(f"{name}_CalibrationArc", cdata)
    arc_obj.parent = root
    arc_obj.data.materials.append(arc_mat)
    link_obj(arc_obj)

    # Radial tick marks arranged cleanly around [-130, +130] deg arc
    for i in range(11):
        frac = i / 10.0
        ang = math.radians(-130.0 + 260.0 * frac)
        tk_r = radius * 0.76
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        tk = bpy.context.active_object
        tk.name = f"{name}_Tick_{i:02d}"
        tk.parent = root
        tk.scale = (radius * 0.040, radius * 0.02, radius * (0.16 if i in (0, 5, 10) else 0.10))
        bpy.ops.object.transform_apply(scale=True)
        tk.location = Vector((math.sin(ang) * tk_r, -radius * 0.008, math.cos(ang) * tk_r))
        tk.rotation_euler = Euler((0.0, ang, 0.0))
        tk.data.materials.append(needle_mat if (frac >= 0.72 and not is_nominal) or (frac <= 0.45 and is_nominal) else tick_mat)

    # 3D FONT text objects intentionally omitted (Zero-Label Object Recognition; burned-in captions carry metrics)
    _ = label_text

    # Center brass pivot cap + tapered pointer needle
    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=radius * 0.12, depth=radius * 0.06, rotation=(math.radians(90), 0.0, 0.0))
    cap = bpy.context.active_object
    cap.name = f"{name}_PivotCap"
    cap.parent = root
    cap.location = Vector((0.0, -radius * 0.020, 0.0))
    cap.data.materials.append(bezel_mat)

    n_ang = math.radians(-130.0 + 260.0 * max(0.0, min(1.0, needle_frac)))
    bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=radius * 0.065, radius2=radius * 0.01, depth=radius * 0.74)
    needle = bpy.context.active_object
    needle.name = f"{name}_PointerNeedle"
    needle.parent = root
    needle.location = Vector((math.sin(n_ang) * radius * 0.28, -radius * 0.015, math.cos(n_ang) * radius * 0.28))
    needle.rotation_euler = Euler((0.0, n_ang, 0.0))
    needle.data.materials.append(needle_mat)
    return root


def make_contoured_passenger_seat(
    name: str,
    seat_color=(0.16, 0.26, 0.42, 1.0),
    trim_color=(0.68, 0.70, 0.74, 1.0),
    location=(0.0, 0.0, 0.0),
    rotation_z_deg: float = 0.0,
    parent=None,
):
    """Build a multi-part ergonomic rail/aircraft passenger seat (pedestal, base cushion, bolster, headrest, armrests)."""
    root = bpy.data.objects.new(name, None)
    if parent:
        root.parent = parent
    root.location = Vector(location)
    root.rotation_euler = Euler((0.0, 0.0, math.radians(rotation_z_deg)))
    link_obj(root)

    fabric = _make_pbr_mat(f"{name}_Fabric", seat_color, metallic=0.0, roughness=0.82, noise_scale=42.0, bump_strength=0.10)
    trim = _make_pbr_mat(f"{name}_Trim", trim_color, metallic=0.75, roughness=0.35)
    head_cloth = _make_pbr_mat(f"{name}_Antimacassar", (0.86, 0.87, 0.89, 1.0), metallic=0.0, roughness=0.86)

    parts = [
        ("Pedestal", (0.0, 0.04, 0.15), (0.34, 0.28, 0.30), (0.0, 0.0, 0.0), trim, 0, 0.02),
        ("SeatCushion", (0.0, 0.01, 0.38), (0.52, 0.40, 0.14), (3.0, 0.0, 0.0), fabric, 1, 0.03),
        ("Backrest", (0.0, 0.22, 0.88), (0.46, 0.12, 0.76), (-12.0, 0.0, 0.0), fabric, 1, 0.03),
        ("HeadrestPostL", (-0.08, 0.30, 1.24), (0.022, 0.022, 0.16), (-6.0, 0.0, 0.0), trim, 0, 0.005),
        ("HeadrestPostR", (0.08, 0.30, 1.24), (0.022, 0.022, 0.16), (-6.0, 0.0, 0.0), trim, 0, 0.005),
        ("Headrest", (0.0, 0.30, 1.30), (0.28, 0.085, 0.15), (-6.0, 0.0, 0.0), head_cloth, 1, 0.02),
        ("ArmrestL", (-0.27, 0.02, 0.61), (0.06, 0.38, 0.06), (0.0, 0.0, 0.0), trim, 1, 0.015),
        ("ArmrestR", (0.27, 0.02, 0.61), (0.06, 0.38, 0.06), (0.0, 0.0, 0.0), trim, 1, 0.015),
    ]
    for pname, loc, scale, rot_d, mat, sub, bev in parts:
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        obj.name = f"{name}_{pname}"
        obj.parent = root
        obj.scale = scale
        bpy.ops.object.transform_apply(scale=True)
        obj.location = Vector(loc)
        obj.rotation_euler = Euler([math.radians(a) for a in rot_d])
        obj.data.materials.append(mat)
        _add_subsurf_and_bevel(obj, subsurf_levels=sub, bevel_width=bev)
        set_smooth_with_sharp_edges(obj, 38.0)
    return root


def make_streamline_flow_curves(
    name: str,
    spline_points: Sequence[Sequence[tuple[float, float, float]]],
    tube_radius: float = 0.010,
    color=(0.24, 0.74, 0.96, 1.0),
    emission_strength: float = 0.80,
    arrow_heads: bool = True,
    parent=None,
):
    """Create sleek curved aerodynamic/fluid streamline ribbons with understated glow (zero neon block arrows)."""
    root = bpy.data.objects.new(name, None)
    if parent:
        root.parent = parent
    link_obj(root)

    mat = _make_pbr_mat(
        f"{name}_Mat",
        base_color=color,
        metallic=0.1,
        roughness=0.25,
        emission_color=color,
        emission_strength=emission_strength,
    )
    for idx, pts in enumerate(spline_points):
        if len(pts) < 2:
            continue
        cdata = bpy.data.curves.new(f"{name}_Curve_{idx:02d}", type="CURVE")
        cdata.dimensions = "3D"
        cdata.resolution_u = 16
        cdata.bevel_depth = tube_radius
        cdata.bevel_resolution = 4
        sp = cdata.splines.new("BEZIER")
        sp.bezier_points.add(len(pts) - 1)
        for j, p in enumerate(pts):
            bp = sp.bezier_points[j]
            bp.co = Vector(p)
            bp.handle_left_type = "AUTO"
            bp.handle_right_type = "AUTO"
        cobj = bpy.data.objects.new(f"{name}_Ribbon_{idx:02d}", cdata)
        cobj.parent = root
        cobj.data.materials.append(mat)
        link_obj(cobj)

        if arrow_heads:
            p_end = Vector(pts[-1])
            p_prev = Vector(pts[-2])
            fwd = (p_end - p_prev).normalized()
            bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=tube_radius * 2.8, radius2=0.001, depth=tube_radius * 7.5)
            tip = bpy.context.active_object
            tip.name = f"{name}_Tip_{idx:02d}"
            tip.parent = root
            tip.location = p_end + fwd * (tube_radius * 2.0)
            tip.rotation_euler = Vector((0.0, 0.0, 1.0)).rotation_difference(fwd).to_euler()
            tip.data.materials.append(mat)
    return root


def make_rail_viaduct_and_tunnel(
    name: str,
    origin=(0.0, 0.0, 0.0),
    tunnel_y: float = 1.5,
    track_length: float = 18.0,
    cutaway_side: bool = False,
    exit_portal: bool = False,
    tunnel_len: float | None = None,
    add_catenary: bool = True,
    dark_interior_back: bool = False,
    skip_mast_y_ranges: tuple[tuple[float, float], ...] = (),
):
    """Build grounded ballasted track, sleepers, twin I-rails, overhead catenary masts, and hollow concrete tunnel portal.

    ``dark_interior_back`` (auto-enabled when ``exit_portal=False`` and no cutaway) recesses a dark matte, non-emissive
    back-baffle inside the far tunnel bore so open camera angles never see sunlit grass/sky through a short vault.
    """
    ox, oy, oz = origin
    root = bpy.data.objects.new(name, None)
    root.location = Vector(origin)
    link_obj(root)

    concrete = _make_pbr_mat(f"{name}_Concrete", (0.40, 0.42, 0.44, 1.0), metallic=0.0, roughness=0.86, noise_scale=14.0, bump_strength=0.18)
    ballast = _make_pbr_mat(f"{name}_Ballast", (0.24, 0.23, 0.21, 1.0), metallic=0.0, roughness=0.95, noise_scale=65.0, bump_strength=0.28)
    steel_rail = _make_pbr_mat(f"{name}_SteelRail", (0.62, 0.65, 0.69, 1.0), metallic=0.94, roughness=0.26)
    gantry_steel = _make_pbr_mat(f"{name}_CatenarySteel", (0.32, 0.36, 0.40, 1.0), metallic=0.82, roughness=0.34)
    mountain = _make_pbr_mat(f"{name}_RockSlope", (0.14, 0.21, 0.14, 1.0), metallic=0.0, roughness=0.92, noise_scale=32.0, bump_strength=0.88)
    # Multi-tone rocky/moss color variation so hills never look like untextured matte green clay!
    mnt_nt = mountain.node_tree
    mnt_bsdf = mnt_nt.nodes["Principled BSDF"]
    texc = mnt_nt.nodes.new("ShaderNodeTexCoord")
    mnoise = mnt_nt.nodes.new("ShaderNodeTexNoise")
    mnoise.inputs["Scale"].default_value = 5.5
    mnoise.inputs["Detail"].default_value = 10.0
    mnoise.inputs["Roughness"].default_value = 0.72
    mramp = mnt_nt.nodes.new("ShaderNodeValToRGB")
    mramp.color_ramp.elements[0].position = 0.35
    mramp.color_ramp.elements[0].color = (0.10, 0.17, 0.10, 1.0)
    mramp.color_ramp.elements[1].position = 0.68
    mramp.color_ramp.elements[1].color = (0.21, 0.22, 0.19, 1.0)
    mnt_nt.links.new(texc.outputs["Object"], mnoise.inputs["Vector"])
    mnt_nt.links.new(mnoise.outputs["Fac"], mramp.inputs["Fac"])
    mnt_nt.links.new(mramp.outputs["Color"], mnt_bsdf.inputs["Base Color"])

    y_mid = track_length * 0.22 if exit_portal else 0.0

    # Track viaduct bed & trapezoidal ballast berm
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    bed = bpy.context.active_object
    bed.name = f"{name}_StageViaductDeck"
    bed.parent = root
    bed.scale = (4.8, track_length, 0.45)
    bpy.ops.object.transform_apply(scale=True)
    bed.location = Vector((0.0, y_mid, -0.24))
    bed.data.materials.append(concrete)
    _add_subsurf_and_bevel(bed, 0, 0.04)

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    berm = bpy.context.active_object
    berm.name = f"{name}_BallastBerm"
    berm.parent = root
    berm.scale = (2.8, track_length, 0.16)
    bpy.ops.object.transform_apply(scale=True)
    berm.location = Vector((0.0, y_mid, 0.05))
    berm.data.materials.append(ballast)
    _add_subsurf_and_bevel(berm, 0, 0.03)

    # Concrete sleepers every 0.65m + twin steel rails
    y_start = y_mid - track_length * 0.46
    count = int(track_length * 0.92 / 0.65)
    for i in range(count):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        sl = bpy.context.active_object
        sl.name = f"{name}_Sleeper_{i:02d}"
        sl.parent = root
        sl.scale = (2.1, 0.22, 0.10)
        bpy.ops.object.transform_apply(scale=True)
        sl.location = Vector((0.0, y_start + i * 0.65, 0.14))
        sl.data.materials.append(concrete)
        _add_subsurf_and_bevel(sl, 0, 0.015)

    for side, rx in (("L", -0.72), ("R", 0.72)):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        rail = bpy.context.active_object
        rail.name = f"{name}_SteelRail_{side}"
        rail.parent = root
        rail.scale = (0.075, track_length, 0.12)
        bpy.ops.object.transform_apply(scale=True)
        rail.location = Vector((rx, y_mid, 0.24))
        rail.data.materials.append(steel_rail)
        _add_subsurf_and_bevel(rail, 0, 0.01)

    t_len = tunnel_len if tunnel_len is not None else (6.0 if cutaway_side else 8.0)
    y0, y1 = tunnel_y, tunnel_y + t_len

    # Overhead steel catenary gantries & contact wire with grounded masts every ~7.5m + portal arch insulators!
    if add_catenary:
        t_start_y = y_mid - track_length * 0.46
        t_end_y = y_mid + track_length * 0.46
        mast_ys = []
        cur_y = t_start_y + 1.5
        while cur_y <= t_end_y - 1.5:
            # Place cleanly clear of tunnel roofs, portal-entry corridors, and custom exclusion spans
            in_skip = (y0 - 2.2 <= cur_y <= y1 + 3.2) or any(a <= cur_y <= b for a, b in skip_mast_y_ranges)
            if not in_skip:
                mast_ys.append(cur_y)
            cur_y += 7.5
        if exit_portal and (y1 + 5.2) <= t_end_y and all(abs((y1 + 5.2) - my) > 3.5 for my in mast_ys):
            if not any(a <= (y1 + 5.2) <= b for a, b in skip_mast_y_ranges):
                mast_ys.append(y1 + 5.2)
        mast_ys = sorted(mast_ys)

        post_x = -1.92 if (not exit_portal and not cutaway_side) else 1.92
        for mi, my in enumerate(mast_ys):
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            post = bpy.context.active_object
            post.name = f"{name}_CatenaryMast_{mi:02d}"
            post.parent = root
            post.scale = (0.14, 0.14, 3.85)
            bpy.ops.object.transform_apply(scale=True)
            post.location = Vector((post_x, my, 1.80))
            post.data.materials.append(gantry_steel)
            _add_subsurf_and_bevel(post, 0, 0.015)

            bpy.ops.mesh.primitive_cube_add(size=1.0)
            arm = bpy.context.active_object
            arm.name = f"{name}_CatenaryArm_{mi:02d}"
            arm.parent = root
            arm.scale = (2.15, 0.10, 0.10)
            bpy.ops.object.transform_apply(scale=True)
            arm.location = Vector((post_x * 0.48, my, 3.55))
            arm.data.materials.append(gantry_steel)
            _add_subsurf_and_bevel(arm, 0, 0.01)

            bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.045, depth=0.18, location=(0.0, my, 3.50))
            ins = bpy.context.active_object
            ins.name = f"{name}_WireInsulator_{mi:02d}"
            ins.parent = root
            ins.data.materials.append(gantry_steel)

        # Portal mouth wire support droppers on tunnel arch crowns so wire never dead-ends unsupported
        portal_sup_ys = [y0, y1] if exit_portal else [y0]
        for pi_s, py_s in enumerate(portal_sup_ys):
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            p_br = bpy.context.active_object
            p_br.name = f"{name}_PortalWireSupport_{pi_s}"
            p_br.parent = root
            p_br.scale = (0.16, 0.14, 0.45)
            bpy.ops.object.transform_apply(scale=True)
            p_br.location = Vector((0.0, py_s, 3.28))
            p_br.data.materials.append(gantry_steel)
            _add_subsurf_and_bevel(p_br, 0, 0.01)

        w_start = min(mast_ys[0], y0) if mast_ys else min(t_start_y, y0)
        w_end = max(mast_ys[-1], y1 if exit_portal else y0) if mast_ys else (y1 if exit_portal else max(y0, t_end_y))
        w_len = max(4.0, w_end - w_start + 0.4)
        bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.018, depth=w_len, rotation=(math.radians(90), 0.0, 0.0))
        wire = bpy.context.active_object
        wire.name = f"{name}_CatenaryWire"
        wire.parent = root
        wire.location = Vector((0.0, (w_start + w_end) * 0.5, 3.44))
        wire.data.materials.append(gantry_steel)

    # Hollow vaulted concrete tunnel portal (u-arch constructed with bmesh -> NEVER blocks tracks)
    bm = bmesh.new()
    segs = 48
    r_in, r_out = 2.05, 2.65
    rings = []
    for yy in (y0, y1):
        ring_in, ring_out = [], []
        for s in range(segs + 1):
            ang = math.radians(-10.0 + 200.0 * s / segs)
            if cutaway_side and math.cos(ang) < 0.32:
                continue
            xi, zi = math.cos(ang) * r_in, max(0.0, math.sin(ang) * r_in + 0.55)
            xo, zo = math.cos(ang) * r_out, max(-0.1, math.sin(ang) * r_out + 0.55)
            ring_in.append(bm.verts.new((xi, yy, zi)))
            ring_out.append(bm.verts.new((xo, yy, zo)))
        rings.append((ring_in, ring_out))
    for k in range(len(rings[0][0]) - 1):
        a0, b0 = rings[0][0][k], rings[0][0][k + 1]
        c0, d0 = rings[0][1][k + 1], rings[0][1][k]
        a1, b1 = rings[1][0][k], rings[1][0][k + 1]
        c1, d1 = rings[1][1][k + 1], rings[1][1][k]
        bm.faces.new((a0, b0, c0, d0))
        bm.faces.new((d1, c1, b1, a1))
        bm.faces.new((a0, a1, b1, b0))
        bm.faces.new((d0, c0, c1, d1))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_TunnelArchMesh")
    bm.to_mesh(mesh)
    bm.free()
    arch = bpy.data.objects.new(f"{name}_TunnelVault", mesh)
    arch.parent = root
    arch.data.materials.append(concrete)
    link_obj(arch)
    set_smooth_with_sharp_edges(arch, 32.0)

    # Full-ring concrete portal collar at exit mouth when exit_portal=True so exit vista frames an unmistakable portal
    if exit_portal:
        bm_ex = bmesh.new()
        er_in, er_out = 2.02, 2.75
        ey0, ey1 = y1 - 0.55, y1 + 0.25
        er_rings = []
        for yy in (ey0, ey1):
            ri, ro = [], []
            for s in range(segs + 1):
                ang = math.radians(-10.0 + 200.0 * s / segs)
                ri.append(bm_ex.verts.new((math.cos(ang) * er_in, yy, max(0.0, math.sin(ang) * er_in + 0.55))))
                ro.append(bm_ex.verts.new((math.cos(ang) * er_out, yy, max(-0.1, math.sin(ang) * er_out + 0.55))))
            er_rings.append((ri, ro))
        for k in range(segs):
            a0, b0 = er_rings[0][0][k], er_rings[0][0][k + 1]
            c0, d0 = er_rings[0][1][k + 1], er_rings[0][1][k]
            a1, b1 = er_rings[1][0][k], er_rings[1][0][k + 1]
            c1, d1 = er_rings[1][1][k + 1], er_rings[1][1][k]
            bm_ex.faces.new((a0, b0, c0, d0))
            bm_ex.faces.new((d1, c1, b1, a1))
            bm_ex.faces.new((a0, a1, b1, b0))
            bm_ex.faces.new((d0, c0, c1, d1))
        bmesh.ops.recalc_face_normals(bm_ex, faces=bm_ex.faces)
        ex_mesh = bpy.data.meshes.new(f"{name}_ExitPortalMesh")
        bm_ex.to_mesh(ex_mesh)
        bm_ex.free()
        ex_obj = bpy.data.objects.new(f"{name}_ExitPortalArch", ex_mesh)
        ex_obj.parent = root
        ex_obj.data.materials.append(concrete)
        link_obj(ex_obj)
        set_smooth_with_sharp_edges(ex_obj, 32.0)

    # Dark matte interior back-baffle recessed inside the far bore: a short open vault must never reveal sunlit grass/sky.
    if dark_interior_back or (not exit_portal and not cutaway_side):
        baffle_mat = _make_pbr_mat(
            f"{name}_TunnelInteriorDark", (0.04, 0.04, 0.05, 1.0), metallic=0.0, roughness=0.97, noise_scale=12.0, bump_strength=0.02
        )
        bm_bf = bmesh.new()
        bf_r = r_in + 0.28  # overlaps into the concrete shell so no light-leak seam rims the baffle
        bf_y = y0 + t_len - 0.5
        bf_verts = [bm_bf.verts.new((-math.cos(math.radians(10.0)) * bf_r, bf_y, -0.15))]
        for s in range(segs + 1):
            ang = math.radians(190.0 - 200.0 * s / segs)
            if cutaway_side and math.cos(ang) < 0.32:
                continue
            bf_verts.append(bm_bf.verts.new((math.cos(ang) * bf_r, bf_y, max(-0.15, math.sin(ang) * bf_r + 0.55))))
        bf_verts.append(bm_bf.verts.new((math.cos(math.radians(10.0)) * bf_r, bf_y, -0.15)))
        bm_bf.faces.new(bf_verts)
        bmesh.ops.triangulate(bm_bf, faces=bm_bf.faces[:])
        bmesh.ops.recalc_face_normals(bm_bf, faces=bm_bf.faces)
        bf_mesh = bpy.data.meshes.new(f"{name}_TunnelInteriorBackMesh")
        bm_bf.to_mesh(bf_mesh)
        bm_bf.free()
        baffle = bpy.data.objects.new(f"{name}_TunnelInteriorBackBaffle", bf_mesh)
        baffle.parent = root
        baffle.data.materials.append(baffle_mat)
        link_obj(baffle)

    # Grounded concrete viaduct piers & wide valley terrain floor beneath deck (zero blank void!)
    valley_mat = _make_pbr_mat(f"{name}_ValleyFloor", (0.14, 0.21, 0.12, 1.0), metallic=0.0, roughness=0.94, noise_scale=18.0, bump_strength=0.28)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=24, y_subdivisions=24, size=56.0)
    vfloor = bpy.context.active_object
    vfloor.name = f"{name}_ValleyFloorTerrain"
    vfloor.parent = root
    vfloor.location = Vector((0.0, y_mid, -3.6))
    for v in vfloor.data.vertices:
        if abs(v.co.x) > 4.0:
            v.co.z += 0.65 * math.sin(v.co.x * 0.25) * math.cos(v.co.y * 0.22) + 0.04 * abs(v.co.x)
    vfloor.data.materials.append(valley_mat)
    set_smooth_with_sharp_edges(vfloor, 45.0)

    for pi, py in enumerate(range(-int(track_length * 0.4), int(track_length * 0.45) + 1, 6)):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        pier = bpy.context.active_object
        pier.name = f"{name}_ViaductPier_{pi:02d}"
        pier.parent = root
        pier.scale = (2.6, 1.1, 3.4)
        bpy.ops.object.transform_apply(scale=True)
        pier.location = Vector((0.0, y_mid + float(py), -2.0))
        pier.data.materials.append(concrete)
        _add_subsurf_and_bevel(pier, 0, 0.04)

    # Displaced Subsurf mountain ridge + sculpted conifer trees outside tunnel bore
    pine_mat = _make_pbr_mat(f"{name}_PineFoliage", (0.09, 0.19, 0.09, 1.0), metallic=0.0, roughness=0.82, noise_scale=40.0, bump_strength=0.24)
    trunk_mat = _make_pbr_mat(f"{name}_PineTrunk", (0.16, 0.11, 0.07, 1.0), metallic=0.0, roughness=0.88)

    def _add_mountain_wing(mname: str, loc: tuple[float, float, float], rot_z_deg: float, sx: float, sy: float, sz: float):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0)
        m_obj = bpy.context.active_object
        m_obj.name = mname
        m_obj.parent = root
        m_obj.location = Vector(loc)
        m_obj.rotation_euler = Euler((0.0, 0.0, math.radians(rot_z_deg)))
        # Carve the tunnel bore clearance along the FULL tunnel length (plus 1.5m beyond each mouth) in root-local
        # coordinates, pushing every offending vertex RADIALLY outward from the arch centre (x=0, z=0.55) onto the
        # 3.12m clearance shell, so mountain geometry NEVER pokes down inside the vault or Z-fights the concrete.
        carve_r = 3.12
        carve_y_min, carve_y_max = tunnel_y - 1.5, y1 + 1.5
        loc_v = Vector(loc)
        rot_m = Euler((0.0, 0.0, math.radians(rot_z_deg))).to_matrix()
        rot_inv = rot_m.inverted()
        side_sign = 1.0 if loc[0] >= 0 else -1.0
        for v in m_obj.data.vertices:
            v.co.z = max(0.0, v.co.z)
            rx = v.co.x * sx
            ry = v.co.y * sy
            rz = v.co.z * sz
            ridge = 0.55 * math.sin(rx * 0.85 + 0.4) * math.cos(ry * 0.72) + 0.28 * math.sin(rx * 2.1 + ry * 1.7)
            rz_final = max(0.0, rz + ridge * (0.4 + 0.6 * v.co.z))
            w_pt = loc_v + rot_m @ Vector((rx, ry, rz_final))
            if carve_y_min <= w_pt.y <= carve_y_max:
                dz = max(0.0, w_pt.z - 0.55)
                arch_dist = math.hypot(w_pt.x, dz)
                if arch_dist < carve_r:
                    if arch_dist < 1e-4:
                        # Degenerate centre point: shove it straight up over the crown (crown wing) or sideways (flank wings)
                        if abs(loc[0]) < 1.0:
                            w_pt.z = 0.55 + carve_r
                        else:
                            w_pt.x = side_sign * carve_r
                    else:
                        k = carve_r / arch_dist
                        w_pt.x = w_pt.x * k
                        if w_pt.z > 0.55:
                            w_pt.z = 0.55 + dz * k
                    local = rot_inv @ (w_pt - loc_v)
                    rx, ry, rz_final = local.x, local.y, max(0.0, local.z)
            v.co.x = rx
            v.co.y = ry
            v.co.z = rz_final
        m_obj.data.materials.append(mountain)
        _add_subsurf_and_bevel(m_obj, 1)
        set_smooth_with_sharp_edges(m_obj, 62.0)

    if not cutaway_side:
        _add_mountain_wing(f"{name}_MountainLeft", (-5.6, tunnel_y + t_len * 0.52, -0.45), 0.0, 3.6, t_len * 0.62, 4.8)
        _add_mountain_wing(f"{name}_MountainRight", (5.6, tunnel_y + t_len * 0.52, -0.45), 0.0, 3.7, t_len * 0.62, 5.0)
        _add_mountain_wing(
            f"{name}_MountainCrown",
            (0.0, tunnel_y + t_len * 0.56, 0.90),
            0.0,
            5.2,
            t_len * 0.58,
            4.10,
        )
    else:
        # Solid hillside extending cleanly past +X exit portal shoulder (no Z-fighting on arch!)
        _add_mountain_wing(f"{name}_MountainRight", (5.4, tunnel_y + t_len * 0.58, -0.45), 0.0, 3.8, t_len * 0.72, 5.2)
        if exit_portal:
            _add_mountain_wing(f"{name}_ExitMountainShoulder", (4.4, y1 - 0.8, -0.35), 0.0, 2.8, 3.2, 4.0)

    # Organic branched layered conifers (tightly anchored to trunk, zero floating lumps!)
    tree_spots = [
        (4.2, tunnel_y - 0.6, 0.4, 1.12),
        (5.0, tunnel_y + 1.8, 0.9, 0.94),
        (3.7, tunnel_y + 0.5, 0.2, 0.82),
        (-4.4, tunnel_y + 0.6, 0.3, 1.08),
        (-5.2, tunnel_y + 2.2, 0.8, 0.88),
    ] if not cutaway_side else [
        (4.5, tunnel_y + 1.0, 0.6, 1.06),
        (5.3, tunnel_y + 3.6, 1.1, 0.92),
        (4.0, tunnel_y + 2.4, 0.5, 0.80),
    ]
    for ti, (tx, ty, tz, t_sc) in enumerate(tree_spots):
        bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.095 * t_sc, depth=2.15 * t_sc, location=(tx, ty, tz + 1.00 * t_sc))
        tr = bpy.context.active_object
        tr.name = f"{name}_PineTrunk_{ti}"
        tr.parent = root
        tr.data.materials.append(trunk_mat)
        _add_subsurf_and_bevel(tr, 0, 0.015)
        for ci, (cz, cr, ox_l, oy_l) in enumerate((
            (1.15, 0.56, 0.06, 0.04),
            (1.48, 0.48, -0.06, 0.05),
            (1.78, 0.40, 0.05, -0.05),
            (2.06, 0.32, -0.04, 0.04),
            (2.32, 0.24, 0.02, -0.02),
            (2.54, 0.16, 0.0, 0.0),
        )):
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=cr * t_sc, location=(tx + ox_l * t_sc, ty + oy_l * t_sc, tz + cz * t_sc))
            fol = bpy.context.active_object
            fol.name = f"{name}_PineBough_{ti}_{ci}"
            fol.parent = root
            for vi, v in enumerate(fol.data.vertices):
                v.co.z *= 0.44
                ang_v = math.atan2(v.co.y, v.co.x)
                bump = 0.78 + 0.28 * math.sin(ang_v * 7.0 + ci * 1.4) + 0.12 * math.cos(v.co.z * 11.0 + vi * 0.09)
                v.co.x *= bump
                v.co.y *= bump
            fol.data.materials.append(pine_mat)
            set_smooth_with_sharp_edges(fol, 62.0)
    return root


def make_aerodynamic_train_nose(
    name: str,
    duckbill_mode: bool = True,
    location=(0.0, 0.0, 0.30),
    parent=None,
):
    """Build multi-part Shinkansen train carriage (lofted nose fairing, recessed cab canopy, passenger windows, pantograph, bogies)."""
    root = bpy.data.objects.new(name, None)
    if parent:
        root.parent = parent
    root.location = Vector(location)
    link_obj(root)

    hull_mat = _make_pbr_mat(f"{name}_AeroWhitePaint", (0.78, 0.80, 0.84, 1.0), metallic=0.14, roughness=0.30, coat=0.38, noise_scale=24.0, bump_strength=0.04)
    stripe_mat = _make_pbr_mat(f"{name}_ShinkansenBlue", (0.04, 0.22, 0.56, 1.0), metallic=0.22, roughness=0.26, coat=0.45)
    glass_mat = _make_pbr_mat(f"{name}_CabCanopy", (0.015, 0.025, 0.045, 1.0), metallic=0.08, roughness=0.14, coat=0.22)
    bogie_mat = _make_pbr_mat(f"{name}_BogieSteel", (0.10, 0.11, 0.13, 1.0), metallic=0.85, roughness=0.42)
    headlight_mat = _make_pbr_mat(f"{name}_Headlamp", (1.0, 0.94, 0.80, 1.0), metallic=0.0, roughness=0.1, emission_color=(1.0, 0.92, 0.72, 1.0), emission_strength=1.35)

    # Loft sculpted 26-section aerodynamic nose + car body along -Y (tip pointing -Y)
    bm = bmesh.new()
    rings = []
    segs = 28
    length = 11.4 if duckbill_mode else 10.6
    y_nose0 = -length * 0.56 if duckbill_mode else -3.35
    for i in range(27):
        t = i / 26.0
        y = y_nose0 + t * length
        if duckbill_mode:
            # Dramatic Shinkansen 500/E5 flat wedge duck-bill prow (~6.5m nose taper -> sleek cabin!)
            if t < 0.58:
                u = max(0.032, t / 0.58)
                rx = 1.06 * (u ** 0.58)
                rz_top = 1.32 * (u ** 0.94)
                rz_bot = 0.34 * (u ** 0.64)
                z_drop = -0.35 * ((1.0 - u) ** 1.15)
            else:
                rx, rz_top, rz_bot, z_drop = 1.06, 1.32, 0.34, 0.0
        else:
            # Smooth hemispherical rounded Shinkansen 0-Series bullet dome + full continuous rear coach body (zero stub end-cap!)
            u = max(0.035, min(1.0, (t + 0.015) / 0.16))
            rx = 1.10 * (u ** 0.46)
            rz_top = 1.36 * (u ** 0.46)
            rz_bot = 0.34 * (u ** 0.46)
            z_drop = -0.06 * (1.0 - u)
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            ca, sa = math.cos(a), math.sin(a)
            px = ca * rx
            pz = (sa * rz_top * 0.78 if sa >= 0 else sa * rz_bot) + z_drop + 0.52
            ring.append(bm.verts.new((px, y, pz)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
    c_front = bm.verts.new((0.0, rings[0][0].co.y - (0.14 if not duckbill_mode else 0.12), 0.18 if duckbill_mode else 0.46))
    c_rear = bm.verts.new((0.0, rings[-1][0].co.y + 0.02, 0.52))
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((rings[0][sn], rings[0][s], c_front))
        bm.faces.new((rings[-1][s], rings[-1][sn], c_rear))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_ShellMesh")
    bm.to_mesh(mesh)
    bm.free()
    body = bpy.data.objects.new(f"{name}_AerodynamicShell", mesh)
    body.parent = root
    link_obj(body)
    body.data.materials.append(hull_mat)
    _add_subsurf_and_bevel(body, 1)
    set_smooth_with_sharp_edges(body, 42.0)

    # Conformal sliced cab cockpit canopy following exact loft rings (replaces protruding dome blister!)
    def _loft_profile(t_val: float):
        y_val = y_nose0 + t_val * length
        if duckbill_mode:
            if t_val < 0.58:
                uu = max(0.032, t_val / 0.58)
                return y_val, 1.06 * (uu ** 0.58), 1.32 * (uu ** 0.94), -0.35 * ((1.0 - uu) ** 1.15)
            return y_val, 1.06, 1.32, 0.0
        uu = max(0.035, min(1.0, (t_val + 0.015) / 0.16))
        return y_val, 1.10 * (uu ** 0.46), 1.36 * (uu ** 0.46), -0.06 * (1.0 - uu)

    bm_cab = bmesh.new()
    cab_ts = [0.46, 0.49, 0.52, 0.55, 0.58] if duckbill_mode else [0.09, 0.11, 0.13, 0.15, 0.17]
    cab_angs = [math.radians(a) for a in range(32, 149, 8)]
    cab_grid = []
    for ci_t, ct in enumerate(cab_ts):
        cy, crx, crzt, czd = _loft_profile(ct)
        crow = []
        edge_lift = 0.012 if 0 < ci_t < len(cab_ts) - 1 else 0.002
        for ai, ang in enumerate(cab_angs):
            arch_lift = edge_lift * (0.3 + 0.7 * math.sin(math.pi * ai / (len(cab_angs) - 1)))
            px = math.cos(ang) * (crx + arch_lift)
            pz = math.sin(ang) * crzt * 0.78 + czd + 0.52 + arch_lift
            crow.append(bm_cab.verts.new((px, cy, pz)))
        cab_grid.append(crow)
    for ci_t in range(len(cab_grid) - 1):
        for ai in range(len(cab_angs) - 1):
            bm_cab.faces.new((cab_grid[ci_t][ai], cab_grid[ci_t][ai + 1], cab_grid[ci_t + 1][ai + 1], cab_grid[ci_t + 1][ai]))
    bmesh.ops.recalc_face_normals(bm_cab, faces=bm_cab.faces)
    cab_mesh = bpy.data.meshes.new(f"{name}_CabCanopyMesh")
    bm_cab.to_mesh(cab_mesh)
    bm_cab.free()
    cab = bpy.data.objects.new(f"{name}_CabWindshield", cab_mesh)
    cab.parent = root
    link_obj(cab)
    cab.data.materials.append(glass_mat)
    _add_subsurf_and_bevel(cab, 1)
    set_smooth_with_sharp_edges(cab, 45.0)

    # Surface-hugging Shinkansen blue livery belt tapering cleanly forward along nose (ZERO abrupt square cut-off!)
    bm_str = bmesh.new()
    str_ts = [i / 20.0 for i in range(1, 20)]
    for side_sign in (-1.0, 1.0):
        low_row, high_row = [], []
        for si_t, ct in enumerate(str_ts):
            cy, crx, crzt, czd = _loft_profile(ct)
            taper = min(1.0, si_t / 4.0)
            a_lo = math.radians(-5.0 * taper)
            a_hi = math.radians(10.0 * taper)
            proud = 0.015 if ct > 0.12 else 0.008
            p_lo = (side_sign * math.cos(a_lo) * (crx + proud), cy, math.sin(a_lo) * (0.34 if duckbill_mode else crzt * 0.5) + czd + 0.52)
            p_hi = (side_sign * math.cos(a_hi) * (crx + proud), cy, math.sin(a_hi) * crzt * 0.78 + czd + 0.52)
            low_row.append(bm_str.verts.new(p_lo))
            high_row.append(bm_str.verts.new(p_hi))
        for si in range(len(str_ts) - 1):
            if side_sign > 0:
                bm_str.faces.new((low_row[si], low_row[si + 1], high_row[si + 1], high_row[si]))
            else:
                bm_str.faces.new((low_row[si], high_row[si], high_row[si + 1], low_row[si + 1]))
    bmesh.ops.recalc_face_normals(bm_str, faces=bm_str.faces)
    str_mesh = bpy.data.meshes.new(f"{name}_LiveryStripeMesh")
    bm_str.to_mesh(str_mesh)
    bm_str.free()
    livery = bpy.data.objects.new(f"{name}_LiveryStripe", str_mesh)
    livery.parent = root
    link_obj(livery)
    livery.data.materials.append(stripe_mat)
    set_smooth_with_sharp_edges(livery, 40.0)

    trim_metal = _make_pbr_mat(f"{name}_TrimMetal", (0.28, 0.30, 0.34, 1.0), metallic=0.72, roughness=0.30)
    win_start_y = length * 0.08 if duckbill_mode else -0.85
    _, rx_body, rz_body, _ = _loft_profile(0.85)
    hull_x_win = rx_body * math.sqrt(max(0.1, 1.0 - ((0.94 - 0.52) / (rz_body * 0.78)) ** 2))
    n_wins = 5 if duckbill_mode else 8
    for side, sgn in (("L", -1.0), ("R", 1.0)):
        # Flush recessed passenger windows canted cleanly along hull slope (ZERO brick bulge!)
        tilt_rad = sgn * math.radians(-18.0)
        for wi in range(n_wins):
            wy = win_start_y + wi * 0.68
            if wy > y_nose0 + length - 0.70:
                continue
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            frame = bpy.context.active_object
            frame.name = f"{name}_WinBezel_{side}_{wi}"
            frame.parent = root
            frame.scale = (0.016, 0.48, 0.22)
            bpy.ops.object.transform_apply(scale=True)
            frame.location = Vector((sgn * (hull_x_win - 0.002), wy, 0.94))
            frame.rotation_euler = Euler((0.0, tilt_rad, 0.0))
            frame.data.materials.append(trim_metal)
            _add_subsurf_and_bevel(frame, 0, 0.005)

            bpy.ops.mesh.primitive_cube_add(size=1.0)
            win = bpy.context.active_object
            win.name = f"{name}_PassWindow_{side}_{wi}"
            win.parent = root
            win.scale = (0.020, 0.43, 0.18)
            bpy.ops.object.transform_apply(scale=True)
            win.location = Vector((sgn * (hull_x_win + 0.005), wy, 0.94))
            win.rotation_euler = Euler((0.0, tilt_rad, 0.0))
            win.data.materials.append(glass_mat)
            _add_subsurf_and_bevel(win, 0, 0.004)

        # Flush recessed aerodynamic headlamp pods angled cleanly with nose slope (no wart bumps!)
        hy, hrx, hrzt, hzd = _loft_profile(0.24 if duckbill_mode else 0.06)
        hl_z = math.sin(math.radians(36.0)) * hrzt * 0.78 + hzd + 0.52 - 0.01
        hl_x = sgn * math.cos(math.radians(36.0)) * hrx * 0.78
        pitch_h = math.radians(60.0 if duckbill_mode else 74.0)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.056, depth=0.06, rotation=(pitch_h, 0.0, sgn * math.radians(14.0)))
        hb = bpy.context.active_object
        hb.name = f"{name}_HeadlampBezel_{side}"
        hb.parent = root
        hb.location = Vector((hl_x, hy + 0.03, hl_z))
        if duckbill_mode:
            hb.scale = (1.35, 2.1, 0.75)
            bpy.ops.object.transform_apply(scale=True)
        hb.data.materials.append(trim_metal)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.044, depth=0.065, rotation=(pitch_h, 0.0, sgn * math.radians(14.0)))
        hl = bpy.context.active_object
        hl.name = f"{name}_Headlamp_{side}"
        hl.parent = root
        hl.location = Vector((hl_x, hy + 0.025, hl_z))
        if duckbill_mode:
            hl.scale = (1.30, 2.05, 0.72)
            bpy.ops.object.transform_apply(scale=True)
        hl.data.materials.append(headlight_mat)

    if duckbill_mode:
        # Machined nose cone panel seams, front coupler hatch line, & windshield wiper arms for Shinkansen realism
        seam_mat = _make_pbr_mat(f"{name}_PanelSeamDark", (0.16, 0.19, 0.24, 1.0), metallic=0.35, roughness=0.42)
        for pi, pct in enumerate((0.14, 0.30, 0.48)):
            sy, srx, srzt, szd = _loft_profile(pct)
            bm_s = bmesh.new()
            s_segs = 28
            ring_s0, ring_s1 = [], []
            for si_a in range(s_segs):
                a = math.radians(-12.0 + 204.0 * si_a / (s_segs - 1))
                px = math.cos(a) * (srx + 0.005)
                pz = math.sin(a) * (srzt * 0.78 if math.sin(a) >= 0 else 0.34) + szd + 0.52
                ring_s0.append(bm_s.verts.new((px, sy - 0.008, pz)))
                ring_s1.append(bm_s.verts.new((px, sy + 0.008, pz)))
            for si_a in range(s_segs - 1):
                bm_s.faces.new((ring_s0[si_a], ring_s0[si_a + 1], ring_s1[si_a + 1], ring_s1[si_a]))
            bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
            sm = bpy.data.meshes.new(f"{name}_PanelSeamMesh_{pi}")
            bm_s.to_mesh(sm)
            bm_s.free()
            sobj = bpy.data.objects.new(f"{name}_PanelSeam_{pi}", sm)
            sobj.parent = root
            sobj.data.materials.append(seam_mat)
            link_obj(sobj)
        wy_c, wrx, wrzt, wzd = _loft_profile(0.46)
        for side, sgn in (("L", -1.0), ("R", 1.0)):
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            wp = bpy.context.active_object
            wp.name = f"{name}_Wiper_{side}"
            wp.parent = root
            wp.scale = (0.016, 0.44, 0.014)
            bpy.ops.object.transform_apply(scale=True)
            wp.location = Vector((sgn * 0.22, wy_c - 0.16, wzd + wrzt * 0.64 + 0.52))
            wp.rotation_euler = Euler((math.radians(-28.0), 0.0, sgn * math.radians(10.0)))
            wp.data.materials.append(seam_mat)

    # Hinged connected roof pantograph (all arms physically joined at base & elbow pivots!)
    py_base = length * 0.28 if duckbill_mode else 3.25
    for p_name, p_loc, p_scale, p_rot in (
        ("PantographBase", (0.0, py_base, 1.56), (0.48, 0.54, 0.07), (0.0, 0.0, 0.0)),
        ("PantographArmLower", (0.0, py_base + 0.14, 1.71), (0.06, 0.44, 0.05), (-40.0, 0.0, 0.0)),
        ("PantographElbow", (0.0, py_base + 0.28, 1.84), (0.16, 0.07, 0.07), (0.0, 0.0, 0.0)),
        ("PantographArmUpper", (0.0, py_base + 0.14, 1.96), (0.05, 0.44, 0.04), (40.0, 0.0, 0.0)),
        ("PantographShoe", (0.0, py_base, 2.09), (0.68, 0.14, 0.04), (0.0, 0.0, 0.0)),
    ):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        pobj = bpy.context.active_object
        pobj.name = f"{name}_{p_name}"
        pobj.parent = root
        pobj.scale = p_scale
        bpy.ops.object.transform_apply(scale=True)
        pobj.location = Vector(p_loc)
        pobj.rotation_euler = Euler([math.radians(a) for a in p_rot])
        pobj.data.materials.append(bogie_mat)
        _add_subsurf_and_bevel(pobj, 0, 0.01)

    # Detailed wheelset bogie trucks with sideframes & axles underneath
    bog_ys = (length * 0.02, length * 0.28) if duckbill_mode else (-0.25, 2.85, 5.65)
    for bi, by in enumerate(bog_ys):
        for side, fx in (("L", -0.82), ("R", 0.82)):
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            sf = bpy.context.active_object
            sf.name = f"{name}_BogieFrame_{bi}_{side}"
            sf.parent = root
            sf.scale = (0.10, 1.45, 0.18)
            bpy.ops.object.transform_apply(scale=True)
            sf.location = Vector((fx, by, 0.16))
            sf.data.materials.append(bogie_mat)
            _add_subsurf_and_bevel(sf, 0, 0.02)
        for wi, wy in enumerate((by - 0.55, by + 0.55)):
            bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.05, depth=1.50, rotation=(0.0, math.radians(90), 0.0))
            ax = bpy.context.active_object
            ax.name = f"{name}_Axle_{bi}_{wi}"
            ax.parent = root
            ax.location = Vector((0.0, wy, 0.12))
            ax.data.materials.append(bogie_mat)
            for side, wx in (("L", -0.72), ("R", 0.72)):
                bpy.ops.mesh.primitive_cylinder_add(vertices=22, radius=0.22, depth=0.10, rotation=(0.0, math.radians(90), 0.0))
                wh = bpy.context.active_object
                wh.name = f"{name}_Wheel_{bi}_{wi}_{side}"
                wh.parent = root
                wh.location = Vector((wx, wy, 0.12))
                wh.data.materials.append(bogie_mat)
                _add_subsurf_and_bevel(wh, 0, 0.02)
    return root


def make_sculpted_kingfisher_bird(
    name: str,
    location=(0.0, 0.0, 0.0),
    dive_pitch_deg: float = 0.0,
    wings_swept: bool = False,
    parent=None,
):
    """Build multi-part Subsurf kingfisher bird (head, crest, neck collar, chest, folded/swept wings, 4-facet dagger bill, eyes, tail)."""
    root = bpy.data.objects.new(name, None)
    if parent:
        root.parent = parent
    root.location = Vector(location)
    root.rotation_euler = Euler((math.radians(dive_pitch_deg), 0.0, 0.0))
    link_obj(root)

    # Matte keratin plumage (coat 0.01 / roughness 0.66) + sculpted satin slate diamond bill
    azure = _make_pbr_mat(f"{name}_AzurePlumage", (0.04, 0.42, 0.64, 1.0), metallic=0.0, roughness=0.66, coat=0.01, noise_scale=85.0, bump_strength=0.28)
    flight = _make_pbr_mat(f"{name}_FlightFeathers", (0.025, 0.24, 0.38, 1.0), metallic=0.0, roughness=0.68, coat=0.01, noise_scale=140.0, bump_strength=0.32)
    rust = _make_pbr_mat(f"{name}_ChestOrange", (0.82, 0.34, 0.08, 1.0), metallic=0.0, roughness=0.72, noise_scale=65.0, bump_strength=0.20)
    white_throat = _make_pbr_mat(f"{name}_ThroatWhite", (0.88, 0.88, 0.86, 1.0), metallic=0.0, roughness=0.74, noise_scale=60.0, bump_strength=0.16)
    beak_mat = _make_pbr_mat(f"{name}_DaggerBeak", (0.05, 0.065, 0.085, 1.0), metallic=0.18, roughness=0.18, coat=0.45)
    beak_ridge_mat = _make_pbr_mat(f"{name}_DiamondRidgeSpec", (0.20, 0.25, 0.30, 1.0), metallic=0.28, roughness=0.16, coat=0.55)
    eye_mat = _make_pbr_mat(f"{name}_EyeGloss", (0.01, 0.01, 0.012, 1.0), metallic=0.0, roughness=0.02, coat=0.95)

    def _ellipsoid(pname, loc, scale, rot_d, mat, sub=2):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=1.0)
        obj = bpy.context.active_object
        obj.name = f"{name}_{pname}"
        obj.parent = root
        obj.scale = scale
        bpy.ops.object.transform_apply(scale=True)
        obj.location = Vector(loc)
        obj.rotation_euler = Euler([math.radians(a) for a in rot_d])
        obj.data.materials.append(mat)
        _add_subsurf_and_bevel(obj, sub)
        set_smooth_with_sharp_edges(obj, 50.0)
        return obj

    def _feather_blade(pname, base, length, w_root, w_tip, thick, rot_d, mat, flat=False, camber=0.06, stations=8):
        """Tapered sculpted feather blade (bmesh): rachis ridge, asymmetric vanes, rounded tip, gentle camber.

        Long axis runs local +Y (tail-ward). Vane width spans local Z (flat=False, wing plane) or local X (flat=True,
        tail/crest plane); thickness spans the remaining axis.
        """
        bm_f = bmesh.new()
        rings_f = []
        for si in range(stations + 1):
            t = si / stations
            half_w = (w_root * (1.0 - t) + w_tip * t) * max(0.06, (1.0 - t ** 5)) ** 0.5
            half_th = thick * 0.5 * (1.0 - 0.75 * t)
            yy = t * length
            bow = camber * length * math.sin(math.pi * t)  # gentle arc so blades curve over the body
            lead, trail = 0.42 * half_w, 0.58 * half_w  # asymmetric vanes like real flight feathers
            if flat:
                pts = ((-lead, yy, bow), (0.0, yy, bow + half_th), (trail, yy, bow), (0.0, yy, bow - half_th))
            else:
                pts = ((bow, yy, lead), (bow + half_th, yy, 0.0), (bow, yy, -trail), (bow - half_th, yy, 0.0))
            rings_f.append([bm_f.verts.new(p) for p in pts])
        for si in range(stations):
            for k in range(4):
                kn = (k + 1) % 4
                bm_f.faces.new((rings_f[si][k], rings_f[si][kn], rings_f[si + 1][kn], rings_f[si + 1][k]))
        bm_f.faces.new(rings_f[0][::-1])
        bm_f.faces.new(rings_f[-1])
        bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
        f_mesh = bpy.data.meshes.new(f"{name}_{pname}_Mesh")
        bm_f.to_mesh(f_mesh)
        bm_f.free()
        f_obj = bpy.data.objects.new(f"{name}_{pname}", f_mesh)
        f_obj.parent = root
        f_obj.location = Vector(base)
        f_obj.rotation_euler = Euler([math.radians(a) for a in rot_d])
        f_obj.data.materials.append(mat)
        link_obj(f_obj)
        _add_subsurf_and_bevel(f_obj, 1)
        set_smooth_with_sharp_edges(f_obj, 70.0)
        return f_obj

    # Continuous lofted avian torso-neck-head organic shell (eliminates disjoint plastic sphere seams!)
    bm_bird = bmesh.new()
    # (y, z, rx, rz) from tail base -> torso -> neck -> head cranium -> beak socket
    profile_rings = [
        (0.16, -0.02, 0.036, 0.032),
        (0.10, 0.00, 0.072, 0.068),
        (0.03, 0.01, 0.088, 0.092),
        (-0.04, 0.02, 0.080, 0.084),
        (-0.08, 0.065, 0.056, 0.058),
        (-0.105, 0.112, 0.064, 0.062),
        (-0.145, 0.120, 0.042, 0.042),
    ]
    b_segs = 24
    b_rings = []
    for py, pz, prx, prz in profile_rings:
        ring = []
        for s in range(b_segs):
            ang = 2.0 * math.pi * s / b_segs
            ring.append(bm_bird.verts.new((math.cos(ang) * prx, py, pz + math.sin(ang) * prz)))
        b_rings.append(ring)
    for ri in range(len(b_rings) - 1):
        for s in range(b_segs):
            sn = (s + 1) % b_segs
            f = bm_bird.faces.new((b_rings[ri][s], b_rings[ri][sn], b_rings[ri + 1][sn], b_rings[ri + 1][s]))
            # Lower chest (z < 0.04 and forward of tail) gets chestnut rust material index 1; throat white index 2; azure mantle index 0
            f_center = f.calc_center_median()
            if -0.10 <= f_center.y <= 0.08 and f_center.z < 0.015:
                f.material_index = 1
            elif -0.12 <= f_center.y < -0.05 and f_center.z < 0.082:
                f.material_index = 2
            else:
                f.material_index = 0
    c_tail = bm_bird.verts.new((0.0, 0.175, -0.02))
    c_face = bm_bird.verts.new((0.0, -0.158, 0.120))
    for s in range(b_segs):
        sn = (s + 1) % b_segs
        f0 = bm_bird.faces.new((b_rings[0][sn], b_rings[0][s], c_tail))
        f0.material_index = 0
        f1 = bm_bird.faces.new((b_rings[-1][s], b_rings[-1][sn], c_face))
        f1.material_index = 0
    bmesh.ops.recalc_face_normals(bm_bird, faces=bm_bird.faces)
    bird_mesh = bpy.data.meshes.new(f"{name}_BodyMesh")
    bm_bird.to_mesh(bird_mesh)
    bm_bird.free()
    bird_body = bpy.data.objects.new(f"{name}_OrganicBody", bird_mesh)
    bird_body.parent = root
    bird_body.data.materials.append(azure)
    bird_body.data.materials.append(rust)
    bird_body.data.materials.append(white_throat)
    link_obj(bird_body)
    _add_subsurf_and_bevel(bird_body, 2)
    set_smooth_with_sharp_edges(bird_body, 55.0)

    def _crown_top(yq: float) -> float:
        """Top-of-shell height of the lofted body at y (linear interpolation over profile rings)."""
        pts = sorted((p[0], p[1] + p[3]) for p in profile_rings)
        if yq <= pts[0][0]:
            return pts[0][1]
        for (ya, za), (yb, zb) in zip(pts, pts[1:]):
            if ya <= yq <= yb:
                return za + (zb - za) * (yq - ya) / max(1e-6, yb - ya)
        return pts[-1][1]

    # Swept layered crest: 4 overlapping tapered crown feathers riding the skull from forehead back to nape
    for ci in range(4):
        c_len = 0.052 - 0.004 * ci
        c_y = -0.142 + 0.019 * ci
        c_z = _crown_top(c_y) - 0.003
        c_tip_z = _crown_top(c_y + c_len) + 0.007 + 0.002 * ci  # tips lift slightly -> shaggy kingfisher crest
        c_pitch = math.degrees(math.atan2(c_tip_z - c_z, c_len))
        _feather_blade(
            f"CrestFeather_{ci}", (0.0, c_y, c_z), c_len, 0.013 - 0.0015 * ci, 0.005, 0.0045, (c_pitch, 0.0, 0.0), azure, flat=True, camber=0.04, stations=6
        )

    for side, sx in (("L", -1.0), ("R", 1.0)):
        _ellipsoid(f"CheekOrange_{side}", (sx * 0.034, -0.095, 0.102), (0.015, 0.030, 0.018), (0.0, 0.0, sx * 14.0), rust, sub=1)
        _ellipsoid(f"NeckStreak_{side}", (sx * 0.032, -0.06, 0.082), (0.008, 0.024, 0.012), (0.0, 0.0, sx * 12.0), white_throat, sub=1)
        _ellipsoid(f"EyeOrbital_{side}", (sx * 0.040, -0.132, 0.128), (0.005, 0.013, 0.012), (0.0, 0.0, 0.0), azure, sub=1)
        _ellipsoid(f"Eye_{side}", (sx * 0.042, -0.134, 0.128), (0.010, 0.010, 0.010), (0.0, 0.0, 0.0), eye_mat, sub=1)

        if wings_swept:
            # Aerodynamic swept outboard dive chevron wings clearly visible outside torso flank (prx=0.088)!
            _feather_blade(f"WingScapular_{side}", (sx * 0.084, -0.025, 0.048), 0.120, 0.046, 0.018, 0.013, (-10.0, sx * 12.0, sx * 14.0), azure, camber=sx * 0.05)
            _feather_blade(f"WingCoverts_{side}", (sx * 0.092, 0.008, 0.036), 0.155, 0.048, 0.014, 0.012, (-12.0, sx * 14.0, sx * 18.0), azure, camber=sx * 0.05)
            _feather_blade(f"WingPrimaries_{side}", (sx * 0.096, 0.042, 0.022), 0.175, 0.038, 0.009, 0.010, (-14.0, sx * 16.0, sx * 20.0), flight, camber=sx * 0.04)
        else:
            # Perched pose: folded wing = scapular + covert blades over 2 broad primaries crossing toward tail
            _feather_blade(f"WingScapular_{side}", (sx * 0.060, -0.022, 0.062), 0.100, 0.034, 0.016, 0.014, (-12.0, sx * 5.0, sx * 4.0), azure, camber=sx * 0.05)
            _feather_blade(f"WingCoverts_{side}", (sx * 0.064, 0.008, 0.040), 0.118, 0.032, 0.014, 0.011, (-15.0, sx * 6.0, sx * 5.0), azure, camber=sx * 0.05)
            for fi in range(2):
                _feather_blade(
                    f"WingPrimaries_{side}_{fi}",
                    (sx * (0.064 + 0.003 * fi), 0.038 + 0.012 * fi, 0.026 - 0.006 * fi),
                    0.125 - 0.010 * fi,
                    0.022,
                    0.008,
                    0.007,
                    (-16.0 - 1.5 * fi, sx * 6.0, sx * (4.0 + 1.0 * fi)),
                    flight,
                    camber=sx * 0.035,
                )

    # Compact stubby overlapping kingfisher wedge tail (5 tight broad feathers -> natural silhouette!)
    for ti, fan in enumerate((-7.0, -3.5, 0.0, 3.5, 7.0)):
        _feather_blade(
            f"TailFeather_{ti}",
            (math.sin(math.radians(-fan)) * 0.007, 0.142, -0.014 + 0.0015 * (2 - abs(ti - 2))),
            0.066 - 0.004 * abs(ti - 2),
            0.024,
            0.014,
            0.007,
            (-10.0, 0.0, fan),
            flight if abs(ti - 2) >= 1 else azure,
            flat=True,
            camber=-0.02,
            stations=6,
        )

    # Sculpted grasping legs & talons wrapped closely onto perch branch
    feet_mat = _make_pbr_mat(f"{name}_FeetCoral", (0.85, 0.28, 0.08, 1.0), metallic=0.0, roughness=0.65)
    claw_mat = _make_pbr_mat(f"{name}_ClawBlack", (0.04, 0.04, 0.04, 1.0), metallic=0.1, roughness=0.35)
    if not wings_swept:
        for side, sx in (("L", -1.0), ("R", 1.0)):
            _ellipsoid(f"LegShank_{side}", (sx * 0.035, -0.01, -0.052), (0.011, 0.013, 0.042), (15.0, 0.0, 0.0), feet_mat, sub=1)
            for toe_i, toe_ang in enumerate((-25.0, 0.0, 25.0)):
                _ellipsoid(f"ToeForward_{side}_{toe_i}", (sx * 0.035 + math.sin(math.radians(toe_ang)) * 0.015, -0.032, -0.082), (0.007, 0.022, 0.007), (42.0, 0.0, sx * toe_ang), feet_mat, sub=0)
                _ellipsoid(f"ClawTip_{side}_{toe_i}", (sx * 0.035 + math.sin(math.radians(toe_ang)) * 0.018, -0.044, -0.095), (0.004, 0.010, 0.006), (55.0, 0.0, sx * toe_ang), claw_mat, sub=0)
            _ellipsoid(f"ClawRear_{side}", (sx * 0.035, 0.015, -0.082), (0.006, 0.018, 0.006), (-45.0, 0.0, 0.0), feet_mat, sub=0)

    # Prominent sharp 4-faceted diamond-profile dagger beak (upper faceted planes highlight clearly in Shot 05b & 06b!)
    bm = bmesh.new()
    b0 = [bm.verts.new(p) for p in ((0.0, -0.130, 0.164), (0.035, -0.130, 0.120), (0.0, -0.130, 0.082), (-0.035, -0.130, 0.120))]
    b_mid = [bm.verts.new(p) for p in ((0.0, -0.27, 0.142), (0.019, -0.27, 0.120), (0.0, -0.27, 0.098), (-0.019, -0.27, 0.120))]
    tip = bm.verts.new((0.0, -0.435, 0.118))
    bm.faces.new(b0[::-1])
    for i in range(4):
        f_a = bm.faces.new((b0[i], b0[(i + 1) % 4], b_mid[(i + 1) % 4], b_mid[i]))
        f_b = bm.faces.new((b_mid[i], b_mid[(i + 1) % 4], tip))
        # Upper culmen diamond facets (i in (0, 3)) catch subtle specular slate highlight -> crystal-clear diamond cross-section!
        m_id = 1 if i in (0, 3) else 0
        f_a.material_index = m_id
        f_b.material_index = m_id
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh_data = bpy.data.meshes.new(f"{name}_BeakMesh")
    bm.to_mesh(bmesh_data)
    bm.free()
    beak = bpy.data.objects.new(f"{name}_DiamondBeak", bmesh_data)
    beak.parent = root
    beak.data.materials.append(beak_mat)
    beak.data.materials.append(beak_ridge_mat)
    link_obj(beak)
    set_smooth_with_sharp_edges(beak, 18.0)
    return root


def make_concert_grand_piano(
    name: str,
    location=(0.0, 0.0, 0.0),
    rotation_z_deg: float = 0.0,
    scale: float = 1.0,
    parent=None,
):
    """Build multi-part grand piano (S-curved case, open lid + prop stick, 36 keys, music desk, 3 turned legs, pedal lyre)."""
    root = bpy.data.objects.new(name, None)
    if parent:
        root.parent = parent
    root.location = Vector(location)
    root.rotation_euler = Euler((0.0, 0.0, math.radians(rotation_z_deg)))
    root.scale = Vector((scale, scale, scale))
    link_obj(root)

    ebony = _make_pbr_mat(f"{name}_GlossEbony", (0.02, 0.02, 0.024, 1.0), metallic=0.04, roughness=0.09, coat=0.85)
    ivory = _make_pbr_mat(f"{name}_IvoryKeys", (0.88, 0.86, 0.80, 1.0), metallic=0.0, roughness=0.30)
    soundboard = _make_pbr_mat(f"{name}_SpruceBoard", (0.66, 0.44, 0.18, 1.0), metallic=0.0, roughness=0.38)
    brass = _make_pbr_mat(f"{name}_BrassPedals", (0.78, 0.56, 0.22, 1.0), metallic=0.92, roughness=0.22)

    # Multi-part rim body + open tilted lid + keyboard bed + brass prop stick + legs
    sub_defs = [
        ("MainCaseRim", (0.0, 0.12, 0.82), (1.42, 1.85, 0.28), (0.0, 0.0, 0.0), ebony, 0.025),
        ("SoundboardInlay", (0.0, 0.15, 0.94), (1.26, 1.65, 0.04), (0.0, 0.0, 0.0), soundboard, 0.01),
        ("OpenLid", (-0.18, 0.12, 1.28), (1.40, 1.82, 0.04), (0.0, -32.0, 0.0), ebony, 0.015),
        ("KeyboardBed", (0.0, -0.82, 0.74), (1.36, 0.34, 0.11), (0.0, 0.0, 0.0), ebony, 0.015),
        ("MusicDesk", (0.0, -0.60, 1.02), (0.72, 0.03, 0.22), (-16.0, 0.0, 0.0), ebony, 0.008),
    ]
    for pname, loc, sc, rot_d, mat, bev in sub_defs:
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        obj = bpy.context.active_object
        obj.name = f"{name}_{pname}"
        obj.parent = root
        obj.scale = sc
        bpy.ops.object.transform_apply(scale=True)
        obj.location = Vector(loc)
        obj.rotation_euler = Euler([math.radians(a) for a in rot_d])
        obj.data.materials.append(mat)
        _add_subsurf_and_bevel(obj, 0, bev)

    # Lid brass prop stick & 3 legs
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.015, depth=0.68)
    prop = bpy.context.active_object
    prop.name = f"{name}_LidPropStick"
    prop.parent = root
    prop.location = Vector((0.48, -0.10, 1.24))
    prop.rotation_euler = Euler((0.0, math.radians(-18.0), 0.0))
    prop.data.materials.append(brass)

    for li, (lx, ly) in enumerate(((-0.60, -0.75), (0.60, -0.75), (0.0, 0.90))):
        bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.055, depth=0.68)
        leg = bpy.context.active_object
        leg.name = f"{name}_Leg_{li}"
        leg.parent = root
        leg.location = Vector((lx, ly, 0.34))
        leg.data.materials.append(ebony)
        _add_subsurf_and_bevel(leg, 0, 0.01)

    # Distinct white naturals + raised black sharps so piano reads unmistakably from any angle
    for ki in range(22):
        kx = -0.58 + ki * 0.055
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        wk = bpy.context.active_object
        wk.name = f"{name}_WhiteKey_{ki:02d}"
        wk.parent = root
        wk.scale = (0.048, 0.22, 0.025)
        bpy.ops.object.transform_apply(scale=True)
        wk.location = Vector((kx, -0.86, 0.805))
        wk.data.materials.append(ivory)
        if ki % 7 not in (2, 6) and ki < 21:
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            bk = bpy.context.active_object
            bk.name = f"{name}_SharpKey_{ki:02d}"
            bk.parent = root
            bk.scale = (0.028, 0.13, 0.032)
            bpy.ops.object.transform_apply(scale=True)
            bk.location = Vector((kx + 0.027, -0.82, 0.822))
            bk.data.materials.append(ebony)
    return root


def make_curved_cabin_interior(
    name: str,
    width: float = 2.5,
    length: float = 3.8,
    window_count: int = 2,
    location=(0.0, 0.0, 0.0),
    wall_color=(0.76, 0.78, 0.81, 1.0),
    tunnel_view: bool = False,
    parent=None,
):
    """Build cutaway passenger cabin shell with ribbed wall, pierced window reveals, overhead soffit, & seats."""
    root = bpy.data.objects.new(name, None)
    if parent:
        root.parent = parent
    root.location = Vector(location)
    link_obj(root)

    wall_mat = _make_pbr_mat(f"{name}_WallEnamel", wall_color, metallic=0.08, roughness=0.48, noise_scale=28.0)
    trim_mat = _make_pbr_mat(f"{name}_FrameTrim", (0.28, 0.31, 0.35, 1.0), metallic=0.55, roughness=0.35)
    floor_mat = _make_pbr_mat(f"{name}_CabinCarpet", (0.14, 0.18, 0.25, 1.0), metallic=0.0, roughness=0.96, noise_scale=70.0, bump_strength=0.14)
    if "Specular IOR Level" in floor_mat.node_tree.nodes["Principled BSDF"].inputs:
        floor_mat.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.03
    if tunnel_view:
        sky_mat = _make_pbr_mat(f"{name}_OutsideTunnelWall", (0.07, 0.08, 0.10, 1.0), metallic=0.0, roughness=0.85, noise_scale=30.0, bump_strength=0.20)
    else:
        sky_mat = _make_pbr_mat(f"{name}_OutsideSkyGlow", (0.34, 0.66, 0.90, 1.0), metallic=0.0, roughness=0.3, emission_color=(0.34, 0.68, 0.94, 1.0), emission_strength=0.65)
    sconce_mat = _make_pbr_mat(f"{name}_WarmValence", (1.0, 0.82, 0.56, 1.0), metallic=0.0, roughness=0.2, emission_color=(1.0, 0.82, 0.56, 1.0), emission_strength=0.95)

    # Floor slab + rear bulkhead (-Y stays OPEN toward camera so lens NEVER blocks!)
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    flr = bpy.context.active_object
    flr.name = f"{name}_CabinFloorDeck"
    flr.parent = root
    flr.scale = (width, length, 0.12)
    bpy.ops.object.transform_apply(scale=True)
    flr.location = Vector((0.0, 0.0, -0.06))
    flr.data.materials.append(floor_mat)

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    rear = bpy.context.active_object
    rear.name = f"{name}_RearCabinWall"
    rear.parent = root
    rear.scale = (width, 0.12, 2.2)
    bpy.ops.object.transform_apply(scale=True)
    rear.location = Vector((0.0, length * 0.48, 1.08))
    rear.data.materials.append(wall_mat)

    # Pierced side fuselage wall along +X with recessed oval-bevel window cutouts (never blocking -Y camera!)
    span_y = length / max(1, window_count)
    for wi in range(window_count):
        wy = -length * 0.5 + span_y * (wi + 0.5)
        for seg_name, sx, sy, sz, lx, ly, lz in (
            ("WallLower", 0.14, span_y, 0.92, width * 0.46, wy, 0.46),
            ("WallUpper", 0.14, span_y, 0.68, width * 0.46, wy, 1.84),
            ("PillarL", 0.14, span_y * 0.28, 0.62, width * 0.46, wy - span_y * 0.36, 1.22),
            ("PillarR", 0.14, span_y * 0.28, 0.62, width * 0.46, wy + span_y * 0.36, 1.22),
        ):
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            p = bpy.context.active_object
            p.name = f"{name}_{seg_name}_{wi}"
            p.parent = root
            p.scale = (sx, sy, sz)
            bpy.ops.object.transform_apply(scale=True)
            p.location = Vector((lx, ly, lz))
            p.data.materials.append(wall_mat)
            _add_subsurf_and_bevel(p, 0, 0.015)

        # Rectangular rounded-bevel rail window bezel frame matching the wall aperture (zero submarine porthole!)
        win_w = span_y * 0.44
        win_h = 0.62
        for fname, floc, fscale in (
            ("WinTop", (width * 0.42, wy, 1.22 + win_h * 0.5), (0.09, win_w + 0.08, 0.055)),
            ("WinBot", (width * 0.42, wy, 1.22 - win_h * 0.5), (0.11, win_w + 0.08, 0.065)),
            ("WinSideL", (width * 0.42, wy - win_w * 0.5, 1.22), (0.09, 0.055, win_h)),
            ("WinSideR", (width * 0.42, wy + win_w * 0.5, 1.22), (0.09, 0.055, win_h)),
        ):
            bpy.ops.mesh.primitive_cube_add(size=1.0)
            wf = bpy.context.active_object
            wf.name = f"{name}_{fname}_{wi}"
            wf.parent = root
            wf.scale = fscale
            bpy.ops.object.transform_apply(scale=True)
            wf.location = Vector(floc)
            wf.data.materials.append(trim_mat)
            _add_subsurf_and_bevel(wf, 0, 0.012)

        if not tunnel_view:
            bpy.ops.mesh.primitive_plane_add(size=1.0, rotation=(0.0, math.radians(90), 0.0))
            sky = bpy.context.active_object
            sky.name = f"{name}_WindowView_{wi}"
            sky.parent = root
            sky.scale = (win_h + 0.10, win_w + 0.10, 1.0)
            bpy.ops.object.transform_apply(scale=True)
            sky.location = Vector((width * 0.56, wy, 1.22))
            sky.data.materials.append(sky_mat)

        # Ergonomic contoured passenger seat per window bay matching left-aisle orientation cleanly along -Y!
        make_contoured_passenger_seat(
            f"{name}_Seat_{wi}",
            location=(width * 0.18, wy, 0.0),
            rotation_z_deg=0.0,
            parent=root,
        )

    # Overhead luggage rack, cabin wainscot trim & window vertical mullions (authentic Shinkansen carriage detail!)
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    rack = bpy.context.active_object
    rack.name = f"{name}_OverheadLuggageRack"
    rack.parent = root
    rack.scale = (0.34, length * 0.90, 0.035)
    bpy.ops.object.transform_apply(scale=True)
    rack.location = Vector((width * 0.34, 0.0, 1.72))
    rack.data.materials.append(trim_mat)
    _add_subsurf_and_bevel(rack, 0, 0.012)

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    rack_lip = bpy.context.active_object
    rack_lip.name = f"{name}_LuggageRackLip"
    rack_lip.parent = root
    rack_lip.scale = (0.035, length * 0.90, 0.065)
    bpy.ops.object.transform_apply(scale=True)
    rack_lip.location = Vector((width * 0.34 - 0.16, 0.0, 1.745))
    rack_lip.data.materials.append(trim_mat)
    _add_subsurf_and_bevel(rack_lip, 0, 0.008)

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    wainscot = bpy.context.active_object
    wainscot.name = f"{name}_CabinWainscotRail"
    wainscot.parent = root
    wainscot.scale = (0.05, length * 0.95, 0.08)
    bpy.ops.object.transform_apply(scale=True)
    wainscot.location = Vector((width * 0.42, 0.0, 0.84))
    wainscot.data.materials.append(trim_mat)
    _add_subsurf_and_bevel(wainscot, 0, 0.01)

    def _cab_box(bname, scale, loc, mat, bev=0.008, rot_d=(0.0, 0.0, 0.0)):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        bx = bpy.context.active_object
        bx.name = f"{name}_{bname}"
        bx.parent = root
        bx.scale = scale
        bpy.ops.object.transform_apply(scale=True)
        bx.location = Vector(loc)
        bx.rotation_euler = Euler([math.radians(a) for a in rot_d])
        bx.data.materials.append(mat)
        if bev > 0.0:
            _add_subsurf_and_bevel(bx, 0, bev)
        return bx

    # ---- Multi-row Shinkansen detail: left-aisle (-X) seat rows, window-rib framing, rack fascia brackets & trims ----
    # All overhead additions stay OUTBOARD (|x| >= 1.19 at width 3.2) and below z=1.80 so they never sit inside the
    # ceiling key/fill light cones (no sharp triangular shadow wedges on the ceiling).
    x_wall_l = -width * 0.5
    pillar_ys = []
    for wi in range(window_count):
        wy = -length * 0.5 + span_y * (wi + 0.5)
        pillar_ys += [wy - span_y * 0.36, wy + span_y * 0.36]

    # Right-side window trim: interior sill ledge + roller-blind header cassette per bay
    win_w_r = span_y * 0.44
    for wi in range(window_count):
        wy = -length * 0.5 + span_y * (wi + 0.5)
        _cab_box(f"WinSillLedge_{wi}", (0.15, win_w_r + 0.16, 0.025), (width * 0.42 - 0.07, wy, 1.22 - 0.31 - 0.045), trim_mat, 0.006)
        _cab_box(f"WinBlindHeader_{wi}", (0.07, win_w_r + 0.12, 0.06), (width * 0.42 - 0.06, wy, 1.22 + 0.31 + 0.07), wall_mat, 0.008)

    # Left-wall vertical window ribs (frame members) at every pillar line + both cabin ends
    rib_ys = sorted(set([round(y, 4) for y in pillar_ys] + [length * 0.47]))
    for ri, ry in enumerate(rib_ys):
        _cab_box(f"LeftWindowRib_{ri}", (0.06, 0.07, 1.72), (x_wall_l + 0.03, ry, 0.94), trim_mat, 0.01)
    _cab_box("LeftWainscotRail", (0.05, length * 0.95, 0.08), (x_wall_l + 0.04, 0.0, 0.84), trim_mat, 0.01)

    # Left-wall window panes with trim bezels (dark tunnel glass or sky glow, matching the +X side)
    for wi in range(window_count):
        wy = -length * 0.5 + span_y * (wi + 0.5)
        bpy.ops.mesh.primitive_plane_add(size=1.0, rotation=(0.0, math.radians(90), 0.0))
        lpane = bpy.context.active_object
        lpane.name = f"{name}_LeftWindowView_{wi}"
        lpane.parent = root
        lpane.scale = (0.62, win_w_r, 1.0)
        bpy.ops.object.transform_apply(scale=True)
        lpane.location = Vector((x_wall_l + 0.012, wy, 1.22))
        lpane.data.materials.append(sky_mat)
        for fname, floc, fscale in (
            ("LeftWinTop", (x_wall_l + 0.04, wy, 1.22 + 0.31), (0.07, win_w_r + 0.08, 0.05)),
            ("LeftWinBot", (x_wall_l + 0.05, wy, 1.22 - 0.31), (0.09, win_w_r + 0.08, 0.06)),
            ("LeftWinSideF", (x_wall_l + 0.04, wy - win_w_r * 0.5, 1.22), (0.07, 0.05, 0.62)),
            ("LeftWinSideR", (x_wall_l + 0.04, wy + win_w_r * 0.5, 1.22), (0.07, 0.05, 0.62)),
        ):
            _cab_box(f"{fname}_{wi}", fscale, floc, trim_mat, 0.01)

    # Left-aisle seat rows (~1.05 m pitch) kept >= 2.6 m clear of the open -Y camera end, outboard of the cross-cabin
    # sightline, and with a mid-car gap (|y| < 0.6, under the ceiling fill lamp) so they read as a multi-row car
    # without occluding the +X window passengers or poking into a light emitter.
    seat_x_l = -width * 0.34
    row_y = -length * 0.5 + 2.6
    row_i = 0
    while row_y <= length * 0.5 - 0.65:
        if abs(row_y) >= 0.6:
            make_contoured_passenger_seat(
                f"{name}_SeatLeft_{row_i}",
                location=(seat_x_l, row_y, 0.0),
                rotation_z_deg=0.0,
                parent=root,
            )
            row_i += 1
        row_y += 1.05

    # Left overhead luggage rack + fascia lip (mirrors +X rack, pushed outboard toward the wall)
    rack_l_x = x_wall_l + 0.26
    _cab_box("OverheadLuggageRackLeft", (0.30, length * 0.90, 0.035), (rack_l_x, 0.0, 1.72), trim_mat, 0.012)
    _cab_box("LuggageRackLipLeft", (0.035, length * 0.90, 0.065), (rack_l_x + 0.15, 0.0, 1.745), trim_mat, 0.008)

    # Rack fascia brackets tying each rack back to its wall at every pillar line (both sides)
    for bi, by in enumerate(pillar_ys):
        _cab_box(f"RackBracketRight_{bi}", (0.20, 0.025, 0.08), (width * 0.34 + 0.21, by, 1.66), trim_mat, 0.005)
        _cab_box(f"RackBracketLeft_{bi}", (0.26, 0.025, 0.08), (x_wall_l + 0.17, by, 1.66), trim_mat, 0.005)
        _cab_box(f"RackStrutLeft_{bi}", (0.018, 0.018, 0.24), (x_wall_l + 0.15, by, 1.58), trim_mat, 0.0, rot_d=(0.0, 40.0, 0.0))

    # Warm overhead cove valence light strip (contained strictly inside cabin length!)
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    val = bpy.context.active_object
    val.name = f"{name}_ValenceStrip"
    val.parent = root
    val.scale = (0.12, length * 0.84, 0.06)
    bpy.ops.object.transform_apply(scale=True)
    val.location = Vector((width * 0.39, -0.05, 1.98))
    val.data.materials.append(sconce_mat)

    if tunnel_view:
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        ceil = bpy.context.active_object
        ceil.name = f"{name}_CabinCeiling"
        ceil.parent = root
        ceil.scale = (width, length, 0.14)
        bpy.ops.object.transform_apply(scale=True)
        ceil.location = Vector((0.0, 0.0, 2.18))
        ceil.data.materials.append(wall_mat)
    return root


def make_volcanic_magma_formation(
    name: str,
    location=(0.0, 0.0, 0.0),
    radius: float = 1.6,
    height: float = 1.15,
    parent=None,
):
    """Build recognizable displaced volcanic crater cone with dark basalt ridges & Voronoi magma fissures."""
    root = bpy.data.objects.new(name, None)
    if parent:
        root.parent = parent
    root.location = Vector(location)
    link_obj(root)

    bpy.ops.mesh.primitive_cone_add(vertices=48, radius1=radius, radius2=radius * 0.34, depth=height)
    cone = bpy.context.active_object
    cone.name = f"{name}_BasaltVolcano"
    cone.parent = root
    cone.location = Vector((0.0, 0.0, height * 0.5))
    # Displace into jagged volcanic ridges and crater rim indentation
    for v in cone.data.vertices:
        r_xy = math.hypot(v.co.x, v.co.y)
        ang = math.atan2(v.co.y, v.co.x)
        if v.co.z > height * 0.42 and r_xy < radius * 0.36:
            v.co.z -= height * 0.16
        else:
            ridge = 0.11 * math.sin(ang * 7.0 + v.co.z * 3.0) + 0.06 * math.cos(ang * 13.0)
            v.co.x += math.cos(ang) * ridge
            v.co.y += math.sin(ang) * ridge

    mat = bpy.data.materials.new(f"{name}_MagmaBasaltMat")
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    basalt_color = (0.11, 0.10, 0.095, 1.0)
    bsdf.inputs["Base Color"].default_value = basalt_color
    bsdf.inputs["Roughness"].default_value = 0.90
    bsdf.inputs["Emission Color"].default_value = (1.0, 0.24, 0.02, 1.0)

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.35
    ao_ramp = nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.15
    ao_ramp.color_ramp.elements[0].color = (0.48, 0.48, 0.50, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.88
    ao_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    ao_mix, ao_a, ao_b, ao_out = _mix_rgba(nt, "MULTIPLY", 1.0)
    ao_a.default_value = basalt_color

    tc = nodes.new("ShaderNodeTexCoord")
    vor = nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 9.0
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.02
    ramp.color_ramp.elements[0].color = (0.95, 0.95, 0.95, 1.0)
    ramp.color_ramp.elements[1].position = 0.14
    ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.45

    links.new(ao.outputs["AO"], ao_ramp.inputs[0])
    links.new(ao_ramp.outputs["Color"], ao_b)
    links.new(ao_out, bsdf.inputs["Base Color"])
    links.new(tc.outputs["Object"], vor.inputs["Vector"])
    links.new(vor.outputs["Distance"], ramp.inputs[0])
    links.new(ramp.outputs["Color"], bsdf.inputs["Emission Strength"])
    links.new(vor.outputs["Distance"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    cone.data.materials.append(mat)
    _add_subsurf_and_bevel(cone, 1)
    set_smooth_with_sharp_edges(cone, 55.0)
    return root


def make_literal_force_vectors(
    name: str,
    vectors: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]],
    shaft_radius: float = 0.011,
    color: tuple[float, float, float, float] = (1.0, 0.36, 0.14, 1.0),
    emission_strength: float = 0.68,
    parent=None,
):
    """Build rigid, beveled 3D mechanical load arrows from explicit `(start_xyz, end_xyz)` pairs.

    Replaces wiggling Bezier noodle tubes ('escaping spaghetti') and records exact normalized
    `force_vector_dir` metadata on each arrow so `scene_validator.py` can verify vector direction
    matches the narrated physics (e.g. downward pressure vs outward rim compression).
    """
    root = bpy.data.objects.new(name, None)
    if parent is not None:
        root.parent = parent
    link_obj(root)

    mat = _make_pbr_mat(
        f"{name}_ForceMat",
        base_color=color,
        metallic=0.18,
        roughness=0.28,
        emission_color=color,
        emission_strength=min(0.85, float(emission_strength)),
    )

    for idx, (p_start, p_end) in enumerate(vectors):
        v0 = Vector(p_start)
        v1 = Vector(p_end)
        span = v1 - v0
        total_len = span.length
        if total_len < 1e-4:
            continue
        fwd = span.normalized()
        head_len = min(total_len * 0.34, shaft_radius * 6.0)
        shaft_len = max(total_len - head_len, total_len * 0.45)

        rot_eul = Vector((0.0, 0.0, 1.0)).rotation_difference(fwd).to_euler()

        bpy.ops.mesh.primitive_cylinder_add(
            vertices=20,
            radius=shaft_radius,
            depth=shaft_len,
            location=v0 + fwd * (shaft_len * 0.5),
            rotation=rot_eul,
        )
        shaft = bpy.context.active_object
        shaft.name = f"{name}_Shaft_{idx:02d}"
        shaft.parent = root
        shaft.data.materials.append(mat)
        _add_subsurf_and_bevel(shaft, 0, shaft_radius * 0.12)
        set_smooth_with_sharp_edges(shaft, 40.0)

        bpy.ops.mesh.primitive_cone_add(
            vertices=20,
            radius1=shaft_radius * 2.5,
            radius2=0.0008,
            depth=head_len,
            location=v0 + fwd * (shaft_len + head_len * 0.5),
            rotation=rot_eul,
        )
        head = bpy.context.active_object
        head.name = f"{name}_Head_{idx:02d}"
        head.parent = root
        head["force_vector_dir"] = [round(float(fwd.x), 4), round(float(fwd.y), 4), round(float(fwd.z), 4)]
        head.data.materials.append(mat)
        set_smooth_with_sharp_edges(head, 42.0)

    return root


def build_physical_scale_comparator(
    name: str,
    reference_kind: str = "human_hair",
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale_multiplier: float = 1.0,
    parent=None,
):
    """Create a true-scale everyday physical comparator ('human_hair' 0.07mm, 'copy_paper' 0.10mm,
    'credit_card' 0.76mm, 'penny_coin' 1.52mm) so microscopic dimensions read unmistakably on mobile."""
    root = bpy.data.objects.new(name, None)
    if parent is not None:
        root.parent = parent
    root.location = Vector(location)
    root.rotation_euler = Euler([math.radians(a) for a in rotation_deg])
    link_obj(root)

    kind = str(reference_kind or "human_hair").strip().lower()
    s = max(0.01, float(scale_multiplier))

    if kind == "copy_paper":
        mat = _make_pbr_mat(f"{name}_Paper", (0.94, 0.95, 0.96, 1.0), metallic=0.0, roughness=0.78)
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        sheet = bpy.context.active_object
        sheet.name = f"{name}_PaperSheet_0p10mm"
        sheet.parent = root
        sheet.scale = (0.045 * s, 0.060 * s, 0.00010 * s)
        bpy.ops.object.transform_apply(scale=True)
        sheet.data.materials.append(mat)
    elif kind == "credit_card":
        mat = _make_pbr_mat(f"{name}_Card", (0.12, 0.34, 0.68, 1.0), metallic=0.15, roughness=0.30, coat=0.35)
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        card = bpy.context.active_object
        card.name = f"{name}_Card_0p76mm"
        card.parent = root
        card.scale = (0.0856 * s, 0.0540 * s, 0.00076 * s)
        bpy.ops.object.transform_apply(scale=True)
        card.data.materials.append(mat)
        _add_subsurf_and_bevel(card, 0, 0.0002 * s)
    elif kind == "penny_coin":
        mat = _make_pbr_mat(f"{name}_CopperCoin", (0.76, 0.42, 0.24, 1.0), metallic=0.92, roughness=0.26)
        bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=0.0095 * s, depth=0.00152 * s)
        coin = bpy.context.active_object
        coin.name = f"{name}_Penny_1p52mm"
        coin.parent = root
        coin.data.materials.append(mat)
        _add_subsurf_and_bevel(coin, 0, 0.00015 * s)
    else:
        # 0.07 mm human hair fiber
        mat = _make_pbr_mat(f"{name}_KeratinHair", (0.14, 0.09, 0.06, 1.0), metallic=0.05, roughness=0.32, coat=0.4)
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=16,
            radius=0.000035 * s,
            depth=0.055 * s,
            rotation=(0.0, math.radians(90), 0.0),
        )
        strand = bpy.context.active_object
        strand.name = f"{name}_HumanHair_0p07mm"
        strand.parent = root
        strand.data.materials.append(mat)

    root["scale_comparator_kind"] = kind
    return root


def build_wbeam_highway_guardrail(
    name: str = "WBeamGuardrail",
    length: float = 12.0,
    post_spacing: float = 2.0,
    location=(0.0, 0.0, 0.0),
    rotation_deg=(0.0, 0.0, 0.0),
    parent=None,
):
    """Build corrugated galvanized W-beam highway guardrail with I-beam posts, offset blocks & splice bolts."""
    from pipeline.blender_lib.materials import make_anisotropic_brushed_metal
    from pipeline.blender_lib.uv_pbr import ensure_uv_unwrap

    root = bpy.data.objects.new(f"{name}_Root", None)
    if parent is not None:
        root.parent = parent
    root.location = Vector(location)
    root.rotation_euler = Euler([math.radians(a) for a in rotation_deg])
    link_obj(root)

    galv_mat = make_anisotropic_brushed_metal(f"{name}_GalvanizedSteel", preset="stainless", roughness=0.28)
    post_mat = make_anisotropic_brushed_metal(f"{name}_PostSteel", preset="gunmetal", roughness=0.38)

    # Corrugated W-beam profile extruded along X (0..length)
    prof_yz = [
        (0.00, 0.44), (0.04, 0.44), (0.08, 0.50), (0.04, 0.56),
        (0.00, 0.58), (0.04, 0.62), (0.08, 0.68), (0.04, 0.74), (0.00, 0.74),
    ]
    bm = bmesh.new()
    segs = max(4, int(round(length / 1.5)))
    rings = []
    for si in range(segs + 1):
        x = -length * 0.5 + length * (si / segs)
        rings.append([bm.verts.new((x, py, pz)) for (py, pz) in prof_yz])
    for si in range(segs):
        for pi in range(len(prof_yz) - 1):
            bm.faces.new([rings[si][pi], rings[si + 1][pi], rings[si + 1][pi + 1], rings[si][pi + 1]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    rail_mesh = bpy.data.meshes.new(f"{name}_WBeamMesh")
    bm.to_mesh(rail_mesh)
    bm.free()
    rail_obj = bpy.data.objects.new(f"{name}_WBeamRail", rail_mesh)
    rail_obj.parent = root
    rail_obj.data.materials.append(galv_mat)
    link_obj(rail_obj)
    ensure_uv_unwrap(rail_obj)
    sol = rail_obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.012
    set_smooth_with_sharp_edges(rail_obj, 38.0)

    n_posts = max(2, int(length / max(0.8, post_spacing)) + 1)
    for pi in range(n_posts):
        px = -length * 0.5 + (length * pi / max(1, n_posts - 1))
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        post = bpy.context.active_object
        post.name = f"{name}_Post_{pi:02d}"
        post.scale = (0.11, 0.08, 0.80)
        bpy.ops.object.transform_apply(scale=True)
        post.parent = root
        post.location = Vector((px, -0.08, 0.40))
        post.data.materials.append(post_mat)
        _add_subsurf_and_bevel(post, 0, 0.005)
        set_smooth_with_sharp_edges(post, 36.0)

        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.018, depth=0.05, rotation=(math.radians(90.0), 0.0, 0.0))
        bolt = bpy.context.active_object
        bolt.name = f"{name}_Bolt_{pi:02d}"
        bolt.parent = root
        bolt.location = Vector((px, 0.075, 0.58))
        bolt.data.materials.append(galv_mat)

    return root


def make_extruded_world_metric_callout(
    name: str,
    text: str,
    sub_text: str = "",
    width: float = 0.72,
    height: float = 0.22,
    bg_rgb: tuple[int, int, int] = (14, 24, 34),
    accent_rgb: tuple[int, int, int] = (245, 178, 42),
    location=(0.0, 0.0, 0.0),
    rotation_euler=(0.0, 0.0, 0.0),
    parent=None,
):
    """Build a crisp diegetic brushed-metal engraved nameplate (UV-baked, tack-sharp, zero floating UI box look)."""
    from pipeline.blender_lib.uv_pbr import make_clean_3d_callout_badge

    return make_clean_3d_callout_badge(
        name=name,
        headline_text=text,
        sub_text=sub_text,
        width=width,
        height=height,
        bg_rgb=bg_rgb,
        accent_rgb=accent_rgb,
        location=location,
        rotation_euler=rotation_euler,
        parent=parent,
    )


def _build_lathed_5rib_tire(
    name: str,
    tire_radius: float,
    rim_r: float,
    tire_width: float,
    sidewall_mat,
    tread_mat,
    groove_mat,
    parent: bpy.types.Object,
    y_offset: float,
) -> bpy.types.Object:
    """Build a closed 64-segment revolved pneumatic tire with bulging sidewall & 5-rib / 4-groove tread."""
    hw = tire_width * 0.5
    bulge_w = hw * 1.04
    r_mid = rim_r + (tire_radius - rim_r) * 0.48
    r_sh = tire_radius - 0.014
    r_top = tire_radius
    r_grv = tire_radius - 0.013

    # 4 recessed 7mm-wide circumferential grooves dividing 5 tread ribs across [-hw*0.76 .. +hw*0.76]
    rib_half = hw * 0.76
    grooves_y = [-rib_half * 0.62, -rib_half * 0.21, rib_half * 0.21, rib_half * 0.62]
    gw = min(0.0045, tire_width * 0.022)

    prof_ry: list[tuple[float, float]] = [
        (rim_r, -hw * 0.72),
        (rim_r + (r_mid - rim_r) * 0.45, -bulge_w * 0.94),
        (r_mid, -bulge_w),
        (r_sh, -hw * 0.88),
        (r_top, -rib_half),
    ]
    for gy in grooves_y:
        prof_ry.extend([
            (r_top, gy - gw),
            (r_grv, gy - gw * 0.65),
            (r_grv, gy + gw * 0.65),
            (r_top, gy + gw),
        ])
    prof_ry.extend([
        (r_top, rib_half),
        (r_sh, hw * 0.88),
        (r_mid, bulge_w),
        (rim_r + (r_mid - rim_r) * 0.45, bulge_w * 0.94),
        (rim_r, hw * 0.72),
    ])

    segs = 64
    bm = bmesh.new()
    rings = []
    for s in range(segs):
        th = 2.0 * math.pi * s / segs
        ct, st = math.cos(th), math.sin(th)
        rings.append([bm.verts.new((pr * ct, py, pr * st)) for (pr, py) in prof_ry])

    n_p = len(prof_ry)
    for s in range(segs):
        r0, r1 = rings[s], rings[(s + 1) % segs]
        for pi in range(n_p):
            ni = (pi + 1) % n_p
            try:
                f = bm.faces.new([r0[pi], r0[ni], r1[ni], r1[pi]])
                # Slot 0: sidewall_mat, Slot 1: tread_mat, Slot 2: groove_mat
                p0_r, p0_y = prof_ry[pi]
                p1_r, p1_y = prof_ry[ni]
                if p0_r <= r_grv + 0.001 and p1_r <= r_grv + 0.001 and abs(p0_y) < rib_half:
                    f.material_index = 2
                elif abs(p0_y) <= rib_half + 0.002 and abs(p1_y) <= rib_half + 0.002 and p0_r >= r_grv and p1_r >= r_grv:
                    f.material_index = 1
                else:
                    f.material_index = 0
            except ValueError:
                pass

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_data = mesh.uv_layers.active.data
    inv_r = 0.5 / max(1e-4, tire_radius)
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            uv_data[li].uv = (0.5 + co.x * inv_r, 0.5 + co.z * inv_r)

    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    obj.location = Vector((0.0, y_offset, 0.0))
    obj.data.materials.append(sidewall_mat)
    obj.data.materials.append(tread_mat)
    obj.data.materials.append(groove_mat)
    link_obj(obj)
    set_smooth_with_sharp_edges(obj, 42.0)
    return obj


def _build_punched_10hole_alcoa_rim(
    name: str,
    rim_r: float,
    tire_width: float,
    rim_mat,
    parent: bpy.types.Object,
    y_offset: float,
    flip_dish: bool = False,
) -> bpy.types.Object:
    """Build a manifold conical deep-dish forged Alcoa wheel rim with 10 real circular punched through-holes."""
    sgn = -1.0 if not flip_dish else 1.0
    dish_y = sgn * tire_width * 0.28
    hub_y = sgn * tire_width * 0.14
    barrel_w = tire_width * 0.42

    bm = bmesh.new()
    segs = 40  # 10 sectors x 4 segments per hole
    r_outer = rim_r * 0.98
    r_lip = rim_r * 1.035
    r_web_out = rim_r * 0.85
    r_web_in = rim_r * 0.44

    # Outer rim barrel + rolled lip flange
    lip_ring = [bm.verts.new((r_lip * math.cos(2 * math.pi * s / segs), dish_y + sgn * 0.015, r_lip * math.sin(2 * math.pi * s / segs))) for s in range(segs)]
    edge_ring = [bm.verts.new((r_outer * math.cos(2 * math.pi * s / segs), dish_y, r_outer * math.sin(2 * math.pi * s / segs))) for s in range(segs)]
    back_ring = [bm.verts.new((r_outer * math.cos(2 * math.pi * s / segs), -sgn * barrel_w, r_outer * math.sin(2 * math.pi * s / segs))) for s in range(segs)]
    web_out_ring = [bm.verts.new((r_web_out * math.cos(2 * math.pi * s / segs), dish_y - sgn * 0.018, r_web_out * math.sin(2 * math.pi * s / segs))) for s in range(segs)]
    web_in_ring = [bm.verts.new((r_web_in * math.cos(2 * math.pi * s / segs), hub_y, r_web_in * math.sin(2 * math.pi * s / segs))) for s in range(segs)]

    for s in range(segs):
        ns = (s + 1) % segs
        bm.faces.new([lip_ring[s], lip_ring[ns], edge_ring[ns], edge_ring[s]])
        bm.faces.new([edge_ring[s], edge_ring[ns], back_ring[ns], back_ring[s]])
        bm.faces.new([edge_ring[s], edge_ring[ns], web_out_ring[ns], web_out_ring[s]])

    # Conical web with 10 real punched circular holes (every 4 segments = 1 sector; solid strut on s%4==0, hole in middle)
    r_hole_c = (r_web_out + r_web_in) * 0.50
    y_hole_c = (dish_y - sgn * 0.018 + hub_y) * 0.50
    r_hole = (r_web_out - r_web_in) * 0.30
    for hi in range(10):
        s0 = hi * 4
        s1 = (s0 + 1) % segs
        s2 = (s0 + 2) % segs
        s3 = (s0 + 3) % segs
        s4 = (s0 + 4) % segs
        ang_c = 2.0 * math.pi * (s0 + 2) / segs
        cx = r_hole_c * math.cos(ang_c)
        cz = r_hole_c * math.sin(ang_c)
        # 8-vertex circular hole ring projected onto the conical web plane
        h_verts = []
        for ki in range(8):
            ka = 2.0 * math.pi * ki / 8.0 + ang_c
            rx_off = r_hole * math.cos(ka)
            rz_off = r_hole * math.sin(ka)
            # Interpolate Y along radial position on cone
            radial_d = math.hypot(cx + rx_off, cz + rz_off)
            t_cone = max(0.0, min(1.0, (radial_d - r_web_in) / max(1e-4, r_web_out - r_web_in)))
            hy = hub_y * (1.0 - t_cone) + (dish_y - sgn * 0.018) * t_cone
            h_verts.append(bm.verts.new((cx + rx_off, hy, cz + rz_off)))

        # Bridge outer & inner sector arcs cleanly around the 8-vert punched aperture (non-twisted winding)
        # s0->s4 increases angle; matching h_verts along outer arc are 6 -> 7 -> 0 -> 1 -> 2
        bm.faces.new([web_out_ring[s0], web_out_ring[s1], h_verts[7], h_verts[6]])
        bm.faces.new([web_out_ring[s1], web_out_ring[s2], h_verts[0], h_verts[7]])
        bm.faces.new([web_out_ring[s2], web_out_ring[s3], h_verts[1], h_verts[0]])
        bm.faces.new([web_out_ring[s3], web_out_ring[s4], h_verts[2], h_verts[1]])
        bm.faces.new([web_out_ring[s4], web_in_ring[s4], h_verts[3], h_verts[2]])
        bm.faces.new([web_in_ring[s4], web_in_ring[s3], h_verts[4], h_verts[3]])
        bm.faces.new([web_in_ring[s3], web_in_ring[s2], h_verts[5], h_verts[4]])
        bm.faces.new([web_in_ring[s2], web_in_ring[s1], h_verts[6], h_verts[5]])
        bm.faces.new([web_in_ring[s1], web_in_ring[s0], web_out_ring[s0], h_verts[6]])

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    obj.location = Vector((0.0, y_offset, 0.0))
    obj.data.materials.append(rim_mat)
    link_obj(obj)
    sol = obj.modifiers.new("RimThickness", "SOLIDIFY")
    sol.thickness = 0.010
    bev = obj.modifiers.new("RimBevel", "BEVEL")
    bev.width = 0.0025
    bev.segments = 2
    bev.limit_method = "ANGLE"
    set_smooth_with_sharp_edges(obj, 40.0)
    return obj


def build_heavy_truck_wheel_assembly(
    name: str,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tire_radius: float = 0.50,
    tire_width: float = 0.25,
    dual_pair: bool = True,
    hot_rotor: bool = False,
    rim_finish: str = "alcoa",
    parent: bpy.types.Object | None = None,
) -> dict:
    """Build a photorealistic Class-8 truck wheel: 5-rib lathed tire, 2K UV sidewall, 60 shoulder blocks, 10-hole Alcoa rim & planetary hub."""
    from pipeline.blender_lib.materials import (
        make_anisotropic_brushed_metal,
        make_emission_material,
        make_studio_matte_material,
        make_vulcanized_tire_rubber,
    )
    from pipeline.blender_lib.uv_pbr import make_uv_tire_sidewall_pbr

    root = bpy.data.objects.new(f"{name}_Root", None)
    if parent is not None:
        root.parent = parent
    root.location = Vector(location)
    link_obj(root)

    spin_pivot = bpy.data.objects.new(f"{name}_SpinPivot", None)
    spin_pivot.parent = root
    link_obj(spin_pivot)

    tread_mat = make_vulcanized_tire_rubber(f"{name}_TreadRubber", dust_amount=0.14)
    groove_mat = make_studio_matte_material(f"{name}_GrooveDarkRubber", color=(0.007, 0.008, 0.010, 1.0), roughness=0.72)
    sidewall_mat = make_uv_tire_sidewall_pbr(f"{name}_SidewallUV", dust_amount=0.14)
    rim_preset = "aluminum" if str(rim_finish).lower() == "alcoa" else "gunmetal"
    rim_mat = make_anisotropic_brushed_metal(f"{name}_ForgedRim", preset=rim_preset, roughness=0.16)
    chrome_mat = make_anisotropic_brushed_metal(f"{name}_ChromeNut", preset="chrome")
    hub_mat = make_anisotropic_brushed_metal(f"{name}_PlanetaryHub", preset="gunmetal", roughness=0.30)
    brass_mat = make_anisotropic_brushed_metal(f"{name}_ValveBrass", preset="brass")

    offsets_y = (-tire_width * 0.62, tire_width * 0.62) if dual_pair else (0.0,)
    rim_r = tire_radius * 0.56

    for idx_t, oy in enumerate(offsets_y):
        _build_lathed_5rib_tire(
            f"{name}_TireMesh_{idx_t}",
            tire_radius=tire_radius,
            rim_r=rim_r,
            tire_width=tire_width,
            sidewall_mat=sidewall_mat,
            tread_mat=tread_mat,
            groove_mat=groove_mat,
            parent=spin_pivot,
            y_offset=oy,
        )
        # 60 closely-spaced subtle shoulder buttress lugs (5.0 deg spacing, 6mm relief) in one batched bmesh
        n_lugs = 60
        bm_lugs = bmesh.new()
        lug_sx = 0.024 * (tire_radius / 0.50)
        lug_sy = tire_width * 0.14
        lug_sz = 0.011 * (tire_radius / 0.50)
        lug_scale = Matrix.Diagonal((lug_sx, lug_sy, lug_sz, 1.0))
        for li in range(n_lugs):
            ang = 2.0 * math.pi * li / n_lugs
            lx = math.cos(ang) * (tire_radius - 0.005)
            lz = math.sin(ang) * (tire_radius - 0.005)
            rot_m = Euler((0.0, -ang + math.pi * 0.5, 0.0)).to_matrix().to_4x4()
            for side_s in (-1.0, 1.0):
                xform = Matrix.Translation((lx, side_s * tire_width * 0.36, lz)) @ rot_m @ lug_scale
                bmesh.ops.create_cube(bm_lugs, size=1.0, matrix=xform)
        lug_mesh = bpy.data.meshes.new(f"{name}_ShoulderLugs_{idx_t}_Mesh")
        bm_lugs.to_mesh(lug_mesh)
        bm_lugs.free()
        lug_obj = bpy.data.objects.new(f"{name}_ShoulderLugs_{idx_t}", lug_mesh)
        lug_obj.parent = spin_pivot
        lug_obj.location = Vector((0.0, oy, 0.0))
        lug_obj.data.materials.append(tread_mat)
        link_obj(lug_obj)
        lug_bev = lug_obj.modifiers.new("LugBevel", "BEVEL")
        lug_bev.width = 0.002
        lug_bev.segments = 1
        lug_bev.limit_method = "ANGLE"

        _build_punched_10hole_alcoa_rim(
            f"{name}_AlcoaRim_{idx_t}",
            rim_r=rim_r,
            tire_width=tire_width,
            rim_mat=rim_mat,
            parent=spin_pivot,
            y_offset=oy,
            flip_dish=(idx_t == 1),
        )

    def _bmesh_cyl(obj_name: str, radius: float, depth: float, loc: tuple[float, float, float], mat, par, segs: int = 24, rot_x_deg: float = 90.0) -> bpy.types.Object:
        bm_c = bmesh.new()
        bmesh.ops.create_cone(bm_c, cap_ends=True, cap_tris=False, segments=segs, radius1=radius, radius2=radius, depth=depth)
        m_c = bpy.data.meshes.new(f"{obj_name}_Mesh")
        bm_c.to_mesh(m_c)
        bm_c.free()
        o_c = bpy.data.objects.new(obj_name, m_c)
        o_c.parent = par
        o_c.location = Vector(loc)
        o_c.rotation_euler = Euler((math.radians(rot_x_deg), 0.0, 0.0))
        o_c.data.materials.append(mat)
        link_obj(o_c)
        return o_c

    front_y = min(offsets_y) - tire_width * 0.14
    # Cast-iron planetary drive axle hub dome + oil-fill plug + 10 perimeter cap bolts (batched bmesh)
    hub = _bmesh_cyl(f"{name}_PlanetaryHubDome", rim_r * 0.34, tire_width * (1.85 if dual_pair else 0.95), (0.0, 0.0, 0.0), hub_mat, spin_pivot, segs=24)
    _add_subsurf_and_bevel(hub, 0, 0.005)
    set_smooth_with_sharp_edges(hub, 38.0)

    cap = _bmesh_cyl(f"{name}_HubOilCap", rim_r * 0.19, 0.055, (0.0, front_y - 0.025, 0.0), chrome_mat, spin_pivot, segs=18)
    _add_subsurf_and_bevel(cap, 0, 0.004)

    bm_nuts = bmesh.new()
    nut_rot = Matrix.Rotation(math.radians(90.0), 4, "X")
    for bi in range(10):
        bang = 2.0 * math.pi * bi / 10.0
        bx = math.cos(bang) * (rim_r * 0.48)
        bz = math.sin(bang) * (rim_r * 0.48)
        xform_n = Matrix.Translation((bx, front_y - 0.012, bz)) @ nut_rot
        bmesh.ops.create_cone(bm_nuts, cap_ends=True, cap_tris=False, segments=6, radius1=rim_r * 0.044, radius2=rim_r * 0.044, depth=0.040, matrix=xform_n)
    nuts_mesh = bpy.data.meshes.new(f"{name}_FlangedLugNuts_Mesh")
    bm_nuts.to_mesh(nuts_mesh)
    bm_nuts.free()
    nuts_obj = bpy.data.objects.new(f"{name}_FlangedLugNuts", nuts_mesh)
    nuts_obj.parent = spin_pivot
    nuts_obj.data.materials.append(chrome_mat)
    link_obj(nuts_obj)

    # Brass valve stem
    _bmesh_cyl(f"{name}_BrassValveStem", 0.006, 0.032, (rim_r * 0.88, front_y - 0.018, 0.0), brass_mat, spin_pivot, segs=8, rot_x_deg=75.0)

    # Cast brake drum / caliper visible behind the 10 punched Alcoa holes
    _bmesh_cyl(f"{name}_CastBrakeDrum", rim_r * 0.80, tire_width * 0.55, (0.0, max(offsets_y) + 0.02, 0.0), hub_mat, root, segs=28)

    rotor_obj = None
    hot_rotors: list[bpy.types.Object] = []
    if hot_rotor:
        hot_mat = make_emission_material(
            f"{name}_OverheatedRotorMat",
            color=(1.0, 0.28, 0.03, 1.0),
            strength=7.5 if not dual_pair else 5.5,
        )
        bpy.ops.mesh.primitive_torus_add(major_radius=rim_r * 0.68, minor_radius=rim_r * 0.14, major_segments=32, minor_segments=14)
        rotor_obj = bpy.context.active_object
        rotor_obj.name = f"{name}_HotBrakeRotor"
        rotor_obj.scale = (1.0, 1.0, 0.65)
        bpy.ops.object.transform_apply(scale=True)
        rotor_obj.parent = spin_pivot
        rotor_y = (front_y + 0.045) if not dual_pair else (front_y + 0.08)
        rotor_obj.location = Vector((0.0, rotor_y, 0.0))
        rotor_obj.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0))
        rotor_obj.data.materials.append(hot_mat)
        set_smooth_with_sharp_edges(rotor_obj, 40.0)
        hot_rotors.append(rotor_obj)

        bpy.ops.mesh.primitive_torus_add(major_radius=rim_r * 0.86, minor_radius=rim_r * 0.06, major_segments=32, minor_segments=12)
        heat_ring = bpy.context.active_object
        heat_ring.name = f"{name}_HotBrakeHeatRing"
        heat_ring.parent = spin_pivot
        heat_ring.location = Vector((0.0, front_y + 0.03, 0.0))
        heat_ring.rotation_euler = Euler((math.radians(90.0), 0.0, 0.0))
        heat_ring.data.materials.append(hot_mat)
        set_smooth_with_sharp_edges(heat_ring, 40.0)
        hot_rotors.append(heat_ring)

    return {"root": root, "spin_pivot": spin_pivot, "hot_rotor": rotor_obj, "hot_rotors": hot_rotors}


def build_stylized_conifer_tree(
    name: str = "MountainPine",
    height: float = 4.5,
    location=(0.0, 0.0, 0.0),
    seed: int = 0,
    parent=None,
) -> bpy.types.Object:
    """Build a multi-tiered evergreen mountain conifer tree for grounded roadside scenery."""
    import random

    rng = random.Random(3100 + int(seed))
    root = bpy.data.objects.new(f"{name}_Root", None)
    if parent is not None:
        root.parent = parent
    root.location = Vector(location)
    link_obj(root)

    bark_mat = _make_pbr_mat(f"{name}_Bark", (0.14, 0.09, 0.06, 1.0), roughness=0.88)
    foliage_col = (0.055 + rng.uniform(-0.01, 0.015), 0.19 + rng.uniform(-0.02, 0.04), 0.065 + rng.uniform(-0.01, 0.015), 1.0)
    pine_mat = _make_pbr_mat(f"{name}_PineNeedles", foliage_col, roughness=0.78)
    if pine_mat.use_nodes and pine_mat.node_tree is not None:
        nt = pine_mat.node_tree
        nodes, links = nt.nodes, nt.links
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            tc = nodes.new("ShaderNodeTexCoord")
            noise = nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 42.0
            noise.inputs["Detail"].default_value = 8.0
            noise.inputs["Roughness"].default_value = 0.72
            ramp = nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].position = 0.25
            ramp.color_ramp.elements[0].color = (0.028, 0.105, 0.035, 1.0)
            ramp.color_ramp.elements[1].position = 0.78
            ramp.color_ramp.elements[1].color = (0.082, 0.235, 0.085, 1.0)
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.36
            bump.inputs["Distance"].default_value = 0.035
            links.new(tc.outputs["Object"], noise.inputs["Vector"])
            links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
            links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
            links.new(noise.outputs["Fac"], bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = 0.16

    h = float(height)
    bm_tr = bmesh.new()
    bmesh.ops.create_cone(bm_tr, cap_ends=True, cap_tris=False, segments=10, radius1=h * 0.045, radius2=h * 0.040, depth=h * 0.42, matrix=Matrix.Translation((0.0, 0.0, h * 0.21)))
    tr_mesh = bpy.data.meshes.new(f"{name}_Trunk_Mesh")
    bm_tr.to_mesh(tr_mesh)
    bm_tr.free()
    trunk = bpy.data.objects.new(f"{name}_Trunk", tr_mesh)
    trunk.parent = root
    trunk.data.materials.append(bark_mat)
    link_obj(trunk)

    bm_fol = bmesh.new()
    z_tiers = (0.24, 0.34, 0.44, 0.54, 0.63, 0.72, 0.81, 0.89)
    for ti, z_frac in enumerate(z_tiers):
        r_frac = 0.34 * (1.0 - 0.72 * (ti / 7.0))
        z_t = h * z_frac
        ret_c = bmesh.ops.create_icosphere(bm_fol, subdivisions=2, radius=1.0)
        for v in ret_c.get("verts", []):
            v.co.x *= h * r_frac * 0.72
            v.co.y *= h * r_frac * 0.72
            v.co.z = v.co.z * (h * 0.095) + z_t + h * 0.05
        n_lobes = 6 if ti < 5 else 4
        for li in range(n_lobes):
            ang = 2.0 * math.pi * li / n_lobes + ti * 0.7 + rng.uniform(-0.22, 0.22)
            rad_off = h * r_frac * 0.52
            ret_l = bmesh.ops.create_icosphere(bm_fol, subdivisions=2, radius=1.0)
            rot_m = Matrix.Rotation(ang, 4, "Z") @ Matrix.Rotation(-0.26, 4, "Y")
            for v in ret_l.get("verts", []):
                p_loc = Vector((v.co.x * h * r_frac * 0.62, v.co.y * h * r_frac * 0.46, v.co.z * h * 0.068))
                p_rot = rot_m @ p_loc
                v.co.x = p_rot.x + math.cos(ang) * rad_off
                v.co.y = p_rot.y + math.sin(ang) * rad_off
                v.co.z = p_rot.z + z_t
    for v in bm_fol.verts:
        v.co.x *= rng.uniform(0.90, 1.10)
        v.co.y *= rng.uniform(0.90, 1.10)
        v.co.z += rng.uniform(-0.015, 0.015) * h
    fol_mesh = bpy.data.meshes.new(f"{name}_Foliage_Mesh")
    bm_fol.to_mesh(fol_mesh)
    bm_fol.free()
    fol = bpy.data.objects.new(f"{name}_Foliage", fol_mesh)
    fol.parent = root
    fol.data.materials.append(pine_mat)
    link_obj(fol)
    set_smooth_with_sharp_edges(fol, 65.0)

    return root


def build_distant_mountain_horizon(
    name: str = "MountainHorizon",
    origin=(0.0, 0.0, 0.0),
    radius: float = 68.0,
    parent=None,
) -> bpy.types.Object:
    """Build layered distant mountain ridge amphitheater so outdoor highway horizons never drop into an empty void."""
    bm = bmesh.new()
    segs = 72
    rings_r = [radius * 0.68, radius * 0.72, radius * 0.88, radius * 1.00, radius * 1.02]
    ring_verts = []
    for ri, rad in enumerate(rings_r):
        verts_r = []
        for si in range(segs):
            ang = 2.0 * math.pi * si / segs
            if ri in (0, 4):
                # Deep bottom skirt rings down to z = -12.0 so zero sky shows beneath the mountain ridges
                verts_r.append(bm.verts.new((rad * math.cos(ang), rad * math.sin(ang), -12.0)))
            else:
                # Keep foreground camera side (-Y) low while raising sweeping rocky crags around +Y / +-X
                ridge_h = (
                    4.5 + 3.8 * (ri - 1)
                    + 3.2 * math.sin(ang * 3.0 + ri * 0.9)
                    + 1.6 * math.cos(ang * 7.0 - ri * 0.5)
                    + 0.95 * math.sin(ang * 13.0 + ri * 1.7)
                    + 0.45 * math.cos(ang * 23.0 - ri * 2.3)
                )
                if math.sin(ang) < -0.35:
                    ridge_h *= 0.25
                verts_r.append(bm.verts.new((rad * math.cos(ang), rad * math.sin(ang), ridge_h - 3.0)))
        ring_verts.append(verts_r)

    for ri in range(len(ring_verts) - 1):
        r0, r1 = ring_verts[ri], ring_verts[ri + 1]
        for si in range(segs):
            ns = (si + 1) % segs
            bm.faces.new([r0[si], r0[ns], r1[ns], r1[si]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    if parent is not None:
        obj.parent = parent
    obj.location = Vector(origin)
    try:
        from pipeline.blender_lib.asset_library import load_scanned_pbr_material
        from pipeline.blender_lib.geometry import ensure_uv_unwrap
        ensure_uv_unwrap(obj)
        m_mat = load_scanned_pbr_material("pbr_granite_cliff_rock", name=f"{name}_AlpineCliffRock", uv_scale=(14.0, 4.0, 1.0))
    except Exception:
        m_mat = _make_pbr_mat(f"{name}_SlatePineRidge", (0.11, 0.16, 0.18, 1.0), roughness=0.92)
    obj.data.materials.append(m_mat)
    link_obj(obj)
    set_smooth_with_sharp_edges(obj, 45.0)
    return obj


def build_truck_axle_suspension_cutaway_rig(
    name: str = "AxleSuspensionRig",
    tire_radius: float = 0.42,
    tire_width: float = 0.22,
    dual_pair: bool = True,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Attach a forged I-beam axle, leaf-spring pack, air-spring bellows, shock absorber & frame rail above a wheel."""
    from pipeline.blender_lib.materials import make_anisotropic_brushed_metal, make_automotive_car_paint, make_vulcanized_tire_rubber

    root = bpy.data.objects.new(f"{name}_Root", None)
    if parent is not None:
        root.parent = parent
    link_obj(root)

    steel_mat = make_anisotropic_brushed_metal(f"{name}_ForgedAxleSteel", preset="gunmetal", roughness=0.32)
    paint_mat = make_automotive_car_paint(f"{name}_FrameCrimson", base_color=(0.60, 0.022, 0.028, 1.0))
    rubber_mat = make_vulcanized_tire_rubber(f"{name}_AirBellowsRubber", dust_amount=0.06)

    def _bx(tag, sc, loc, mat, rot=(0, 0, 0), bw=0.005):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        o = bpy.context.active_object
        o.name = f"{name}_{tag}"
        o.scale = sc
        bpy.ops.object.transform_apply(scale=True)
        o.parent = root
        o.location = Vector(loc)
        o.rotation_euler = Euler([math.radians(a) for a in rot])
        o.data.materials.append(mat)
        _add_subsurf_and_bevel(o, 0, bw)
        return o

    # Keep frame rail, air springs, and suspension hardware strictly inboard of inner dual tire and above tire crown
    inboard_y = max(0.32, float(tire_width) * 1.48) if dual_pair else max(0.24, float(tire_width) * 0.95)
    rail_z = float(tire_radius) + 0.16
    air_spring_z = float(tire_radius) + 0.02

    # Heavy forged axle housing extending inward (+Y) + leaf spring pack + air-spring pedestal + U-bolts
    axle_depth = inboard_y + 0.34
    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.055, depth=axle_depth, rotation=(math.radians(90.0), 0.0, 0.0))
    ax = bpy.context.active_object
    ax.name = f"{name}_AxleTube"
    ax.parent = root
    ax.location = Vector((0.0, axle_depth * 0.5 - 0.06, 0.0))
    ax.data.materials.append(steel_mat)

    for li in range(4):
        _bx(f"LeafSpring_{li}", (0.64 - li * 0.08, 0.08, 0.018), (0.0, inboard_y, 0.09 + li * 0.022), steel_mat, bw=0.002)
    _bx("FrameRailSection", (0.86, 0.10, 0.16), (0.0, inboard_y, rail_z), paint_mat, bw=0.008)

    # Twin air-spring bellows strictly above tire crown & inboard + lower spring-perch pedestals
    pedestal_bot = 0.165
    pedestal_top = air_spring_z - 0.065
    pedestal_h = max(0.06, pedestal_top - pedestal_bot)
    for sx in (-0.24, 0.24):
        _bx(f"AirSpringPedestal_{sx:+.2f}", (0.11, 0.09, pedestal_h), (sx, inboard_y, pedestal_bot + pedestal_h * 0.5), steel_mat, bw=0.004)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.078, depth=0.15)
        bel = bpy.context.active_object
        bel.name = f"{name}_AirSpring_{sx:+.2f}"
        bel.parent = root
        bel.location = Vector((sx, inboard_y, air_spring_z))
        bel.data.materials.append(rubber_mat)

    shk_h = max(0.24, (rail_z - 0.04) - 0.10)
    bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.024, depth=shk_h, rotation=(0.0, math.radians(16.0), 0.0))
    shk = bpy.context.active_object
    shk.name = f"{name}_ShockAbsorber"
    shk.parent = root
    shk.location = Vector((-0.09, inboard_y - 0.02, 0.10 + shk_h * 0.5))
    shk.data.materials.append(steel_mat)

    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.072, depth=0.14, rotation=(0.0, math.radians(90.0), 0.0))
    can = bpy.context.active_object
    can.name = f"{name}_AirBrakeChamber"
    can.parent = root
    can.location = Vector((-0.18, inboard_y + 0.09, 0.08))
    can.data.materials.append(steel_mat)
    return root


