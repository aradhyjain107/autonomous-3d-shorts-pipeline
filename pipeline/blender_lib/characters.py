"""Articulated Armature-driven documentary character builder & pose system for Blender 5.3."""

import math
import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

from pipeline.blender_lib.geometry import link_obj, set_smooth_with_sharp_edges
from pipeline.blender_lib.materials import (
    make_emission_material,
    make_rubber_gasket_material,
    make_studio_matte_material,
    make_stylized_skin_material,
    make_textured_metal,
    make_woven_fabric_material,
)


def _add_lofted_part(
    bm: bmesh.types.BMesh,
    rings: list[tuple[Vector, float, float, dict[str, float]]],
    n_seg: int = 20,
    mat_idx: int = 0,
    cap_start: bool = True,
    cap_end: bool = True,
    tilt_y_on_rings: list[float] | None = None,
) -> dict[bmesh.types.BMVert, dict[str, float]]:
    """Build a closed/open lofted elliptical tube directly in bmesh and return per-vert bone weights."""
    vert_weights: dict[bmesh.types.BMVert, dict[str, float]] = {}
    ring_verts: list[list[bmesh.types.BMVert]] = []

    for ri, (center, rx, ry, wdict) in enumerate(rings):
        tilt = tilt_y_on_rings[ri] if tilt_y_on_rings else 0.0
        rot_m = Euler((tilt, 0.0, 0.0), "XYZ").to_matrix()
        cur_ring: list[bmesh.types.BMVert] = []
        for s in range(n_seg):
            ang = 2.0 * math.pi * s / n_seg
            local_p = Vector((math.cos(ang) * rx, math.sin(ang) * ry, 0.0))
            v = bm.verts.new(center + rot_m @ local_p)
            vert_weights[v] = dict(wdict)
            cur_ring.append(v)
        ring_verts.append(cur_ring)

    for r in range(len(ring_verts) - 1):
        r0, r1 = ring_verts[r], ring_verts[r + 1]
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx

    if cap_start and len(ring_verts[0]) >= 3:
        center_v = bm.verts.new(rings[0][0])
        vert_weights[center_v] = dict(rings[0][3])
        r0 = ring_verts[0]
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            f = bm.faces.new((r0[sn], r0[s], center_v))
            f.material_index = mat_idx

    if cap_end and len(ring_verts[-1]) >= 3:
        center_v = bm.verts.new(rings[-1][0])
        vert_weights[center_v] = dict(rings[-1][3])
        r_last = ring_verts[-1]
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            f = bm.faces.new((r_last[s], r_last[sn], center_v))
            f.material_index = mat_idx

    return vert_weights


def _add_weighted_sphere(
    bm: bmesh.types.BMesh,
    center: Vector,
    radius_xyz: tuple[float, float, float],
    wdict: dict[str, float],
    mat_idx: int = 0,
    u_seg: int = 16,
    v_seg: int = 12,
    rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[bmesh.types.BMVert, dict[str, float]]:
    tmp = bmesh.new()
    bmesh.ops.create_uvsphere(tmp, u_segments=u_seg, v_segments=v_seg, radius=1.0)
    rot_m = Euler(rot_euler, "XYZ").to_matrix()
    scale_v = Vector(radius_xyz)
    vmap: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
    out_w: dict[bmesh.types.BMVert, dict[str, float]] = {}
    for tv in tmp.verts:
        p = Vector((tv.co.x * scale_v.x, tv.co.y * scale_v.y, tv.co.z * scale_v.z))
        nv = bm.verts.new(center + rot_m @ p)
        vmap[tv] = nv
        out_w[nv] = dict(wdict)
    for tf in tmp.faces:
        nf = bm.faces.new([vmap[tv] for tv in tf.verts])
        nf.material_index = mat_idx
    tmp.free()
    return out_w


def _add_weighted_box(
    bm: bmesh.types.BMesh,
    center: Vector,
    size_xyz: tuple[float, float, float],
    wdict: dict[str, float],
    mat_idx: int = 0,
    rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel: float = 0.004,
) -> dict[bmesh.types.BMVert, dict[str, float]]:
    tmp = bmesh.new()
    bmesh.ops.create_cube(tmp, size=1.0)
    rot_m = Euler(rot_euler, "XYZ").to_matrix()
    sx, sy, sz = size_xyz
    for tv in tmp.verts:
        tv.co = Vector((tv.co.x * sx, tv.co.y * sy, tv.co.z * sz))
    if bevel > 0.0:
        bmesh.ops.bevel(tmp, geom=list(tmp.edges), offset=bevel, segments=2, affect="EDGES")
    vmap = {}
    out_w = {}
    for tv in tmp.verts:
        nv = bm.verts.new(center + rot_m @ tv.co)
        vmap[tv] = nv
        out_w[nv] = dict(wdict)
    for tf in tmp.faces:
        nf = bm.faces.new([vmap[tv] for tv in tf.verts])
        nf.material_index = mat_idx
    tmp.free()
    return out_w


def _add_weighted_torus_or_tube(
    bm: bmesh.types.BMesh,
    pts: list[Vector],
    radii: list[float],
    wdict: dict[str, float],
    mat_idx: int = 0,
    n_seg: int = 12,
    closed: bool = False,
) -> dict[bmesh.types.BMVert, dict[str, float]]:
    out_w: dict[bmesh.types.BMVert, dict[str, float]] = {}
    rings: list[list[bmesh.types.BMVert]] = []
    count = len(pts)
    for idx, p in enumerate(pts):
        if closed:
            tangent = (pts[(idx + 1) % count] - pts[(idx - 1) % count]).normalized()
        else:
            p_prev = pts[max(0, idx - 1)]
            p_next = pts[min(count - 1, idx + 1)]
            tangent = (p_next - p_prev).normalized()
        up = Vector((0.0, 0.0, 1.0))
        if abs(tangent.dot(up)) > 0.92:
            up = Vector((1.0, 0.0, 0.0))
        normal = tangent.cross(up).normalized()
        binorm = tangent.cross(normal).normalized()
        r = radii[idx]
        ring: list[bmesh.types.BMVert] = []
        for s in range(n_seg):
            ang = 2.0 * math.pi * s / n_seg
            v = bm.verts.new(p + normal * (math.cos(ang) * r) + binorm * (math.sin(ang) * r))
            out_w[v] = dict(wdict)
            ring.append(v)
        rings.append(ring)

    ring_pairs = range(count) if closed else range(count - 1)
    for r in ring_pairs:
        r0 = rings[r]
        r1 = rings[(r + 1) % count]
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
    if not closed:
        bm.faces.new(list(reversed(rings[0]))).material_index = mat_idx
        bm.faces.new(rings[-1]).material_index = mat_idx
    return out_w


def _create_crew_armature(name: str):
    """Build deterministic Blender armature for articulated documentary character poses."""
    arm_data = bpy.data.armatures.new(f"{name}_ArmData")
    arm_obj = bpy.data.objects.new(f"{name}_Rig", arm_data)
    link_obj(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    specs = [
        # (name, head, tail, parent, connected)
        ("pelvis", (0.0, 0.0, 0.88), (0.0, 0.0, 1.00), None, False),
        ("spine", (0.0, 0.0, 1.00), (0.0, -0.01, 1.22), "pelvis", True),
        ("chest", (0.0, -0.01, 1.22), (0.0, 0.0, 1.44), "spine", True),
        ("neck", (0.0, 0.0, 1.44), (0.0, -0.01, 1.52), "chest", True),
        ("head", (0.0, -0.01, 1.52), (0.0, -0.01, 1.72), "neck", True),
        ("brow.L", (0.036, -0.095, 1.652), (0.058, -0.095, 1.654), "head", False),
        ("brow.R", (-0.036, -0.095, 1.652), (-0.058, -0.095, 1.654), "head", False),
        ("eyelid.L", (0.035, -0.092, 1.630), (0.035, -0.106, 1.630), "head", False),
        ("eyelid.R", (-0.035, -0.092, 1.630), (-0.035, -0.106, 1.630), "head", False),
        ("jaw", (0.0, -0.025, 1.560), (0.0, -0.096, 1.545), "head", False),
        # Left arm (+X) and Right arm (-X)
        ("clavicle.L", (0.055, 0.0, 1.39), (0.185, 0.01, 1.38), "chest", False),
        ("upper_arm.L", (0.185, 0.01, 1.38), (0.225, 0.02, 1.12), "clavicle.L", True),
        ("forearm.L", (0.225, 0.02, 1.12), (0.235, -0.035, 0.87), "upper_arm.L", True),
        ("hand.L", (0.235, -0.035, 0.87), (0.235, -0.065, 0.77), "forearm.L", True),
        ("clavicle.R", (-0.055, 0.0, 1.39), (-0.185, 0.01, 1.38), "chest", False),
        ("upper_arm.R", (-0.185, 0.01, 1.38), (-0.225, 0.02, 1.12), "clavicle.R", True),
        ("forearm.R", (-0.225, 0.02, 1.12), (-0.235, -0.035, 0.87), "upper_arm.R", True),
        ("hand.R", (-0.235, -0.035, 0.87), (-0.235, -0.065, 0.77), "forearm.R", True),
        # Legs
        ("thigh.L", (0.095, 0.0, 0.88), (0.102, -0.018, 0.48), "pelvis", False),
        ("shin.L", (0.102, -0.018, 0.48), (0.098, 0.008, 0.09), "thigh.L", True),
        ("foot.L", (0.098, 0.008, 0.09), (0.098, -0.125, 0.03), "shin.L", True),
        ("thigh.R", (-0.095, 0.0, 0.88), (-0.102, -0.018, 0.48), "pelvis", False),
        ("shin.R", (-0.102, -0.018, 0.48), (-0.098, 0.008, 0.09), "thigh.R", True),
        ("foot.R", (-0.098, 0.008, 0.09), (-0.098, -0.125, 0.03), "shin.R", True),
    ]

    created = {}
    for bname, h, t, parent, conn in specs:
        bone = eb.new(bname)
        bone.head = Vector(h)
        bone.tail = Vector(t)
        bone.roll = 0.0
        if parent:
            bone.parent = created[parent]
            bone.use_connect = conn
        created[bname] = bone

    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return arm_obj


def build_trieste_crewmember(
    name: str = "Piccard",
    role: str = "piccard",
    suit_color: tuple[float, float, float, float] | None = None,
    hair_color: tuple[float, float, float, float] | None = None,
):
    """Build an articulated, connected documentary crew figure with coverall, harness, facial rig & props.

    Returns ``(armature_obj, mesh_obj)``. Character faces ``-Y`` in local space (`z=0` floor).
    """
    is_piccard = role.lower() == "piccard"
    is_passenger = role.lower() in ("passenger", "civilian", "commuter")
    is_engineer = role.lower() in ("engineer", "designer", "scientist")
    is_worker = role.lower() in ("worker", "utility", "crew")

    # Rich tactile shaders (never flat solid plastic)
    if is_passenger:
        skin_tone = (0.78, 0.58, 0.46, 1.0)
        suit_col = suit_color or (0.14, 0.18, 0.24, 1.0)
        hair_col = hair_color or (0.10, 0.07, 0.05, 1.0)
    elif is_engineer:
        skin_tone = (0.78, 0.57, 0.45, 1.0)
        suit_col = suit_color or (0.12, 0.17, 0.26, 1.0)
        hair_col = hair_color or (0.09, 0.06, 0.04, 1.0)
    elif is_piccard:
        skin_tone = (0.76, 0.54, 0.43, 1.0)
        suit_col = suit_color or (0.24, 0.25, 0.17, 1.0)
        hair_col = hair_color or (0.06, 0.045, 0.035, 1.0)
    else:
        skin_tone = (0.78, 0.56, 0.45, 1.0)
        suit_col = suit_color or (0.08, 0.13, 0.22, 1.0)
        hair_col = hair_color or (0.08, 0.055, 0.038, 1.0)

    mat_skin = make_stylized_skin_material(f"{name}_Skin", tone=skin_tone)
    mat_suit = make_woven_fabric_material(f"{name}_Coverall", color=suit_col)
    mat_harness = (
        make_rubber_gasket_material(f"{name}_WorkGloves", color=(0.09, 0.065, 0.045, 1.0))
        if is_worker
        else make_woven_fabric_material(f"{name}_Harness", color=(0.12, 0.11, 0.09, 1.0))
    )
    mat_boots = make_rubber_gasket_material(f"{name}_Boots", color=(0.04, 0.042, 0.046, 1.0))
    mat_brass = make_textured_metal(f"{name}_TrimMetal", base_color=(0.64, 0.48, 0.22, 1.0), metallic=0.88)
    mat_sclera = make_studio_matte_material(f"{name}_Sclera", color=(0.95, 0.94, 0.92, 1.0), roughness=0.14, coat=0.45)
    mat_iris = make_studio_matte_material(
        f"{name}_Iris",
        color=(0.07, 0.15, 0.24, 1.0) if is_piccard else (0.06, 0.16, 0.26, 1.0),
        roughness=0.10,
        coat=0.60,
    )
    mat_pupil = make_studio_matte_material(f"{name}_Pupil", color=(0.008, 0.008, 0.010, 1.0), roughness=0.04)
    mat_hair = make_studio_matte_material(f"{name}_Hair", color=hair_col, roughness=0.58)
    mat_lip = make_studio_matte_material(f"{name}_Lip", color=(0.56, 0.34, 0.29, 1.0), roughness=0.38, subsurface=0.18)

    materials = [mat_skin, mat_suit, mat_harness, mat_boots, mat_brass, mat_sclera, mat_iris, mat_pupil, mat_hair, mat_lip]
    IDX_SKIN, IDX_SUIT, IDX_HARNESS, IDX_BOOTS, IDX_BRASS, IDX_SCLERA, IDX_IRIS, IDX_PUPIL, IDX_HAIR, IDX_LIP = range(10)

    arm_obj = _create_crew_armature(name)
    bm = bmesh.new()
    all_weights: dict[bmesh.types.BMVert, dict[str, float]] = {}

    def reg(wmap: dict[bmesh.types.BMVert, dict[str, float]]):
        all_weights.update(wmap)

    # 1. Unified connected coverall torso + hip seat + neck collar -> neck skin
    torso_rings = [
        (Vector((0.0, 0.006, 0.835)), 0.145, 0.098, {"pelvis": 1.0}),
        (Vector((0.0, 0.004, 0.885)), 0.160, 0.106, {"pelvis": 0.96, "spine": 0.04}),
        (Vector((0.0, 0.002, 0.945)), 0.156, 0.108, {"pelvis": 0.82, "spine": 0.18}),
        (Vector((0.0, -0.004, 1.035)), 0.144, 0.104, {"pelvis": 0.25, "spine": 0.75}),
        (Vector((0.0, -0.008, 1.160)), 0.162, 0.114, {"spine": 0.62, "chest": 0.38}),
        (Vector((0.0, -0.008, 1.288)), 0.176, 0.114, {"chest": 0.90, "spine": 0.10}),
        (Vector((0.0, -0.004, 1.356)), 0.166, 0.105, {"chest": 0.90, "neck": 0.10}),
        (Vector((0.0, -0.002, 1.398)), 0.142, 0.094, {"chest": 0.72, "neck": 0.28}),
        (Vector((0.0, 0.0, 1.435)), 0.104, 0.084, {"chest": 0.45, "neck": 0.55}),
    ]
    reg(_add_lofted_part(bm, torso_rings, n_seg=24, mat_idx=IDX_SUIT))

    # Tailored beveled coverall collar ring bridging torso shoulder line up around bare neck
    collar_rings = [
        (Vector((0.0, -0.001, 1.425)), 0.088, 0.084, {"chest": 0.45, "neck": 0.55}),
        (Vector((0.0, -0.002, 1.442)), 0.084, 0.080, {"chest": 0.32, "neck": 0.68}),
        (Vector((0.0, -0.003, 1.456)), 0.072, 0.070, {"chest": 0.24, "neck": 0.76}),
        (Vector((0.0, -0.003, 1.446)), 0.060, 0.058, {"chest": 0.28, "neck": 0.72}),
    ]
    reg(_add_lofted_part(bm, collar_rings, n_seg=24, mat_idx=IDX_SUIT, cap_start=True, cap_end=False))

    # Connected collar & bare neck rising into head
    neck_rings = [
        (Vector((0.0, -0.002, 1.425)), 0.062, 0.060, {"chest": 0.40, "neck": 0.60}),
        (Vector((0.0, -0.006, 1.475)), 0.056, 0.056, {"neck": 0.85, "head": 0.15}),
        (Vector((0.0, -0.008, 1.535)), 0.060, 0.062, {"neck": 0.25, "head": 0.75}),
    ]
    reg(_add_lofted_part(bm, neck_rings, n_seg=18, mat_idx=IDX_SKIN))

    # Tailored shirt & tie cleanly nested flush behind jacket lapels (no floating white rectangle!)
    if is_passenger or is_engineer:
        reg(_add_weighted_box(bm, Vector((0.0, -0.086, 1.388)), (0.030, 0.008, 0.042), {"chest": 0.9, "neck": 0.1}, IDX_SCLERA, bevel=0.002))
        reg(_add_weighted_box(bm, Vector((0.0, -0.095, 1.320)), (0.016, 0.006, 0.102), {"chest": 0.82, "spine": 0.18}, IDX_HARNESS, bevel=0.002))
        for sx in (1.0, -1.0):
            reg(_add_weighted_box(bm, Vector((sx * 0.028, -0.097, 1.355)), (0.024, 0.010, 0.072), {"chest": 0.9, "neck": 0.1}, IDX_SUIT, (0.0, sx * 0.22, 0.0), bevel=0.003))
    else:
        reg(_add_weighted_box(bm, Vector((0.0, -0.106, 1.385)), (0.010, 0.006, 0.036), {"chest": 1.0}, IDX_BRASS, bevel=0.001))
        reg(_add_weighted_box(bm, Vector((0.084, -0.102, 1.29)), (0.048, 0.007, 0.058), {"chest": 1.0}, IDX_SUIT, (0.0, -0.06, 0.0), bevel=0.002))
        reg(_add_weighted_box(bm, Vector((-0.084, -0.102, 1.29)), (0.048, 0.007, 0.058), {"chest": 1.0}, IDX_SUIT, (0.0, 0.06, 0.0), bevel=0.002))

    # Contoured safety harness belt & curved slim shoulder straps hugging torso shell surface cleanly (bathyscaphe crew only)
    if not (is_passenger or is_engineer or is_worker):
        reg(_add_lofted_part(bm, [
            (Vector((0.0, -0.003, 0.995)), 0.148, 0.109, {"pelvis": 0.55, "spine": 0.45}),
            (Vector((0.0, -0.005, 1.032)), 0.147, 0.108, {"pelvis": 0.35, "spine": 0.65}),
        ], n_seg=24, mat_idx=IDX_HARNESS))
        reg(_add_weighted_box(bm, Vector((0.0, -0.111, 1.014)), (0.038, 0.012, 0.036), {"pelvis": 0.5, "spine": 0.5}, IDX_BRASS, bevel=0.002))
        for sx in (1.0, -1.0):
            strap_pts = [
                (Vector((sx * 0.080, -0.102, 1.040)), {"pelvis": 0.25, "spine": 0.75}),
                (Vector((sx * 0.095, -0.111, 1.160)), {"spine": 0.60, "chest": 0.40}),
                (Vector((sx * 0.102, -0.112, 1.290)), {"chest": 0.90, "spine": 0.10}),
                (Vector((sx * 0.108, -0.088, 1.385)), {"chest": 0.95, "neck": 0.05}),
                (Vector((sx * 0.108, 0.002, 1.428)), {"chest": 0.95, "neck": 0.05}),
                (Vector((sx * 0.092, 0.098, 1.280)), {"chest": 0.90, "spine": 0.10}),
                (Vector((sx * 0.080, 0.098, 1.040)), {"pelvis": 0.25, "spine": 0.75}),
            ]
            for pi in range(len(strap_pts) - 1):
                p0, w0 = strap_pts[pi]
                p1, w1 = strap_pts[pi + 1]
                mid_w = {k: (w0.get(k, 0.0) + w1.get(k, 0.0)) * 0.5 for k in set(w0) | set(w1)}
                seg_d = p1 - p0
                mid_p = 0.5 * (p0 + p1)
                q_seg = Vector((0.0, 0.0, 1.0)).rotation_difference(seg_d.normalized()).to_euler()
                reg(_add_weighted_box(bm, mid_p, (0.024, 0.008, seg_d.length + 0.012), mid_w, IDX_HARNESS, q_seg, bevel=0.002))

    # 2. Connected Arms (continuous sculpted shoulder-deltoid sleeve -> forearm -> cuff -> hand; ZERO pinched sphere seam!)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        clav = f"clavicle.{side}"
        ua = f"upper_arm.{side}"
        fa = f"forearm.{side}"
        hd = f"hand.{side}"
        arm_rings = [
            (Vector((sx * 0.095, 0.002, 1.365)), 0.064, 0.066, {"chest": 0.65, clav: 0.25, ua: 0.10}),
            (Vector((sx * 0.138, 0.004, 1.340)), 0.056, 0.058, {"chest": 0.25, clav: 0.45, ua: 0.30}),
            (Vector((sx * 0.172, 0.008, 1.298)), 0.050, 0.052, {clav: 0.20, ua: 0.80}),
            (Vector((sx * 0.194, 0.012, 1.240)), 0.047, 0.049, {ua: 0.95, clav: 0.05}),
            (Vector((sx * 0.212, 0.016, 1.130)), 0.045, 0.045, {ua: 0.52, fa: 0.48}),
            (Vector((sx * 0.222, -0.010, 0.995)), 0.043, 0.043, {fa: 1.0}),
            (Vector((sx * 0.228, -0.030, 0.905)), 0.041, 0.040, {fa: 1.0}),
        ]
        reg(_add_lofted_part(bm, arm_rings, n_seg=18, mat_idx=IDX_SUIT))
        # Tapered wrist cleanly exiting sleeve cuff -> rounded sculpted palm -> naturally curled fingers (leather-gloved for workers)
        hand_mat_idx = IDX_HARNESS if is_worker else IDX_SKIN
        hand_rings = [
            (Vector((sx * 0.228, -0.032, 0.912)), 0.026, 0.021, {fa: 0.70, hd: 0.30}),
            (Vector((sx * 0.228, -0.036, 0.882)), 0.028, 0.020, {fa: 0.25, hd: 0.75}),
            (Vector((sx * 0.228, -0.044, 0.850)), 0.033, 0.019, {hd: 1.0}),
            (Vector((sx * 0.228, -0.052, 0.816)), 0.034, 0.017, {hd: 1.0}),
            (Vector((sx * 0.228, -0.054, 0.802)), 0.028, 0.013, {hd: 1.0}),
        ]
        reg(_add_lofted_part(bm, hand_rings, n_seg=14, mat_idx=hand_mat_idx))
        # 4 distinct tapered fingers curving into a ~30mm C-grip toward palm side (-Y)
        for fi, fx_off in enumerate((-0.021, -0.007, 0.007, 0.021)):
            flen = 0.056 if fi in (1, 2) else (0.048 if fi == 0 else 0.040)
            scale_f = flen / 0.056
            fx = sx * 0.228 + fx_off
            reg(_add_lofted_part(bm, [
                (Vector((fx, -0.054, 0.806)), 0.0076, 0.0076, {hd: 1.0}),
                (Vector((fx, -0.054 - 0.026 * scale_f, 0.806 - 0.018 * scale_f)), 0.0070, 0.0070, {hd: 1.0}),
                (Vector((fx - sx * 0.002, -0.054 - 0.032 * scale_f, 0.806 - 0.038 * scale_f)), 0.0060, 0.0060, {hd: 1.0}),
                (Vector((fx - sx * 0.004, -0.054 - 0.014 * scale_f, 0.806 - 0.034 * scale_f)), 0.0048, 0.0048, {hd: 1.0}),
            ], n_seg=8, mat_idx=hand_mat_idx))
        # Opposable thumb wrapped forward and inward opposing the C-grip fingers
        reg(_add_lofted_part(bm, [
            (Vector((sx * 0.207, -0.050, 0.848)), 0.0105, 0.0105, {hd: 1.0}),
            (Vector((sx * 0.189, -0.074, 0.822)), 0.0088, 0.0088, {hd: 1.0}),
            (Vector((sx * 0.201, -0.086, 0.798)), 0.0074, 0.0074, {hd: 1.0}),
            (Vector((sx * 0.215, -0.078, 0.790)), 0.0062, 0.0062, {hd: 1.0}),
        ], n_seg=10, mat_idx=hand_mat_idx))

        if side == "L" and not (is_passenger or is_engineer or is_worker):
            # Brass chronometer wristband wrapped cleanly around sleeve cuff (zero Z-fighting with hand!)
            reg(_add_lofted_part(bm, [
                (Vector((sx * 0.228, -0.028, 0.924)), 0.046, 0.044, {fa: 1.0}),
                (Vector((sx * 0.228, -0.030, 0.908)), 0.046, 0.044, {fa: 1.0}),
            ], n_seg=16, mat_idx=IDX_BRASS))

    # 3. Connected Legs & Boots (padded hip bridge + flared trouser cuff overlapping narrow boot shaft)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        th = f"thigh.{side}"
        sh = f"shin.{side}"
        ft = f"foot.{side}"
        reg(_add_weighted_sphere(
            bm, Vector((sx * 0.058, 0.002, 0.880)), (0.076, 0.078, 0.076),
            {"pelvis": 0.72, th: 0.28}, IDX_SUIT, u_seg=16, v_seg=12,
        ))
        leg_rings = [
            (Vector((sx * 0.076, 0.002, 0.922)), 0.095, 0.096, {"pelvis": 0.85, th: 0.15}),
            (Vector((sx * 0.096, -0.004, 0.750)), 0.082, 0.084, {th: 1.0}),
            (Vector((sx * 0.100, -0.014, 0.560)), 0.068, 0.070, {th: 0.92, sh: 0.08}),
            (Vector((sx * 0.102, -0.016, 0.475)), 0.063, 0.065, {th: 0.48, sh: 0.52}),
            (Vector((sx * 0.100, 0.0, 0.290)), 0.058, 0.060, {sh: 1.0}),
            (Vector((sx * 0.098, 0.006, 0.130)), 0.058, 0.060, {sh: 0.90, ft: 0.10}),
        ]
        reg(_add_lofted_part(bm, leg_rings, n_seg=18, mat_idx=IDX_SUIT))
        # Narrow leather boot collar inside pant hem -> solid ankle -> sculpted toe cap
        reg(_add_lofted_part(bm, [
            (Vector((sx * 0.098, 0.006, 0.145)), 0.042, 0.044, {sh: 0.60, ft: 0.40}),
            (Vector((sx * 0.098, -0.008, 0.065)), 0.046, 0.058, {ft: 1.0}),
            (Vector((sx * 0.098, -0.052, 0.034)), 0.052, 0.098, {ft: 1.0}),
            (Vector((sx * 0.098, -0.056, 0.005)), 0.056, 0.106, {ft: 1.0}),
        ], n_seg=16, mat_idx=IDX_BOOTS))

    # 4. Expressive Sculpted Documentary Head, Nose, Ears, Jaw, Eyes, Brows, Hair & Gear
    head_w = {"head": 1.0}
    reg(_add_lofted_part(bm, [
        (Vector((0.0, -0.014, 1.525)), 0.066, 0.074, {"neck": 0.20, "head": 0.72, "jaw": 0.08}),
        (Vector((0.0, -0.022, 1.565)), 0.082, 0.094, {"head": 0.80, "jaw": 0.20}),
        (Vector((0.0, -0.016, 1.618)), 0.092, 0.102, head_w),
        (Vector((0.0, -0.010, 1.668)), 0.094, 0.105, head_w),
        (Vector((0.0, -0.005, 1.716)), 0.078, 0.092, head_w),
        (Vector((0.0, 0.0, 1.744)), 0.042, 0.052, head_w),
    ], n_seg=24, mat_idx=IDX_SKIN))

    # Nose bridge & nostrils
    reg(_add_lofted_part(bm, [
        (Vector((0.0, -0.106, 1.630)), 0.010, 0.014, head_w),
        (Vector((0.0, -0.122, 1.600)), 0.015, 0.018, head_w),
        (Vector((0.0, -0.114, 1.592)), 0.017, 0.014, head_w),
    ], n_seg=12, mat_idx=IDX_SKIN))

    # Sculpted curved lip line resting cleanly flush on mouth contour
    reg(_add_weighted_torus_or_tube(
        bm,
        [Vector((-0.020, -0.110, 1.568)), Vector((0.0, -0.114, 1.567)), Vector((0.020, -0.110, 1.568))],
        [0.004, 0.005, 0.004],
        {"head": 0.60, "jaw": 0.40},
        IDX_LIP,
        n_seg=8,
    ))

    # Ears, Eyes (sclera + iris + pupil), Upper Eyelids & Sculpted Brow Ridge
    for side, sx in (("L", 1.0), ("R", -1.0)):
        reg(_add_weighted_sphere(bm, Vector((sx * 0.094, -0.008, 1.615)), (0.014, 0.022, 0.030), head_w, IDX_SKIN))
        eye_c = Vector((sx * 0.036, -0.1025, 1.626))
        reg(_add_weighted_sphere(bm, eye_c, (0.0175, 0.0165, 0.0165), head_w, IDX_SCLERA, u_seg=16, v_seg=12))
        reg(_add_weighted_sphere(bm, eye_c + Vector((0.0, -0.0115, 0.0)), (0.0112, 0.0075, 0.0112), head_w, IDX_IRIS, u_seg=14, v_seg=10))
        reg(_add_weighted_sphere(bm, eye_c + Vector((0.0, -0.0158, 0.0)), (0.0062, 0.0050, 0.0062), head_w, IDX_PUPIL, u_seg=12, v_seg=8))
        reg(_add_weighted_sphere(bm, eye_c + Vector((0.0, 0.001, 0.0125)), (0.0190, 0.0165, 0.0110), {f"eyelid.{side}": 1.0}, IDX_SKIN, u_seg=14, v_seg=10))
        reg(_add_weighted_box(
            bm,
            Vector((sx * 0.037, -0.107, 1.646)),
            (0.042, 0.014, 0.012),
            head_w,
            IDX_SKIN,
            rot_euler=(0.0, sx * 0.08, sx * -0.10),
            bevel=0.004,
        ))
        reg(_add_weighted_box(
            bm,
            Vector((sx * 0.037, -0.111, 1.649)),
            (0.040, 0.012, 0.011),
            {f"brow.{side}": 1.0},
            IDX_HAIR,
            rot_euler=(0.0, sx * 0.08, sx * -0.12),
            bevel=0.003,
        ))

    # Hair cap embracing scalp & sideburns naturally behind ears
    reg(_add_weighted_sphere(bm, Vector((0.0, 0.014, 1.668)), (0.102, 0.114, 0.088), head_w, IDX_HAIR, u_seg=22, v_seg=14))
    reg(_add_weighted_sphere(bm, Vector((0.0, -0.012, 1.716)), (0.092, 0.094, 0.044), head_w, IDX_HAIR, u_seg=18, v_seg=12))
    for sx in (1.0, -1.0):
        reg(_add_weighted_sphere(bm, Vector((sx * 0.086, -0.016, 1.648)), (0.015, 0.024, 0.038), head_w, IDX_HAIR, u_seg=12, v_seg=8))
    if is_piccard:
        reg(_add_weighted_sphere(bm, Vector((-0.020, -0.028, 1.724)), (0.086, 0.088, 0.036), head_w, IDX_HAIR, u_seg=18, v_seg=12, rot_euler=(0.12, -0.14, 0.0)))
        # Classic round brass wire spectacles
        for sx in (1.0, -1.0):
            pts = [
                Vector((sx * 0.036 + math.cos(2 * math.pi * k / 16) * 0.022, -0.114, 1.628 + math.sin(2 * math.pi * k / 16) * 0.020))
                for k in range(16)
            ]
            reg(_add_weighted_torus_or_tube(bm, pts, [0.0022] * 16, head_w, IDX_BRASS, n_seg=6, closed=True))
            reg(_add_weighted_torus_or_tube(
                bm,
                [Vector((sx * 0.058, -0.114, 1.630)), Vector((sx * 0.094, -0.060, 1.630)), Vector((sx * 0.094, -0.006, 1.628))],
                [0.002, 0.002, 0.002],
                head_w,
                IDX_BRASS,
                n_seg=6,
            ))
        reg(_add_weighted_torus_or_tube(bm, [Vector((-0.014, -0.116, 1.631)), Vector((0.014, -0.116, 1.631))], [0.002, 0.002], head_w, IDX_BRASS, n_seg=6))
    elif not (is_passenger or is_engineer or is_worker):
        # Naval headset earcups + spring headband + coiled steel boom mic (bathyscaphe crew only)
        for sx in (1.0, -1.0):
            reg(_add_weighted_sphere(bm, Vector((sx * 0.102, -0.006, 1.618)), (0.020, 0.032, 0.038), head_w, IDX_BOOTS, u_seg=14, v_seg=10))
        reg(_add_weighted_torus_or_tube(
            bm,
            [Vector((-0.104, -0.004, 1.64)), Vector((-0.095, -0.002, 1.725)), Vector((0.0, 0.0, 1.762)), Vector((0.095, -0.002, 1.725)), Vector((0.104, -0.004, 1.64))],
            [0.006, 0.006, 0.007, 0.006, 0.006],
            head_w,
            IDX_BRASS,
            n_seg=8,
        ))
        reg(_add_weighted_torus_or_tube(
            bm,
            [Vector((-0.105, -0.020, 1.605)), Vector((-0.095, -0.075, 1.580)), Vector((-0.032, -0.112, 1.564))],
            [0.003, 0.003, 0.006],
            head_w,
            IDX_BOOTS,
            n_seg=8,
        ))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    mesh_obj = bpy.data.objects.new(f"{name}_Body", mesh)
    link_obj(mesh_obj)
    for m in materials:
        mesh_obj.data.materials.append(m)

    # Create explicit vertex groups and populate weights 1:1 from dict
    vg_cache: dict[str, bpy.types.VertexGroup] = {}
    for v_idx, wdict in enumerate(all_weights.values()):
        pass  # keep vertex indices authoritative via mesh.vertices order
    v_list = list(all_weights.keys())
    # Re-create weights indexed by numeric vertex index before bm.free? Wait: bm.to_mesh preserves creation order!
    # Safer: build weight list directly in creation order from all_weights.values()
    weights_by_idx = list(all_weights.values())
    for vi, wdict in enumerate(weights_by_idx):
        for bname, wval in wdict.items():
            vg = vg_cache.get(bname)
            if vg is None:
                vg = mesh_obj.vertex_groups.new(name=bname)
                vg_cache[bname] = vg
            vg.add([vi], float(wval), "REPLACE")

    mesh_obj.parent = arm_obj
    arm_mod = mesh_obj.modifiers.new("Armature", "ARMATURE")
    arm_mod.object = arm_obj
    set_smooth_with_sharp_edges(mesh_obj, angle_deg=44.0)
    return arm_obj, mesh_obj


def _aim_bone_world(arm_obj, bone_name: str, target_dir_world: Vector, roll_deg: float = 0.0) -> None:
    """Orient a pose bone deterministically so its rest axis points along ``target_dir_world``."""
    pb = arm_obj.pose.bones[bone_name]
    bone = pb.bone
    # Bone's rest direction in armature object space is (+Y in local bone matrix -> bone.matrix_local)
    rest_vec = (bone.matrix_local.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
    tgt_dir = target_dir_world.normalized()
    world_q = rest_vec.rotation_difference(tgt_dir)

    if abs(roll_deg) > 1e-4:
        world_q = Quaternion(tgt_dir, math.radians(roll_deg)) @ world_q

    if pb.parent is not None:
        parent_mat = pb.parent.matrix.to_3x3()
        # Local basis alignment in Blender pose bone: rotation_quaternion applies inside parent-aligned rest frame
        # Use direct pose matrix construction to keep composition exact!
        target_basis = world_q.to_matrix() @ bone.matrix_local.to_3x3()
        pb.rotation_quaternion = (pb.matrix_basis.inverted().to_3x3() if False else (
            (parent_mat @ (bone.parent.matrix_local.to_3x3().inverted() @ bone.matrix_local.to_3x3())).inverted()
            @ target_basis
        )).to_quaternion()
    else:
        pb.rotation_quaternion = (bone.matrix_local.to_3x3().inverted() @ (world_q.to_matrix() @ bone.matrix_local.to_3x3())).to_quaternion()


# Presets tuned for Trieste cramped 2-meter sphere & standing cutaway gestures
CREW_POSES: dict[str, dict] = {
    "seated_tense": {
        "pelvis_dz": -0.34,
        "pelvis": (0.0, 0.04, 1.0),
        "spine": (0.0, -0.22, 0.98),
        "chest": (0.0, -0.26, 0.96),
        "neck": (0.0, -0.08, 1.0),
        "head": (0.06, -0.18, 0.98),
        "thigh.L": (0.14, -0.96, -0.18),
        "shin.L": (0.02, -0.12, -0.99),
        "foot.L": (0.0, -0.98, -0.14),
        "thigh.R": (-0.14, -0.96, -0.18),
        "shin.R": (-0.02, -0.12, -0.99),
        "foot.R": (0.0, -0.98, -0.14),
        "clavicle.L": (0.98, -0.14, 0.10),
        "upper_arm.L": (0.20, -0.36, -0.91),
        "forearm.L": (-0.14, -0.95, 0.28),
        "hand.L": (-0.18, -0.96, 0.12),
        "clavicle.R": (-0.98, -0.14, 0.10),
        "upper_arm.R": (-0.22, -0.34, -0.91),
        "forearm.R": (0.16, -0.94, 0.28),
        "hand.R": (0.18, -0.96, 0.10),
        "eyelid_lift": 0.10,
        "brow_lift": -0.05,
        "jaw_open": 0.0,
    },
    "braced_startle": {
        "pelvis_dz": -0.35,
        "pelvis": (0.0, 0.10, 1.0),
        "spine": (0.0, -0.06, 0.99),
        "chest": (0.0, 0.08, 0.99),
        "neck": (0.0, 0.08, 0.99),
        "head": (0.10, -0.18, 0.98),
        "thigh.L": (0.18, -0.94, -0.22),
        "shin.L": (0.02, -0.18, -0.98),
        "foot.L": (0.0, -0.98, -0.10),
        "thigh.R": (-0.18, -0.94, -0.22),
        "shin.R": (-0.02, -0.18, -0.98),
        "foot.R": (0.0, -0.98, -0.10),
        "clavicle.L": (0.96, -0.14, 0.08),
        "upper_arm.L": (0.20, -0.44, -0.87),
        "forearm.L": (-0.34, -0.86, -0.36),
        "hand.L": (-0.28, -0.90, -0.32),
        "clavicle.R": (-0.94, -0.16, 0.14),
        "upper_arm.R": (-0.30, -0.54, -0.78),
        "forearm.R": (0.26, -0.82, 0.12),
        "hand.R": (0.16, -0.90, 0.04),
        "rolls": {"forearm.L": -75.0, "hand.L": -75.0, "forearm.R": 65.0, "hand.R": 70.0},
        "eyelid_lift": 0.36,
        "brow_lift": 0.32,
        "jaw_open": 0.16,
    },
    "lean_inspect": {
        "pelvis_dz": -0.34,
        "pelvis": (0.0, -0.02, 1.0),
        "spine": (0.0, -0.34, 0.94),
        "chest": (0.0, -0.38, 0.92),
        "neck": (0.0, -0.12, 0.99),
        "head": (-0.06, -0.30, 0.95),
        "thigh.L": (0.14, -0.96, -0.18),
        "shin.L": (0.02, -0.12, -0.99),
        "foot.L": (0.0, -0.98, -0.14),
        "thigh.R": (-0.14, -0.96, -0.18),
        "shin.R": (-0.02, -0.12, -0.99),
        "foot.R": (0.0, -0.98, -0.14),
        "clavicle.L": (0.98, -0.10, 0.05),
        "upper_arm.L": (0.18, -0.48, -0.86),
        "forearm.L": (-0.20, -0.90, 0.38),
        "hand.L": (-0.22, -0.92, 0.25),
        "clavicle.R": (-0.96, -0.20, 0.14),
        "upper_arm.R": (-0.28, -0.68, -0.67),
        "forearm.R": (0.08, -0.94, 0.34),
        "hand.R": (0.10, -0.95, 0.22),
        "eyelid_lift": -0.05,
        "brow_lift": -0.14,
        "jaw_open": 0.0,
    },
    "calm_relief": {
        "pelvis_dz": -0.34,
        "pelvis": (0.0, 0.06, 1.0),
        "spine": (0.0, -0.10, 0.99),
        "chest": (0.0, -0.12, 0.99),
        "neck": (0.0, -0.04, 1.0),
        "head": (-0.14, -0.20, 0.97),
        "thigh.L": (0.14, -0.96, -0.18),
        "shin.L": (0.02, -0.12, -0.99),
        "foot.L": (0.0, -0.98, -0.14),
        "thigh.R": (-0.14, -0.96, -0.18),
        "shin.R": (-0.02, -0.12, -0.99),
        "foot.R": (0.0, -0.98, -0.14),
        "clavicle.L": (0.99, -0.06, 0.02),
        "upper_arm.L": (0.20, -0.22, -0.95),
        "forearm.L": (-0.18, -0.92, -0.34),
        "hand.L": (-0.16, -0.94, -0.28),
        "clavicle.R": (-0.99, -0.06, 0.02),
        "upper_arm.R": (-0.20, -0.22, -0.95),
        "forearm.R": (0.18, -0.92, -0.34),
        "hand.R": (0.16, -0.94, -0.28),
        "rolls": {"forearm.L": -75.0, "hand.L": -75.0, "forearm.R": 75.0, "hand.R": 75.0},
        "eyelid_lift": 0.16,
        "brow_lift": 0.12,
        "jaw_open": 0.02,
    },
    "passenger_relaxed": {
        "pelvis_dz": -0.39,
        "pelvis": (0.0, 0.02, 1.0),
        "spine": (0.0, -0.02, 1.0),
        "chest": (0.0, -0.03, 1.0),
        "neck": (0.0, -0.02, 1.0),
        "head": (-0.04, -0.10, 0.995),
        "thigh.L": (0.11, -0.99, -0.03),
        "shin.L": (0.01, -0.03, -0.999),
        "foot.L": (0.0, -0.99, -0.08),
        "thigh.R": (-0.11, -0.99, -0.03),
        "shin.R": (-0.01, -0.03, -0.999),
        "foot.R": (0.0, -0.99, -0.08),
        "clavicle.L": (0.99, -0.04, 0.0),
        "upper_arm.L": (0.06, -0.22, -0.97),
        "forearm.L": (-0.34, -0.76, -0.55),
        "hand.L": (-0.28, -0.84, -0.46),
        "clavicle.R": (-0.99, -0.04, 0.0),
        "upper_arm.R": (-0.06, -0.22, -0.97),
        "forearm.R": (0.34, -0.76, -0.55),
        "hand.R": (0.28, -0.84, -0.46),
        "rolls": {"forearm.L": -70.0, "hand.L": -70.0, "forearm.R": 70.0, "hand.R": 70.0},
        "eyelid_lift": 0.16,
        "brow_lift": 0.10,
        "jaw_open": 0.0,
    },
    "standing_push": {
        "pelvis_dz": 0.0,
        "pelvis": (0.0, -0.06, 1.0),
        "spine": (0.0, -0.14, 0.99),
        "chest": (0.0, -0.18, 0.98),
        "neck": (0.0, -0.06, 1.0),
        "head": (0.0, -0.22, 0.97),
        "thigh.L": (0.05, -0.08, -0.99),
        "shin.L": (0.02, 0.06, -0.99),
        "foot.L": (0.0, -0.99, -0.05),
        "thigh.R": (-0.05, -0.04, -0.99),
        "shin.R": (-0.02, 0.08, -0.99),
        "foot.R": (0.0, -0.99, -0.05),
        "clavicle.L": (0.98, -0.10, 0.04),
        "upper_arm.L": (0.14, -0.68, -0.72),
        "forearm.L": (-0.08, -0.96, -0.26),
        "hand.L": (-0.06, -0.95, -0.28),
        "clavicle.R": (-0.98, -0.10, 0.04),
        "upper_arm.R": (-0.14, -0.68, -0.72),
        "forearm.R": (0.08, -0.96, -0.26),
        "hand.R": (0.06, -0.95, -0.28),
        "eyelid_lift": 0.05,
        "brow_lift": -0.04,
        "jaw_open": 0.0,
    },
    "standing_alert": {
        "pelvis_dz": -0.025,
        "pelvis": (0.0, 0.04, 1.0),
        "spine": (0.0, 0.08, 0.99),
        "chest": (0.0, 0.14, 0.99),
        "neck": (0.0, 0.12, 0.99),
        "head": (0.0, 0.25, 0.96),
        "thigh.L": (0.08, -0.10, -0.99),
        "shin.L": (0.02, 0.04, -0.99),
        "foot.L": (0.0, -0.99, -0.04),
        "thigh.R": (-0.08, -0.06, -0.99),
        "shin.R": (-0.02, 0.06, -0.99),
        "foot.R": (0.0, -0.99, -0.04),
        "clavicle.L": (0.96, -0.14, 0.08),
        "upper_arm.L": (0.28, -0.45, -0.84),
        "forearm.L": (-0.22, -0.88, 0.42),
        "hand.L": (-0.18, -0.90, 0.38),
        "clavicle.R": (-0.96, -0.14, 0.08),
        "upper_arm.R": (-0.28, -0.45, -0.84),
        "forearm.R": (0.22, -0.88, 0.42),
        "hand.R": (0.18, -0.90, 0.38),
        "eyelid_lift": 0.45,
        "brow_lift": 0.35,
        "jaw_open": 0.28,
    },
    "standing_study": {
        "pelvis_dz": -0.025,
        "pelvis": (0.0, 0.02, 1.0),
        "spine": (0.04, -0.10, 0.99),
        "chest": (0.06, -0.16, 0.98),
        "neck": (0.04, -0.14, 0.99),
        "head": (0.04, -0.22, 0.97),
        "thigh.L": (0.08, -0.06, -0.99),
        "shin.L": (0.02, 0.04, -0.99),
        "foot.L": (0.0, -0.99, -0.04),
        "thigh.R": (-0.08, -0.04, -0.99),
        "shin.R": (-0.02, 0.06, -0.99),
        "foot.R": (0.0, -0.99, -0.04),
        "clavicle.L": (0.98, -0.06, -0.04),
        "upper_arm.L": (0.14, -0.18, -0.97),
        "forearm.L": (-0.08, -0.52, -0.85),
        "hand.L": (-0.06, -0.60, -0.80),
        "clavicle.R": (-0.96, -0.14, 0.04),
        "upper_arm.R": (-0.22, -0.45, -0.86),
        "forearm.R": (0.14, -0.92, 0.36),
        "hand.R": (0.12, -0.95, 0.28),
        "eyelid_lift": 0.12,
        "brow_lift": -0.08,
        "jaw_open": 0.0,
    },
}


def apply_crew_pose(arm_obj, pose_name: str, keyframe: int | None = None, head_yaw_deg: float = 0.0) -> None:
    """Apply an articulated world-aimed preset pose to ``arm_obj`` (optionally inserting keyframes)."""
    spec = CREW_POSES[pose_name]
    pelvis = arm_obj.pose.bones["pelvis"]
    # Convert desired armature-space vertical Z drop into pelvis bone-rest local coordinates (since bone +Y is armature +Z!)
    pelvis.location = pelvis.bone.matrix_local.to_3x3().inverted() @ Vector((0.0, 0.0, float(spec["pelvis_dz"])))
    if keyframe is not None:
        pelvis.keyframe_insert(data_path="location", frame=keyframe)

    chain_order = [
        "pelvis",
        "spine",
        "chest",
        "neck",
        "head",
        "clavicle.L",
        "upper_arm.L",
        "forearm.L",
        "hand.L",
        "clavicle.R",
        "upper_arm.R",
        "forearm.R",
        "hand.R",
        "thigh.L",
        "shin.L",
        "foot.L",
        "thigh.R",
        "shin.R",
        "foot.R",
    ]
    bpy.context.view_layer.update()
    rolls = spec.get("rolls", {})
    for bname in chain_order:
        v = Vector(spec[bname])
        roll = head_yaw_deg if bname == "head" else float(rolls.get(bname, 0.0))
        _aim_bone_world(arm_obj, bname, v, roll_deg=roll)
        bpy.context.view_layer.update()
        if keyframe is not None:
            arm_obj.pose.bones[bname].keyframe_insert(data_path="rotation_quaternion", frame=keyframe)

    # Expressive face bones (brows, eyelids, jaw)
    eye_lift = float(spec.get("eyelid_lift", 0.0))
    brow_lift = float(spec.get("brow_lift", 0.0))
    jaw_open = float(spec.get("jaw_open", 0.0))

    for side, sx in (("L", 1.0), ("R", -1.0)):
        eb = arm_obj.pose.bones[f"eyelid.{side}"]
        eb.rotation_quaternion = Euler((eye_lift, 0.0, 0.0), "XYZ").to_quaternion()
        br = arm_obj.pose.bones[f"brow.{side}"]
        br.rotation_quaternion = Euler((0.0, sx * brow_lift * 0.4, 0.0), "XYZ").to_quaternion()
        br.location = Vector((0.0, 0.0, brow_lift * 0.015))
        if keyframe is not None:
            eb.keyframe_insert(data_path="rotation_quaternion", frame=keyframe)
            br.keyframe_insert(data_path="rotation_quaternion", frame=keyframe)
            br.keyframe_insert(data_path="location", frame=keyframe)

    jw = arm_obj.pose.bones["jaw"]
    jw.rotation_quaternion = Euler((jaw_open, 0.0, 0.0), "XYZ").to_quaternion()
    if keyframe is not None:
        jw.keyframe_insert(data_path="rotation_quaternion", frame=keyframe)
    bpy.context.view_layer.update()
