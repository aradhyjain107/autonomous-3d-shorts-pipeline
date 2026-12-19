"""Reusable manifold watertight Blender 5.3 cutaway & stylized character geometry builders."""

import math
import bmesh
import bpy
from mathutils import Euler, Vector


def link_obj(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


def set_smooth_with_sharp_edges(obj, angle_deg: float = 36.0, flat_material_indices: tuple[int, ...] = ()) -> None:
    if obj.type != "MESH":
        return
    mesh = obj.data
    flat_set = set(flat_material_indices)
    for p in mesh.polygons:
        p.use_smooth = p.material_index not in flat_set
    # Preserve crisp machined cut faces via sharp-edge attribute when supported in Blender 5.x
    bm = bmesh.new()
    bm.from_mesh(mesh)
    thresh = math.radians(angle_deg)
    for e in bm.edges:
        if len(e.link_faces) == 2:
            if e.link_faces[0].material_index in flat_set or e.link_faces[1].material_index in flat_set:
                e.smooth = False
            else:
                ang = e.link_faces[0].normal.angle(e.link_faces[1].normal, 0.0)
                e.smooth = ang < thresh
        else:
            e.smooth = False
    bm.to_mesh(mesh)
    bm.free()


def build_watertight_half_lathe(
    name: str,
    profile_rz: list[tuple[float, float]],
    body_mat,
    cut_mat,
    location=(0.0, 0.0, 0.0),
    segments: int = 48,
    angle_span: float = math.pi,
    start_angle: float = 0.0,
):
    """Build a closed manifold watertight cutaway solid so VolumeAbsorption works cleanly in EEVEE Next.

    ``profile_rz`` must describe a closed 2D polygonal cross-section in (r, z) space (vertices connected
    in cyclic order). The curved outer/inner revolved surfaces receive ``body_mat`` (slot 0) and the
    two planar end caps at ``start_angle`` and ``start_angle + angle_span`` receive ``cut_mat`` (slot 1).
    """
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()

    n_prof = len(profile_rz)
    rings: list[list] = []
    for s in range(segments + 1):
        theta = start_angle + (angle_span * s / segments)
        ct, st = math.cos(theta), math.sin(theta)
        ring = [bm.verts.new((r * ct, r * st, z)) for (r, z) in profile_rz]
        rings.append(ring)

    # Revolved shell faces (slot 0 -> body_mat)
    for s in range(segments):
        r0, r1 = rings[s], rings[s + 1]
        for i in range(n_prof):
            ni = (i + 1) % n_prof
            pts = [r0[i], r0[ni], r1[ni], r1[i]]
            uniq = list(dict.fromkeys(pts))
            if len(uniq) >= 3:
                try:
                    f = bm.faces.new(uniq)
                    f.material_index = 0
                except ValueError:
                    pass

    # Cap both open planar cut ends cleanly (slot 1 -> cut_mat) so the volume is 100% manifold
    cap_faces = []
    for end_ring in (rings[0], list(reversed(rings[-1]))):
        if len(end_ring) >= 3:
            try:
                cf = bm.faces.new(end_ring)
                cf.material_index = 1
                cap_faces.append(cf)
            except ValueError:
                pass

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    # Ear-clip triangulate concave N-gon caps (e.g. thick C-section hollow spheres) to stop chord bridging
    valid_caps = [f for f in bm.faces if f.is_valid and f.material_index == 1 and len(f.verts) > 4]
    if valid_caps:
        res = bmesh.ops.triangulate(bm, faces=valid_caps, quad_method="BEAUTY", ngon_method="EAR_CLIP")
        for nf in res.get("faces", []):
            nf.material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(location)
    obj.data.materials.append(body_mat)
    obj.data.materials.append(cut_mat)
    link_obj(obj)
    set_smooth_with_sharp_edges(obj, angle_deg=35.0, flat_material_indices=(1,))
    return obj


def build_watertight_revolved_solid(
    name: str,
    profile_rz: list[tuple[float, float]],
    material,
    location=(0.0, 0.0, 0.0),
    segments: int = 48,
):
    """Build a closed 360-degree manifold revolved solid from a cyclic (r, z) profile."""
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    n_prof = len(profile_rz)
    rings = []
    for s in range(segments):
        theta = 2.0 * math.pi * s / segments
        ct, st = math.cos(theta), math.sin(theta)
        rings.append([bm.verts.new((r * ct, r * st, z)) for (r, z) in profile_rz])

    for s in range(segments):
        r0 = rings[s]
        r1 = rings[(s + 1) % segments]
        for i in range(n_prof):
            ni = (i + 1) % n_prof
            pts = [r0[i], r0[ni], r1[ni], r1[i]]
            uniq = list(dict.fromkeys(pts))
            if len(uniq) >= 3:
                try:
                    bm.faces.new(uniq)
                except ValueError:
                    pass

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(location)
    obj.data.materials.append(material)
    link_obj(obj)
    set_smooth_with_sharp_edges(obj, angle_deg=36.0)
    return obj


def build_stylized_crewmember(
    name_prefix: str,
    mats: dict,
    parent,
    location=(0.0, 0.0, 0.0),
    yaw_deg: float = 0.0,
    seated: bool = True,
    head_pitch_deg: float = 24.0,
    head_yaw_deg: float = 0.0,
    headset: bool = True,
):
    """Build an articulated, recognizable stylized crew member (never a chess pawn!)."""
    root = bpy.data.objects.new(f"{name_prefix}_Root", None)
    root.parent = parent
    root.location = Vector(location)
    root.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)))
    link_obj(root)

    def _part(suffix, prim_fn, loc, scale=(1, 1, 1), rot=(0, 0, 0), mat=None, p_obj=root):
        prim_fn()
        o = bpy.context.active_object
        o.name = f"{name_prefix}_{suffix}"
        o.parent = p_obj
        o.location = Vector(loc)
        o.scale = Vector(scale)
        o.rotation_euler = Euler(tuple(math.radians(a) for a in rot))
        if mat:
            o.data.materials.append(mat)
        for p in o.data.polygons:
            p.use_smooth = True
        return o

    suit = mats["jumpsuit"]
    skin = mats["skin"]
    hair = mats["hair"]
    belt_mat = mats["rubber"]
    metal = mats["steel"]

    # Pelvis & sculpted jacketed torso
    _part("Pelvis", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.145),
          (0.0, 0.0, 0.14), (1.15, 0.85, 0.80), mat=suit)
    _part("Torso", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=0.185),
          (0.0, 0.0, 0.34), (1.16, 0.78, 1.38), rot=(-6, 0, 0), mat=suit)
    _part("Belt", lambda: bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.17, depth=0.055),
          (0.0, 0.0, 0.21), (1.16, 0.82, 1.0), mat=belt_mat)
    _part("Collar", lambda: bpy.ops.mesh.primitive_torus_add(major_radius=0.085, minor_radius=0.025, major_segments=18, minor_segments=10),
          (0.0, -0.01, 0.56), (1.05, 0.95, 1.0), rot=(12, 0, 0), mat=suit)

    # Legs (seated bent thighs + shins + boots resting naturally on deck)
    for side, sx in (("L", -0.095), ("R", 0.095)):
        if seated:
            _part(f"Thigh_{side}", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.072),
                  (sx, -0.14, 0.11), (0.95, 2.05, 0.90), rot=(12, 0, -6 if side == "L" else 6), mat=suit)
            _part(f"Shin_{side}", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.056),
                  (sx * 1.04, -0.24, -0.04), (0.95, 0.95, 2.15), rot=(8, 0, 0), mat=suit)
            _part(f"Boot_{side}", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=10, radius=0.052),
                  (sx * 1.04, -0.28, -0.14), (0.85, 1.45, 0.65), mat=belt_mat)
        else:
            _part(f"Leg_{side}", lambda: bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.066, depth=0.48),
                  (sx, 0.0, -0.08), mat=suit)

    # Articulated organic arms & hands (blended shoulder caps tucked inside jacket torso, zero detached robot spheres!)
    for side, sx, roll in (("L", -0.175, 16), ("R", 0.175, -16)):
        _part(f"UpperArm_{side}", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=12, radius=0.052),
              (sx * 1.02, -0.03, 0.38), (0.88, 0.92, 2.35), rot=(-22, roll, 0), mat=suit)
        _part(f"Forearm_{side}", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=12, radius=0.044),
              (sx * 0.92, -0.16, 0.31), (0.88, 0.88, 2.25), rot=(66, -roll * 0.6, 0), mat=suit)
        _part(f"Hand_{side}", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.036),
              (sx * 0.80, -0.26, 0.34), (0.82, 1.12, 0.72), mat=skin)

    # Neck + Head Pivot (tilted upward toward the sealed hatch / forward window; Euler -X tilts gaze UP along -Y!)
    neck_pivot = bpy.data.objects.new(f"{name_prefix}_HeadPivot", None)
    neck_pivot.parent = root
    neck_pivot.location = Vector((0.0, -0.01, 0.59))
    neck_pivot.rotation_euler = Euler((math.radians(-head_pitch_deg), 0.0, math.radians(head_yaw_deg)))
    link_obj(neck_pivot)

    _part("Neck", lambda: bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.044, depth=0.10),
          (0.0, 0.0, 0.03), mat=skin, p_obj=neck_pivot)
    _part("Head", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.115),
          (0.0, -0.015, 0.155), (0.86, 0.96, 1.08), mat=skin, p_obj=neck_pivot)
    _part("Jaw", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.070),
          (0.0, -0.045, 0.095), (0.86, 0.90, 0.92), mat=skin, p_obj=neck_pivot)
    _part("NoseBridge", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.022),
          (0.0, -0.120, 0.145), (0.68, 1.25, 0.92), mat=skin, p_obj=neck_pivot)
    for side, ex in (("L", -0.096), ("R", 0.096)):
        _part(f"Ear_{side}", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=8, radius=0.024),
              (ex, -0.01, 0.145), (0.45, 0.85, 1.25), mat=skin, p_obj=neck_pivot)
        _part(f"EyeWhite_{side}", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.018),
              (ex * 0.40, -0.108, 0.168), (1.0, 0.65, 0.92), mat=mats["eye_white"], p_obj=neck_pivot)
        _part(f"EyePupil_{side}", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.0105),
              (ex * 0.40, -0.119, 0.172), mat=belt_mat, p_obj=neck_pivot)
        _part(f"Brow_{side}", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=0.012),
              (ex * 0.42, -0.114, 0.194), (1.85, 0.55, 0.42), rot=(0, 6 if side == "L" else -6, 0), mat=hair, p_obj=neck_pivot)

    # Hair crown + optional aviation/submarine headset
    _part("HairCrown", lambda: bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.118),
          (0.0, 0.005, 0.185), (0.90, 1.0, 0.92), mat=hair, p_obj=neck_pivot)
    if headset:
        _part("HeadsetBand", lambda: bpy.ops.mesh.primitive_torus_add(major_radius=0.116, minor_radius=0.012, major_segments=22, minor_segments=8),
              (0.0, -0.005, 0.175), (1.0, 0.45, 1.05), rot=(0, 90, 0), mat=metal, p_obj=neck_pivot)
        for side, ex in (("L", -0.108), ("R", 0.108)):
            _part(f"EarCup_{side}", lambda: bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.032, depth=0.024),
                  (ex, -0.01, 0.150), rot=(0, 90, 0), mat=belt_mat, p_obj=neck_pivot)

    return root


def build_streamlined_pressure_arrow(
    name: str,
    mat,
    parent=None,
    length: float = 0.72,
    radius: float = 0.042,
):
    """Build a crisp sleek 3D vector arrow pointing along -Z with beveled collar."""
    root = bpy.data.objects.new(name, None)
    if parent:
        root.parent = parent
    link_obj(root)

    head_len = min(0.20, length * 0.34)
    shaft_len = max(0.10, length - head_len)
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=radius, depth=shaft_len)
    shaft = bpy.context.active_object
    shaft.name = f"{name}_Shaft"
    shaft.parent = root
    shaft.location = Vector((0.0, 0.0, shaft_len * 0.5 + head_len))
    shaft.data.materials.append(mat)
    set_smooth_with_sharp_edges(shaft, 40.0)

    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=radius * 2.45, radius2=0.003, depth=head_len)
    head = bpy.context.active_object
    head.name = f"{name}_Head"
    head.parent = root
    head.location = Vector((0.0, 0.0, head_len * 0.5))
    head.rotation_euler = Euler((math.pi, 0.0, 0.0))
    head.data.materials.append(mat)
    set_smooth_with_sharp_edges(head, 40.0)
    return root


def build_submarine_gauge(
    name: str,
    mats: dict,
    parent=None,
    location=(0.0, 0.0, 0.0),
    radius: float = 0.14,
):
    """Build a detailed brass-bezel submarine depth/pressure dial with dark face and glowing indicator needle."""
    root = bpy.data.objects.new(name, None)
    if parent:
        root.parent = parent
    root.location = Vector(location)
    link_obj(root)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=radius, minor_radius=radius * 0.14, major_segments=28, minor_segments=10,
        rotation=(math.radians(90), 0.0, 0.0),
    )
    bezel = bpy.context.active_object
    bezel.name = f"{name}_Bezel"
    bezel.parent = root
    bezel.data.materials.append(mats["brass"])
    set_smooth_with_sharp_edges(bezel, 40.0)

    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=radius * 0.94, depth=0.03, rotation=(math.radians(90), 0.0, 0.0))
    face = bpy.context.active_object
    face.name = f"{name}_Face"
    face.parent = root
    face.data.materials.append(mats["rubber"])

    bpy.ops.mesh.primitive_torus_add(
        major_radius=radius * 0.72, minor_radius=radius * 0.035, major_segments=24, minor_segments=8,
        location=(0.0, -0.015, 0.0), rotation=(math.radians(90), 0.0, 0.0),
    )
    ring = bpy.context.active_object
    ring.name = f"{name}_ScaleArc"
    ring.parent = root
    ring.data.materials.append(mats["cyan_gauge"])

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(radius * 0.18, -0.02, radius * 0.14), rotation=(0.0, math.radians(-38), 0.0))
    needle = bpy.context.active_object
    needle.name = f"{name}_Needle"
    needle.parent = root
    needle.scale = (radius * 0.62, 0.012, radius * 0.06)
    bpy.ops.object.transform_apply(scale=True)
    needle.data.materials.append(mats["force_amber"])
    return root


def build_profile_lofted_mesh(
    name: str,
    station_profiles: list[tuple[float, list[tuple[float, float]]]],
    material,
    axis: str = "X",
    closed_loop: bool = True,
    cap_ends: bool = True,
    subsurf_levels: int = 1,
    sharp_angle_deg: float = 40.0,
    parent=None,
    location=(0.0, 0.0, 0.0),
):
    """Loft a smooth watertight 3D body through ``station_profiles=[(coord_along_axis, [(u, v), ...]), ...]``."""
    from pipeline.blender_lib.uv_pbr import ensure_uv_unwrap

    if len(station_profiles) < 2:
        raise ValueError("station_profiles requires at least 2 stations")
    n_pts = len(station_profiles[0][1])
    if n_pts < 3:
        raise ValueError("each station profile requires at least 3 points")

    bm = bmesh.new()
    ax = str(axis).upper()
    rings = []
    for s_coord, pts_2d in station_profiles:
        if len(pts_2d) != n_pts:
            raise ValueError("all station profiles must have identical vertex counts")
        ring = []
        for u, v in pts_2d:
            if ax == "X":
                co = (float(s_coord), float(u), float(v))
            elif ax == "Y":
                co = (float(u), float(s_coord), float(v))
            else:
                co = (float(u), float(v), float(s_coord))
            ring.append(bm.verts.new(co))
        rings.append(ring)

    seg_count = n_pts if closed_loop else (n_pts - 1)
    for si in range(len(rings) - 1):
        r0, r1 = rings[si], rings[si + 1]
        for pi in range(seg_count):
            ni = (pi + 1) % n_pts
            try:
                bm.faces.new([r0[pi], r0[ni], r1[ni], r1[pi]])
            except ValueError:
                pass

    if cap_ends and closed_loop:
        for cap_verts in (list(reversed(rings[0])), rings[-1]):
            try:
                bm.faces.new(cap_verts)
            except ValueError:
                pass

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    if parent is not None:
        obj.parent = parent
    obj.location = Vector(location)
    if material is not None:
        obj.data.materials.append(material)
    link_obj(obj)
    ensure_uv_unwrap(obj)
    if subsurf_levels > 0:
        sub = obj.modifiers.new("LoftSubsurf", "SUBSURF")
        sub.levels = int(subsurf_levels)
        sub.render_levels = int(subsurf_levels)
    set_smooth_with_sharp_edges(obj, angle_deg=float(sharp_angle_deg))
    return obj


def build_sculpted_rock_prototypes(
    prefix: str,
    count: int = 6,
    radius: float = 0.055,
    style: str = "river_cobble",
) -> list[bpy.types.Mesh]:
    """Build UV-unwrapped multi-harmonic river cobbles or planar-fractured angular quarry clasts (no plain spheres)."""
    import random

    meshes: list[bpy.types.Mesh] = []
    style_l = str(style).lower()
    for i in range(max(1, int(count))):
        rng = random.Random(4200 + i * 37)
        bm = bmesh.new()
        if style_l == "angular_quarry":
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=float(radius) * 1.18)
            # Clamp vertices against 8 random fracture planes so mesh stays 100% watertight solid angular rock
            planes = [
                (
                    Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))).normalized(),
                    float(radius) * rng.uniform(0.54, 0.88),
                )
                for _ in range(8)
            ]
            for v in bm.verts:
                for n, d in planes:
                    proj = v.co.dot(n)
                    if proj > d:
                        v.co -= n * (proj - d)
                v.co.x *= rng.uniform(0.96, 1.06)
                v.co.y *= rng.uniform(0.94, 1.04)
                v.co.z *= rng.uniform(0.90, 1.04)
        else:
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=float(radius))
            ax = rng.uniform(0.95, 1.32)
            ay = rng.uniform(0.78, 1.08)
            az = rng.uniform(0.56, 0.82)
            ph1, ph2, ph3 = rng.uniform(0, 6.2), rng.uniform(0, 6.2), rng.uniform(0, 6.2)
            for v in bm.verts:
                p = v.co
                disp = (
                    1.0
                    + 0.09 * math.sin(p.x * 28.0 + ph1) * math.cos(p.y * 24.0 + ph2)
                    + 0.05 * math.cos(p.z * 36.0 + ph3)
                )
                v.co.x = p.x * ax * disp
                v.co.y = p.y * ay * disp
                v.co.z = p.z * az * disp

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"{prefix}_RockProto_{style_l}_{i:02d}")
        bm.to_mesh(mesh)
        bm.free()
        for p in mesh.polygons:
            p.use_smooth = (style_l != "angular_quarry")
        # Assign simple box UVs directly on mesh
        if not mesh.uv_layers:
            mesh.uv_layers.new(name="UVMap")
        uv_data = mesh.uv_layers.active.data
        for poly in mesh.polygons:
            nx, ny, nz = abs(poly.normal.x), abs(poly.normal.y), abs(poly.normal.z)
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                if nz >= nx and nz >= ny:
                    uv_data[li].uv = (co.x * 8.0 + 0.5, co.y * 8.0 + 0.5)
                elif nx >= ny:
                    uv_data[li].uv = (co.y * 8.0 + 0.5, co.z * 8.0 + 0.5)
                else:
                    uv_data[li].uv = (co.x * 8.0 + 0.5, co.z * 8.0 + 0.5)
        meshes.append(mesh)
    return meshes


def apply_bevel(obj, width: float = 0.012, segments: int = 2, subsurf: int = 0) -> None:
    """Apply clean angle-limited Bevel (and optional Subsurf) modifiers to a mesh object."""
    if width > 0.0:
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = float(width)
        bev.segments = int(segments)
        bev.limit_method = "ANGLE"
    if subsurf > 0:
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = int(subsurf)
        sub.render_levels = int(subsurf)


def part_box(
    name: str,
    scale: tuple[float, float, float],
    loc: tuple[float, float, float],
    mat,
    parent=None,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel_w: float = 0.012,
):
    """Create a UV-unwrapped, beveled, angle-smoothed box sub-part (eliminates copy-pasted boilerplate)."""
    from pipeline.blender_lib.uv_pbr import ensure_uv_unwrap

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    bpy.ops.object.transform_apply(scale=True)
    if parent is not None:
        o.parent = parent
    o.location = Vector(loc)
    o.rotation_euler = Euler([math.radians(a) for a in rot_deg])
    ensure_uv_unwrap(o)
    if mat is not None:
        o.data.materials.append(mat)
    apply_bevel(o, bevel_w, 2)
    set_smooth_with_sharp_edges(o, 36.0)
    return o


def part_cyl(
    name: str,
    radius: float,
    depth: float,
    loc: tuple[float, float, float],
    mat,
    parent=None,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    vertices: int = 28,
    bevel_w: float = 0.006,
):
    """Create a cylinder-UV-unwrapped, beveled, angle-smoothed cylinder sub-part."""
    from pipeline.blender_lib.uv_pbr import ensure_uv_unwrap

    bpy.ops.mesh.primitive_cylinder_add(vertices=int(vertices), radius=float(radius), depth=float(depth))
    o = bpy.context.active_object
    o.name = name
    if parent is not None:
        o.parent = parent
    o.location = Vector(loc)
    o.rotation_euler = Euler([math.radians(a) for a in rot_deg])
    ensure_uv_unwrap(o, method="CYLINDER")
    if mat is not None:
        o.data.materials.append(mat)
    apply_bevel(o, bevel_w, 2)
    set_smooth_with_sharp_edges(o, 38.0)
    return o
