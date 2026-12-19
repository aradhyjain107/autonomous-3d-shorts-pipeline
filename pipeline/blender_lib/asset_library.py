"""Curated CC0 Asset Loader & Articulated 5-Finger Human Hand / Everyday Context Builders.

Replaces 3,700-line per-episode bmesh lathe scripts with reusable, subdivision-smooth,
UV-textured everyday props, environments, and a 19-bone articulated 5-finger human hand rig
with fingernails, knuckle folds, and Random-Walk SSS skin.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Vector

from pipeline.blender_lib.materials import (
    make_acrylic_glass,
    make_studio_matte_material,
    make_stylized_skin_material,
    make_textured_metal,
)
from pipeline.blender_lib.uv_pbr import (
    ensure_uv_unwrap,
    make_uv_printed_can_label_pbr,
    make_uv_wood_pbr,
)
from pipeline.config import CURATED_ASSETS_DIR


ALLOWED_MANIFEST_LICENSES = ("CC0", "PUBLIC_DOMAIN", "CC-BY-4.0", "CC_BY_4", "ORIGINAL")


def _resolve_and_verify_manifest_file(bucket: str, item_id: str, auto_hydrate: bool = True) -> tuple[dict, Path]:
    manifest_p = CURATED_ASSETS_DIR / "manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Missing curated asset manifest: {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    entry = (manifest.get(bucket) or {}).get(item_id)
    if not entry:
        raise KeyError(f"Item '{item_id}' not registered under '{bucket}' in {manifest_p}")
    lic = str(entry.get("license", "")).upper()
    if lic not in ALLOWED_MANIFEST_LICENSES:
        raise PermissionError(f"Item '{item_id}' has disallowed license '{lic}' (expected {ALLOWED_MANIFEST_LICENSES})")

    rel_file = str(entry["file"]).lstrip("/")
    abs_path = (CURATED_ASSETS_DIR / rel_file).resolve()
    abs_path.relative_to(CURATED_ASSETS_DIR.resolve())
    if not abs_path.exists() and auto_hydrate and entry.get("provider") and entry.get("remote_id"):
        from pipeline.asset_harvester import harvest_single_asset

        harvest_single_asset(provider=entry["provider"], remote_id=entry["remote_id"], asset_id=item_id, force=True)
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        entry = (manifest.get(bucket) or {}).get(item_id) or entry
        rel_file = str(entry["file"]).lstrip("/")
        abs_path = (CURATED_ASSETS_DIR / rel_file).resolve()
        abs_path.relative_to(CURATED_ASSETS_DIR.resolve())
    if not abs_path.exists():
        raise FileNotFoundError(f"Registered asset file missing: {abs_path}")

    actual_sha = hashlib.sha256(abs_path.read_bytes()).hexdigest()
    if entry.get("sha256") and actual_sha != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for curated item '{item_id}'")
    return entry, abs_path


def load_curated_cc0_asset(
    asset_id: str,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    target_max_dim: float | None = None,
    center_on_ground: bool = True,
    auto_hydrate: bool = True,
) -> bpy.types.Object:
    """Load a SHA-256-verified `.glb`/`.blend` asset from `assets_library/manifest.json`, pack textures, and ground-align."""
    _entry, asset_path = _resolve_and_verify_manifest_file("assets", asset_id, auto_hydrate=auto_hydrate)

    before_objs = set(bpy.data.objects)
    before_imgs = set(bpy.data.images)
    if asset_path.suffix.lower() in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(asset_path))
    elif asset_path.suffix.lower() == ".blend":
        with bpy.data.libraries.load(str(asset_path), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for o in data_to.objects:
            if o is not None and o.type in ("MESH", "ARMATURE", "EMPTY", "CURVE"):
                bpy.context.scene.collection.objects.link(o)
            elif o is not None:
                bpy.data.objects.remove(o, do_unlink=True)
    else:
        raise ValueError(f"Unsupported curated asset format: {asset_path.suffix}")

    # Pack any external images so compiled .blend files ship self-contained to Colab GPU
    for img in set(bpy.data.images) - before_imgs:
        if not img.packed_file and img.filepath:
            img.pack()
            assert img.packed_file is not None, f"Failed to pack image: {img.name} ({img.filepath})"

    new_objs = [o for o in bpy.data.objects if o not in before_objs]
    mesh_objs = [o for o in new_objs if o.type == "MESH" and len(o.data.vertices) > 0]

    # Measure imported world bounds before parenting so heterogeneous origins/scales normalize cleanly
    deps = bpy.context.evaluated_depsgraph_get()
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]
    for mo in mesh_objs:
        ev = mo.evaluated_get(deps)
        for corner in ev.bound_box:
            wc = ev.matrix_world @ Vector(corner)
            for i in range(3):
                mins[i] = min(mins[i], wc[i])
                maxs[i] = max(maxs[i], wc[i])

    root = bpy.data.objects.new(f"CC0_{asset_id}_Root", None)
    bpy.context.scene.collection.objects.link(root)

    top_children = [o for o in new_objs if o.parent is None]
    offset_vec = Vector((0.0, 0.0, 0.0))
    max_dim = 0.0
    if mesh_objs and maxs[0] > mins[0] - 1.0:
        dims = [max(0.0, maxs[i] - mins[i]) for i in range(3)]
        max_dim = max(dims)
        if center_on_ground:
            offset_vec = Vector((-(mins[0] + maxs[0]) * 0.5, -(mins[1] + maxs[1]) * 0.5, -mins[2]))

    for o in top_children:
        o.location = Vector(o.location) + offset_vec
        o.parent = root

    final_scale = float(scale)
    if target_max_dim is not None and max_dim > 1e-6:
        final_scale *= float(target_max_dim) / max_dim

    root.location = location
    root.rotation_euler = rotation_euler
    root.scale = (final_scale, final_scale, final_scale)
    return root


def load_scanned_pbr_material(
    material_id: str,
    name: str | None = None,
    uv_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    normal_strength: float = 0.85,
    auto_hydrate: bool = True,
    tint_color: tuple[float, float, float, float] | None = None,
    bevel_radius: float = 0.0025,
) -> bpy.types.Material:
    """Build a packed Principled BSDF material from scanned CC0 maps registered in `manifest.json['pbr_materials']`."""
    entry, _albedo_p = _resolve_and_verify_manifest_file("pbr_materials", material_id, auto_hydrate=auto_hydrate)
    maps = entry.get("maps") or {}

    mat = bpy.data.materials.new(name or f"ScannedPBR_{material_id}")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = uv_scale
    links.new(tc.outputs["UV"], mapping.inputs["Vector"])

    def _load_packed_map(rel_str: str, non_color: bool = False) -> bpy.types.Image:
        mp = (CURATED_ASSETS_DIR / str(rel_str).lstrip("/")).resolve()
        mp.relative_to(CURATED_ASSETS_DIR.resolve())
        img = bpy.data.images.load(str(mp), check_existing=True)
        if non_color:
            try:
                img.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
        if not img.packed_file:
            img.pack()
        assert img.packed_file is not None, f"Failed to pack PBR map: {mp}"
        return img

    if "albedo" in maps:
        tex_c = nodes.new("ShaderNodeTexImage")
        tex_c.image = _load_packed_map(maps["albedo"], non_color=False)
        links.new(mapping.outputs["Vector"], tex_c.inputs["Vector"])
        col_sock = tex_c.outputs["Color"]

        if "ao" in maps and (CURATED_ASSETS_DIR / maps["ao"]).exists():
            tex_ao = nodes.new("ShaderNodeTexImage")
            tex_ao.image = _load_packed_map(maps["ao"], non_color=True)
            links.new(mapping.outputs["Vector"], tex_ao.inputs["Vector"])
            ao_mix = nodes.new("ShaderNodeMix")
            ao_mix.data_type = "RGBA"
            ao_mix.blend_type = "MULTIPLY"
            ao_mix.inputs[0].default_value = 0.45
            a_s = next(s for s in ao_mix.inputs if s.name == "A" and s.type == "RGBA")
            b_s = next(s for s in ao_mix.inputs if s.name == "B" and s.type == "RGBA")
            links.new(col_sock, a_s)
            links.new(tex_ao.outputs["Color"], b_s)
            col_sock = next(s for s in ao_mix.outputs if s.type == "RGBA")

        if tint_color is not None:
            t_mix = nodes.new("ShaderNodeMix")
            t_mix.data_type = "RGBA"
            t_mix.blend_type = "MULTIPLY"
            t_mix.inputs[0].default_value = 1.0
            a_s = next(s for s in t_mix.inputs if s.name == "A" and s.type == "RGBA")
            b_s = next(s for s in t_mix.inputs if s.name == "B" and s.type == "RGBA")
            b_s.default_value = tuple(float(v) for v in tint_color[:4]) if len(tint_color) >= 4 else (*tint_color[:3], 1.0)
            links.new(col_sock, a_s)
            col_sock = next(s for s in t_mix.outputs if s.type == "RGBA")

        links.new(col_sock, bsdf.inputs["Base Color"])

    if "roughness" in maps and (CURATED_ASSETS_DIR / maps["roughness"]).exists():
        tex_r = nodes.new("ShaderNodeTexImage")
        tex_r.image = _load_packed_map(maps["roughness"], non_color=True)
        links.new(mapping.outputs["Vector"], tex_r.inputs["Vector"])
        links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    if "metallic" in maps and (CURATED_ASSETS_DIR / maps["metallic"]).exists():
        tex_m = nodes.new("ShaderNodeTexImage")
        tex_m.image = _load_packed_map(maps["metallic"], non_color=True)
        links.new(mapping.outputs["Vector"], tex_m.inputs["Vector"])
        links.new(tex_m.outputs["Color"], bsdf.inputs["Metallic"])

    bevel = None
    if bevel_radius > 0.0:
        bevel = nodes.new("ShaderNodeBevel")
        bevel.samples = 4
        bevel.inputs["Radius"].default_value = float(bevel_radius)

    if "normal" in maps and (CURATED_ASSETS_DIR / maps["normal"]).exists():
        tex_n = nodes.new("ShaderNodeTexImage")
        tex_n.image = _load_packed_map(maps["normal"], non_color=True)
        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = float(normal_strength)
        links.new(mapping.outputs["Vector"], tex_n.inputs["Vector"])
        links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        if bevel is not None:
            bump_bev = nodes.new("ShaderNodeBump")
            bump_bev.inputs["Strength"].default_value = 0.0
            links.new(nmap.outputs["Normal"], bump_bev.inputs["Normal"])
            # Blend bevel normal subtly via VectorMath? Or feed bevel directly when no normal map, and normal map when present.
            # Actually in Cycles ShaderNodeNormalMap output can't take Bevel; feed nmap directly so tangent normal map stays exact.
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    elif bevel is not None:
        links.new(bevel.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _polish_macro_hand_skin_material(
    skin_mat: bpy.types.Material,
    tone: tuple[float, float, float, float],
    hand_scale: float = 1.0,
) -> bpy.types.Material:
    """Tune skin shader for macro close-ups: micro-pore bump (Scale ~210) + warm non-waxy SSS."""
    nt = skin_mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        return skin_mat

    for sock_name, val in (
        ("Subsurface Weight", 0.38),
        ("Subsurface Scale", 0.005 * max(float(hand_scale), 1.0)),
        ("Subsurface Radius", (1.0, 0.34, 0.18)),
        ("Coat Weight", 0.0),
        ("Specular IOR Level", 0.38),
    ):
        if sock_name in bsdf.inputs:
            bsdf.inputs[sock_name].default_value = val

    tc_node = next((n for n in nodes if n.type == "TEX_COORD"), None)
    for node in nodes:
        if node.type == "TEX_NOISE":
            node.inputs["Scale"].default_value = 210.0
            node.inputs["Detail"].default_value = 10.0
            node.inputs["Roughness"].default_value = 0.65
        elif node.type == "BUMP":
            node.inputs["Strength"].default_value = 0.020
            node.inputs["Distance"].default_value = 0.0005
        elif node.type == "VALTORGB":
            node.color_ramp.elements[0].color = (0.42, 0.42, 0.42, 1.0)
            node.color_ramp.elements[1].color = (0.58, 0.58, 0.58, 1.0)

    if tc_node is not None and "Base Color" in bsdf.inputs:
        tone_rgba = (float(tone[0]), float(tone[1]), float(tone[2]), float(tone[3]) if len(tone) > 3 else 1.0)
        dermal_rgba = (tone_rgba[0] * 0.91, tone_rgba[1] * 0.85, tone_rgba[2] * 0.83, 1.0)
        mottle_noise = nodes.new("ShaderNodeTexNoise")
        mottle_noise.inputs["Scale"].default_value = 48.0
        mottle_noise.inputs["Detail"].default_value = 4.0
        fac_scale = nodes.new("ShaderNodeMath")
        fac_scale.operation = "MULTIPLY"
        fac_scale.inputs[1].default_value = 0.22
        tone_mix = nodes.new("ShaderNodeMix")
        tone_mix.data_type = "RGBA"
        tone_mix.blend_type = "MIX"
        a_sock = next(s for s in tone_mix.inputs if s.name == "A" and s.type == "RGBA")
        b_sock = next(s for s in tone_mix.inputs if s.name == "B" and s.type == "RGBA")
        out_sock = next(s for s in tone_mix.outputs if s.type == "RGBA")
        a_sock.default_value = tone_rgba
        b_sock.default_value = dermal_rgba
        links.new(tc_node.outputs["Object"], mottle_noise.inputs["Vector"])
        links.new(mottle_noise.outputs["Fac"], fac_scale.inputs[0])
        links.new(fac_scale.outputs["Value"], tone_mix.inputs[0])
        links.new(out_sock, bsdf.inputs["Base Color"])

    return skin_mat


def _make_keratin_nail_material(name: str, hand_scale: float = 1.0) -> bpy.types.Material:
    """Warm pinkish-ivory translucent keratin fingernail shader with zero grey AO/metallic tint."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    for sock_name, val in (
        ("Base Color", (0.86, 0.72, 0.68, 1.0)),
        ("Metallic", 0.0),
        ("Roughness", 0.22),
        ("Specular IOR Level", 0.48),
        ("Coat Weight", 0.35),
        ("Coat Roughness", 0.12),
        ("Subsurface Weight", 0.25),
        ("Subsurface Scale", 0.002 * max(float(hand_scale), 1.0)),
        ("Subsurface Radius", (1.0, 0.48, 0.36)),
    ):
        if sock_name in bsdf.inputs:
            bsdf.inputs[sock_name].default_value = val
    return mat


def build_articulated_human_hand(
    name: str = "HumanHand",
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    skin_tone: tuple[float, float, float, float] = (0.83, 0.58, 0.45, 1.0),
    finger_curls_deg: dict[str, tuple[float, float, float]] | None = None,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Build a realistic sculpted 5-finger + palm + forearm human hand with 19 armature bones, fingernails & SSS skin.

    ``finger_curls_deg`` maps ``"thumb"|"index"|"middle"|"ring"|"pinky"`` -> ``(mcp_deg, pip_deg, dip_deg)``
    so scenes can pose natural pinching, pressing, pointing, or gripping in 1 line.
    """
    arm_data = bpy.data.armatures.new(f"{name}_ArmData")
    arm_obj = bpy.data.objects.new(f"{name}_Rig", arm_data)
    arm_obj.location = location
    arm_obj.rotation_euler = rotation_euler
    arm_obj.scale = (scale, scale, scale)
    bpy.context.scene.collection.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    forearm = eb.new("forearm")
    forearm.head = Vector((0.0, -0.24, 0.0))
    forearm.tail = Vector((0.0, 0.0, 0.0))

    palm = eb.new("palm")
    palm.head = Vector((0.0, 0.0, 0.0))
    palm.tail = Vector((0.0, 0.088, 0.0))
    palm.parent = forearm

    finger_specs = [
        ("thumb", (-0.040, 0.026, -0.005), (-0.42, 0.88, 0.0), (0.033, 0.026, 0.021), 0.0110),
        ("index", (-0.029, 0.080, 0.001), (-0.05, 0.99, 0.0), (0.039, 0.027, 0.020), 0.0098),
        ("middle", (-0.008, 0.084, 0.002), (0.0, 1.0, 0.0), (0.043, 0.030, 0.021), 0.0102),
        ("ring", (0.014, 0.080, 0.001), (0.04, 0.99, 0.0), (0.040, 0.027, 0.020), 0.0096),
        ("pinky", (0.033, 0.073, 0.000), (0.09, 0.99, 0.0), (0.032, 0.022, 0.017), 0.0084),
    ]

    bone_chains: dict[str, list[tuple[str, Vector, Vector, float, Vector]]] = {}
    for fname, base_xyz, dir_xyz, seg_lens, base_rad in finger_specs:
        dvec = Vector(dir_xyz).normalized()
        cur = Vector(base_xyz)
        parent_b = palm
        chain_info = []
        for si, slen in enumerate(seg_lens, start=1):
            bname = f"{fname}.{si}"
            b = eb.new(bname)
            b.head = cur.copy()
            b.tail = (cur + dvec * slen).copy()
            b.parent = parent_b
            b.use_connect = si > 1
            chain_info.append((bname, cur.copy(), (cur + dvec * slen).copy(), base_rad * (0.91 ** (si - 1)), dvec))
            cur = cur + dvec * slen
            parent_b = b
        bone_chains[fname] = chain_info

    bpy.ops.object.mode_set(mode="OBJECT")

    # Build smooth organic skin + fingernail mesh bound cleanly to vertex groups
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    skin_mat = _polish_macro_hand_skin_material(
        make_stylized_skin_material(f"{name}_Skin", tone=skin_tone),
        tone=skin_tone,
        hand_scale=scale,
    )
    nail_mat = _make_keratin_nail_material(f"{name}_KeratinNail", hand_scale=scale)
    mesh.materials.append(skin_mat)
    mesh.materials.append(nail_mat)

    hand_obj = bpy.data.objects.new(name, mesh)
    hand_obj.parent = arm_obj
    bpy.context.scene.collection.objects.link(hand_obj)

    bm = bmesh.new()
    dvert_lay = bm.verts.layers.deform.new()
    vgroups = {b.name: hand_obj.vertex_groups.new(name=b.name).index for b in arm_data.bones}

    def _add_loft_tube(rings: list[tuple[Vector, float, float, dict[str, float]]], cap_end: bool = True, add_nail: bool = False):
        n_seg = 16
        ring_verts = []
        for center, rx, rz, weights in rings:
            rv = []
            for k in range(n_seg):
                ang = 2.0 * math.pi * k / n_seg
                # Subtle knuckle flatten on dorsal (+Z) side
                cz = math.sin(ang) * rz * (0.86 if math.sin(ang) > 0 else 1.04)
                v = bm.verts.new(center + Vector((math.cos(ang) * rx, 0.0, cz)))
                for gname, wval in weights.items():
                    v[dvert_lay][vgroups[gname]] = wval
                rv.append(v)
            ring_verts.append(rv)
        for ri in range(len(ring_verts) - 1):
            r0, r1 = ring_verts[ri], ring_verts[ri + 1]
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                f = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
                f.smooth = True
                f.material_index = 0
        if cap_end and ring_verts:
            last_r = ring_verts[-1]
            tip_c = sum((v.co for v in last_r), Vector((0.0, 0.0, 0.0))) / len(last_r) + Vector((0.0, 0.004, -0.001))
            tv = bm.verts.new(tip_c)
            for gname, wval in rings[-1][3].items():
                tv[dvert_lay][vgroups[gname]] = wval
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                f = bm.faces.new((last_r[k], last_r[kn], tv))
                f.smooth = True
                f.material_index = 0
            if add_nail and len(rings) >= 2:
                # Subtle embedded keratin fingernail plate on dorsal distal phalanx
                c_tip = rings[-1][0]
                c_base = rings[-2][0].lerp(c_tip, 0.40)
                nrx = rings[-1][1] * 0.64
                nrz = rings[-1][2] * 0.80
                n0 = bm.verts.new(c_base + Vector((-nrx, 0.0, nrz)))
                n1 = bm.verts.new(c_base + Vector((nrx, 0.0, nrz)))
                n2 = bm.verts.new(c_tip + Vector((nrx * 0.78, 0.0015, nrz * 0.68)))
                n3 = bm.verts.new(c_tip + Vector((-nrx * 0.78, 0.0015, nrz * 0.68)))
                for nv in (n0, n1, n2, n3):
                    for gname, wval in rings[-1][3].items():
                        nv[dvert_lay][vgroups[gname]] = wval
                nf = bm.faces.new((n0, n1, n2, n3))
                nf.smooth = True
                nf.material_index = 1

    # Forearm -> wrist -> contoured metacarpal palm overlapping deep past MCP knuckles (zero gaps on bend)
    _add_loft_tube(
        [
            (Vector((0.0, -0.24, 0.0)), 0.036, 0.030, {"forearm": 1.0}),
            (Vector((0.0, -0.14, 0.0)), 0.033, 0.027, {"forearm": 1.0}),
            (Vector((0.0, -0.04, 0.0)), 0.030, 0.021, {"forearm": 0.8, "palm": 0.2}),
            (Vector((0.0, 0.00, 0.0)), 0.034, 0.019, {"forearm": 0.35, "palm": 0.65}),
            (Vector((0.0, 0.042, -0.002)), 0.046, 0.018, {"palm": 1.0}),
            (Vector((0.0, 0.074, 0.000)), 0.044, 0.015, {"palm": 1.0}),
            (Vector((0.0, 0.090, 0.001)), 0.039, 0.012, {"palm": 1.0}),
        ],
        cap_end=True,
        add_nail=False,
    )

    for fname, chain in bone_chains.items():
        f_rings = []
        for si, (bname, h_co, t_co, rad, dvec) in enumerate(chain):
            prev_b = "palm" if si == 0 else chain[si - 1][0]
            if si == 0:
                root_co = h_co - dvec * 0.024
                f_rings.append((root_co, rad * 1.18, rad * 1.12, {"palm": 0.94, bname: 0.06}))
                f_rings.append((h_co - dvec * 0.010, rad * 1.10, rad * 1.02, {"palm": 0.72, bname: 0.28}))
                # Subtle knuckle joint prominence + crease pinch
                f_rings.append((h_co, rad * 1.08, rad * 1.02, {"palm": 0.44, bname: 0.56}))
            else:
                # Interphalangeal joint knuckle swell + flexion crease ring
                f_rings.append((h_co - dvec * 0.003, rad * 0.94, rad * 0.88, {prev_b: 0.65, bname: 0.35}))
                f_rings.append((h_co, rad * 1.05, rad * 0.99, {prev_b: 0.44, bname: 0.56}))
                f_rings.append((h_co + dvec * 0.003, rad * 0.95, rad * 0.89, {prev_b: 0.20, bname: 0.80}))
            f_rings.append((h_co.lerp(t_co, 0.54), rad * 0.94, rad * 0.89, {bname: 1.0}))
            if si == len(chain) - 1:
                f_rings.append((t_co, rad * 0.80, rad * 0.72, {bname: 1.0}))
        _add_loft_tube(f_rings, cap_end=True, add_nail=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    arm_mod = hand_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = arm_obj
    sub_mod = hand_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    sub_mod.levels = 2
    sub_mod.render_levels = 2
    hand_obj["is_procedural_hand"] = True

    # Tailored woven jacket/shirt sleeve cuff wrapping forearm so arms NEVER end in a severed clay stump
    sleeve_mesh = bpy.data.meshes.new(f"{name}_SleeveMesh")
    sleeve_mat = bpy.data.materials.new(name=f"{name}_WovenSleeve")
    sleeve_mat.use_nodes = True
    s_bsdf = sleeve_mat.node_tree.nodes["Principled BSDF"]
    s_bsdf.inputs["Base Color"].default_value = (0.13, 0.18, 0.26, 1.0)
    s_bsdf.inputs["Roughness"].default_value = 0.84
    if "Sheen Weight" in s_bsdf.inputs:
        s_bsdf.inputs["Sheen Weight"].default_value = 0.35
    sleeve_mesh.materials.append(sleeve_mat)

    sleeve_obj = bpy.data.objects.new(f"{name}_ForearmSleeve", sleeve_mesh)
    sleeve_obj.parent = arm_obj
    s_fg_idx = sleeve_obj.vertex_groups.new(name="forearm").index

    s_bm = bmesh.new()
    s_dlay = s_bm.verts.layers.deform.new()
    cuff_rings = [
        (-0.26, 0.045, 0.039),
        (-0.15, 0.042, 0.036),
        (-0.072, 0.039, 0.032),
        (-0.056, 0.041, 0.034),
        (-0.048, 0.036, 0.028),
    ]
    s_verts = []
    for y_c, srx, srz in cuff_rings:
        rv = []
        for k in range(20):
            ang = 2.0 * math.pi * k / 20
            sv = s_bm.verts.new(Vector((math.cos(ang) * srx, y_c, math.sin(ang) * srz)))
            sv[s_dlay][s_fg_idx] = 1.0
            rv.append(sv)
        s_verts.append(rv)
    for ri in range(len(s_verts) - 1):
        for k in range(20):
            kn = (k + 1) % 20
            sf_face = s_bm.faces.new((s_verts[ri][k], s_verts[ri][kn], s_verts[ri + 1][kn], s_verts[ri + 1][k]))
            sf_face.smooth = True
    bmesh.ops.recalc_face_normals(s_bm, faces=s_bm.faces)
    s_bm.to_mesh(sleeve_mesh)
    s_bm.free()

    s_arm = sleeve_obj.modifiers.new(name="Armature", type="ARMATURE")
    s_arm.object = arm_obj
    s_sub = sleeve_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    s_sub.levels = 1
    s_sub.render_levels = 2
    bpy.context.scene.collection.objects.link(sleeve_obj)

    if finger_curls_deg:
        pose_hand_fingers(arm_obj, finger_curls_deg)

    return arm_obj, hand_obj


def pose_hand_fingers(
    hand_rig: bpy.types.Object,
    finger_curls_deg: dict[str, tuple[float, float, float]],
    frame: int | None = None,
) -> None:
    """Pose or keyframe individual finger phalange curls ``(mcp_deg, pip_deg, dip_deg)``."""
    for fname, curls in finger_curls_deg.items():
        for si, deg in enumerate(curls, start=1):
            pb = hand_rig.pose.bones.get(f"{fname}.{si}")
            if pb is None:
                continue
            pb.rotation_mode = "XYZ"
            # Positive curl flexes fingers downward (-X local pitch) toward palm
            pb.rotation_euler = Euler((-math.radians(float(deg)), 0.0, 0.0), "XYZ")
            if frame is not None:
                pb.keyframe_insert(data_path="rotation_euler", frame=int(frame))


def build_everyday_tabletop_stage(
    name: str = "EverydayKitchenTable",
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    width: float = 3.2,
    depth: float = 2.6,
) -> bpy.types.Object:
    """Grounded, relatable sunlit wood tabletop + soft interior wall replacing sterile grey lab slabs."""
    cx, cy, cz = center
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, cz - 0.04))
    table = bpy.context.active_object
    table.name = name
    table.scale = (width, depth, 0.08)
    bpy.ops.object.transform_apply(scale=True)
    ensure_uv_unwrap(table)
    table.data.materials.append(make_uv_wood_pbr(f"{name}_Wood"))
    bev = table.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.008
    bev.segments = 3
    return table


def build_pbr_beverage_can(
    name: str = "EverydaySodaCan",
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    height: float = 0.122,
    radius: float = 0.033,
    brand_text: str = "FIZZ COLA",
    color_rgb: tuple[int, int, int] = (214, 28, 38),
    bottom_mode: str = "domed",
    finish: str = "painted",
) -> bpy.types.Object:
    """True-scale 12.2cm aluminum soda can with chronology-faithful ``bottom_mode`` ('domed'|'flat') and ``finish`` ('painted'|'raw_aluminum')."""
    bm = bmesh.new()
    if str(bottom_mode).lower() == "flat":
        bottom_profile = [
            (0.0, 0.000),
            (radius * 0.50, 0.000),
            (radius * 0.88, 0.000),
            (radius * 0.96, 0.003),
            (radius * 1.00, 0.014),
        ]
        body_start_idx = 4
    else:
        bottom_profile = [
            (0.0, 0.011),
            (radius * 0.36, 0.0095),
            (radius * 0.68, 0.0045),
            (radius * 0.78, 0.000),
            (radius * 0.84, 0.002),
            (radius * 0.98, 0.012),
            (radius * 1.00, 0.018),
        ]
        body_start_idx = 5

    profile = bottom_profile + [
        (radius * 1.00, height - 0.018),
        (radius * 0.84, height - 0.003),
        (radius * 0.86, height),
        (radius * 0.80, height - 0.004),
        (0.0, height - 0.004),
    ]
    segs = 48
    rings = []
    for r, z in profile:
        if r <= 1e-6:
            rings.append([bm.verts.new((0.0, 0.0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * k / segs), r * math.sin(2 * math.pi * k / segs), z)) for k in range(segs)])
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        is_body = body_start_idx <= i <= (body_start_idx + 1)
        if len(r0) == 1:
            for k in range(segs):
                f = bm.faces.new((r0[0], r1[(k + 1) % segs], r1[k]))
                f.smooth = True
                f.material_index = 1
        elif len(r1) == 1:
            for k in range(segs):
                f = bm.faces.new((r0[k], r0[(k + 1) % segs], r1[0]))
                f.smooth = True
                f.material_index = 1
        else:
            for k in range(segs):
                kn = (k + 1) % segs
                f = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
                f.smooth = True
                f.material_index = 0 if is_body else 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    can = bpy.data.objects.new(name, mesh)
    can.location = location
    bpy.context.scene.collection.objects.link(can)
    ensure_uv_unwrap(can, method="CYLINDER")
    bare_alum = make_textured_metal(f"{name}_BareAluminum", base_color=(0.82, 0.84, 0.87, 1.0), roughness_min=0.16, roughness_max=0.26)
    if str(finish).lower() == "raw_aluminum":
        can.data.materials.append(bare_alum)
    else:
        can.data.materials.append(make_uv_printed_can_label_pbr(f"{name}_Label", primary_hex_rgb=color_rgb, headline_text=brand_text))
    can.data.materials.append(bare_alum)

    # Sculpted stay-on pull-tab ring on lid
    bpy.ops.mesh.primitive_torus_add(
        major_radius=radius * 0.22,
        minor_radius=radius * 0.035,
        location=(0.0, -radius * 0.16, height - 0.002),
    )
    tab = bpy.context.active_object
    tab.name = f"{name}_PullTab"
    tab.scale = (0.85, 1.35, 0.55)
    bpy.ops.object.transform_apply(scale=True)
    tab.data.materials.append(can.data.materials[1])
    tab.parent = can
    tab.location = (0.0, -radius * 0.16, height - 0.002)
    return can
