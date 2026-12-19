"""Procedural hero assets for ep007_soda_can_curved_bottom ("Why Soda Cans Have A Curved Bottom").

Tactile Documentary Diorama craft rules (Blender 5.3 EEVEE Next):
- Zero 3D FONT / text_add objects anywhere.
- Zero SOLIDIFY modifiers; all solid shells and cutaways are built directly in watertight bmesh
  with matched outer/inner profiles and crisp flat-shaded vertical cut-face endcaps.
- All Emission Strengths <= 0.78; all metallic/light albedo channels <= 0.72 for AgX luma safety.
"""

from __future__ import annotations

import math
from typing import Sequence

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

from pipeline.blender_lib import uv_pbr
from pipeline.blender_lib.asset_library import load_scanned_pbr_material
from pipeline.blender_lib.geometry import link_obj, set_smooth_with_sharp_edges
from pipeline.blender_lib.materials import (
    _mix_rgba,
    _wire_emission_core_to_rim,
    make_aged_brass,
    make_machined_cutaway_steel,
    make_rubber_gasket_material,
    make_textured_metal,
)
from pipeline.blender_lib.uv_pbr import (
    _numpy_rgba_to_packed_image,
    _stamp_numpy_text,
    _wire_uv_image_pbr,
    ensure_uv_unwrap,
    make_uv_printed_can_label_pbr,
    make_uv_wood_pbr,
)

__all__ = [
    "make_soda_can",
    "make_pressure_gauge_pedestal",
    "make_car_tire_assembly",
    "make_open_c_micrometer",
    "make_steel_forming_die",
    "make_studio_lab_bench",
    "make_can_test_clamp",
    "make_braided_pressure_hose",
    "make_sculpted_fingertip",
    "make_aluminum_billet_stack",
]


# ---------------------------------------------------------------------------
# Internal geometry & material helpers
# ---------------------------------------------------------------------------


def _clamp_rgb(color: Sequence[float], max_ch: float = 0.96) -> tuple[float, float, float, float]:
    r = min(max(0.0, float(color[0])), max_ch)
    g = min(max(0.0, float(color[1])), max_ch)
    b = min(max(0.0, float(color[2])), max_ch)
    a = float(color[3]) if len(color) > 3 else 1.0
    return (r, g, b, a)


def _new_empty(
    name: str,
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
    parent=None,
) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, None)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rotation_deg))
    if parent is not None:
        obj.parent = parent
    link_obj(obj)
    return obj


def _finalize_bmesh_obj(
    name: str,
    bm: bmesh.types.BMesh,
    materials: Sequence[bpy.types.Material],
    location: Sequence[float] = (0.0, 0.0, 0.0),
    rotation_deg: Sequence[float] = (0.0, 0.0, 0.0),
    parent=None,
    smooth_angle_deg: float = 36.0,
    flat_material_indices: tuple[int, ...] = (),
    merge_dist: float = 1e-5,
) -> bpy.types.Object:
    if merge_dist > 0.0:
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_dist)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(tuple(math.radians(a) for a in rotation_deg))
    if parent is not None:
        obj.parent = parent
    for mat in materials:
        if mat is not None:
            obj.data.materials.append(mat)
    link_obj(obj)
    set_smooth_with_sharp_edges(
        obj,
        angle_deg=smooth_angle_deg,
        flat_material_indices=flat_material_indices,
    )
    return obj


def _make_brushed_aluminum(name: str = "EP007_RawBrushedAluminum") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.92
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.62

    tc = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (48.0, 48.0, 48.0)

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 42.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.58

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.14

    ao_ramp = nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.15
    ao_ramp.color_ramp.elements[0].color = (0.36, 0.38, 0.42, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.85
    ao_ramp.color_ramp.elements[1].color = (0.64, 0.67, 0.70, 1.0)

    rough_ramp = nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.22
    rough_ramp.color_ramp.elements[0].color = (0.18, 0.18, 0.18, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.80
    rough_ramp.color_ramp.elements[1].color = (0.27, 0.27, 0.27, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.015
    bump.inputs["Distance"].default_value = 0.0015

    links.new(tc.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    links.new(ao.outputs["AO"], ao_ramp.inputs[0])
    links.new(ao_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], rough_ramp.inputs[0])
    links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_pull_tab_silver(name: str = "EP007_PullTabSilver") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.92
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.65

    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 64.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.55

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.08

    ao_ramp = nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.14
    ao_ramp.color_ramp.elements[0].color = (0.42, 0.45, 0.48, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.84
    ao_ramp.color_ramp.elements[1].color = (0.66, 0.69, 0.72, 1.0)

    rough_ramp = nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.22
    rough_ramp.color_ramp.elements[0].color = (0.19, 0.19, 0.19, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.80
    rough_ramp.color_ramp.elements[1].color = (0.29, 0.29, 0.29, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.010
    bump.inputs["Distance"].default_value = 0.001

    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(ao.outputs["AO"], ao_ramp.inputs[0])
    links.new(ao_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], rough_ramp.inputs[0])
    links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_interior_void_mat(name: str = "EP007_InteriorVoid") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.014, 0.016, 0.020, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.08
    bsdf.inputs["Roughness"].default_value = 0.88
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.08
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_mirror_dome_aluminum(name: str = "EP007_MirrorDomeAluminum") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.96
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.25
        bsdf.inputs["Coat Roughness"].default_value = 0.08

    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 85.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.56

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.14

    col_ramp = nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.14
    col_ramp.color_ramp.elements[0].color = (0.34, 0.37, 0.40, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.82
    col_ramp.color_ramp.elements[1].color = (0.66, 0.69, 0.72, 1.0)

    rough_ramp = nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.20
    rough_ramp.color_ramp.elements[0].color = (0.13, 0.13, 0.13, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.80
    rough_ramp.color_ramp.elements[1].color = (0.22, 0.22, 0.22, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.008
    bump.inputs["Distance"].default_value = 0.001

    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(ao.outputs["AO"], col_ramp.inputs[0])
    links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], rough_ramp.inputs[0])
    links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_anodized_sleeve_mat(sleeve_color: Sequence[float]) -> bpy.types.Material:
    rgba = _clamp_rgb(sleeve_color, max_ch=0.95)
    key = f"EP007_AnodizedSleeve_{int(rgba[0]*1000)}_{int(rgba[1]*1000)}_{int(rgba[2]*1000)}"
    if key in bpy.data.materials:
        return bpy.data.materials[key]

    mat = bpy.data.materials.new(key)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.82
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.24
        bsdf.inputs["Coat Roughness"].default_value = 0.18

    tc = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (24.0, 24.0, 6.0)

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.2
    noise.inputs["Detail"].default_value = 7.0
    noise.inputs["Roughness"].default_value = 0.58

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.18

    ao_ramp = nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.15
    ao_ramp.color_ramp.elements[0].color = (
        rgba[0] * 0.42,
        rgba[1] * 0.42,
        rgba[2] * 0.42,
        1.0,
    )
    ao_ramp.color_ramp.elements[1].position = 0.86
    ao_ramp.color_ramp.elements[1].color = rgba

    rough_ramp = nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.22
    rough_ramp.color_ramp.elements[0].color = (0.21, 0.21, 0.21, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.80
    rough_ramp.color_ramp.elements[1].color = (0.31, 0.31, 0.31, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.022
    bump.inputs["Distance"].default_value = 0.002

    links.new(tc.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    links.new(ao.outputs["AO"], ao_ramp.inputs[0])
    links.new(ao_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], rough_ramp.inputs[0])
    links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_cut_edge_mat(name: str = "EP007_CutEdgeMat") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    return make_machined_cutaway_steel(
        name=name,
        base_color=(0.48, 0.52, 0.56, 1.0),
        rim_tint=(0.66, 0.69, 0.72, 1.0),
    )


def _make_soda_liquid_mat(name: str = "EP007_CarbonatedAmberSoda") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.06
    bsdf.inputs["IOR"].default_value = 1.35
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.78
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.65
        bsdf.inputs["Coat Roughness"].default_value = 0.04

    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.34

    col_mix, ca, cb, col_out = _mix_rgba(nt, "MIX", 0.5)
    ca.default_value = (0.28, 0.075, 0.014, 1.0)
    cb.default_value = (0.58, 0.25, 0.045, 1.0)
    links.new(lw.outputs["Facing"], col_mix.inputs[0])
    links.new(col_out, bsdf.inputs["Base Color"])

    alpha_ramp = nodes.new("ShaderNodeValToRGB")
    alpha_ramp.color_ramp.elements[0].position = 0.0
    alpha_ramp.color_ramp.elements[0].color = (0.34, 0.34, 0.34, 1.0)
    alpha_ramp.color_ramp.elements[1].position = 0.88
    alpha_ramp.color_ramp.elements[1].color = (0.62, 0.62, 0.62, 1.0)
    links.new(lw.outputs["Facing"], alpha_ramp.inputs[0])
    links.new(alpha_ramp.outputs["Color"], bsdf.inputs["Alpha"])

    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 12.0
    noise.inputs["Detail"].default_value = 4.0
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.035
    bump.inputs["Distance"].default_value = 0.004
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def _make_co2_bubble_mat(name: str = "EP007_CO2MicroBubble") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.94, 0.97, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.04
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.12
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.92
    elif "Transmission" in bsdf.inputs:
        bsdf.inputs["Transmission"].default_value = 0.92
    bsdf.inputs["Alpha"].default_value = 0.55
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.85
        bsdf.inputs["Coat Roughness"].default_value = 0.02
    bsdf.inputs["Emission Color"].default_value = (0.94, 0.97, 1.0, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.02
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def _make_dark_steel(name: str = "EP007_DarkMachinedSteel") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    return make_textured_metal(
        name=name,
        base_color=(0.14, 0.16, 0.19, 1.0),
        metallic=0.88,
        roughness_min=0.24,
        roughness_max=0.42,
        bump_strength=0.055,
        scale=20.0,
    )


def _make_chrome_steel(name: str = "EP007_PolishedChromeSteel") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    return make_textured_metal(
        name=name,
        base_color=(0.60, 0.63, 0.67, 1.0),
        metallic=0.95,
        roughness_min=0.11,
        roughness_max=0.20,
        bump_strength=0.02,
        scale=26.0,
    )


def _make_alloy_silver(name: str = "EP007_BrushedAlloyRim") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    return make_textured_metal(
        name=name,
        base_color=(0.56, 0.59, 0.63, 1.0),
        metallic=0.90,
        roughness_min=0.28,
        roughness_max=0.38,
        bump_strength=0.008,
        scale=28.0,
    )


def _make_brass_mat(name: str = "EP007_AgedInstrumentBrass") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    return make_aged_brass(name=name)


def _make_rubber_mat(
    name: str = "EP007_ClampRubber",
    color=(0.04, 0.044, 0.048, 1.0),
) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    return make_rubber_gasket_material(name=name, color=color)


def _make_tire_rubber_mat(name: str = "EP007_VulcanizedTireRubber") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.28

    tc = nodes.new("ShaderNodeTexCoord")
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.10

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 115.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.72

    col_ramp = nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.16
    col_ramp.color_ramp.elements[0].color = (0.014, 0.015, 0.018, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.84
    col_ramp.color_ramp.elements[1].color = (0.032, 0.035, 0.040, 1.0)

    rough_ramp = nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.22
    rough_ramp.color_ramp.elements[0].color = (0.72, 0.72, 0.72, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.80
    rough_ramp.color_ramp.elements[1].color = (0.84, 0.84, 0.84, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.004

    links.new(ao.outputs["AO"], col_ramp.inputs[0])
    links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], rough_ramp.inputs[0])
    links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_dial_emissive_mat(
    name: str,
    color: Sequence[float],
    strength: float = 0.68,
) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    rgba = _clamp_rgb(color, max_ch=0.96)
    clamped_s = min(max(0.0, float(strength)), 0.75)
    bsdf.inputs["Base Color"].default_value = (rgba[0] * 0.28, rgba[1] * 0.28, rgba[2] * 0.28, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.30
    bsdf.inputs["Emission Strength"].default_value = clamped_s
    _wire_emission_core_to_rim(nt, bsdf, rgba, rim_scale=0.55, blend=0.32)
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_uv_gauge_dial_face(high_zone_red: bool = True) -> bpy.types.Material:
    """Packed 1024x1024 NumPy UV-PBR calibrated pressure gauge dial face (zero 3D FONT)."""
    mat_name = "EP007_GaugeDialFace_90PSI" if high_zone_red else "EP007_GaugeDialFace_48PSI"
    if mat_name in bpy.data.materials:
        return bpy.data.materials[mat_name]

    # Ensure 5x7 glyphs for all numeric dial digits ("4", "6", "7", "8")
    uv_pbr._GLYPH_5X7.setdefault("4", ("10001", "10001", "10001", "11111", "00001", "00001", "00001"))
    uv_pbr._GLYPH_5X7.setdefault("6", ("00110", "01000", "10000", "11110", "10001", "10001", "01110"))
    uv_pbr._GLYPH_5X7.setdefault("7", ("11111", "00001", "00010", "00100", "01000", "01000", "01000"))
    uv_pbr._GLYPH_5X7.setdefault("8", ("01110", "10001", "10001", "01110", "10001", "10001", "01110"))

    size = 1024
    cx, cy = 512.0, 512.0
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    rad = np.sqrt(dx * dx + dy * dy)
    ang_deg = np.degrees(np.arctan2(dx, -dy))

    # Crisp satin warm-ivory ceramic enamel dial plate with subtle perimeter vignette
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    vign = np.clip(1.0 - 0.10 * ((rad / 512.0) ** 2), 0.86, 1.0)
    arr[:, :, 0] = np.clip(242.0 * vign, 0, 255).astype(np.uint8)
    arr[:, :, 1] = np.clip(245.0 * vign, 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(248.0 * vign, 0, 255).astype(np.uint8)
    arr[:, :, 3] = 255

    # Perimeter ring + inner tick track hairline
    outer_ring = (rad >= 464.0) & (rad <= 480.0)
    arr[outer_ring, :3] = (46, 54, 64)
    inner_track = (rad >= 312.0) & (rad <= 318.0) & (ang_deg >= -124.0) & (ang_deg <= 124.0)
    arr[inner_track, :3] = (72, 82, 96)

    # Dual-zone printed arc bands (emerald nominal left, crimson/amber high right)
    em_mask = (rad >= 392.0) & (rad <= 436.0) & (ang_deg >= -120.0) & (ang_deg <= -10.0)
    arr[em_mask, :3] = (24, 178, 98)
    hi_mask = (rad >= 392.0) & (rad <= 436.0) & (ang_deg >= -6.0) & (ang_deg <= 120.0)
    arr[hi_mask, :3] = (220, 46, 34) if high_zone_red else (228, 152, 28)

    # 25 crisp radial calibration ticks (-120 .. +120 deg)
    for ti in range(25):
        a_deg = -120.0 + 10.0 * ti
        a_rad = math.radians(a_deg)
        ux, uy = math.sin(a_rad), -math.cos(a_rad)
        px_u, py_u = -uy, ux
        is_major = ti % 4 == 0
        is_med = ti % 2 == 0
        r_in = 316.0 if is_major else (336.0 if is_med else 352.0)
        r_out = 388.0
        half_w = 6.4 if is_major else (4.2 if is_med else 2.4)
        proj_r = dx * ux + dy * uy
        proj_p = np.abs(dx * px_u + dy * py_u)
        t_mask = (proj_r >= r_in) & (proj_r <= r_out) & (proj_p <= half_w)
        arr[t_mask, :3] = (22, 28, 36) if (is_major or is_med) else (68, 76, 88)

    labels = ("0", "30", "60", "90") if high_zone_red else ("0", "16", "32", "48")
    specs = [
        (labels[0], -120.0, 228.0, 7, (20, 26, 34, 255)),
        (labels[1], -40.0, 228.0, 7, (20, 26, 34, 255)),
        (labels[2], 40.0, 228.0, 7, (20, 26, 34, 255)),
        (labels[3], 120.0, 228.0, 7, (186, 32, 26, 255) if high_zone_red else (20, 26, 34, 255)),
        ("90 PSI" if high_zone_red else "48 PSI", 180.0, 210.0, 5, (186, 32, 26, 255) if high_zone_red else (20, 26, 34, 255)),
    ]
    for txt, a_deg, r_lbl, sc, col_rgba in specs:
        a_rad = math.radians(a_deg)
        lx = int(round(cx + r_lbl * math.sin(a_rad)))
        ly = int(round(cy - r_lbl * math.cos(a_rad)))
        _stamp_numpy_text(arr, txt, lx, ly, scale=sc, rgba=col_rgba)

    alb_img = _numpy_rgba_to_packed_image(f"{mat_name}_Alb", arr, "sRGB")
    mat = _wire_uv_image_pbr(name=mat_name, albedo_img=alb_img, metallic=0.04, coat=0.38)
    mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.28
    return mat


def _make_charcoal_dial_face(name: str = "EP007_GaugeCharcoalFace") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.08
    bsdf.inputs["Roughness"].default_value = 0.58

    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 48.0
    noise.inputs["Detail"].default_value = 5.0

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.08

    col_ramp = nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.15
    col_ramp.color_ramp.elements[0].color = (0.030, 0.036, 0.045, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.85
    col_ramp.color_ramp.elements[1].color = (0.060, 0.070, 0.085, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.03
    bump.inputs["Distance"].default_value = 0.002

    links.new(ao.outputs["AO"], col_ramp.inputs[0])
    links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_braided_hose_mat(name: str = "EP007_BraidedStainlessHose") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.90

    tc = nodes.new("ShaderNodeTexCoord")
    m1 = nodes.new("ShaderNodeMapping")
    m1.inputs["Rotation"].default_value = (0.0, 0.785, 0.785)
    m2 = nodes.new("ShaderNodeMapping")
    m2.inputs["Rotation"].default_value = (0.0, -0.785, 0.785)

    w1 = nodes.new("ShaderNodeTexWave")
    w1.wave_type = "BANDS"
    w1.inputs["Scale"].default_value = 65.0
    w1.inputs["Detail"].default_value = 2.0

    w2 = nodes.new("ShaderNodeTexWave")
    w2.wave_type = "BANDS"
    w2.inputs["Scale"].default_value = 65.0
    w2.inputs["Detail"].default_value = 2.0

    weave_mix, wa, wb, weave_out = _mix_rgba(nt, "MULTIPLY", 1.0)
    col_ramp = nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.15
    col_ramp.color_ramp.elements[0].color = (0.24, 0.27, 0.30, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.80
    col_ramp.color_ramp.elements[1].color = (0.56, 0.60, 0.64, 1.0)

    rough_ramp = nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.20
    rough_ramp.color_ramp.elements[0].color = (0.22, 0.22, 0.22, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.80
    rough_ramp.color_ramp.elements[1].color = (0.42, 0.42, 0.42, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.003

    links.new(tc.outputs["Object"], m1.inputs["Vector"])
    links.new(tc.outputs["Object"], m2.inputs["Vector"])
    links.new(m1.outputs["Vector"], w1.inputs["Vector"])
    links.new(m2.outputs["Vector"], w2.inputs["Vector"])
    links.new(w1.outputs["Fac"], wa)
    links.new(w2.outputs["Fac"], wb)
    links.new(weave_out, col_ramp.inputs[0])
    links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(weave_out, rough_ramp.inputs[0])
    links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(weave_out, bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_studio_bench_mat(name: str = "EP007_SunlitOakBench") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    try:
        mat = load_scanned_pbr_material(
            "pbr_oak_wood_fine",
            name=name,
            uv_scale=(10.0, 4.0, 1.0),
            normal_strength=0.45,
        )
    except Exception:
        mat = make_uv_wood_pbr(
            name=name,
            base_rgb=(0.44, 0.29, 0.16),
            grain_rgb=(0.27, 0.16, 0.08),
            size=1024,
            uv_scale=(12.0, 5.0, 1.0),
        )
    if mat.use_nodes and mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED" and "Coat Weight" in node.inputs:
                node.inputs["Coat Weight"].default_value = 0.0
    return mat


def _make_cyclorama_mat(name: str = "EP007_StudioTealCyclorama") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.90
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.10

    tc = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")

    # Map Object Z (-0.3 .. +5.2) cleanly into 0..1 gradient
    map_r = nodes.new("ShaderNodeMapRange")
    map_r.clamp = True
    map_r.inputs["From Min"].default_value = -0.3
    map_r.inputs["From Max"].default_value = 5.2
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = 1.0

    grad_ramp = nodes.new("ShaderNodeValToRGB")
    grad_ramp.color_ramp.elements[0].position = 0.0
    grad_ramp.color_ramp.elements[0].color = (0.22, 0.60, 0.76, 1.0)
    grad_ramp.color_ramp.elements[1].position = 1.0
    grad_ramp.color_ramp.elements[1].color = (0.32, 0.72, 0.86, 1.0)
    mid_el = grad_ramp.color_ramp.elements.new(0.42)
    mid_el.color = (0.27, 0.66, 0.81, 1.0)

    # Gentle studio cyclorama micro-dither noise to avoid flat banding
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.75
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.55

    n_ramp = nodes.new("ShaderNodeValToRGB")
    n_ramp.color_ramp.elements[0].position = 0.20
    n_ramp.color_ramp.elements[0].color = (0.94, 0.96, 0.98, 1.0)
    n_ramp.color_ramp.elements[1].position = 0.82
    n_ramp.color_ramp.elements[1].color = (1.06, 1.06, 1.06, 1.0)

    cmix, ca, cb, cout = _mix_rgba(nt, "MULTIPLY", 0.35)

    links.new(tc.outputs["Object"], sep.inputs["Vector"])
    links.new(sep.outputs["Z"], map_r.inputs["Value"])
    links.new(map_r.outputs["Result"], grad_ramp.inputs[0])
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], n_ramp.inputs[0])
    links.new(grad_ramp.outputs["Color"], ca)
    links.new(n_ramp.outputs["Color"], cb)
    links.new(cout, bsdf.inputs["Base Color"])
    if "Emission Color" in bsdf.inputs:
        links.new(cout, bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 0.34
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _bm_add_box(
    bm: bmesh.types.BMesh,
    size_xyz: tuple[float, float, float],
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bevel: float = 0.0,
    mat_idx: int = 0,
) -> list[bmesh.types.BMFace]:
    rot_m = Euler(tuple(math.radians(a) for a in rot_deg)).to_matrix().to_4x4()
    scale_m = Matrix.Diagonal((size_xyz[0], size_xyz[1], size_xyz[2], 1.0))
    trans_m = Matrix.Translation(Vector(center))
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=trans_m @ rot_m @ scale_m)
    verts = res["verts"]
    faces = list({f for v in verts for f in v.link_faces})
    for f in faces:
        f.material_index = mat_idx
    if bevel > 0.0:
        edges = list({e for f in faces for e in f.edges})
        bev = bmesh.ops.bevel(
            bm,
            geom=edges,
            offset=bevel,
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
        for f in bev.get("faces", []):
            f.material_index = mat_idx
        faces = [f for f in bm.faces if f.is_valid and f.material_index == mat_idx]
    return faces


def _bm_add_cylinder(
    bm: bmesh.types.BMesh,
    radius1: float,
    radius2: float,
    depth: float,
    segments: int = 32,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat_idx: int = 0,
    cap_ends: bool = True,
) -> None:
    rot_m = Euler(tuple(math.radians(a) for a in rot_deg)).to_matrix().to_4x4()
    trans_m = Matrix.Translation(Vector(center))
    res = bmesh.ops.create_cone(
        bm,
        cap_ends=cap_ends,
        cap_tris=False,
        segments=segments,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
        matrix=trans_m @ rot_m,
    )
    for v in res["verts"]:
        for f in v.link_faces:
            f.material_index = mat_idx


def _bm_add_hex_bolt(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    head_radius: float = 0.015,
    head_height: float = 0.012,
    washer_radius: float = 0.020,
    washer_height: float = 0.004,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat_idx: int = 0,
) -> None:
    rot_m = Euler(tuple(math.radians(a) for a in rot_deg)).to_matrix().to_4x4()
    base = Vector(center)
    up = (rot_m.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
    w_center = base + up * (washer_height * 0.5)
    h_center = base + up * (washer_height + head_height * 0.5)
    _bm_add_cylinder(
        bm,
        radius1=washer_radius,
        radius2=washer_radius * 0.96,
        depth=washer_height,
        segments=18,
        center=tuple(w_center),
        rot_deg=rot_deg,
        mat_idx=mat_idx,
    )
    _bm_add_cylinder(
        bm,
        radius1=head_radius,
        radius2=head_radius * 0.94,
        depth=head_height,
        segments=6,
        center=tuple(h_center),
        rot_deg=rot_deg,
        mat_idx=mat_idx,
    )


def _bm_revolve_closed_profile(
    bm: bmesh.types.BMesh,
    profile_rz: Sequence[tuple[float, float]],
    segments: int = 48,
    axis: str = "Z",
    center_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat_idx: int = 0,
    seg_mat_fn=None,
) -> None:
    """Revolve a cyclic (r, axial) profile 360 degrees around axis ('Z', 'Y', or 'X')."""
    ox, oy, oz = center_offset
    n_p = len(profile_rz)
    rings: list[list[bmesh.types.BMVert]] = []
    for s in range(segments):
        th = 2.0 * math.pi * s / segments
        ct, st = math.cos(th), math.sin(th)
        ring = []
        for r, ax in profile_rz:
            if axis == "Z":
                pt = (ox + r * ct, oy + r * st, oz + ax)
            elif axis == "Y":
                pt = (ox + r * ct, oy + ax, oz + r * st)
            else:
                pt = (ox + ax, oy + r * ct, oz + r * st)
            ring.append(bm.verts.new(pt))
        rings.append(ring)

    for s in range(segments):
        r0 = rings[s]
        r1 = rings[(s + 1) % segments]
        for i in range(n_p):
            ni = (i + 1) % n_p
            pts = [r0[i], r0[ni], r1[ni], r1[i]]
            uniq = list(dict.fromkeys(pts))
            if len(uniq) >= 3:
                try:
                    f = bm.faces.new(uniq)
                    f.material_index = seg_mat_fn(i) if seg_mat_fn else mat_idx
                except ValueError:
                    pass


def _bm_revolve_matched_shell(
    bm: bmesh.types.BMesh,
    outer_pts: Sequence[tuple[float, float]],
    inner_pts: Sequence[tuple[float, float]],
    outer_mat_indices: Sequence[int],
    inner_mat_idx: int,
    cut_mat_idx: int,
    segments: int = 64,
    cutaway: bool = False,
    start_deg: float = 10.0,
    span_deg: float = 210.0,
    close_top_rim: bool = True,
) -> tuple[list[list[bmesh.types.BMVert]], list[list[bmesh.types.BMVert]]]:
    """Build a watertight double-walled revolved shell with zero SOLIDIFY and all-quad cut endcaps.

    outer_pts and inner_pts must have identical length K, ordered from bottom axis (r=0)
    to top axis (r=0). outer_mat_indices has length K-1 (material for segment i -> i+1).
    """
    k = len(outer_pts)
    assert len(inner_pts) == k and len(outer_mat_indices) == k - 1

    start_rad = math.radians(start_deg)
    span_rad = math.radians(span_deg) if cutaway else 2.0 * math.pi
    ring_count = (segments + 1) if cutaway else segments

    out_rings: list[list[bmesh.types.BMVert]] = []
    in_rings: list[list[bmesh.types.BMVert]] = []

    # Shared axis pole vertices when r <= 1e-6 to keep topology clean and watertight
    bot_out_pole = bm.verts.new((0.0, 0.0, outer_pts[0][1])) if outer_pts[0][0] <= 1e-6 else None
    top_out_pole = bm.verts.new((0.0, 0.0, outer_pts[-1][1])) if outer_pts[-1][0] <= 1e-6 else None
    bot_in_pole = bm.verts.new((0.0, 0.0, inner_pts[0][1])) if inner_pts[0][0] <= 1e-6 else None
    top_in_pole = bm.verts.new((0.0, 0.0, inner_pts[-1][1])) if inner_pts[-1][0] <= 1e-6 else None

    for s in range(ring_count):
        th = start_rad + span_rad * (s / segments)
        ct, st = math.cos(th), math.sin(th)
        o_ring: list[bmesh.types.BMVert] = []
        i_ring: list[bmesh.types.BMVert] = []
        for idx, ((ro, zo), (ri, zi)) in enumerate(zip(outer_pts, inner_pts)):
            if idx == 0 and bot_out_pole is not None:
                o_ring.append(bot_out_pole)
            elif idx == k - 1 and top_out_pole is not None:
                o_ring.append(top_out_pole)
            else:
                o_ring.append(bm.verts.new((ro * ct, ro * st, zo)))

            if idx == 0 and bot_in_pole is not None:
                i_ring.append(bot_in_pole)
            elif idx == k - 1 and top_in_pole is not None:
                i_ring.append(top_in_pole)
            else:
                i_ring.append(bm.verts.new((ri * ct, ri * st, zi)))
        out_rings.append(o_ring)
        in_rings.append(i_ring)

    # Revolved outer & inner surfaces
    for s in range(segments):
        ns = (s + 1) if cutaway else ((s + 1) % segments)
        o0, o1 = out_rings[s], out_rings[ns]
        i0, i1 = in_rings[s], in_rings[ns]
        for idx in range(k - 1):
            # Outer quad/tri
            pts_o = list(dict.fromkeys([o0[idx], o1[idx], o1[idx + 1], o0[idx + 1]]))
            if len(pts_o) >= 3:
                try:
                    fo = bm.faces.new(pts_o)
                    fo.material_index = outer_mat_indices[idx]
                except ValueError:
                    pass
            # Inner quad/tri (reversed winding for inward normal)
            pts_i = list(dict.fromkeys([i0[idx], i0[idx + 1], i1[idx + 1], i1[idx]]))
            if len(pts_i) >= 3:
                try:
                    fi = bm.faces.new(pts_i)
                    fi.material_index = inner_mat_idx
                except ValueError:
                    pass

        # Close open radial rim at profile start/end when radius > 0 (e.g. thick spherical caps)
        if outer_pts[0][0] > 1e-6:
            pts_r0 = list(dict.fromkeys([o0[0], i0[0], i1[0], o1[0]]))
            if len(pts_r0) >= 3:
                try:
                    fr0 = bm.faces.new(pts_r0)
                    fr0.material_index = inner_mat_idx
                except ValueError:
                    pass
        if close_top_rim and outer_pts[-1][0] > 1e-6:
            pts_rk = list(dict.fromkeys([o0[-1], o1[-1], i1[-1], i0[-1]]))
            if len(pts_rk) >= 3:
                try:
                    frk = bm.faces.new(pts_rk)
                    frk.material_index = inner_mat_idx
                except ValueError:
                    pass

    # If cutaway, seal both vertical planar cut ends with pure all-quad strips (zero N-gon spikes!)
    if cutaway:
        for o_end, i_end, flip in (
            (out_rings[0], in_rings[0], False),
            (out_rings[-1], in_rings[-1], True),
        ):
            for idx in range(k - 1):
                if flip:
                    pts = [o_end[idx], o_end[idx + 1], i_end[idx + 1], i_end[idx]]
                else:
                    pts = [o_end[idx], i_end[idx], i_end[idx + 1], o_end[idx + 1]]
                uniq = list(dict.fromkeys(pts))
                if len(uniq) >= 3:
                    try:
                        fc = bm.faces.new(uniq)
                        fc.material_index = cut_mat_idx
                    except ValueError:
                        pass

    return out_rings, in_rings


# ---------------------------------------------------------------------------
# 1. Hero Soda Can (Domed or Flat+Bulge, Optional 150-deg Cutaway + Soda + Pull Tab)
# ---------------------------------------------------------------------------


def make_soda_can(
    name: str,
    location=(0.0, 0.0, 0.0),
    radius: float = 0.22,
    height: float = 0.76,
    bottom_style: str = "domed",
    cutaway: bool = False,
    sleeve_color=(0.62, 0.07, 0.09, 1.0),
    wall_thickness_scale: float = 1.0,
    show_liquid: bool = False,
    parent=None,
    cut_start_deg: float = 10.0,
    cut_span_deg: float = 210.0,
    brand_label: str | None = "FIZZ COLA",
    sub_label: str = "355 ML 90 PSI",
) -> bpy.types.Object:
    """Build a hero 64-segment smooth-shaded brushed aluminum soda can.

    Local coordinates:
    - Bottom stand chime rests dead-flush at local z = 0.000m.
    - Top double-seamed lip sits at local z = height (default 0.760m).
    - Cutaway removes exterior outside [cut_start_deg, cut_start_deg + cut_span_deg] (default 10..220 deg).
    - Child Empty ``f"{name}_PullTabPivot"`` at (0, 0, height - 0.0095) tilts stay-on tab via rotation_euler[0].
    - When not cutaway, child Empty ``f"{name}_DrinkFlapPivot"`` at (0, -0.024 * scale_r, z_lid_deck + 0.001)
      swings ``f"{name}_DrinkFlap"`` cleanly down into the dark cavity when rotation_euler[0] = math.radians(-38.0).
    - When bottom_style == "flat", child mesh ``f"{name}_BulgeBase"`` anchored at z = 0.0015m includes
      a ``"ChimePin"`` vertex group (r >= 0.66 * bulge_r) for Cloth pressure deformation.
    - When bottom_style == "stamping", ``f"{name}_Shell"`` starts flat on ``"Basis"`` and includes shape key
      ``"DomePressed"`` deforming all dome-zone rings smoothly inward to the concave dome profile.
    """
    root = _new_empty(name, location=location, parent=parent)

    raw_alum = _make_brushed_aluminum()
    if brand_label:
        rgb_255 = tuple(
            int(round(max(0.0, min(1.0, float(c))) * 255.0))
            for c in sleeve_color[:3]
        )
        if rgb_255 == (158, 18, 23):
            rgb_255 = (214, 28, 38)
        label_key = f"EP007_CanLabel_{brand_label}_{sub_label}_{rgb_255[0]}_{rgb_255[1]}_{rgb_255[2]}"
        if label_key in bpy.data.materials:
            sleeve_mat = bpy.data.materials[label_key]
        else:
            sleeve_mat = make_uv_printed_can_label_pbr(
                name=label_key,
                primary_hex_rgb=rgb_255,
                headline_text=brand_label,
                sub_text=sub_label,
                metallic=0.78,
            )
    else:
        sleeve_mat = _make_anodized_sleeve_mat(sleeve_color)
    dome_alum = _make_mirror_dome_aluminum()
    cut_edge_mat = _make_cut_edge_mat()
    void_mat = _make_interior_void_mat()
    tab_silver = _make_pull_tab_silver()

    r_out = float(radius)
    h = float(height)
    scale_r = r_out / 0.22
    h_scale = h / 0.76
    r_neck = 0.84 * r_out
    r_chime = (0.73 * r_out) if bottom_style in ("domed", "stamping") else (0.76 * r_out)
    z_collar = min(0.064, h * 0.145)
    z_shoulder_start = max(z_collar + 0.025, h * 0.855)
    z_lid_deck = h - 0.022

    t_side = min(0.007 * float(wall_thickness_scale), r_out * 0.16)
    t_bot = min(0.016 * float(wall_thickness_scale), h * 0.08)
    t_lid = min(0.008 * float(wall_thickness_scale), 0.014)

    # Build matched outer & inner (r, z) profile arrays from bottom center to top lid center.
    # Material slots on shell: 0=raw_alum, 1=sleeve_mat, 2=dome_alum, 3=cut_edge_mat, 4=void_mat
    outer_pts: list[tuple[float, float]] = []
    inner_pts: list[tuple[float, float]] = []
    seg_mats: list[int] = []
    stamping_outer_targets: dict[int, tuple[float, float]] = {}
    stamping_inner_targets: dict[int, tuple[float, float]] = {}

    def _push(o_rz: tuple[float, float], i_rz: tuple[float, float], mat_slot: int | None = None) -> None:
        if outer_pts:
            seg_mats.append(0 if mat_slot is None else mat_slot)
        outer_pts.append(o_rz)
        inner_pts.append(i_rz)

    if bottom_style in ("domed", "stamping"):
        dome_apex_z = min(0.145, h * 0.24)
        dome_r_end = 0.62 * r_out
        dome_z_end = 0.022
        # Smooth concave dome (36 samples from apex r=0 to mid-chime forming step)
        n_dome = 36
        for i in range(n_dome + 1):
            u = i / n_dome
            ang = u * (math.pi * 0.5)
            ro = dome_r_end * math.sin(ang)
            zo = dome_z_end + (dome_apex_z - dome_z_end) * math.cos(ang)
            # Inward normal of concave dome points upward (+Z) and slightly inward (-R)
            nr = -math.sin(ang) * 0.25
            nz = math.cos(ang) * 0.85 + 0.15
            nlen = math.hypot(nr, nz)
            ri = max(0.0, ro + (nr / nlen) * t_bot) if i > 0 else 0.0
            zi = zo + (nz / nlen) * t_bot
            if bottom_style == "stamping":
                p_idx = len(outer_pts)
                stamping_outer_targets[p_idx] = (ro, zo)
                stamping_inner_targets[p_idx] = (ri, zi)
                zo_flat = 0.0010
                ri_flat = max(0.0, ro - 0.1 * t_bot) if i > 0 else 0.0
                _push((ro, zo_flat), (ri_flat, zo_flat + t_bot), mat_slot=2)
            else:
                _push((ro, zo), (ri, zi), mat_slot=2)

        # Concentric forming step ring at mid-chime before rolling down to stand chime
        step_rings = [
            ((0.660 * r_out, 0.018), (0.640 * r_out, 0.018 + t_bot), 0.0008, 2),
            ((0.688 * r_out, 0.012), (0.672 * r_out, 0.014 + t_bot), 0.0005, 2),
            ((0.712 * r_out, 0.002), (0.698 * r_out, 0.009 + t_bot), 0.0002, 0),
        ]
        for o_d, i_d, z_flat_step, m_slot in step_rings:
            if bottom_style == "stamping":
                p_idx = len(outer_pts)
                stamping_outer_targets[p_idx] = o_d
                stamping_inner_targets[p_idx] = i_d
                _push((o_d[0], z_flat_step), (i_d[0], z_flat_step + t_bot), mat_slot=m_slot)
            else:
                _push(o_d, i_d, mat_slot=m_slot)
        # Rolled stand chime resting dead-flush at z = 0.000m (r_chime = 0.73*r_out nests inside top rim!)
        _push((r_chime, 0.0000), (r_chime - t_side * 0.9, 0.008 + t_bot), mat_slot=0)
        _push((0.755 * r_out, 0.0020), (0.755 * r_out - t_side, 0.011 + t_bot * 0.85), mat_slot=0)
    elif bottom_style == "solid_flat":
        # True thick solid flat bottom slab sitting flush at z = 0.000m (zero hollow pocket)
        z_inner_flat = 0.008 + t_bot
        for i in range(9):
            u = i / 8.0
            ro = (0.715 * r_out) * u
            _push((ro, 0.000 if u > 0.05 else 0.002), (ro, z_inner_flat), mat_slot=2)
        _push((0.735 * r_out, 0.000), (0.724 * r_out, z_inner_flat), mat_slot=0)
        _push((r_chime, 0.0000), (r_chime - t_side * 0.8, z_inner_flat), mat_slot=0)
        _push((0.788 * r_out, 0.002), (0.788 * r_out - t_side, z_inner_flat * 0.92), mat_slot=0)
    else:
        # Flat-bottom chime collar meets deformable BulgeBase cleanly at z = 0.0015..0.000m (zero dark gap!)
        _push((0.722 * r_out, 0.0015), (0.712 * r_out, 0.0025 + t_bot), mat_slot=0)
        _push((0.742 * r_out, 0.0004), (0.730 * r_out, 0.0020 + t_bot), mat_slot=0)
        _push((r_chime, 0.0000), (r_chime - t_side * 0.8, 0.0025 + t_bot), mat_slot=0)
        _push((0.788 * r_out, 0.0020), (0.788 * r_out - t_side, 0.0035 + t_bot * 0.9), mat_slot=0)

    # Lower raw-aluminum heel collar (domed keeps a steep nesting skirt clearing Upper/Lower top seams cleanly)
    if bottom_style in ("domed", "stamping"):
        heel_steps = [
            (0.765, 0.022),
            (0.855, 0.032),
            (0.945, 0.044),
            (0.990, 0.055),
            (1.000, z_collar),
        ]
    else:
        heel_steps = [
            (0.845, 0.012),
            (0.915, 0.024),
            (0.968, 0.038),
            (0.996, 0.052),
            (1.000, z_collar),
        ]
    for rf, zv in heel_steps:
        ro = rf * r_out
        ri = max(0.05 * r_out, ro - t_side)
        zi = max(zv + t_side * 0.65, zv + (t_bot * 0.55 if zv < 0.025 else 0.0))
        _push((ro, zv), (ri, zi), mat_slot=0)

    # Straight anodized crimson (or custom sleeve_color) cylindrical body
    n_body = 6
    for i in range(1, n_body + 1):
        zv = z_collar + (z_shoulder_start - z_collar) * (i / n_body)
        _push((r_out, zv), (r_out - t_side, zv), mat_slot=1)

    # Smooth S-curved brushed-aluminum tapered shoulder neck (z_shoulder_start -> h - 0.016)
    z_neck_top = h - 0.016
    n_neck = 8
    for i in range(1, n_neck + 1):
        u = i / n_neck
        # Smoothstep S-curve from r_out -> r_neck
        s_u = u * u * (3.0 - 2.0 * u)
        ro = r_out + (r_neck - r_out) * s_u
        zv = z_shoulder_start + (z_neck_top - z_shoulder_start) * u
        ri = ro - t_side
        _push((ro, zv), (ri, zv - t_side * 0.35), mat_slot=0)

    # Rolled double-seamed top lip peaking cleanly at local z = height
    r_seam_out = r_neck + 0.0045
    r_seam_in = r_neck - 0.011
    _push((r_seam_out, h - 0.008), (r_neck - t_side, h - 0.018), mat_slot=0)
    _push((r_seam_out - 0.001, h - 0.002), (r_seam_in - t_side * 0.4, h - 0.014), mat_slot=0)
    _push((r_neck, h), (r_seam_in - t_side * 0.5, z_lid_deck - t_lid), mat_slot=0)
    _push((r_seam_in + 0.003, h - 0.003), (r_seam_in - t_side * 0.6, z_lid_deck - t_lid), mat_slot=0)
    _push((r_seam_in, z_lid_deck + 0.002), (r_seam_in - t_side * 0.7, z_lid_deck - t_lid), mat_slot=0)

    if cutaway:
        # Recessed countersunk lid disk (r_seam_in -> 0.0 at z = z_lid_deck)
        for frac in (0.78, 0.58, 0.36, 0.16, 0.0):
            ro = r_seam_in * frac
            _push((ro, z_lid_deck), (ro, z_lid_deck - t_lid), mat_slot=0)
    else:
        # Stop revolved rim cleanly at r_seam_in so we can bridge to an open oval mouth cavity
        _push((r_seam_in, z_lid_deck), (r_seam_in, z_lid_deck - t_lid), mat_slot=0)

    shell_segments = 80 if not cutaway else 64
    bm_shell = bmesh.new()
    out_rings, in_rings = _bm_revolve_matched_shell(
        bm_shell,
        outer_pts=outer_pts,
        inner_pts=inner_pts,
        outer_mat_indices=seg_mats,
        inner_mat_idx=0,
        cut_mat_idx=3,
        segments=shell_segments,
        cutaway=cutaway,
        start_deg=cut_start_deg,
        span_deg=cut_span_deg,
        close_top_rim=cutaway,
    )

    oval_cy = -0.072 * scale_r
    oval_rx = 0.056 * scale_r
    oval_ry = 0.052 * scale_r

    if not cutaway:
        # Bridge countersunk lid deck (r_seam_in) directly to an actual open oval mouth + dark interior void
        n_seg = len(out_rings)
        cav_depth = max(0.045, min(0.080 * max(1.0, scale_r), h * 0.18))
        r_deck_outer = [out_rings[s][-1] for s in range(n_seg)]
        r_deck_inner = [in_rings[s][-1] for s in range(n_seg)]

        ring_mid: list[bmesh.types.BMVert] = []
        ring_bezel: list[bmesh.types.BMVert] = []
        ring_lip: list[bmesh.types.BMVert] = []
        ring_drop: list[bmesh.types.BMVert] = []
        ring_cav_mid: list[bmesh.types.BMVert] = []
        ring_cav_bot: list[bmesh.types.BMVert] = []
        ring_under_wall: list[bmesh.types.BMVert] = []
        ring_under_bot: list[bmesh.types.BMVert] = []

        for s in range(n_seg):
            vo = r_deck_outer[s]
            ang = math.atan2(vo.co.y - oval_cy, vo.co.x)
            taper = 1.0 - 0.16 * max(0.0, math.sin(ang))
            dx = oval_rx * taper * math.cos(ang)
            dy = oval_ry * math.sin(ang)

            # Mid-deck concentric ring between seam and oval bezel for smooth shading
            mx = 0.52 * vo.co.x + 0.48 * (dx * 1.12)
            my = 0.52 * vo.co.y + 0.48 * (oval_cy + dy * 1.12)
            ring_mid.append(bm_shell.verts.new((mx, my, z_lid_deck)))
            ring_bezel.append(bm_shell.verts.new((dx * 1.08, oval_cy + dy * 1.08, z_lid_deck + 0.0020)))
            ring_lip.append(bm_shell.verts.new((dx * 1.00, oval_cy + dy * 1.00, z_lid_deck + 0.0005)))
            ring_drop.append(bm_shell.verts.new((dx * 1.00, oval_cy + dy * 1.00, z_lid_deck - 0.006)))
            ring_cav_mid.append(bm_shell.verts.new((dx * 1.18, oval_cy + dy * 1.18, z_lid_deck - 0.020)))
            ring_cav_bot.append(bm_shell.verts.new((dx * 1.18, oval_cy + dy * 1.18, z_lid_deck - cav_depth)))

            # Manifold outer enclosure around dark cavity cup sealing inner shell wall
            ring_under_wall.append(bm_shell.verts.new((dx * 1.24, oval_cy + dy * 1.24, z_lid_deck - t_lid)))
            ring_under_bot.append(bm_shell.verts.new((dx * 1.24, oval_cy + dy * 1.24, z_lid_deck - cav_depth - 0.005)))

        v_cav_center = bm_shell.verts.new((0.0, oval_cy, z_lid_deck - cav_depth))
        v_under_center = bm_shell.verts.new((0.0, oval_cy, z_lid_deck - cav_depth - 0.005))

        def _bridge_rings(ra: list[bmesh.types.BMVert], rb: list[bmesh.types.BMVert], mat_i: int) -> None:
            for idx_s in range(n_seg):
                ns = (idx_s + 1) % n_seg
                try:
                    f = bm_shell.faces.new([ra[idx_s], ra[ns], rb[ns], rb[idx_s]])
                    f.material_index = mat_i
                except ValueError:
                    pass

        _bridge_rings(r_deck_outer, ring_mid, 0)
        _bridge_rings(ring_mid, ring_bezel, 0)
        _bridge_rings(ring_bezel, ring_lip, 0)
        _bridge_rings(ring_lip, ring_drop, 0)
        _bridge_rings(ring_drop, ring_cav_mid, 4)
        _bridge_rings(ring_cav_mid, ring_cav_bot, 4)
        for idx_s in range(n_seg):
            ns = (idx_s + 1) % n_seg
            try:
                fc = bm_shell.faces.new([ring_cav_bot[idx_s], ring_cav_bot[ns], v_cav_center])
                fc.material_index = 4
            except ValueError:
                pass

        # Seal inner ceiling to manifold outer cavity jacket
        _bridge_rings(r_deck_inner, ring_under_wall, 0)
        _bridge_rings(ring_under_wall, ring_under_bot, 0)
        for idx_s in range(n_seg):
            ns = (idx_s + 1) % n_seg
            try:
                fu = bm_shell.faces.new([ring_under_bot[ns], ring_under_bot[idx_s], v_under_center])
                fu.material_index = 0
            except ValueError:
                pass

    dome_vert_targets: dict[int, tuple[float, float, float]] = {}
    if bottom_style == "stamping":
        bm_shell.verts.ensure_lookup_table()
        bm_shell.verts.index_update()
        s_start_rad = math.radians(cut_start_deg)
        s_span_rad = math.radians(cut_span_deg) if cutaway else 2.0 * math.pi
        for s_idx in range(len(out_rings)):
            th = s_start_rad + s_span_rad * (s_idx / float(shell_segments))
            ct, st = math.cos(th), math.sin(th)
            for p_idx, (ro_d, zo_d) in stamping_outer_targets.items():
                vo = out_rings[s_idx][p_idx]
                dome_vert_targets[vo.index] = (ro_d * ct, ro_d * st, zo_d)
                ri_d, zi_d = stamping_inner_targets[p_idx]
                vi = in_rings[s_idx][p_idx]
                dome_vert_targets[vi.index] = (ri_d * ct, ri_d * st, zi_d)

    shell_obj = _finalize_bmesh_obj(
        f"{name}_Shell",
        bm_shell,
        materials=(raw_alum, sleeve_mat, dome_alum, cut_edge_mat, void_mat),
        parent=root,
        smooth_angle_deg=35.0,
        flat_material_indices=(3,),
        merge_dist=0.0 if bottom_style == "stamping" else 1e-5,
    )
    if brand_label:
        ensure_uv_unwrap(shell_obj, method="CYLINDER")
    if bottom_style == "stamping":
        shell_obj.shape_key_add(name="Basis", from_mix=False)
        dome_sk = shell_obj.shape_key_add(name="DomePressed", from_mix=False)
        dome_sk.value = 0.0
        for v_idx, target_co in dome_vert_targets.items():
            dome_sk.data[v_idx].co = target_co

    # Flat-bottom single-surface cloth-ready circular membrane at z = 0.0015m + Solidify upward
    bulge_obj = None
    if bottom_style == "flat":
        bulge_r = 0.728 * r_out
        n_b = 24
        n_seg_b = 48
        start_rad_b = math.radians(cut_start_deg)
        span_rad_b = math.radians(cut_span_deg) if cutaway else 2.0 * math.pi
        ring_cnt_b = (n_seg_b + 1) if cutaway else n_seg_b

        bm_bulge = bmesh.new()
        v_pole = bm_bulge.verts.new((0.0, 0.0, 0.0))
        b_rings: list[list[bmesh.types.BMVert]] = []
        for i in range(1, n_b + 1):
            ro = bulge_r * (i / n_b)
            zo = 0.0
            ring_v: list[bmesh.types.BMVert] = []
            for s in range(ring_cnt_b):
                th = start_rad_b + span_rad_b * (s / n_seg_b)
                ring_v.append(bm_bulge.verts.new((ro * math.cos(th), ro * math.sin(th), zo)))
            b_rings.append(ring_v)

        # Wind faces so normals point cleanly downward (-Z)
        for s in range(n_seg_b):
            ns = (s + 1) if cutaway else ((s + 1) % n_seg_b)
            try:
                f_tri = bm_bulge.faces.new([v_pole, b_rings[0][ns], b_rings[0][s]])
                f_tri.material_index = 0
            except ValueError:
                pass
            for i in range(n_b - 1):
                r_in_ring = b_rings[i]
                r_out_ring = b_rings[i + 1]
                try:
                    f_q = bm_bulge.faces.new([r_in_ring[s], r_in_ring[ns], r_out_ring[ns], r_out_ring[s]])
                    f_q.material_index = 0
                except ValueError:
                    pass

        bmesh.ops.remove_doubles(bm_bulge, verts=bm_bulge.verts, dist=1e-5)
        bm_bulge.normal_update()
        for f in bm_bulge.faces:
            if f.normal.z > 0.0:
                f.normal_flip()

        bulge_mesh = bpy.data.meshes.new(f"{name}_BulgeBase_Mesh")
        bm_bulge.to_mesh(bulge_mesh)
        bm_bulge.free()

        bulge_obj = bpy.data.objects.new(f"{name}_BulgeBase", bulge_mesh)
        bulge_obj.location = Vector((0.0, 0.0, 0.0015))
        bulge_obj.parent = root
        bulge_obj.data.materials.append(raw_alum)
        link_obj(bulge_obj)
        set_smooth_with_sharp_edges(bulge_obj, angle_deg=55.0)

        pin_vg = bulge_obj.vertex_groups.new(name="ChimePin")
        pin_indices = [
            v.index
            for v in bulge_obj.data.vertices
            if math.hypot(v.co.x, v.co.y) >= 0.70 * bulge_r
        ]
        if pin_indices:
            pin_vg.add(pin_indices, 1.0, "REPLACE")

        bulge_sol = bulge_obj.modifiers.new(name="BulgeSolidify", type="SOLIDIFY")
        bulge_sol.thickness = 0.014
        bulge_sol.offset = 1.0

    # Integral domed rivet post on lid
    bm_lid_detail = bmesh.new()
    _bm_add_cylinder(
        bm_lid_detail,
        radius1=0.017 * scale_r,
        radius2=0.015 * scale_r,
        depth=0.0135,
        segments=24,
        center=(0.0, 0.0, z_lid_deck + 0.00675),
        mat_idx=0,
    )
    res_dome = bmesh.ops.create_uvsphere(
        bm_lid_detail,
        u_segments=20,
        v_segments=10,
        radius=0.0145 * scale_r,
        matrix=Matrix.Translation((0.0, 0.0, z_lid_deck + 0.0130))
        @ Matrix.Diagonal((1.0, 1.0, 0.42, 1.0)),
    )
    for v in res_dome["verts"]:
        for f in v.link_faces:
            f.material_index = 0

    _finalize_bmesh_obj(
        f"{name}_LidDetails",
        bm_lid_detail,
        materials=(raw_alum, _make_dark_steel()),
        parent=root,
        smooth_angle_deg=34.0,
    )

    # Independent animatable hinged teardrop drink flap when intact (not cutaway)
    if not cutaway:
        hinge_y = -0.024 * scale_r
        flap_pivot = _new_empty(
            f"{name}_DrinkFlapPivot",
            location=(0.0, hinge_y, z_lid_deck + 0.001),
            rotation_deg=(0.0, 0.0, 180.0),
            parent=root,
        )
        bm_flap = bmesh.new()
        n_flap = 36
        flap_top: list[bmesh.types.BMVert] = []
        flap_bot: list[bmesh.types.BMVert] = []
        flap_bead_out: list[bmesh.types.BMVert] = []
        flap_bead_in: list[bmesh.types.BMVert] = []
        for i in range(n_flap):
            th = 2.0 * math.pi * i / n_flap
            taper = 1.0 - 0.16 * max(0.0, math.sin(th))
            ox = 0.93 * oval_rx * taper * math.cos(th)
            oy_can = oval_cy + 0.93 * oval_ry * math.sin(th)
            # Map from can space into DrinkFlapPivot local space (Rz(180) -> x_loc=-ox, y_loc=hinge_y - oy_can)
            lx = -ox
            ly = hinge_y - oy_can
            flap_top.append(bm_flap.verts.new((lx, ly, 0.0012)))
            flap_bot.append(bm_flap.verts.new((lx, ly, -0.0018)))
            # Embossed stiffening bead ring inside flap
            ly_mid = hinge_y - oval_cy
            bx = lx * 0.72
            by = ly_mid + (ly - ly_mid) * 0.72
            flap_bead_out.append(bm_flap.verts.new((bx, by, 0.0024)))
            flap_bead_in.append(bm_flap.verts.new((lx * 0.56, ly_mid + (ly - ly_mid) * 0.56, 0.0014)))

        for i in range(n_flap):
            ni = (i + 1) % n_flap
            for quad, m_i in (
                ([flap_bot[i], flap_bot[ni], flap_top[ni], flap_top[i]], 1),
                ([flap_top[i], flap_top[ni], flap_bead_out[ni], flap_bead_out[i]], 0),
                ([flap_bead_out[i], flap_bead_out[ni], flap_bead_in[ni], flap_bead_in[i]], 0),
            ):
                try:
                    f = bm_flap.faces.new(quad)
                    f.material_index = m_i
                except ValueError:
                    pass
        try:
            bm_flap.faces.new(flap_bead_in).material_index = 0
            bm_flap.faces.new(list(reversed(flap_bot))).material_index = 0
        except ValueError:
            pass

        # Small hinge neck tab anchoring flap cleanly to pivot origin (0, 0, 0)
        _bm_add_box(
            bm_flap,
            size_xyz=(0.022 * scale_r, 0.016 * scale_r, 0.0032),
            center=(0.0, 0.004 * scale_r, -0.0002),
            bevel=0.0008,
            mat_idx=0,
        )

        _finalize_bmesh_obj(
            f"{name}_DrinkFlap",
            bm_flap,
            materials=(raw_alum, cut_edge_mat),
            parent=flap_pivot,
            smooth_angle_deg=34.0,
        )

    # Unified continuous stamped-aluminum stay-on pull tab parented to animatable PullTabPivot
    tab_pivot = _new_empty(
        f"{name}_PullTabPivot",
        location=(0.0, 0.0, h - 0.0095),
        parent=root,
    )
    bm_tab = bmesh.new()

    def _inside_tab_outer(px: float, py: float) -> bool:
        ax = abs(px) / scale_r
        yn = py / scale_r
        if yn >= 0.072:
            return (ax / 0.056) ** 2 + ((yn - 0.072) / 0.052) ** 2 <= 1.0
        if yn <= -0.030:
            return (ax / 0.026) ** 2 + ((yn + 0.030) / 0.030) ** 2 <= 1.0
        if yn <= 0.000:
            u = (yn + 0.030) / 0.030
            w = 0.026 + (0.044 - 0.026) * (u * u * (3.0 - 2.0 * u))
            return ax <= w
        u = yn / 0.072
        w = 0.044 + 0.012 * (u * u * (3.0 - 2.0 * u))
        return ax <= w

    hole_cy = 0.074 * scale_r
    rx_hole = 0.035 * scale_r
    ry_hole = 0.031 * scale_r
    tab_segs = 48
    n_mid_web = 4
    n_rad = 6 + n_mid_web  # k=0,1 (inner bead), 2..5 (web), 6..7 (web/outer), etc.

    top_rings: list[list[bmesh.types.BMVert]] = []
    bot_rings: list[list[bmesh.types.BMVert]] = []

    for i in range(tab_segs):
        th = 2.0 * math.pi * i / tab_segs
        ct, st = math.cos(th), math.sin(th)
        sx_h = math.copysign(abs(ct) ** 0.85, ct)
        sy_h = math.copysign(abs(st) ** 0.85, st)
        hx = rx_hole * sx_h
        hy = hole_cy + ry_hole * sy_h

        # Ray direction strictly radial from finger-hole center guarantees zero crossing
        dx_r = hx
        dy_r = hy - hole_cy
        r_len = math.hypot(dx_r, dy_r)
        ux_r, uy_r = dx_r / r_len, dy_r / r_len

        lo, hi = r_len, 0.22 * scale_r
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if _inside_tab_outer(mid * ux_r, hole_cy + mid * uy_r):
                lo = mid
            else:
                hi = mid
        ox = lo * ux_r
        oy = hole_cy + lo * uy_r

        span = max(0.008 * scale_r, lo - r_len)
        d_list: list[float] = [
            0.0,
            min(0.22 * span, 0.0050 * scale_r),
            min(0.38 * span, 0.0105 * scale_r),
        ]
        d_web_in = d_list[-1]
        d_web_out = max(0.62 * span, span - 0.0105 * scale_r)
        for m in range(1, n_mid_web + 1):
            d_list.append(d_web_in + (d_web_out - d_web_in) * (m / (n_mid_web + 1)))
        d_list.extend([
            d_web_out,
            max(0.78 * span, span - 0.0050 * scale_r),
            span,
        ])

        row_t: list[bmesh.types.BMVert] = []
        row_b: list[bmesh.types.BMVert] = []
        n_d = len(d_list)
        for k, d_val in enumerate(d_list):
            t_d = d_val / span
            px = hx + (ox - hx) * t_d
            py = hy + (oy - hy) * t_d

            # Subtle ergonomic rear upward tilt + gentle front nose dip clearing lid deck at +30 deg pop
            z_tilt = 0.024 * max(0.0, py - 0.020 * scale_r) - 0.010 * max(0.0, -0.018 * scale_r - py)

            if k == 0:
                zt, zb = 0.0038, -0.0014
            elif k == 1:
                zt, zb = 0.0052, -0.0010
            elif k == n_d - 2:
                zt, zb = 0.0056, -0.0014
            elif k == n_d - 1:
                zt, zb = 0.0034, -0.0022
            else:
                zt, zb = 0.0018, -0.0016
                # Sculpted tapered rivet tongue bridge over central rivet (0, 0)
                r_riv = math.hypot(px, py)
                if r_riv < 0.022 * scale_r:
                    zt += 0.0022 * math.cos((r_riv / (0.022 * scale_r)) * (math.pi * 0.5))
                elif 0.023 * scale_r < r_riv < 0.036 * scale_r and py > -0.008 * scale_r:
                    zt -= 0.0010 * math.sin(
                        math.pi * (r_riv - 0.023 * scale_r) / (0.013 * scale_r)
                    )

            row_t.append(bm_tab.verts.new((px, py, zt + z_tilt)))
            row_b.append(bm_tab.verts.new((px, py, zb + z_tilt)))
        top_rings.append(row_t)
        bot_rings.append(row_b)

    n_d = len(top_rings[0])
    for i in range(tab_segs):
        ni = (i + 1) % tab_segs
        for k in range(n_d - 1):
            for q in (
                [top_rings[i][k], top_rings[i][k + 1], top_rings[ni][k + 1], top_rings[ni][k]],
                [bot_rings[i][k], bot_rings[ni][k], bot_rings[ni][k + 1], bot_rings[i][k + 1]],
            ):
                try:
                    f = bm_tab.faces.new(q)
                    f.material_index = 0
                except ValueError:
                    pass
        # Outer rolled perimeter wall & inner finger-hole rolled wall
        for q in (
            [bot_rings[i][-1], bot_rings[ni][-1], top_rings[ni][-1], top_rings[i][-1]],
            [top_rings[i][0], top_rings[ni][0], bot_rings[ni][0], bot_rings[i][0]],
        ):
            try:
                f = bm_tab.faces.new(q)
                f.material_index = 0
            except ValueError:
                pass

    _finalize_bmesh_obj(
        f"{name}_PullTab",
        bm_tab,
        materials=(tab_silver,),
        parent=tab_pivot,
        smooth_angle_deg=42.0,
    )

    # Optional carbonated amber soda liquid body + rising CO2 micro-bubbles
    if show_liquid:
        soda_mat = _make_soda_liquid_mat()
        bubble_mat = _make_co2_bubble_mat()
        r_liq = max(0.04, r_out - t_side - 0.005)
        z_liq_top = max(0.22, h - 0.14)
        z_liq_floor = (0.024 + t_bot) if bottom_style in ("domed", "stamping") else 0.0092

        # Build watertight revolved liquid body following inner dome clearance cleanly
        liq_prof: list[tuple[float, float]] = []
        if bottom_style in ("domed", "stamping"):
            dome_clear_apex = min(0.145, h * 0.24) + t_bot + 0.006
            n_ld = 10
            for i in range(n_ld + 1):
                u = i / n_ld
                ang = u * (math.pi * 0.5)
                rl = (0.64 * r_out) * math.sin(ang)
                zl = z_liq_floor + (dome_clear_apex - z_liq_floor) * math.cos(ang)
                liq_prof.append((rl, zl))
            liq_prof.append((r_liq * 0.86, z_liq_floor + 0.006))
            liq_prof.append((r_liq, z_collar))
        else:
            liq_prof.append((0.0, z_liq_floor))
            liq_prof.append((r_out * 0.690, z_liq_floor))
            liq_prof.append((r_out * 0.720, 0.026))
            liq_prof.append((r_liq, z_collar))

        # Straight outer liquid wall up to slight concave meniscus at z_liq_top
        liq_prof.append((r_liq, z_liq_top + 0.006))
        liq_prof.append((r_liq * 0.90, z_liq_top))
        liq_prof.append((r_liq * 0.45, z_liq_top - 0.002))
        liq_prof.append((0.0, z_liq_top - 0.002))

        bm_liq = bmesh.new()
        n_segs_l = 52
        start_rad = math.radians(cut_start_deg + 1.5) if cutaway else 0.0
        span_rad = math.radians(max(10.0, cut_span_deg - 3.0)) if cutaway else 2.0 * math.pi
        ring_cnt = (n_segs_l + 1) if cutaway else n_segs_l

        bot_p = bm_liq.verts.new((0.0, 0.0, liq_prof[0][1]))
        top_p = bm_liq.verts.new((0.0, 0.0, liq_prof[-1][1]))
        l_rings: list[list[bmesh.types.BMVert]] = []
        for s in range(ring_cnt):
            th = start_rad + span_rad * (s / n_segs_l)
            ct, st = math.cos(th), math.sin(th)
            ring = [bot_p]
            for rl, zl in liq_prof[1:-1]:
                ring.append(bm_liq.verts.new((rl * ct, rl * st, zl)))
            ring.append(top_p)
            l_rings.append(ring)

        n_lp = len(liq_prof)
        for s in range(n_segs_l):
            ns = (s + 1) if cutaway else ((s + 1) % n_segs_l)
            r0, r1 = l_rings[s], l_rings[ns]
            for i in range(n_lp - 1):
                pts = list(dict.fromkeys([r0[i], r1[i], r1[i + 1], r0[i + 1]]))
                if len(pts) >= 3:
                    try:
                        f = bm_liq.faces.new(pts)
                        f.material_index = 0
                    except ValueError:
                        pass

        # Seal planar cutaway ends cleanly with single flat faces (zero diagonal V-line artifacts)
        if cutaway:
            for end_ring, flip in ((l_rings[0], False), (l_rings[-1], True)):
                pts = list(end_ring) if flip else list(reversed(end_ring))
                uniq = list(dict.fromkeys(pts))
                if len(uniq) >= 3:
                    try:
                        fc = bm_liq.faces.new(uniq)
                        fc.material_index = 0
                    except ValueError:
                        pass

        _finalize_bmesh_obj(
            f"{name}_SodaLiquid",
            bm_liq,
            materials=(soda_mat,),
            parent=root,
            smooth_angle_deg=34.0,
        )

        # Smooth, cleanly tucked inner amber floor parented inside BulgeBase (zero cutaway protrusion/facets)
        if bottom_style == "flat" and bulge_obj is not None:
            fill_r = 0.56 * r_out
            z_fill_top = 0.0085
            z_fill_lip = 0.0012
            fill_dip = 0.0130
            n_fb = 24
            n_segs_f = 52
            start_rad_f = math.radians(cut_start_deg + 2.5) if cutaway else 0.0
            span_rad_f = math.radians(max(10.0, cut_span_deg - 5.0)) if cutaway else 2.0 * math.pi
            ring_cnt_f = (n_segs_f + 1) if cutaway else n_segs_f

            fill_radii: list[float] = []
            fill_z_bot: list[float] = []
            for i in range(n_fb + 1):
                u = i / n_fb
                bell = (0.5 * (1.0 + math.cos(u * math.pi))) ** 1.6
                fill_radii.append(fill_r * u)
                fill_z_bot.append(z_fill_top - z_fill_lip - fill_dip * bell)

            bm_fill = bmesh.new()
            f_bot_p = bm_fill.verts.new((0.0, 0.0, fill_z_bot[0]))
            f_top_p = bm_fill.verts.new((0.0, 0.0, z_fill_top))
            bot_rings: list[list[bmesh.types.BMVert]] = []
            top_rings: list[list[bmesh.types.BMVert]] = []
            for s in range(ring_cnt_f):
                th = start_rad_f + span_rad_f * (s / n_segs_f)
                ct, st = math.cos(th), math.sin(th)
                b_ring = [f_bot_p]
                t_ring = [f_top_p]
                for i in range(1, n_fb + 1):
                    rl = fill_radii[i]
                    b_ring.append(bm_fill.verts.new((rl * ct, rl * st, fill_z_bot[i])))
                    t_ring.append(bm_fill.verts.new((rl * ct, rl * st, z_fill_top)))
                bot_rings.append(b_ring)
                top_rings.append(t_ring)

            for s in range(n_segs_f):
                ns = (s + 1) if cutaway else ((s + 1) % n_segs_f)
                b0, b1 = bot_rings[s], bot_rings[ns]
                t0, t1 = top_rings[s], top_rings[ns]
                # Center pole triangles
                for tri in ([f_bot_p, b1[1], b0[1]], [f_top_p, t0[1], t1[1]]):
                    try:
                        f = bm_fill.faces.new(tri)
                        f.material_index = 0
                    except ValueError:
                        pass
                # Concentric quad rings on bottom & top
                for i in range(1, n_fb):
                    for quad in (
                        [b0[i], b1[i], b1[i + 1], b0[i + 1]],
                        [t0[i], t0[i + 1], t1[i + 1], t1[i]],
                    ):
                        try:
                            f = bm_fill.faces.new(quad)
                            f.material_index = 0
                        except ValueError:
                            pass
                # Clean outer rim quad band (1.2 mm vertical lip)
                try:
                    f_rim = bm_fill.faces.new([b0[n_fb], b1[n_fb], t1[n_fb], t0[n_fb]])
                    f_rim.material_index = 0
                except ValueError:
                    pass

            # All-quad cutaway end-caps (zero giant N-gon facets along the cutaway lip)
            if cutaway:
                for b_end, t_end, rev in (
                    (bot_rings[0], top_rings[0], False),
                    (bot_rings[-1], top_rings[-1], True),
                ):
                    for i in range(n_fb):
                        pts = [b_end[i], b_end[i + 1], t_end[i + 1], t_end[i]]
                        if rev:
                            pts.reverse()
                        try:
                            fc = bm_fill.faces.new(pts)
                            fc.material_index = 0
                        except ValueError:
                            pass

            fill_obj = _finalize_bmesh_obj(
                f"{name}_SodaBulgeFill",
                bm_fill,
                materials=(soda_mat,),
                parent=bulge_obj,
                smooth_angle_deg=42.0,
                merge_dist=0.0,
            )
            fill_sub = fill_obj.modifiers.new(name="BulgeFillSubsurf", type="SUBSURF")
            fill_sub.levels = 1
            fill_sub.render_levels = 2
            fill_sub.boundary_smooth = "PRESERVE_CORNERS"

        # 44 refractive jittered-radius CO2 micro-bubbles (r = 0.004 .. 0.012m)
        bm_bub = bmesh.new()
        golden = 2.399963229728653
        n_bubbles = 44
        rng_bub = np.random.default_rng(707)
        z_min_b = (
            (min(0.145, h * 0.24) + t_bot + 0.028)
            if bottom_style in ("domed", "stamping")
            else (z_liq_floor + 0.025)
        )
        z_max_b = z_liq_top - 0.025
        for i in range(n_bubbles):
            frac = (i + 0.5) / n_bubbles
            zb = float(
                np.clip(
                    z_min_b + (z_max_b - z_min_b) * (frac ** 0.88) + rng_bub.uniform(-0.014, 0.014),
                    z_min_b,
                    z_max_b,
                )
            )
            # Distribute cleanly inside the visible cutaway sector (cut_start_deg + 8 .. cut_start_deg + cut_span_deg - 8)
            if cutaway:
                u_ang = float(rng_bub.uniform(0.0, 1.0))
                b_ang_start = cut_start_deg + 8.0
                b_ang_span = max(8.0, cut_span_deg - 16.0)
                ang = math.radians(b_ang_start + b_ang_span * u_ang)
            else:
                ang = i * golden + float(rng_bub.uniform(-0.35, 0.35))
            rad_frac = 0.14 + 0.76 * (float(rng_bub.uniform(0.0, 1.0)) ** 0.65)
            rb_pos = max(0.01, r_liq - 0.018) * rad_frac
            b_rad = float(rng_bub.uniform(0.004, 0.012))
            cx = rb_pos * math.cos(ang)
            cy = rb_pos * math.sin(ang)
            res = bmesh.ops.create_uvsphere(
                bm_bub,
                u_segments=12,
                v_segments=8,
                radius=b_rad,
                matrix=Matrix.Translation((cx, cy, zb)),
            )
            for v in res["verts"]:
                for f in v.link_faces:
                    f.material_index = 0

        _finalize_bmesh_obj(
            f"{name}_CO2Bubbles",
            bm_bub,
            materials=(bubble_mat,),
            parent=root,
            smooth_angle_deg=60.0,
        )

    return root


# ---------------------------------------------------------------------------
# 2. Dual-Zone Pressure Gauge Pedestal (Zero 3D Text, Animatable NeedlePivot)
# ---------------------------------------------------------------------------


def make_pressure_gauge_pedestal(
    name: str,
    location=(0.0, 0.0, 0.0),
    needle_deg: float = -65.0,
    high_zone_red: bool = True,
    radius: float = 0.20,
    stand_height: float = 0.68,
    parent=None,
) -> bpy.types.Object:
    """Build a grounded studio pressure gauge stand facing -Y with dual-zone glowing arcs.

    Local coordinates:
    - Pedestal base flush at local z = 0.000m (height 0.05m).
    - Vertical post rises from z = 0.05m to z = stand_height - radius (never overlaps dial face).
    - Dial center at (0, 0, stand_height), facing -Y.
    - Animatable child ``f"{name}_NeedlePivot"`` at (0.0, -0.016, stand_height);
      rotation_euler[1] rotates the needle (-68 deg = emerald low / 32 PSI, +72 deg = crimson 90 PSI).
    """
    root = _new_empty(name, location=location, parent=parent)

    stainless = (
        bpy.data.materials["EP007_GaugeBrushedStainless"]
        if "EP007_GaugeBrushedStainless" in bpy.data.materials
        else make_textured_metal(
            name="EP007_GaugeBrushedStainless",
            base_color=(0.64, 0.67, 0.71, 1.0),
            metallic=0.92,
            roughness_min=0.22,
            roughness_max=0.32,
            bump_strength=0.014,
            scale=26.0,
        )
    )
    chrome = _make_chrome_steel()
    bezel_chrome = (
        bpy.data.materials["EP007_GaugeBezelSatinChrome"]
        if "EP007_GaugeBezelSatinChrome" in bpy.data.materials
        else make_textured_metal(
            name="EP007_GaugeBezelSatinChrome",
            base_color=(0.72, 0.75, 0.79, 1.0),
            metallic=0.92,
            roughness_min=0.16,
            roughness_max=0.24,
            bump_strength=0.008,
            scale=24.0,
        )
    )
    brass = _make_brass_mat()
    dial_face_mat = _make_uv_gauge_dial_face(high_zone_red=bool(high_zone_red))
    needle_mat = _make_dial_emissive_mat("EP007_GaugeNeedleCrimson", (0.88, 0.14, 0.06, 1.0), strength=0.42)

    r = float(radius)
    sh = float(stand_height)
    post_top_z = max(0.08, sh - r)

    # Pedestal base (z = 0.000 .. 0.050) + vertical column (z = 0.050 .. stand_height - radius)
    bm_stand = bmesh.new()
    base_prof = [
        (0.0, 0.000),
        (r * 0.92, 0.000),
        (r * 0.94, 0.004),
        (r * 0.94, 0.020),
        (r * 0.88, 0.026),
        (r * 0.68, 0.028),
        (r * 0.66, 0.044),
        (r * 0.58, 0.050),
        (0.0, 0.050),
    ]
    _bm_revolve_closed_profile(bm_stand, base_prof, segments=48, axis="Z", mat_idx=0)

    # 4 perimeter flange bolts on pedestal base
    for k in range(4):
        ang = math.radians(45.0 + 90.0 * k)
        bx = r * 0.78 * math.cos(ang)
        by = r * 0.78 * math.sin(ang)
        _bm_add_hex_bolt(
            bm_stand,
            center=(bx, by, 0.026),
            head_radius=0.011,
            head_height=0.009,
            washer_radius=0.015,
            washer_height=0.003,
            mat_idx=1,
        )

    # Vertical brushed stainless column rising cleanly up to bottom rim of dial bezel
    col_h = max(0.04, post_top_z - 0.050)
    _bm_add_cylinder(
        bm_stand,
        radius1=r * 0.145,
        radius2=r * 0.135,
        depth=col_h,
        segments=28,
        center=(0.0, 0.026, 0.050 + col_h * 0.5),
        mat_idx=0,
    )
    # Brass base collar & upper mounting boss right beneath bezel rim
    _bm_add_cylinder(
        bm_stand,
        radius1=r * 0.24,
        radius2=r * 0.20,
        depth=0.028,
        segments=28,
        center=(0.0, 0.026, 0.064),
        mat_idx=2,
    )
    _bm_add_cylinder(
        bm_stand,
        radius1=r * 0.21,
        radius2=r * 0.23,
        depth=0.036,
        segments=24,
        center=(0.0, 0.026, post_top_z - 0.012),
        mat_idx=2,
    )
    # Brass side pressure-hose manifold inlet port near bottom of stand (z = 0.12)
    _bm_add_cylinder(
        bm_stand,
        radius1=0.022,
        radius2=0.020,
        depth=0.060,
        segments=16,
        center=(0.030, 0.026, min(0.12, post_top_z - 0.05)),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=2,
    )

    _finalize_bmesh_obj(
        f"{name}_Stand",
        bm_stand,
        materials=(stainless, chrome, brass),
        parent=root,
        smooth_angle_deg=35.0,
    )

    # Dial housing + chamfered chrome bezel centered at (0, 0, stand_height)
    bm_dial = bmesh.new()
    housing_prof = [
        (0.0, 0.072),
        (r * 0.90, 0.072),
        (r * 0.98, 0.062),
        (r * 0.99, 0.006),
        (r * 1.04, 0.002),
        (r * 1.04, -0.020),
        (r * 0.98, -0.028),
        (r * 0.90, -0.026),
        (r * 0.88, -0.008),
        (r * 0.88, 0.000),
        (0.0, 0.000),
    ]

    def _housing_mat(seg_idx: int) -> int:
        # Front bezel lip segments -> bezel_chrome (1), back casing -> stainless (0)
        return 1 if seg_idx in (3, 4, 5, 6, 7) else 0

    _bm_revolve_closed_profile(
        bm_dial,
        housing_prof,
        segments=56,
        axis="Y",
        center_offset=(0.0, 0.0, sh),
        seg_mat_fn=_housing_mat,
    )

    # Central brass hub cap in front of needle pivot
    _bm_add_cylinder(
        bm_dial,
        radius1=r * 0.115,
        radius2=r * 0.090,
        depth=0.012,
        segments=28,
        center=(0.0, -0.021, sh),
        rot_deg=(90.0, 0.0, 0.0),
        mat_idx=2,
    )

    _finalize_bmesh_obj(
        f"{name}_Housing",
        bm_dial,
        materials=(stainless, bezel_chrome, brass),
        parent=root,
        smooth_angle_deg=35.0,
    )

    # Separate UV-mapped numeric calibrated DialFace plate at y = -0.005 (facing -Y)
    r_face = r * 0.89
    bm_face = bmesh.new()
    _bm_add_cylinder(
        bm_face,
        radius1=r_face,
        radius2=r_face,
        depth=0.006,
        segments=56,
        center=(0.0, -0.005, sh),
        rot_deg=(90.0, 0.0, 0.0),
        mat_idx=0,
    )
    face_obj = _finalize_bmesh_obj(
        f"{name}_DialFace",
        bm_face,
        materials=(dial_face_mat,),
        parent=root,
        smooth_angle_deg=35.0,
    )
    face_mesh = face_obj.data
    if not face_mesh.uv_layers:
        face_mesh.uv_layers.new(name="UVMap")
    uv_data = face_mesh.uv_layers.active.data
    for poly in face_mesh.polygons:
        for li in poly.loop_indices:
            vco = face_mesh.vertices[face_mesh.loops[li].vertex_index].co
            u_coord = 0.5 + float(vco.x) / (2.0 * r_face)
            v_coord = 0.5 + (float(vco.z) - sh) / (2.0 * r_face)
            uv_data[li].uv = (u_coord, v_coord)

    # Animatable NeedlePivot at local (0.0, -0.016, stand_height)
    needle_pivot = _new_empty(
        f"{name}_NeedlePivot",
        location=(0.0, -0.016, sh),
        parent=root,
    )
    needle_pivot.rotation_euler = Euler((0.0, math.radians(float(needle_deg)), 0.0))

    # Tapered pointer needle pointing straight +Z in NeedlePivot local space
    bm_needle = bmesh.new()
    # Front/back tapered diamond-wedge polygon extruded along Y
    half_y = 0.0032
    pts_2d = [
        (0.0, r * 0.76),            # sharp pointer tip (+Z)
        (r * 0.038, r * 0.05),      # right shoulder
        (r * 0.048, -r * 0.20),     # counterweight tail right
        (-r * 0.048, -r * 0.20),    # counterweight tail left
        (-r * 0.038, r * 0.05),     # left shoulder
    ]
    v_front = [bm_needle.verts.new((px, -half_y, pz)) for px, pz in pts_2d]
    v_back = [bm_needle.verts.new((px, half_y, pz)) for px, pz in pts_2d]
    bm_needle.faces.new(v_front).material_index = 0
    bm_needle.faces.new(list(reversed(v_back))).material_index = 0
    n_p = len(pts_2d)
    for i in range(n_p):
        ni = (i + 1) % n_p
        bm_needle.faces.new([v_front[i], v_back[i], v_back[ni], v_front[ni]]).material_index = 0

    _finalize_bmesh_obj(
        f"{name}_Needle",
        bm_needle,
        materials=(needle_mat,),
        parent=needle_pivot,
        smooth_angle_deg=25.0,
    )

    return root


# ---------------------------------------------------------------------------
# 3. Upright Automotive Car Tire & 5-Spoke Alloy Wheel Assembly
# ---------------------------------------------------------------------------


def make_car_tire_assembly(
    name: str,
    location=(0.0, 0.0, 0.0),
    radius: float = 0.42,
    width: float = 0.26,
    parent=None,
) -> bpy.types.Object:
    """Build an upright matte vulcanized rubber car tire & 5-spoke silver alloy rim.

    Local coordinates:
    - Lowest tread contact rests flush at local z = 0.000m.
    - Hub center sits at local (0.0, 0.0, radius), wheel face oriented cleanly toward -Y.
    """
    root = _new_empty(name, location=location, parent=parent)

    rubber_mat = _make_tire_rubber_mat()
    alloy_mat = _make_alloy_silver()
    chrome_mat = _make_chrome_steel()
    brass_mat = _make_brass_mat()
    rotor_mat = _make_dark_steel()

    r = float(radius)
    w = float(width)
    hw = w * 0.5
    r_rim = r * 0.60
    r_crown = r - 0.011  # tread blocks add 0.011m so outer radius == exact r (flush at z=0.0)

    # Sculpted tire carcass with 3 circumferential rain grooves revolved around Y at (0, 0, r)
    g_d = 0.013  # rain groove depth
    g_w = w * 0.032
    g_pos = (-w * 0.21, 0.0, w * 0.21)

    tire_prof: list[tuple[float, float]] = [
        # Inner bead lip (-Y side)
        (r_rim - 0.006, -hw * 0.80),
        (r_rim + 0.014, -hw * 0.88),
        # Sculpted rounded sidewall bulging to full width at mid-sidewall
        (r_rim + (r_crown - r_rim) * 0.25, -hw * 0.96),
        (r_rim + (r_crown - r_rim) * 0.55, -hw * 1.00),
        (r_rim + (r_crown - r_rim) * 0.84, -hw * 0.96),
        (r_crown - 0.012, -hw * 0.88),
        (r_crown - 0.002, -hw * 0.78),
    ]
    # Crown with 3 crisp circumferential rain channels
    for gp in g_pos:
        tire_prof.append((r_crown, gp - g_w * 1.4))
        tire_prof.append((r_crown - g_d, gp - g_w * 0.8))
        tire_prof.append((r_crown - g_d, gp + g_w * 0.8))
        tire_prof.append((r_crown, gp + g_w * 1.4))

    # Symmetric +Y sidewall back to inner bead
    tire_prof.extend([
        (r_crown - 0.002, hw * 0.78),
        (r_crown - 0.012, hw * 0.88),
        (r_rim + (r_crown - r_rim) * 0.84, hw * 0.96),
        (r_rim + (r_crown - r_rim) * 0.55, hw * 1.00),
        (r_rim + (r_crown - r_rim) * 0.25, hw * 0.96),
        (r_rim + 0.014, hw * 0.88),
        (r_rim - 0.006, hw * 0.80),
        (r_rim - 0.006, -hw * 0.80),
    ])

    bm_tire = bmesh.new()
    _bm_revolve_closed_profile(
        bm_tire,
        tire_prof[:-1],
        segments=64,
        axis="Y",
        center_offset=(0.0, 0.0, r),
        mat_idx=0,
    )
    _finalize_bmesh_obj(
        f"{name}_TireCarcass",
        bm_tire,
        materials=(rubber_mat,),
        parent=root,
        smooth_angle_deg=38.0,
    )

    # 36 sculpted beveled radial tread blocks spanning outer shoulders & inner chevron ribs
    bm_tread = bmesh.new()
    n_lugs = 36
    lug_h = 0.014
    r_lug = r_crown + lug_h * 0.5 - 0.003  # outer surface peaks cleanly at exact r
    lug_len = (2.0 * math.pi * r / n_lugs) * 0.64

    # 4 tread bands separated by the 3 rain channels
    bands = [
        (-w * 0.34, w * 0.165, 14.0),   # front shoulder lug
        (-w * 0.105, w * 0.135, -10.0), # inner-front rib block
        (w * 0.105, w * 0.135, 10.0),   # inner-rear rib block
        (w * 0.34, w * 0.165, -14.0),   # rear shoulder lug
    ]
    for k in range(n_lugs):
        base_ang = 2.0 * math.pi * k / n_lugs
        for b_idx, (by, bw, skew_deg) in enumerate(bands):
            # Half-pitch stagger between inner ribs and outer shoulders
            ang = base_ang + (math.pi / n_lugs if b_idx in (1, 2) else 0.0)
            cx = r_lug * math.cos(ang)
            cz = r + r_lug * math.sin(ang)
            # Align local Z radially outward along (cos(ang), 0, sin(ang))
            radial = Vector((math.cos(ang), 0.0, math.sin(ang)))
            tangent = Vector((-math.sin(ang), 0.0, math.cos(ang)))
            side = Vector((0.0, 1.0, 0.0))
            rot_basis = Matrix((
                (tangent.x, side.x, radial.x, 0.0),
                (tangent.y, side.y, radial.y, 0.0),
                (tangent.z, side.z, radial.z, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            ))
            skew_m = Euler((0.0, 0.0, math.radians(skew_deg))).to_matrix().to_4x4()
            scale_m = Matrix.Diagonal((lug_len, bw, lug_h, 1.0))
            trans_m = Matrix.Translation((cx, by, cz))
            res = bmesh.ops.create_cube(bm_tread, size=1.0, matrix=trans_m @ rot_basis @ skew_m @ scale_m)
            verts = res["verts"]
            for v in verts:
                for f in v.link_faces:
                    f.material_index = 0

    tread_obj = _finalize_bmesh_obj(
        f"{name}_TreadBlocks",
        bm_tread,
        materials=(rubber_mat,),
        parent=root,
        smooth_angle_deg=26.0,
    )
    tread_bev = tread_obj.modifiers.new(name="TreadBevel", type="BEVEL")
    tread_bev.width = 0.003
    tread_bev.segments = 2
    tread_bev.use_clamp_overlap = True

    # Brushed 5-spoke silver alloy wheel rim + recessed brake rotor + 5 chrome lug nuts + brass valve stem
    bm_wheel = bmesh.new()
    # Alloy wheel barrel & outer bead lip revolved around Y at (0, 0, r)
    rim_prof = [
        (r_rim + 0.008, -hw * 0.84),
        (r_rim + 0.008, -hw * 0.72),
        (r_rim - 0.018, -hw * 0.68),
        (r_rim - 0.022, -hw * 0.45),
        (r_rim - 0.042, -hw * 0.10),
        (r_rim - 0.022, hw * 0.68),
        (r_rim + 0.006, hw * 0.74),
        (r_rim + 0.006, hw * 0.84),
        (r_rim - 0.036, hw * 0.82),
        (r_rim - 0.056, hw * 0.10),
        (r_rim - 0.038, -hw * 0.78),
    ]
    _bm_revolve_closed_profile(
        bm_wheel,
        rim_prof,
        segments=56,
        axis="Y",
        center_offset=(0.0, 0.0, r),
        mat_idx=0,
    )

    # Central alloy hub boss (recessed cleanly behind exposed 5-lug pattern) & recessed center cap
    _bm_add_cylinder(
        bm_wheel,
        radius1=r * 0.175,
        radius2=r * 0.165,
        depth=w * 0.22,
        segments=36,
        center=(0.0, -hw * 0.26, r),
        rot_deg=(90.0, 0.0, 0.0),
        mat_idx=0,
    )
    _bm_add_cylinder(
        bm_wheel,
        radius1=r * 0.072,
        radius2=r * 0.064,
        depth=0.018,
        segments=28,
        center=(0.0, -hw * 0.44, r),
        rot_deg=(90.0, 0.0, 0.0),
        mat_idx=1,
    )

    # 5 sculpted tapered alloy spokes with subtle dish toward -Y
    spoke_len = r_rim - 0.024 - r * 0.13
    for s_idx in range(5):
        ang = math.radians(18.0 + 72.0 * s_idx)
        ca, sa = math.cos(ang), math.sin(ang)
        r_mid = r * 0.13 + spoke_len * 0.5
        cx = r_mid * ca
        cz = r + r_mid * sa
        radial = Vector((ca, 0.0, sa))
        tang = Vector((-sa, 0.0, ca))
        axis_y = Vector((0.0, 1.0, 0.0))
        basis = Matrix((
            (tang.x, axis_y.x, radial.x, 0.0),
            (tang.y, axis_y.y, radial.y, 0.0),
            (tang.z, axis_y.z, radial.z, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))
        # Tapered trapezoid spoke cross-section built cleanly in bmesh
        dish_tilt = Euler((math.radians(-7.5), 0.0, 0.0)).to_matrix().to_4x4()
        trans = Matrix.Translation((cx, -hw * 0.52, cz))
        m_spoke = trans @ basis @ dish_tilt
        half_l = spoke_len * 0.52
        w_hub = r * 0.078
        w_rim = r * 0.054
        d_front = -0.016
        d_back = 0.022
        local_verts = [
            (-w_hub, d_front, -half_l), (w_hub, d_front, -half_l),
            (w_rim, d_front, half_l), (-w_rim, d_front, half_l),
            (-w_hub * 0.85, d_back, -half_l), (w_hub * 0.85, d_back, -half_l),
            (w_rim * 0.85, d_back, half_l), (-w_rim * 0.85, d_back, half_l),
        ]
        sv = [bm_wheel.verts.new(m_spoke @ Vector(p)) for p in local_verts]
        spoke_faces = [
            [sv[0], sv[1], sv[2], sv[3]],
            [sv[7], sv[6], sv[5], sv[4]],
            [sv[0], sv[4], sv[5], sv[1]],
            [sv[1], sv[5], sv[6], sv[2]],
            [sv[2], sv[6], sv[7], sv[3]],
            [sv[3], sv[7], sv[4], sv[0]],
        ]
        created_f = []
        for q in spoke_faces:
            f = bm_wheel.faces.new(q)
            f.material_index = 0
            created_f.append(f)
        s_edges = list({e for f in created_f for e in f.edges})
        bev = bmesh.ops.bevel(bm_wheel, geom=s_edges, offset=0.004, segments=2, affect="EDGES", clamp_overlap=True)
        for f in bev.get("faces", []):
            f.material_index = 0

    # 5 chrome hexagonal lug nuts cleanly protruding on recessed hub face (-Y)
    for l_idx in range(5):
        ang = math.radians(54.0 + 72.0 * l_idx)
        lx = r * 0.118 * math.cos(ang)
        lz = r + r * 0.118 * math.sin(ang)
        _bm_add_cylinder(
            bm_wheel,
            radius1=r * 0.024,
            radius2=r * 0.021,
            depth=0.032,
            segments=6,
            center=(lx, -hw * 0.50, lz),
            rot_deg=(90.0, 0.0, 0.0),
            mat_idx=1,
        )

    # Recessed dark-steel brake rotor backing behind spokes (seals inner rim gap against rim-light speckles)
    _bm_add_cylinder(
        bm_wheel,
        radius1=r_rim * 0.90,
        radius2=r_rim * 0.90,
        depth=0.048,
        segments=40,
        center=(0.0, 0.018, r),
        rot_deg=(90.0, 0.0, 0.0),
        mat_idx=3,
    )

    # Brass Schrader valve stem protruding inward from rim barrel at -135 deg (7:30 o'clock facing left 32 PSI gauge)
    v_ang = math.radians(-135.0)
    v_dir = Vector((-math.cos(v_ang), 0.0, -math.sin(v_ang)))  # points inward toward hub
    v_base = Vector(((r_rim - 0.030) * math.cos(v_ang), -hw * 0.62, r + (r_rim - 0.030) * math.sin(v_ang)))
    v_mid = v_base + v_dir * 0.018
    v_tip = v_mid + v_dir * 0.024
    v_rot = (0.0, math.degrees(math.atan2(v_dir.x, v_dir.z)), 0.0)
    root["valve_tip_local"] = (float(v_tip.x), float(v_tip.y), float(v_tip.z))
    _bm_add_cylinder(
        bm_wheel,
        radius1=0.0085,
        radius2=0.0060,
        depth=0.016,
        segments=14,
        center=tuple(v_base + v_dir * 0.006),
        rot_deg=v_rot,
        mat_idx=4,
    )
    _bm_add_cylinder(
        bm_wheel,
        radius1=0.0052,
        radius2=0.0052,
        depth=0.026,
        segments=14,
        center=tuple(v_mid + v_dir * 0.008),
        rot_deg=v_rot,
        mat_idx=2,
    )
    _bm_add_cylinder(
        bm_wheel,
        radius1=0.0064,
        radius2=0.0060,
        depth=0.010,
        segments=12,
        center=tuple(v_mid + v_dir * 0.022),
        rot_deg=v_rot,
        mat_idx=2,
    )

    _finalize_bmesh_obj(
        f"{name}_WheelRim",
        bm_wheel,
        materials=(alloy_mat, chrome_mat, brass_mat, rotor_mat, rubber_mat),
        parent=root,
        smooth_angle_deg=35.0,
    )

    return root


# ---------------------------------------------------------------------------
# 4. Open 210-Degree Brass C-Frame Micrometer (Probe Tip at x=0.000, z=probe_z)
# ---------------------------------------------------------------------------


def make_open_c_micrometer(
    name: str,
    location=(0.0, 0.0, 0.0),
    probe_z: float = 0.38,
    parent=None,
) -> bpy.types.Object:
    """Build a pinching bench micrometer with horizontal open 210-deg beveled brass C-frame bow.

    Local coordinates:
    - local x = 0.000, y = 0.000, z = probe_z is the EXACT 0.1 mm wall pinch contact point.
    - Stepped bolted steel bench base & vertical column centered safely in -Y/+X at (0.20, -0.18, 0..pz).
    - Horizontal open 210-deg beveled brass C-frame bow in XY plane at z = pz sweeps from left anvil
      (-0.040, 0) out into open -Y space (y ~ -0.24) around spine (+0.24, -0.08) to collar (+0.16, 0).
    - Left fixed steel anvil jaw spans x = -0.040 .. -0.001, y = 0, z = pz inside the open can cavity.
    - Fixed brass vernier sleeve spans x = +0.16 .. +0.30.
    - Child Empty ``f"{name}_MovingSpindle"`` at (0, 0, pz) holds carbide tip (x = +0.005 .. +0.16)
      and knurled thimble (x = +0.30 .. +0.42) so sliding location.x from +0.025 -> 0.000 pinches wall.
    """
    root = _new_empty(name, location=location, parent=parent)

    dark_steel = _make_dark_steel()
    chrome = _make_chrome_steel()
    brass = _make_brass_mat()
    pz = float(probe_z)

    # 1. Stepped bolted steel bench base + vertical column centered safely behind/right in +X/+Y at (x=+0.26, y=+0.18)
    #    so the entire -X/-Y front-left macro quadrant (Shot_04a) remains completely unobstructed.
    bm_base = bmesh.new()
    base_cx, base_cy = 0.26, 0.18
    _bm_add_box(
        bm_base,
        size_xyz=(0.24, 0.18, 0.032),
        center=(base_cx, base_cy, 0.016),
        bevel=0.004,
        mat_idx=0,
    )
    _bm_add_box(
        bm_base,
        size_xyz=(0.15, 0.12, 0.030),
        center=(base_cx, base_cy, 0.047),
        bevel=0.004,
        mat_idx=0,
    )
    for bx in (base_cx - 0.092, base_cx + 0.092):
        for by in (base_cy - 0.065, base_cy + 0.065):
            _bm_add_hex_bolt(
                bm_base,
                center=(bx, by, 0.032),
                head_radius=0.010,
                head_height=0.009,
                washer_radius=0.014,
                washer_height=0.003,
                mat_idx=1,
            )

    col_h = max(0.06, pz - 0.062)
    _bm_add_cylinder(
        bm_base,
        radius1=0.026,
        radius2=0.022,
        depth=col_h,
        segments=28,
        center=(base_cx, base_cy, 0.062 + col_h * 0.5),
        mat_idx=0,
    )
    _bm_add_cylinder(
        bm_base,
        radius1=0.040,
        radius2=0.030,
        depth=0.024,
        segments=28,
        center=(base_cx, base_cy, 0.074),
        mat_idx=2,
    )
    # Upper column boss + cantilevered rear support arm reaching forward to C-frame shoulder collar at (0.165, 0, pz)
    _bm_add_box(
        bm_base,
        size_xyz=(0.066, 0.062, 0.054),
        center=(base_cx, base_cy, pz),
        bevel=0.005,
        mat_idx=0,
    )
    clamp_x, clamp_y = 0.165, 0.0
    arm_dx, arm_dy = clamp_x - base_cx, clamp_y - base_cy
    arm_len = math.hypot(arm_dx, arm_dy)
    arm_yaw = math.degrees(math.atan2(arm_dy, arm_dx))
    _bm_add_box(
        bm_base,
        size_xyz=(arm_len, 0.040, 0.036),
        center=(0.5 * (base_cx + clamp_x), 0.5 * (base_cy + clamp_y), pz),
        rot_deg=(0.0, 0.0, arm_yaw),
        bevel=0.004,
        mat_idx=0,
    )
    _bm_add_cylinder(
        bm_base,
        radius1=0.029,
        radius2=0.029,
        depth=0.026,
        segments=28,
        center=(clamp_x, clamp_y, pz),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=0,
    )

    _finalize_bmesh_obj(
        f"{name}_AnvilBase",
        bm_base,
        materials=(dark_steel, chrome, brass),
        parent=root,
        smooth_angle_deg=34.0,
    )

    # 2. Horizontal Open 210-deg Beveled Brass C-Frame Bow (XY plane at z = pz) + Left Fixed Anvil + Fixed Sleeve
    bm_c = bmesh.new()

    def _cubic_bezier(p0, p1, p2, p3, t: float) -> tuple[float, float]:
        mt = 1.0 - t
        b0 = mt * mt * mt
        b1 = 3.0 * mt * mt * t
        b2 = 3.0 * mt * t * t
        b3 = t * t * t
        return (
            b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
            b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
        )

    seg1 = ((-0.040, 0.000), (-0.068, -0.110), (-0.012, -0.242), (0.085, -0.242))
    seg2 = ((0.085, -0.242), (0.195, -0.242), (0.285, -0.085), (0.160, 0.000))
    n_half = 22
    pts_xy: list[tuple[float, float]] = []
    for i in range(n_half):
        pts_xy.append(_cubic_bezier(*seg1, i / n_half))
    for i in range(n_half + 1):
        pts_xy.append(_cubic_bezier(*seg2, i / n_half))

    # Beveled octagonal I-beam cross section (dr in XY normal, dz in Z)
    w_r = 0.017
    w_z = 0.015
    ch = 0.0045
    sec_pts = [
        (-w_r + ch, -w_z),
        (w_r - ch, -w_z),
        (w_r, -w_z + ch),
        (w_r, w_z - ch),
        (w_r - ch, w_z),
        (-w_r + ch, w_z),
        (-w_r, w_z - ch),
        (-w_r, -w_z + ch),
    ]
    n_sec = len(sec_pts)
    n_pts = len(pts_xy)
    c_rings: list[list[bmesh.types.BMVert]] = []
    for idx, (cx, cy) in enumerate(pts_xy):
        p_prev = pts_xy[max(0, idx - 1)]
        p_next = pts_xy[min(n_pts - 1, idx + 1)]
        tx = p_next[0] - p_prev[0]
        ty = p_next[1] - p_prev[1]
        tlen = max(1e-6, math.hypot(tx, ty))
        tx /= tlen
        ty /= tlen
        # Outward XY normal (pointing -X at left jaw, -Y at bottom bow, +X at spine)
        nx, ny = ty, -tx
        u = idx / (n_pts - 1)
        taper = 0.76 + 0.32 * math.sin(math.pi * u)
        ring = []
        for dr, dz in sec_pts:
            px = cx + (dr * taper) * nx
            py = cy + (dr * taper) * ny
            pz_v = pz + dz * (0.85 + 0.20 * math.sin(math.pi * u))
            ring.append(bm_c.verts.new((px, py, pz_v)))
        c_rings.append(ring)

    for s in range(n_pts - 1):
        r0, r1 = c_rings[s], c_rings[s + 1]
        for i in range(n_sec):
            ni = (i + 1) % n_sec
            bm_c.faces.new([r0[i], r0[ni], r1[ni], r1[i]]).material_index = 0
    bm_c.faces.new(list(reversed(c_rings[0]))).material_index = 0
    bm_c.faces.new(c_rings[-1]).material_index = 0

    # Left jaw boss + Left Fixed Steel Anvil Jaw (x = -0.040 .. -0.001, y = 0.0, z = pz)
    _bm_add_cylinder(
        bm_c,
        radius1=0.019,
        radius2=0.017,
        depth=0.022,
        segments=24,
        center=(-0.040, 0.0, pz),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=1,
    )
    _bm_add_cylinder(
        bm_c,
        radius1=0.0105,
        radius2=0.0105,
        depth=0.028,
        segments=24,
        center=(-0.026, 0.0, pz),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=1,
    )
    _bm_add_cylinder(
        bm_c,
        radius1=0.0105,
        radius2=0.0042,
        depth=0.011,
        segments=24,
        center=(-0.0065, 0.0, pz),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=1,
    )

    # Right C-frame spindle collar + Fixed Graduated Brass Vernier Sleeve (x = +0.16 .. +0.30)
    _bm_add_cylinder(
        bm_c,
        radius1=0.024,
        radius2=0.022,
        depth=0.028,
        segments=28,
        center=(0.160, 0.0, pz),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=0,
    )
    _bm_add_cylinder(
        bm_c,
        radius1=0.0185,
        radius2=0.0185,
        depth=0.140,
        segments=32,
        center=(0.230, 0.0, pz),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=0,
    )
    for gx_i in range(8):
        gx = 0.184 + gx_i * 0.014
        is_maj = (gx_i % 2 == 0)
        _bm_add_cylinder(
            bm_c,
            radius1=0.0196 if is_maj else 0.0191,
            radius2=0.0196 if is_maj else 0.0191,
            depth=0.0022,
            segments=32,
            center=(gx, 0.0, pz),
            rot_deg=(0.0, 90.0, 0.0),
            mat_idx=2,
        )

    _finalize_bmesh_obj(
        f"{name}_BrassCFrame",
        bm_c,
        materials=(brass, chrome, dark_steel),
        parent=root,
        smooth_angle_deg=34.0,
    )

    # 3. Animatable Moving Spindle + Knurled Thimble (`{name}_MovingSpindle` at (0, 0, pz))
    #    Sliding MovingSpindle.location.x from +0.025 -> 0.000 visually pinches wall between -0.001 and +0.005!
    moving_pivot = _new_empty(
        f"{name}_MovingSpindle",
        location=(0.0, 0.0, pz),
        parent=root,
    )
    bm_spindle = bmesh.new()

    # Tapered precision carbide spindle tip (x = +0.005 .. +0.025)
    _bm_add_cylinder(
        bm_spindle,
        radius1=0.0042,
        radius2=0.0095,
        depth=0.020,
        segments=28,
        center=(0.015, 0.0, 0.0),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=1,
    )
    # Machined chrome spindle shaft passing cleanly through fixed vernier sleeve (x = +0.025 .. +0.300)
    _bm_add_cylinder(
        bm_spindle,
        radius1=0.0095,
        radius2=0.0095,
        depth=0.275,
        segments=28,
        center=(0.1625, 0.0, 0.0),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=1,
    )
    # Beveled brass thimble cone collar (x = +0.298 .. +0.322)
    _bm_add_cylinder(
        bm_spindle,
        radius1=0.0195,
        radius2=0.0275,
        depth=0.024,
        segments=32,
        center=(0.310, 0.0, 0.0),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=0,
    )
    # Knurled brass ratchet thimble drum (x = +0.322 .. +0.396)
    _bm_add_cylinder(
        bm_spindle,
        radius1=0.0275,
        radius2=0.0275,
        depth=0.074,
        segments=36,
        center=(0.359, 0.0, 0.0),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=0,
    )
    for k in range(24):
        ka = 2.0 * math.pi * k / 24.0
        ky = 0.0282 * math.cos(ka)
        kz = 0.0282 * math.sin(ka)
        _bm_add_box(
            bm_spindle,
            size_xyz=(0.062, 0.0024, 0.0024),
            center=(0.359, ky, kz),
            rot_deg=(math.degrees(ka), 0.0, 0.0),
            mat_idx=0,
        )
    # Stepped friction ratchet stop cap (x = +0.396 .. +0.420)
    _bm_add_cylinder(
        bm_spindle,
        radius1=0.020,
        radius2=0.018,
        depth=0.024,
        segments=24,
        center=(0.408, 0.0, 0.0),
        rot_deg=(0.0, 90.0, 0.0),
        mat_idx=1,
    )

    _finalize_bmesh_obj(
        f"{name}_SpindleAssembly",
        bm_spindle,
        materials=(brass, chrome, dark_steel),
        parent=moving_pivot,
        smooth_angle_deg=35.0,
    )

    return root


# ---------------------------------------------------------------------------
# 5. Precision CNC Steel Dome-Forming Die Assembly
# ---------------------------------------------------------------------------


def make_steel_forming_die(
    name: str,
    location=(0.0, 0.0, 0.0),
    parent=None,
) -> bpy.types.Object:
    """Build a CNC brushed-steel hemispherical dome-stamping die flush at local z = 0.000m.

    Local coordinates:
    - Chamfered circular steel anvil plinth: r = 0.36m, z = 0.000 .. 0.100m.
    - Twin vertical chrome hydraulic guide rods at x = +/- 0.30m (z = 0.100 .. 1.400m, top cap nuts at 1.41m).
    - Stepped ram collar: z = 0.100 .. 0.185m.
    - Mirror-chrome hemispherical dome punch ``f"{name}_PunchHead"`` (r = 0.145m)
      origin at (0, 0, 0.185), dome apex at local z = 0.330m.
    - Animatable upper press crosshead assembly ``f"{name}_UpperCrosshead"`` at default
      local location (0, 0, 0.72) with twin brass guide bushings and recessed can clamping chuck.
    """
    root = _new_empty(name, location=location, parent=parent)

    dark_steel = _make_dark_steel()
    brushed_steel = _make_brushed_aluminum("EP007_CNCBrushedSteel")
    chuck_steel = (
        bpy.data.materials["EP007_ChuckMatteSteel"]
        if "EP007_ChuckMatteSteel" in bpy.data.materials
        else make_textured_metal(
            name="EP007_ChuckMatteSteel",
            base_color=(0.18, 0.20, 0.23, 1.0),
            metallic=0.86,
            roughness_min=0.42,
            roughness_max=0.48,
            bump_strength=0.045,
            scale=24.0,
        )
    )
    chrome = _make_chrome_steel()
    brass = _make_brass_mat()
    mirror_dome = _make_mirror_dome_aluminum()

    # 1. Heavy chamfered circular steel anvil plinth (r = 0.36, h = 0.10) + 6 bolts + twin guide rods
    bm_die = bmesh.new()
    plinth_prof = [
        (0.0, 0.000),
        (0.352, 0.000),
        (0.360, 0.008),
        (0.360, 0.044),
        (0.348, 0.050),
        (0.360, 0.056),
        (0.360, 0.092),
        (0.350, 0.100),
        (0.228, 0.100),
        (0.222, 0.094),
        (0.0, 0.094),
    ]
    _bm_revolve_closed_profile(bm_die, plinth_prof, segments=56, axis="Z", mat_idx=0)

    # 6 radial hex flange bolts around the plinth shoulder (avoiding x = +/-0.30 guide rod axes)
    for b_idx in range(6):
        ang = math.radians(30.0 + 60.0 * b_idx)
        bx = 0.302 * math.cos(ang)
        by = 0.302 * math.sin(ang)
        _bm_add_hex_bolt(
            bm_die,
            center=(bx, by, 0.100),
            head_radius=0.017,
            head_height=0.014,
            washer_radius=0.023,
            washer_height=0.004,
            mat_idx=2,
        )

    # Twin vertical chrome hydraulic guide rods at x = -0.30 and x = +0.30 rising to z = 1.480m
    for sx in (-0.30, 0.30):
        # Brass flanged bronze guide bushing at z = 0.100 .. 0.158
        _bm_add_cylinder(
            bm_die,
            radius1=0.042,
            radius2=0.036,
            depth=0.058,
            segments=28,
            center=(sx, 0.0, 0.129),
            mat_idx=3,
        )
        # Vertical chrome guide rod (z = 0.100 .. 1.480)
        _bm_add_cylinder(
            bm_die,
            radius1=0.024,
            radius2=0.024,
            depth=1.380,
            segments=28,
            center=(sx, 0.0, 0.790),
            mat_idx=2,
        )
        # Chamfered top cap nut at z = 1.490m
        _bm_add_cylinder(
            bm_die,
            radius1=0.032,
            radius2=0.024,
            depth=0.024,
            segments=18,
            center=(sx, 0.0, 1.490),
            mat_idx=1,
        )

    # Stepped hydraulic ram collar seated in center of plinth (z = 0.094 .. 0.185)
    collar_prof = [
        (0.0, 0.094),
        (0.218, 0.094),
        (0.218, 0.128),
        (0.208, 0.136),
        (0.184, 0.138),
        (0.184, 0.172),
        (0.174, 0.182),
        (0.150, 0.185),
        (0.0, 0.185),
    ]
    _bm_revolve_closed_profile(bm_die, collar_prof, segments=52, axis="Z", mat_idx=1)

    # Brass pressure-ring accent collar around stepped ram
    _bm_add_cylinder(
        bm_die,
        radius1=0.190,
        radius2=0.190,
        depth=0.012,
        segments=48,
        center=(0.0, 0.0, 0.144),
        mat_idx=3,
    )

    _finalize_bmesh_obj(
        f"{name}_AnvilPlinth",
        bm_die,
        materials=(dark_steel, brushed_steel, chrome, brass),
        parent=root,
        smooth_angle_deg=35.0,
    )

    # 2. Polished mirror-chrome hemispherical dome punch (`f"{name}_PunchHead"`, r = 0.145)
    bm_punch = bmesh.new()
    p_r = 0.145
    punch_prof: list[tuple[float, float]] = [
        (0.0, -0.020),
        (p_r, -0.020),
        (p_r, 0.000),
    ]
    n_hemi = 40
    for i in range(1, n_hemi + 1):
        ang = (math.pi * 0.5) * (i / n_hemi)
        punch_prof.append((p_r * math.cos(ang), p_r * math.sin(ang)))

    _bm_revolve_closed_profile(bm_punch, punch_prof, segments=64, axis="Z", mat_idx=0)
    _finalize_bmesh_obj(
        f"{name}_PunchHead",
        bm_punch,
        materials=(mirror_dome,),
        location=(0.0, 0.0, 0.185),
        parent=root,
        smooth_angle_deg=45.0,
    )

    # 3. Animatable upper press crosshead assembly (`f"{name}_UpperCrosshead"`, default z = 0.72)
    bm_cross = bmesh.new()
    # Main beveled dark-steel press crossbeam spanning x = -0.36 .. +0.36
    _bm_add_box(
        bm_cross,
        size_xyz=(0.72, 0.132, 0.072),
        center=(0.0, 0.0, 0.036),
        bevel=0.008,
        mat_idx=0,
    )
    # Upper brushed-steel bolster rib & central hydraulic ram stub
    _bm_add_box(
        bm_cross,
        size_xyz=(0.46, 0.092, 0.036),
        center=(0.0, 0.0, 0.088),
        bevel=0.005,
        mat_idx=1,
    )
    _bm_add_cylinder(
        bm_cross,
        radius1=0.052,
        radius2=0.048,
        depth=0.085,
        segments=32,
        center=(0.0, 0.0, 0.145),
        mat_idx=2,
    )
    # Twin flanged brass guide-rod bushings sliding along x = +/- 0.30
    for sx in (-0.30, 0.30):
        _bm_add_cylinder(
            bm_cross,
            radius1=0.042,
            radius2=0.042,
            depth=0.112,
            segments=28,
            center=(sx, 0.0, 0.036),
            mat_idx=3,
        )
        _bm_add_cylinder(
            bm_cross,
            radius1=0.052,
            radius2=0.050,
            depth=0.016,
            segments=28,
            center=(sx, 0.0, 0.080),
            mat_idx=3,
        )
    # 4 top bolster hex cap bolts
    for bx in (-0.18, 0.18):
        for by in (-0.028, 0.028):
            _bm_add_hex_bolt(
                bm_cross,
                center=(bx, by, 0.106),
                head_radius=0.012,
                head_height=0.010,
                washer_radius=0.017,
                washer_height=0.003,
                mat_idx=2,
            )

    # Central recessed inverted aluminum-can clamping chuck ring underneath (z_local = -0.052 .. 0.000)
    chuck_prof = [
        (0.0, -0.016),
        (0.182, -0.016),
        (0.194, -0.048),
        (0.228, -0.048),
        (0.246, -0.036),
        (0.246, -0.006),
        (0.236, 0.000),
        (0.0, 0.000),
    ]
    _bm_revolve_closed_profile(bm_cross, chuck_prof, segments=56, axis="Z", mat_idx=4)
    # Matte dark-steel knurled chuck locking ring around outer chuck collar (eliminates red/gold glare)
    _bm_add_cylinder(
        bm_cross,
        radius1=0.250,
        radius2=0.250,
        depth=0.014,
        segments=52,
        center=(0.0, 0.0, -0.020),
        mat_idx=4,
    )

    _finalize_bmesh_obj(
        f"{name}_UpperCrosshead",
        bm_cross,
        materials=(dark_steel, brushed_steel, chrome, brass, chuck_steel),
        location=(0.0, 0.0, 1.24),
        parent=root,
        smooth_angle_deg=35.0,
    )

    # 4. Guide-rod side trunnion slider collars + inward chrome pivot axles (`f"{name}_TrunnionSlide"`)
    bm_trun = bmesh.new()
    for sx in (-0.30, 0.30):
        _bm_add_cylinder(
            bm_trun,
            radius1=0.036,
            radius2=0.036,
            depth=0.072,
            segments=24,
            center=(sx, 0.0, 0.0),
            mat_idx=1,
        )
        _bm_add_cylinder(
            bm_trun,
            radius1=0.041,
            radius2=0.041,
            depth=0.022,
            segments=24,
            center=(sx, 0.0, 0.0),
            mat_idx=0,
        )
        # Inward chrome pivot axle connecting guide-rod collar (x = +/-0.30) to gimbal ring (x = +/-0.224)
        axle_cx = sx * 0.875
        _bm_add_cylinder(
            bm_trun,
            radius1=0.015,
            radius2=0.015,
            depth=0.085,
            segments=20,
            center=(axle_cx, 0.0, 0.0),
            rot_deg=(0.0, 90.0, 0.0),
            mat_idx=2,
        )
    _finalize_bmesh_obj(
        f"{name}_TrunnionSlide",
        bm_trun,
        materials=(dark_steel, brass, chrome),
        location=(0.0, 0.0, 0.84),
        parent=root,
        smooth_angle_deg=35.0,
    )

    # 5. Pivoting brass/steel gimbal clamp ring (`f"{name}_TrunnionClamp"`) clasping can waist along X axis
    bm_ring = bmesh.new()
    ring_prof = [
        (0.221, -0.026),
        (0.244, -0.026),
        (0.244, 0.026),
        (0.221, 0.026),
    ]
    _bm_revolve_closed_profile(bm_ring, ring_prof, segments=56, axis="Z", mat_idx=0)
    for sx in (-0.238, 0.238):
        _bm_add_cylinder(
            bm_ring,
            radius1=0.026,
            radius2=0.026,
            depth=0.024,
            segments=20,
            center=(sx, 0.0, 0.0),
            rot_deg=(0.0, 90.0, 0.0),
            mat_idx=1,
        )
    _finalize_bmesh_obj(
        f"{name}_TrunnionClamp",
        bm_ring,
        materials=(dark_steel, brass),
        location=(0.0, 0.0, 0.84),
        parent=root,
        smooth_angle_deg=35.0,
    )

    return root


# ---------------------------------------------------------------------------
# 6. Studio Dark-Slate Lab Bench + Integrated Deep-Teal-Slate Cyclorama Wall
# ---------------------------------------------------------------------------


def make_studio_lab_bench(
    name: str,
    location=(0.0, 0.0, 0.0),
    width: float = 14.0,
    depth: float = 6.5,
    parent=None,
) -> bpy.types.Object:
    """Build a wide dark-slate machined studio bench + integrated matte studio cyclorama back wall.

    Local coordinates:
    - Bench tabletop flush at local z = 0.000m (slab z = -0.140 .. 0.000m).
    - Integrated deep-teal-slate cyclorama back wall at y = +3.60m (width 18.0m, height 7.5m,
      visible_shadow=False so lighting stays crisp and zero adjacent 45m stations ever bleed through).
    """
    root = _new_empty(name, location=location, parent=parent)

    bench_mat = _make_studio_bench_mat()
    rail_mat = _make_dark_steel()
    brass_inlay = _make_brass_mat()
    cyc_mat = _make_cyclorama_mat()

    w = max(36.0, float(width))
    d = max(14.0, float(depth))
    bench_cy = 0.0

    # 1. Machined dark-slate tabletop slab (z = -0.140 .. 0.000, beveled top/front edges)
    bm_bench = bmesh.new()
    _bm_add_box(
        bm_bench,
        size_xyz=(w, d, 0.140),
        center=(0.0, bench_cy, -0.070),
        bevel=0.012,
        mat_idx=0,
    )
    # Subtle front edge trim bar only (removed yellow top inlay rails across oak planks)
    front_y = bench_cy - d * 0.5
    _bm_add_box(
        bm_bench,
        size_xyz=(w - 0.04, 0.022, 0.056),
        center=(0.0, front_y - 0.006, -0.072),
        bevel=0.004,
        mat_idx=1,
    )

    tabletop_obj = _finalize_bmesh_obj(
        f"{name}_Tabletop",
        bm_bench,
        materials=(bench_mat, rail_mat, brass_inlay),
        parent=root,
        smooth_angle_deg=32.0,
    )
    ensure_uv_unwrap(tabletop_obj, method="SMART")

    # 2. Integrated smooth matte deep-teal-slate studio cyclorama back wall with full wrap wings
    bm_cyc = bmesh.new()
    cyc_w = max(40.0, w + 4.0)
    cyc_h = 15.0
    z_bot = -1.5
    z_top = z_bot + cyc_h  # +13.5m
    n_x = 32
    n_z = 14
    grid_v: list[list[bmesh.types.BMVert]] = []
    for iz in range(n_z + 1):
        vz = z_bot + cyc_h * (iz / n_z)
        row = []
        for ix in range(n_x + 1):
            u = (ix / n_x) * 2.0 - 1.0  # -1 .. +1
            vx = u * (cyc_w * 0.5)
            # Wrap outer wings forward past bench horizon so angled/wide shots never see void drop-off
            wing = max(0.0, abs(u) - 0.72) / 0.28
            vy = 3.60 - 7.80 * (wing * wing)
            row.append(bm_cyc.verts.new((vx, vy, vz)))
        grid_v.append(row)

    for iz in range(n_z):
        for ix in range(n_x):
            f = bm_cyc.faces.new([
                grid_v[iz][ix],
                grid_v[iz][ix + 1],
                grid_v[iz + 1][ix + 1],
                grid_v[iz + 1][ix],
            ])
            f.material_index = 0

    cyc_obj = _finalize_bmesh_obj(
        f"{name}_Cyclorama",
        bm_cyc,
        materials=(cyc_mat,),
        parent=root,
        smooth_angle_deg=60.0,
    )
    cyc_obj.visible_shadow = False

    return root


# ---------------------------------------------------------------------------
# 7. Hydraulic Can Test Clamp Plinth + 3 Rubber-Tipped Jaws + Braided Hose
# ---------------------------------------------------------------------------


def make_can_test_clamp(
    name: str,
    location=(0.0, 0.0, 0.0),
    radius: float = 0.22,
    hose_target_local=(-0.62, 0.0, 0.12),
    parent=None,
) -> bpy.types.Object:
    """Build a hydraulic test plinth with 3 radial rubber-tipped jaws & braided stainless hose.

    Local coordinates:
    - Plinth base flush at local z = 0.000m, flat top seating deck at EXACT z = 0.060m
      (so a soda can placed at local z = 0.060m rests dead-flush on top!).
    - 3 radial rubber-tipped clamp jaws grip the lower chime collar (angled at -35, +90, +215 deg
      so the front -Y camera view stays 100% unobstructed).
    - Braided stainless NURBS pressure hose sweeps cleanly from plinth manifold to hose_target_local.
    """
    root = _new_empty(name, location=location, parent=parent)

    dark_steel = _make_dark_steel()
    chrome = _make_chrome_steel()
    brass = _make_brass_mat()
    rubber = _make_rubber_mat()
    hose_mat = _make_braided_hose_mat()

    r_can = float(radius)
    r_plinth = max(0.30, r_can * 1.36)
    h_plinth = 0.060

    # 1. Chamfered dark-steel hydraulic test plinth (top dead-flush at z = 0.060m)
    bm_plinth = bmesh.new()
    plinth_prof = [
        (0.0, 0.000),
        (r_plinth - 0.006, 0.000),
        (r_plinth, 0.006),
        (r_plinth, h_plinth - 0.008),
        (r_plinth - 0.008, h_plinth),
        (0.0, h_plinth),
    ]
    _bm_revolve_closed_profile(bm_plinth, plinth_prof, segments=56, axis="Z", mat_idx=0)

    # Flush machined pressure-test O-ring seal seat recessed on top deck
    _bm_add_cylinder(
        bm_plinth,
        radius1=r_can * 0.80,
        radius2=r_can * 0.80,
        depth=0.003,
        segments=48,
        center=(0.0, 0.0, h_plinth - 0.0008),
        mat_idx=3,
    )

    # 6 perimeter hex cap bolts on plinth rim
    for k in range(6):
        ang = math.radians(15.0 + 60.0 * k)
        bx = (r_plinth - 0.030) * math.cos(ang)
        by = (r_plinth - 0.030) * math.sin(ang)
        _bm_add_hex_bolt(
            bm_plinth,
            center=(bx, by, h_plinth),
            head_radius=0.011,
            head_height=0.009,
            washer_radius=0.015,
            washer_height=0.003,
            mat_idx=1,
        )

    # 3 radial rubber-tipped steel clamp jaws (-35 deg, +90 deg rear, +215 deg)
    # Leaves front -Y (-90 deg) cleanly open to camera!
    for j_ang_deg in (-35.0, 90.0, 215.0):
        ja = math.radians(j_ang_deg)
        ca, sa = math.cos(ja), math.sin(ja)
        rad_v = Vector((ca, sa, 0.0))
        tan_v = Vector((-sa, ca, 0.0))
        up_v = Vector((0.0, 0.0, 1.0))
        basis = Matrix((
            (rad_v.x, tan_v.x, up_v.x, 0.0),
            (rad_v.y, tan_v.y, up_v.y, 0.0),
            (rad_v.z, tan_v.z, up_v.z, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))

        def _add_jaw_part(size_xyz, local_pos, mat_i: int, bevel: float = 0.003) -> None:
            world_p = rad_v * local_pos[0] + tan_v * local_pos[1] + up_v * local_pos[2]
            scale_m = Matrix.Diagonal((size_xyz[0], size_xyz[1], size_xyz[2], 1.0))
            res = bmesh.ops.create_cube(
                bm_plinth,
                size=1.0,
                matrix=Matrix.Translation(world_p) @ basis @ scale_m,
            )
            verts = res["verts"]
            faces = list({f for v in verts for f in v.link_faces})
            for f in faces:
                f.material_index = mat_i
            if bevel > 0.0:
                edges = list({e for f in faces for e in f.edges})
                bev = bmesh.ops.bevel(bm_plinth, geom=edges, offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
                for f in bev.get("faces", []):
                    f.material_index = mat_i

        # Bolted steel slide housing on plinth outer edge
        _add_jaw_part((0.068, 0.056, 0.046), (r_plinth - 0.044, 0.0, h_plinth + 0.023), mat_i=0, bevel=0.004)
        # Inward steel clamp arm reaching lower chime collar
        arm_r = (r_can * 0.96 + (r_plinth - 0.044)) * 0.5
        arm_len = max(0.055, (r_plinth - 0.044) - r_can * 0.96 + 0.012)
        _add_jaw_part((arm_len, 0.036, 0.028), (arm_r, 0.0, h_plinth + 0.036), mat_i=1, bevel=0.003)
        # Vulcanized rubber grip pad contacting can lower chime collar cleanly
        _add_jaw_part((0.022, 0.062, 0.044), (r_can * 0.965, 0.0, h_plinth + 0.034), mat_i=3, bevel=0.004)

        # Outward brass tightening thumbscrew
        knob_p = rad_v * (r_plinth + 0.018) + up_v * (h_plinth + 0.028)
        _bm_add_cylinder(
            bm_plinth,
            radius1=0.008,
            radius2=0.008,
            depth=0.042,
            segments=16,
            center=tuple(knob_p - rad_v * 0.012),
            rot_deg=(0.0, 90.0, j_ang_deg),
            mat_idx=2,
        )
        _bm_add_cylinder(
            bm_plinth,
            radius1=0.017,
            radius2=0.017,
            depth=0.014,
            segments=18,
            center=tuple(knob_p + rad_v * 0.010),
            rot_deg=(0.0, 90.0, j_ang_deg),
            mat_idx=2,
        )

    # Brass hydraulic manifold fitting on plinth facing hose_target_local
    target_v = Vector(hose_target_local)
    h_dir = Vector((target_v.x, target_v.y, 0.0))
    if h_dir.length < 1e-4:
        h_dir = Vector((-1.0, 0.0, 0.0))
    else:
        h_dir.normalize()
    hose_yaw_deg = math.degrees(math.atan2(h_dir.y, h_dir.x))
    hose_start = h_dir * (r_plinth + 0.028) + Vector((0.0, 0.0, 0.032))

    # Hex brass manifold bulkhead fitting on plinth side
    _bm_add_cylinder(
        bm_plinth,
        radius1=0.022,
        radius2=0.022,
        depth=0.038,
        segments=6,
        center=tuple(h_dir * (r_plinth + 0.008) + Vector((0.0, 0.0, 0.032))),
        rot_deg=(0.0, 90.0, hose_yaw_deg),
        mat_idx=2,
    )
    # Matching brass hex ferrule collar at hose_target_local end
    _bm_add_cylinder(
        bm_plinth,
        radius1=0.020,
        radius2=0.018,
        depth=0.030,
        segments=6,
        center=tuple(target_v),
        rot_deg=(0.0, 90.0, hose_yaw_deg),
        mat_idx=2,
    )

    _finalize_bmesh_obj(
        f"{name}_ClampPlinth",
        bm_plinth,
        materials=(dark_steel, chrome, brass, rubber),
        parent=root,
        smooth_angle_deg=34.0,
    )

    # 2. Sleek curved braided stainless pressure hose (NURBS curve with metallic bevel)
    curve_data = bpy.data.curves.new(f"{name}_PressureHose_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.0125
    curve_data.bevel_resolution = 8
    curve_data.resolution_u = 24

    spline = curve_data.splines.new("NURBS")
    # Graceful resting bench sweep from plinth fitting to hose_target_local
    span_vec = target_v - hose_start
    perp_v = Vector((-h_dir.y, h_dir.x, 0.0))  # subtle forward/rear slack loop
    ctrl_pts = [
        hose_start,
        hose_start + h_dir * 0.075 + Vector((0.0, 0.0, -0.006)),
        hose_start + span_vec * 0.36 + perp_v * 0.055 + Vector((0.0, 0.0, -0.012)),
        hose_start + span_vec * 0.68 + perp_v * 0.040 + Vector((0.0, 0.0, 0.006)),
        target_v - h_dir * 0.055 + Vector((0.0, 0.0, -0.012)),
        target_v,
    ]
    # Clamp Z softly above bench surface (z >= 0.014) so hose rests cleanly on bench
    safe_pts = [Vector((p.x, p.y, max(0.014, p.z))) for p in ctrl_pts]
    spline.points.add(len(safe_pts) - 1)
    for idx, pt in enumerate(safe_pts):
        spline.points[idx].co = (pt.x, pt.y, pt.z, 1.0)
    spline.use_endpoint_u = True
    spline.order_u = 4

    hose_obj = bpy.data.objects.new(f"{name}_PressureHose", curve_data)
    hose_obj.parent = root
    hose_obj.data.materials.append(hose_mat)
    link_obj(hose_obj)

    return root


# ---------------------------------------------------------------------------
# 8. Standalone Braided Stainless Pressure Hose
# ---------------------------------------------------------------------------


def make_braided_pressure_hose(
    name: str,
    start_pt=(0.0, 0.0, 0.04),
    end_pt=(0.5, 0.0, 0.04),
    slack_vec=(0.0, 0.08, 0.0),
    parent=None,
) -> bpy.types.Object:
    """Build a beveled NURBS braided stainless pressure hose with brass hex ferrule collars.

    Local coordinates:
    - Sweeps smoothly from ``start_pt`` to ``end_pt`` with mid-span ``slack_vec``,
      clamping intermediate control points to ``z >= 0.014m`` so the hose rests cleanly on bench.
    - Brass hex ferrule collars + compression sleeves terminate both endpoints.
    """
    root = _new_empty(name, location=(0.0, 0.0, 0.0), parent=parent)

    hose_mat = _make_braided_hose_mat()
    brass = _make_brass_mat()
    dark_steel = _make_dark_steel()

    s_v = Vector(start_pt)
    e_v = Vector(end_pt)
    sl_v = Vector(slack_vec)
    span = e_v - s_v
    span_len = span.length
    d_v = span.normalized() if span_len > 1e-4 else Vector((1.0, 0.0, 0.0))

    lead = min(0.08, max(0.025, span_len * 0.16))
    ctrl_pts = [
        s_v,
        s_v + d_v * lead,
        s_v + span * 0.35 + sl_v * 0.90,
        s_v + span * 0.65 + sl_v * 0.90,
        e_v - d_v * lead,
        e_v,
    ]
    safe_pts = [
        ctrl_pts[0],
        *[Vector((p.x, p.y, max(0.014, p.z))) for p in ctrl_pts[1:-1]],
        ctrl_pts[-1],
    ]

    curve_data = bpy.data.curves.new(f"{name}_HoseCurve_Data", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.0125
    curve_data.bevel_resolution = 8
    curve_data.resolution_u = 24

    spline = curve_data.splines.new("NURBS")
    spline.points.add(len(safe_pts) - 1)
    for idx, pt in enumerate(safe_pts):
        spline.points[idx].co = (pt.x, pt.y, pt.z, 1.0)
    spline.use_endpoint_u = True
    spline.order_u = 4

    hose_obj = bpy.data.objects.new(f"{name}_HoseCurve", curve_data)
    hose_obj.parent = root
    hose_obj.data.materials.append(hose_mat)
    link_obj(hose_obj)

    # Brass hex ferrule collars + steel compression sleeves at both endpoints
    bm_ferrules = bmesh.new()
    start_dir = (safe_pts[1] - safe_pts[0]).normalized() if (safe_pts[1] - safe_pts[0]).length > 1e-5 else d_v
    end_dir = (safe_pts[-1] - safe_pts[-2]).normalized() if (safe_pts[-1] - safe_pts[-2]).length > 1e-5 else d_v

    for pt, dir_v, sign in ((safe_pts[0], start_dir, 1.0), (safe_pts[-1], end_dir, -1.0)):
        rot_q = Vector((0.0, 0.0, 1.0)).rotation_difference(dir_v)
        rot_deg = tuple(math.degrees(a) for a in rot_q.to_euler())
        _bm_add_cylinder(
            bm_ferrules,
            radius1=0.021,
            radius2=0.021,
            depth=0.032,
            segments=6,
            center=tuple(pt + dir_v * (sign * 0.008)),
            rot_deg=rot_deg,
            mat_idx=0,
        )
        _bm_add_cylinder(
            bm_ferrules,
            radius1=0.0165,
            radius2=0.0165,
            depth=0.022,
            segments=20,
            center=tuple(pt + dir_v * (sign * 0.030)),
            rot_deg=rot_deg,
            mat_idx=1,
        )

    _finalize_bmesh_obj(
        f"{name}_Ferrules",
        bm_ferrules,
        materials=(brass, dark_steel),
        parent=root,
        smooth_angle_deg=34.0,
    )

    return root


# ---------------------------------------------------------------------------
# 9. Sculpted Tactile Human Index Fingertip (Subsurf + Skin SSS + Nail Plate)
# ---------------------------------------------------------------------------


def _make_skin_sss_mat(name: str = "EP007_SculptedSkinSSS") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.42
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.25
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.016

    tc = nodes.new("ShaderNodeTexCoord")
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.06

    col_ramp = nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.12
    col_ramp.color_ramp.elements[0].color = (0.46, 0.26, 0.18, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.85
    col_ramp.color_ramp.elements[1].color = (0.64, 0.42, 0.31, 1.0)

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 95.0
    noise.inputs["Detail"].default_value = 7.0
    noise.inputs["Roughness"].default_value = 0.62

    rough_ramp = nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.20
    rough_ramp.color_ramp.elements[0].color = (0.46, 0.46, 0.46, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.80
    rough_ramp.color_ramp.elements[1].color = (0.55, 0.55, 0.55, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.014
    bump.inputs["Distance"].default_value = 0.001

    links.new(ao.outputs["AO"], col_ramp.inputs[0])
    links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], rough_ramp.inputs[0])
    links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_fingernail_mat(name: str = "EP007_FingernailPlate") -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.20
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.58
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.65
        bsdf.inputs["Coat Roughness"].default_value = 0.07
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.30
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.008

    # Subtle lunula -> warm pink-ivory nail bed -> ivory free-edge keratin gradient along Y
    tc = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    map_r = nodes.new("ShaderNodeMapRange")
    map_r.inputs["From Min"].default_value = -0.016
    map_r.inputs["From Max"].default_value = 0.055
    map_r.inputs["To Min"].default_value = 0.0
    map_r.inputs["To Max"].default_value = 1.0

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.06
    ramp.color_ramp.elements[0].color = (0.85, 0.79, 0.72, 1.0)  # ivory free edge
    e_bed = ramp.color_ramp.elements.new(0.24)
    e_bed.color = (0.76, 0.53, 0.47, 1.0)  # translucent pink-ivory nail bed
    e_bed2 = ramp.color_ramp.elements.new(0.72)
    e_bed2.color = (0.75, 0.52, 0.46, 1.0)
    ramp.color_ramp.elements[-1].position = 0.90
    ramp.color_ramp.elements[-1].color = (0.84, 0.77, 0.72, 1.0)  # pale lunula / cuticle blend

    links.new(tc.outputs["Object"], sep.inputs["Vector"])
    links.new(sep.outputs["Y"], map_r.inputs["Value"])
    links.new(map_r.outputs["Result"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _bm_build_phalanx(
    bm: bmesh.types.BMesh,
    stations: Sequence[tuple[tuple[float, float, float], float, float, float, float]],
    ring_segs: int = 28,
    mat_idx: int = 0,
    sculpt_nail_bed: bool = True,
) -> None:
    """Loft a single continuous watertight organic finger mesh from anatomical stations.

    Each station is ``(center_xyz, rx, rz, pad_flat, crease_delta)``.
    """
    rings: list[list[bmesh.types.BMVert]] = []
    n_st = len(stations)
    for idx, (c_xyz, rx, rz, pad_flat, crease_delta) in enumerate(stations):
        p_prev = Vector(stations[max(0, idx - 1)][0])
        p_next = Vector(stations[min(n_st - 1, idx + 1)][0])
        tang = p_next - p_prev
        if tang.length < 1e-6:
            tang = Vector((0.0, 1.0, 0.0))
        else:
            tang.normalize()
        side = Vector((1.0, 0.0, 0.0))
        up = side.cross(tang).normalized()
        c_v = Vector(c_xyz)

        ring = []
        for s in range(ring_segs):
            ang = 2.0 * math.pi * s / ring_segs
            ca, sa = math.cos(ang), math.sin(ang)
            # Softly flatten fleshy pad underside (sa < 0) for anatomical fingertip contact
            rz_eff = rz * (1.0 - pad_flat * max(0.0, -sa) * 0.35)
            pt = c_v + side * (rx * ca) + up * (rz_eff * sa)

            # Subtle palmar knuckle crease & dorsal knuckle skin fold without segment cuts
            if abs(crease_delta) > 1e-6:
                if sa < -0.25:
                    pt -= up * (crease_delta * (-sa - 0.25))
                elif sa > 0.35:
                    pt += up * (crease_delta * 0.65 * (sa - 0.35))

            # Sculpt recessed dorsal nail bed pocket + lateral/proximal cuticle fold in continuous skin
            if sculpt_nail_bed and sa > 0.30 and -0.020 <= pt.y <= 0.064:
                lat = abs(ca)
                if -0.016 <= pt.y <= 0.054 and lat < 0.72:
                    u_y = (pt.y + 0.016) / 0.070
                    fade_y = math.sin(math.pi * min(1.0, max(0.0, u_y))) ** 0.45
                    fade_x = max(0.0, 1.0 - (lat / 0.72) ** 2.5)
                    pt -= up * (0.0024 * fade_y * fade_x)
                elif 0.70 <= lat <= 0.90 and -0.014 <= pt.y <= 0.056:
                    fold = math.sin(math.pi * (lat - 0.70) / 0.20)
                    pt += up * (0.0012 * fold)
                if 0.048 <= pt.y <= 0.063 and lat < 0.76:
                    c_fold = math.sin(math.pi * (pt.y - 0.048) / 0.015)
                    c_lat = max(0.0, 1.0 - (lat / 0.76) ** 2.0)
                    pt += up * (0.0018 * c_fold * c_lat)

            ring.append(bm.verts.new(tuple(pt)))
        rings.append(ring)

    for i in range(n_st - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(ring_segs):
            ns = (s + 1) % ring_segs
            bm.faces.new([r0[s], r0[ns], r1[ns], r1[s]]).material_index = mat_idx

    # Smooth rounded endcaps
    c_start = Vector(stations[0][0])
    t_start = (Vector(stations[1][0]) - c_start).normalized()
    v_start = bm.verts.new(tuple(c_start - t_start * (stations[0][2] * 0.55)))
    for s in range(ring_segs):
        ns = (s + 1) % ring_segs
        bm.faces.new([v_start, rings[0][ns], rings[0][s]]).material_index = mat_idx

    c_end = Vector(stations[-1][0])
    t_end = (c_end - Vector(stations[-2][0])).normalized()
    v_end = bm.verts.new(tuple(c_end + t_end * (stations[-1][2] * 0.45)))
    for s in range(ring_segs):
        ns = (s + 1) % ring_segs
        bm.faces.new([v_end, rings[-1][s], rings[-1][ns]]).material_index = mat_idx


def _add_subsurf_modifier(obj: bpy.types.Object, levels: int = 2) -> None:
    mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
    mod.levels = levels
    mod.render_levels = levels


def make_sculpted_fingertip(
    name: str,
    location=(0.0, 0.0, 0.0),
    rotation_deg=(0.0, 0.0, 0.0),
    parent=None,
) -> bpy.types.Object:
    """Build a continuous sculpted anatomical human index finger with Subsurf & SSS skin shader.

    Local coordinates:
    - Distal fingertip contact pad underside is centered at local (0.0, 0.0, 0.0) ready to hook/press a pull-tab.
    - Built as ONE continuous watertight lofted bmesh ``f"{name}_FingerBody"`` (Distal -> Middle -> Proximal)
      with subtle anatomical knuckle swells and dorsal nail bed, plus curved ``f"{name}_Fingernail"``.
    """
    root = _new_empty(name, location=location, rotation_deg=rotation_deg, parent=parent)

    skin_mat = _make_skin_sss_mat()
    nail_mat = _make_fingernail_mat()

    # 1. Unified Continuous Anatomical Finger Body (full human proportion ~10cm macro width; dorsal top at local z=0.000)
    bm_body = bmesh.new()
    finger_stations = [
        # Distal tip wedge (dorsal crown calibrated to local z <= 0.000 so finger slips cleanly beneath pull-tab)
        ((0.0, -0.022, -0.012), 0.0260, 0.0090, 0.35, 0.0),
        ((0.0, -0.010, -0.014), 0.0420, 0.0110, 0.45, 0.0),
        ((0.0, 0.008, -0.016), 0.0480, 0.0130, 0.48, 0.0),
        ((0.0, 0.032, -0.014), 0.0500, 0.0150, 0.36, 0.0),
        ((0.0, 0.060, -0.004), 0.0510, 0.0180, 0.22, 0.0),
        # DIP joint curved knuckle
        ((0.0, 0.088, 0.010), 0.0520, 0.0220, 0.14, 0.0006),
        ((0.0, 0.108, 0.022), 0.0550, 0.0240, 0.10, 0.0018),
        ((0.0, 0.128, 0.036), 0.0530, 0.0240, 0.10, 0.0006),
        # Middle phalanx curved arch
        ((0.0, 0.165, 0.068), 0.0540, 0.0260, 0.08, 0.0),
        ((0.0, 0.205, 0.108), 0.0560, 0.0280, 0.07, 0.0),
        # PIP joint arch bend + anatomical knuckle swell
        ((0.0, 0.232, 0.140), 0.0590, 0.0310, 0.06, 0.0007),
        ((0.0, 0.252, 0.166), 0.0620, 0.0330, 0.05, 0.0022),
        ((0.0, 0.272, 0.194), 0.0600, 0.0320, 0.05, 0.0007),
        # Proximal phalanx curving smoothly toward metacarpal hand off-frame
        ((0.0, 0.310, 0.252), 0.0630, 0.0350, 0.04, 0.0),
        ((0.0, 0.350, 0.318), 0.0680, 0.0400, 0.04, 0.0),
        ((0.0, 0.390, 0.388), 0.0760, 0.0460, 0.04, 0.0),
    ]
    _bm_build_phalanx(bm_body, finger_stations, ring_segs=28, mat_idx=0, sculpt_nail_bed=True)
    body_obj = _finalize_bmesh_obj(
        f"{name}_FingerBody",
        bm_body,
        materials=(skin_mat,),
        parent=root,
        smooth_angle_deg=60.0,
    )
    _add_subsurf_modifier(body_obj, levels=2)

    # 2. Curved Dorsal Fingernail Plate nestled cleanly into the sculpted dorsal nail bed pocket (crest at z <= 0.000)
    bm_nail = bmesh.new()
    n_u = 14
    n_v = 12
    nail_top: list[list[bmesh.types.BMVert]] = []
    nail_bot: list[list[bmesh.types.BMVert]] = []
    for iu in range(n_u + 1):
        u = iu / n_u  # 0=distal free edge, 1=proximal cuticle edge
        ny = -0.015 + 0.067 * u
        nz_base = -0.0072 + 0.0042 * u + 0.0095 * (u * u)
        # Tapered broad oval-squircle nail plate contour tucked into lateral nail folds
        half_w = 0.0340 * (0.72 + 0.28 * math.sin(math.pi * (0.14 + 0.74 * u)))
        row_t, row_b = [], []
        for iv in range(n_v + 1):
            v = (iv / n_v) * 2.0 - 1.0
            nx = half_w * v
            arch_z = 0.0052 * (1.0 - v * v)
            edge_taper = 0.55 + 0.45 * math.sin(math.pi * max(0.05, min(0.95, 0.5 * (v + 1.0))))
            taper_thick = 0.0026 * (0.60 + 0.40 * math.sin(math.pi * u)) * edge_taper
            row_t.append(bm_nail.verts.new((nx, ny, nz_base + arch_z + taper_thick)))
            row_b.append(bm_nail.verts.new((nx, ny, nz_base + arch_z - 0.0015)))
        nail_top.append(row_t)
        nail_bot.append(row_b)

    for iu in range(n_u):
        for iv in range(n_v):
            bm_nail.faces.new([
                nail_top[iu][iv],
                nail_top[iu + 1][iv],
                nail_top[iu + 1][iv + 1],
                nail_top[iu][iv + 1],
            ]).material_index = 0
            bm_nail.faces.new([
                nail_bot[iu][iv],
                nail_bot[iu][iv + 1],
                nail_bot[iu + 1][iv + 1],
                nail_bot[iu + 1][iv],
            ]).material_index = 0
    for iu in range(n_u):
        bm_nail.faces.new([nail_top[iu][0], nail_bot[iu][0], nail_bot[iu + 1][0], nail_top[iu + 1][0]]).material_index = 0
        bm_nail.faces.new([nail_top[iu + 1][-1], nail_bot[iu + 1][-1], nail_bot[iu][-1], nail_top[iu][-1]]).material_index = 0
    for iv in range(n_v):
        bm_nail.faces.new([nail_top[0][iv + 1], nail_bot[0][iv + 1], nail_bot[0][iv], nail_top[0][iv]]).material_index = 0
        bm_nail.faces.new([nail_top[-1][iv], nail_bot[-1][iv], nail_bot[-1][iv + 1], nail_top[-1][iv + 1]]).material_index = 0

    nail_obj = _finalize_bmesh_obj(
        f"{name}_Fingernail",
        bm_nail,
        materials=(nail_mat,),
        parent=root,
        smooth_angle_deg=55.0,
    )
    _add_subsurf_modifier(nail_obj, levels=1)

    return root


# ---------------------------------------------------------------------------
# 10. Beveled Aluminum Billet Disc Stack (Beat 6 30% Metal Proof)
# ---------------------------------------------------------------------------


def make_aluminum_billet_stack(
    name: str,
    location=(0.0, 0.0, 0.0),
    disc_count: int = 10,
    disc_radius: float = 0.082,
    disc_height: float = 0.015,
    parent=None,
) -> bpy.types.Object:
    """Build a precision-stacked column of beveled brushed-aluminum ingot discs.

    Local coordinates:
    - Bottom disc rests flush at local z = 0.000m.
    - Total stack height is ``disc_count * disc_height`` (e.g. 10 discs vs 7 discs = 30% less metal).
    """
    root = _new_empty(name, location=location, parent=parent)

    alum_mat = _make_brushed_aluminum()
    chamfer_mat = _make_alloy_silver("EP007_BilletChamferSilver")
    core_mat = _make_pull_tab_silver()

    r_disc = float(disc_radius)
    dh = float(disc_height)
    n_discs = max(1, int(disc_count))
    bev = min(0.0028, dh * 0.22, r_disc * 0.08)

    bm = bmesh.new()
    for idx in range(n_discs):
        z_base = idx * dh
        z_bot = 0.0000 if idx == 0 else 0.0002
        prof = [
            (0.0, z_bot),
            (r_disc - bev, z_bot),
            (r_disc, bev),
            (r_disc, dh - bev),
            (r_disc - bev, dh - 0.0002),
            (r_disc * 0.64, dh - 0.0002),
            (r_disc * 0.60, dh - 0.0014),
            (0.0, dh - 0.0014),
        ]

        def _disc_seg_mat(seg_idx: int) -> int:
            if seg_idx in (1, 3):
                return 1
            if seg_idx in (5, 6):
                return 2
            return 0

        _bm_revolve_closed_profile(
            bm,
            prof,
            segments=48,
            axis="Z",
            center_offset=(0.0, 0.0, z_base),
            seg_mat_fn=_disc_seg_mat,
        )

    _finalize_bmesh_obj(
        f"{name}_Discs",
        bm,
        materials=(alum_mat, chamfer_mat, core_mat),
        parent=root,
        smooth_angle_deg=36.0,
    )
    return root

