"""Rich procedural PBR materials with AO crevice grime, brushed metals, and Volume Absorption glass."""

import bpy


def _set_input(node, name: str, value) -> None:
    if name in node.inputs:
        node.inputs[name].default_value = value


def _mix_rgba(nt, blend_type: str = "MULTIPLY", factor: float = 0.65):
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = blend_type
    mix.inputs[0].default_value = factor
    a_sock = next(s for s in mix.inputs if s.name == "A" and s.type == "RGBA")
    b_sock = next(s for s in mix.inputs if s.name == "B" and s.type == "RGBA")
    out_sock = next(s for s in mix.outputs if s.type == "RGBA")
    return mix, a_sock, b_sock, out_sock


def _rgba(color) -> tuple[float, float, float, float]:
    return (
        float(color[0]),
        float(color[1]),
        float(color[2]),
        float(color[3]) if len(color) > 3 else 1.0,
    )


def _wire_3stop_alpha_ramp(
    nt,
    fac_socket,
    bsdf,
    alpha_face: float,
    alpha_mid: float,
    alpha_edge: float,
    mid_pos: float = 0.45,
    edge_pos: float = 0.88,
) -> None:
    """Drive BSDF Alpha with a 3-stop Fresnel ramp so multi-pane centers stay clear."""
    alpha_ramp = nt.nodes.new("ShaderNodeValToRGB")
    e0 = alpha_ramp.color_ramp.elements[0]
    e1 = alpha_ramp.color_ramp.elements[1]
    e0.position = 0.0
    e0.color = (alpha_face, alpha_face, alpha_face, 1.0)
    e1.position = edge_pos
    e1.color = (alpha_edge, alpha_edge, alpha_edge, 1.0)
    e_mid = alpha_ramp.color_ramp.elements.new(mid_pos)
    e_mid.color = (alpha_mid, alpha_mid, alpha_mid, 1.0)
    nt.links.new(fac_socket, alpha_ramp.inputs[0])
    nt.links.new(alpha_ramp.outputs["Color"], bsdf.inputs["Alpha"])


def _wire_emission_core_to_rim(
    nt,
    bsdf,
    color,
    rim_scale: float = 0.45,
    blend: float = 0.35,
) -> None:
    """Attenuate grazing emission via LayerWeight Facing to stop AgX white clipping."""
    core_rgba = _rgba(color)
    rim_rgba = (
        core_rgba[0] * rim_scale,
        core_rgba[1] * rim_scale,
        core_rgba[2] * rim_scale,
        1.0,
    )
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = blend
    em_mix, ea_s, eb_s, em_out = _mix_rgba(nt, "MIX", 0.5)
    ea_s.default_value = core_rgba
    eb_s.default_value = rim_rgba
    nt.links.new(lw.outputs["Facing"], em_mix.inputs[0])
    nt.links.new(em_out, bsdf.inputs["Emission Color"])


def make_studio_matte_material(
    name: str,
    color=(0.8, 0.8, 0.8, 1.0),
    roughness: float = 0.45,
    metallic: float = 0.0,
    subsurface: float = 0.0,
    coat: float = 0.0,
):
    """Studio PBR material with fine micro-surface grain, tight AO crevice grounding & beveled edge catchlights."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    rgba = _rgba(color)
    _set_input(bsdf, "Metallic", metallic)
    _set_input(bsdf, "Subsurface Weight", subsurface)
    _set_input(bsdf, "Coat Weight", coat)

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.08
    ao.inputs["Color"].default_value = rgba

    # Fine micro-grain (zero giant Perlin blotches)
    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 165.0
    noise.inputs["Detail"].default_value = 6.0

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    r_lo = max(0.05, roughness - 0.035)
    r_hi = min(0.96, roughness + 0.035)
    ramp.color_ramp.elements[0].color = (r_lo, r_lo, r_lo, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (r_hi, r_hi, r_hi, 1.0)

    # Darken only tight crevices (AO < 0.34) to 0.72x so open surfaces keep full saturation
    grime = nodes.new("ShaderNodeValToRGB")
    grime.color_ramp.elements[0].position = 0.0
    grime.color_ramp.elements[0].color = (rgba[0] * 0.72, rgba[1] * 0.72, rgba[2] * 0.72, 1.0)
    grime.color_ramp.elements[1].position = 0.34
    grime.color_ramp.elements[1].color = rgba

    bevel = nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = 0.003

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.015
    bump.inputs["Distance"].default_value = 0.001

    links.new(ao.outputs["AO"], grime.inputs[0])
    links.new(grime.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs[0])
    links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bevel.outputs["Normal"], bump.inputs["Normal"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_painted_naval_hull(
    name: str,
    base_color=(0.74, 0.77, 0.76, 1.0),
    grime_color=(0.24, 0.26, 0.24, 1.0),
    roughness_min: float = 0.28,
    roughness_max: float = 0.56,
    scale: float = 12.0,
):
    """Weathered painted submarine naval enamel with crevice AO, marine staining, and bump."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Metallic", 0.14)
    _set_input(bsdf, "Coat Weight", 0.22)
    _set_input(bsdf, "Coat Roughness", 0.35)

    tc = nodes.new("ShaderNodeTexCoord")
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.45

    noise_macro = nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = scale * 0.35
    noise_macro.inputs["Detail"].default_value = 7.0
    noise_macro.inputs["Roughness"].default_value = 0.68

    noise_micro = nodes.new("ShaderNodeTexNoise")
    noise_micro.inputs["Scale"].default_value = scale * 3.5
    noise_micro.inputs["Detail"].default_value = 10.0

    # Combine macro blotches + AO cavities into paint vs grime mix
    wear_mix, wa_s, wb_s, w_out = _mix_rgba(nt, "MULTIPLY", 0.65)
    wear_ramp = nodes.new("ShaderNodeValToRGB")
    wear_ramp.color_ramp.elements[0].position = 0.28
    wear_ramp.color_ramp.elements[0].color = (0.58, 0.60, 0.58, 1.0)
    wear_ramp.color_ramp.elements[1].position = 0.75
    wear_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

    col_ramp = nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.24
    col_ramp.color_ramp.elements[0].color = grime_color
    col_ramp.color_ramp.elements[1].position = 0.82
    col_ramp.color_ramp.elements[1].color = base_color

    rough_ramp = nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.25
    rough_ramp.color_ramp.elements[0].color = (roughness_min, roughness_min, roughness_min, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.78
    rough_ramp.color_ramp.elements[1].color = (roughness_max, roughness_max, roughness_max, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.008

    links.new(tc.outputs["Object"], noise_macro.inputs["Vector"])
    links.new(tc.outputs["Object"], noise_micro.inputs["Vector"])
    links.new(noise_macro.outputs["Fac"], wear_ramp.inputs[0])
    links.new(ao.outputs["AO"], wa_s)
    links.new(wear_ramp.outputs["Color"], wb_s)
    links.new(w_out, col_ramp.inputs[0])
    links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])

    links.new(noise_macro.outputs["Fac"], rough_ramp.inputs[0])
    links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise_micro.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_textured_metal(
    name: str,
    base_color=(0.14, 0.17, 0.20, 1.0),
    metallic: float = 0.90,
    roughness_min: float = 0.22,
    roughness_max: float = 0.46,
    bump_strength: float = 0.022,
    scale: float = 18.0,
):
    """Directional anisotropic brushed/machined metal with tight AO crevice contrast & beveled edge catchlights."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    rgba = _rgba(base_color)
    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Metallic", metallic)
    _set_input(bsdf, "Anisotropic", 0.48)

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (180.0, 16.0, 180.0)

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.07

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = max(2.5, float(scale) * 0.2)
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.62

    col_ramp = nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.0
    col_ramp.color_ramp.elements[0].color = (rgba[0] * 0.62, rgba[1] * 0.62, rgba[2] * 0.65, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.32
    col_ramp.color_ramp.elements[1].color = rgba

    rough_ramp = nodes.new("ShaderNodeValToRGB")
    rough_ramp.color_ramp.elements[0].position = 0.25
    rough_ramp.color_ramp.elements[0].color = (roughness_min, roughness_min, roughness_min, 1.0)
    rough_ramp.color_ramp.elements[1].position = 0.78
    rough_ramp.color_ramp.elements[1].color = (roughness_max, roughness_max, roughness_max, 1.0)

    bevel = nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = 0.0035

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = min(0.035, float(bump_strength))
    bump.inputs["Distance"].default_value = 0.001

    links.new(ao.outputs["AO"], col_ramp.inputs[0])
    links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], rough_ramp.inputs[0])
    links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bevel.outputs["Normal"], bump.inputs["Normal"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_machined_cutaway_steel(
    name: str = "MachinedCutawaySteel",
    base_color=(0.09, 0.11, 0.13, 1.0),
    rim_tint=(0.24, 0.28, 0.32, 1.0),
):
    """World-space position diagonal saw-cut hatching with gunmetal AO crevice contrast."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Metallic", 0.42)
    _set_input(bsdf, "Roughness", 0.34)
    _set_input(bsdf, "Specular IOR Level", 0.65)

    geom = nodes.new("ShaderNodeNewGeometry")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (0.0, 0.78, 0.45)

    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.inputs["Scale"].default_value = 68.0
    wave.inputs["Detail"].default_value = 4.0
    wave.inputs["Detail Scale"].default_value = 2.0

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.005

    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.28

    mix, a_s, b_s, out_s = _mix_rgba(nt, "MIX", 0.35)
    a_s.default_value = _rgba(base_color)
    b_s.default_value = _rgba(rim_tint)

    hatch_ramp = nodes.new("ShaderNodeValToRGB")
    hatch_ramp.color_ramp.elements[0].position = 0.28
    hatch_ramp.color_ramp.elements[0].color = (0.72, 0.72, 0.72, 1.0)
    hatch_ramp.color_ramp.elements[1].position = 0.72
    hatch_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    hatch_mix, ha_s, hb_s, hatch_out = _mix_rgba(nt, "MULTIPLY", 1.0)

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.25

    ao_ramp = nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.18
    ao_ramp.color_ramp.elements[0].color = (0.45, 0.45, 0.45, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.85
    ao_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    ao_mix, aa_s, ab_s, ao_out = _mix_rgba(nt, "MULTIPLY", 1.0)

    links.new(lw.outputs["Facing"], mix.inputs[0])
    links.new(geom.outputs["Position"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], wave.inputs["Vector"])
    links.new(wave.outputs["Fac"], hatch_ramp.inputs[0])
    links.new(out_s, ha_s)
    links.new(hatch_ramp.outputs["Color"], hb_s)
    links.new(ao.outputs["AO"], ao_ramp.inputs[0])
    links.new(hatch_out, aa_s)
    links.new(ao_ramp.outputs["Color"], ab_s)
    links.new(ao_out, bsdf.inputs["Base Color"])
    links.new(wave.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_hairline_rim_material(
    name: str = "CutawayHairlineAccent",
    color=(0.14, 0.68, 0.78, 1.0),
    strength: float = 0.45,
):
    """Subtle refined metallic accent strictly for narrow ~2-3mm trim strips or gauge bezels."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    rgba = _rgba(color)
    clamped_strength = min(max(0.0, float(strength)), 0.65)
    _set_input(bsdf, "Base Color", rgba)
    _set_input(bsdf, "Metallic", 0.55)
    _set_input(bsdf, "Roughness", 0.32)
    _set_input(bsdf, "Emission Strength", clamped_strength)
    _wire_emission_core_to_rim(nt, bsdf, rgba)
    return mat


def make_glowing_cutaway_rim(
    name: str = "ZackCutawayRim",
    color=(0.14, 0.94, 0.46, 1.0),
    strength: float = 1.35,
):
    """Zack D. Films signature crisp glowing boolean cutaway rim (#22FF66 green, #00E5FF cyan, or #FF3B30 red)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    rgba = _rgba(color)
    clamped = min(max(0.0, float(strength)), 1.75)
    _set_input(bsdf, "Base Color", (rgba[0] * 0.25, rgba[1] * 0.25, rgba[2] * 0.25, 1.0))
    _set_input(bsdf, "Metallic", 0.35)
    _set_input(bsdf, "Roughness", 0.22)
    _set_input(bsdf, "Emission Strength", clamped)
    _wire_emission_core_to_rim(nt, bsdf, rgba, rim_scale=0.72, blend=0.30)
    return mat


def make_xray_shell_material(
    name: str = "ZackXRayShell",
    tint=(0.20, 0.78, 0.98, 1.0),
    center_alpha: float = 0.06,
    edge_alpha: float = 0.54,
    rim_emission: float = 1.12,
):
    """Translucent X-ray cutaway housing shader allowing interior mechanisms to read clearly during camera push-throughs."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    rgba = _rgba(tint)
    _set_input(bsdf, "Base Color", rgba)
    _set_input(bsdf, "Roughness", 0.08)
    _set_input(bsdf, "Metallic", 0.15)
    _set_input(bsdf, "Emission Color", rgba)
    _set_input(bsdf, "Emission Strength", min(max(0.0, float(rim_emission)), 1.65))
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.32
    _wire_3stop_alpha_ramp(nt, lw.outputs["Fresnel"], bsdf, center_alpha, center_alpha * 1.8, edge_alpha)
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def make_cutaway_rim_material(name: str = "CutawaySteelFace", glowing: bool = False, color=(0.14, 0.94, 0.46, 1.0), strength: float = 1.35):
    """Cross-section face material: supports both machined steel and Zack-style glowing cutaway rims."""
    if glowing:
        return make_glowing_cutaway_rim(name=name, color=color, strength=strength)
    return make_machined_cutaway_steel(name=name)


def make_acrylic_glass(
    name: str = "AcrylicPlexiglas",
    tint=(0.86, 0.97, 0.99, 1.0),
    volume_color=(0.76, 0.96, 1.0, 1.0),
    volume_density: float = 0.14,
    ior: float = 1.49,
    roughness: float = 0.02,
    transmission: float = 0.95,
):
    """True refractive optical PMMA / glass under Cycles GPU with dual EEVEE Fresnel output."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    out_cycles = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None) or nodes.new("ShaderNodeOutputMaterial")
    out_cycles.target = "CYCLES"
    out_eevee = nodes.new("ShaderNodeOutputMaterial")
    out_eevee.target = "EEVEE"

    bsdf_cycles = nodes["Principled BSDF"]
    bsdf_eevee = nodes.new("ShaderNodeBsdfPrincipled")
    for bsdf in (bsdf_cycles, bsdf_eevee):
        _set_input(bsdf, "Roughness", roughness)
        _set_input(bsdf, "IOR", ior)
        _set_input(bsdf, "Specular IOR Level", 1.0)
        _set_input(bsdf, "Coat Weight", 0.65)
        _set_input(bsdf, "Coat Roughness", 0.015)

    _set_input(bsdf_cycles, "Base Color", _rgba(tint))
    _set_input(bsdf_cycles, "Transmission Weight", float(transmission))
    _set_input(bsdf_cycles, "Alpha", 1.0)
    links.new(bsdf_cycles.outputs["BSDF"], out_cycles.inputs["Surface"])
    if volume_density > 0.0:
        vol_abs = nodes.new("ShaderNodeVolumeAbsorption")
        vol_abs.inputs["Color"].default_value = _rgba(volume_color)
        vol_abs.inputs["Density"].default_value = float(volume_density)
        links.new(vol_abs.outputs["Volume"], out_cycles.inputs["Volume"])

    _set_input(bsdf_eevee, "Transmission Weight", 0.0)
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.28
    col_mix, ca, cb, col_out = _mix_rgba(nt, "MIX", 0.5)
    ca.default_value = _rgba(tint)
    cb.default_value = _rgba(volume_color)
    links.new(lw.outputs["Facing"], col_mix.inputs[0])
    links.new(col_out, bsdf_eevee.inputs["Base Color"])
    _set_input(bsdf_eevee, "Emission Strength", 0.0)
    _wire_3stop_alpha_ramp(nt, lw.outputs["Facing"], bsdf_eevee, 0.08, 0.12, 0.58)
    links.new(bsdf_eevee.outputs["BSDF"], out_eevee.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def make_seawater_volume(
    name: str = "SeawaterVolume",
    surface_tint=(0.24, 0.72, 0.92, 1.0),
    absorption_color=(0.18, 0.72, 0.90, 1.0),
    density: float = 0.08,
):
    """Refractive liquid/water volume with ripple normal detail (true IOR=1.333 under Cycles GPU, dual EEVEE output)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    out_cycles = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None) or nodes.new("ShaderNodeOutputMaterial")
    out_cycles.target = "CYCLES"
    out_eevee = nodes.new("ShaderNodeOutputMaterial")
    out_eevee.target = "EEVEE"

    bsdf_cycles = nodes["Principled BSDF"]
    bsdf_eevee = nodes.new("ShaderNodeBsdfPrincipled")

    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.8
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.52
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.10
    bump.inputs["Distance"].default_value = 0.02
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])

    for bsdf in (bsdf_cycles, bsdf_eevee):
        _set_input(bsdf, "Roughness", 0.04)
        _set_input(bsdf, "IOR", 1.333)
        _set_input(bsdf, "Specular IOR Level", 0.80)
        _set_input(bsdf, "Coat Weight", 0.35)
        _set_input(bsdf, "Emission Strength", 0.0)
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf_cycles, "Base Color", _rgba(surface_tint))
    _set_input(bsdf_cycles, "Transmission Weight", 0.94)
    links.new(bsdf_cycles.outputs["BSDF"], out_cycles.inputs["Surface"])
    if density > 0.0:
        vol_abs = nodes.new("ShaderNodeVolumeAbsorption")
        vol_abs.inputs["Color"].default_value = _rgba(absorption_color)
        vol_abs.inputs["Density"].default_value = float(density)
        links.new(vol_abs.outputs["Volume"], out_cycles.inputs["Volume"])

    _set_input(bsdf_eevee, "Transmission Weight", 0.0)
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    col_mix, ca, cb, col_out = _mix_rgba(nt, "MIX", 0.5)
    ca.default_value = _rgba(surface_tint)
    cb.default_value = _rgba(absorption_color)
    links.new(lw.outputs["Facing"], col_mix.inputs[0])
    links.new(col_out, bsdf_eevee.inputs["Base Color"])
    alpha_ramp = nodes.new("ShaderNodeValToRGB")
    alpha_ramp.color_ramp.elements[0].position = 0.0
    alpha_ramp.color_ramp.elements[0].color = (0.24, 0.24, 0.24, 1.0)
    alpha_ramp.color_ramp.elements[1].position = 0.88
    alpha_ramp.color_ramp.elements[1].color = (0.50, 0.50, 0.50, 1.0)
    links.new(lw.outputs["Facing"], alpha_ramp.inputs[0])
    links.new(alpha_ramp.outputs["Color"], bsdf_eevee.inputs["Alpha"])
    links.new(bsdf_eevee.outputs["BSDF"], out_eevee.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def make_emission_material(name: str, color=(0.18, 0.78, 0.92, 1.0), strength: float = 1.25):
    """Calibrated AgX emissive accent aligned with compositor Fog Glow threshold (0.92..1.75)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    rgba = _rgba(color)
    clamped_strength = min(max(0.0, float(strength)), 1.75)
    _set_input(bsdf, "Base Color", (rgba[0] * 0.18, rgba[1] * 0.18, rgba[2] * 0.18, 1.0))
    _set_input(bsdf, "Emission Strength", clamped_strength)
    _set_input(bsdf, "Specular IOR Level", 0.35)
    _set_input(bsdf, "Roughness", 0.25)
    _wire_emission_core_to_rim(nt, bsdf, rgba, rim_scale=0.65)
    return mat


def make_stylized_skin_material(
    name: str = "StylizedSkin",
    tone=(0.82, 0.57, 0.45, 1.0),
    flush_strength: float = 0.18,
):
    """Semi-stylized warm human skin shader with tuned thin SSS, subtle blush/flush variation, and pore micro-bump."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Base Color", tone)
    _set_input(bsdf, "Subsurface Weight", 0.28)
    _set_input(bsdf, "Subsurface Scale", 0.008)
    _set_input(bsdf, "Subsurface Radius", (1.0, 0.36, 0.20))
    _set_input(bsdf, "Coat Weight", 0.08)
    _set_input(bsdf, "Coat Roughness", 0.32)
    _set_input(bsdf, "Specular IOR Level", 0.44)

    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 95.0
    noise.inputs["Detail"].default_value = 8.0
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.45, 0.45, 0.45, 1.0)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = (0.62, 0.62, 0.62, 1.0)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.045
    bump.inputs["Distance"].default_value = 0.002

    # Subtle warm rose flush variation (prevents flat plastic mannequin cheeks under AgX Punchy)
    flush_noise = nodes.new("ShaderNodeTexNoise")
    flush_noise.inputs["Scale"].default_value = 12.0
    flush_noise.inputs["Detail"].default_value = 3.0
    flush_mul = nodes.new("ShaderNodeMath")
    flush_mul.operation = "MULTIPLY"
    flush_mul.inputs[1].default_value = max(0.0, min(0.5, float(flush_strength)))

    r0, g0, b0, a0 = _rgba(tone)
    rose_tone = (min(1.0, r0 * 1.08), g0 * 0.84, b0 * 0.82, a0)
    flush_mix = nodes.new("ShaderNodeMix")
    flush_mix.data_type = "RGBA"
    flush_mix.blend_type = "MIX"
    fa = next(s for s in flush_mix.inputs if s.name == "A" and s.type == "RGBA")
    fb = next(s for s in flush_mix.inputs if s.name == "B" and s.type == "RGBA")
    fout = next(s for s in flush_mix.outputs if s.type == "RGBA")
    fa.default_value = (r0, g0, b0, a0)
    fb.default_value = rose_tone

    links.new(tc.outputs["Object"], flush_noise.inputs["Vector"])
    links.new(flush_noise.outputs["Fac"], flush_mul.inputs[0])
    links.new(flush_mul.outputs["Value"], flush_mix.inputs[0])
    links.new(fout, bsdf.inputs["Base Color"])

    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs[0])
    links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_matte_black_material(name: str = "MatteBlack"):
    """True matte-black shader for fine clock hands, gauge needles, and crisp cutaway ink lines under AgX Punchy."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    _set_input(bsdf, "Base Color", (0.0, 0.0, 0.0, 1.0))
    _set_input(bsdf, "Roughness", 0.90)
    _set_input(bsdf, "Specular IOR Level", 0.05)
    return mat


def make_woven_fabric_material(name: str = "CrewJumpsuit", color=(0.14, 0.21, 0.30, 1.0)):
    """Textured woven naval jumpsuit / khaki cotton fabric with AO crease depth."""
    mat = make_studio_matte_material(name, color=color, roughness=0.78, subsurface=0.04)
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    tc = nodes.new("ShaderNodeTexCoord")
    wave = nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 38.0
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    links.new(tc.outputs["Object"], wave.inputs["Vector"])
    links.new(wave.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_rubber_gasket_material(name: str = "VulcanizedRubber", color=(0.03, 0.035, 0.04, 1.0)):
    """Matte dense neoprene/rubber O-ring & grip material."""
    return make_studio_matte_material(name=name, color=color, roughness=0.62, metallic=0.0)


def make_abyssal_seafloor_material(name: str = "SeafloorSilt"):
    """Detailed Challenger Deep silt & basalt seabed with AO rock shadows and stratified ripple bump."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Roughness", 0.88)

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.75

    tc = nodes.new("ShaderNodeTexCoord")
    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.inputs["Scale"].default_value = 0.85
    wave.inputs["Distortion"].default_value = 11.5
    wave.inputs["Detail"].default_value = 6.0

    vor = nodes.new("ShaderNodeTexNoise")
    vor.inputs["Scale"].default_value = 2.4
    vor.inputs["Detail"].default_value = 7.0
    vor.inputs["Roughness"].default_value = 0.68

    silt_mix, sa, sb, silt_out = _mix_rgba(nt, "MIX", 0.62)

    col_ramp = nodes.new("ShaderNodeValToRGB")
    col_ramp.color_ramp.elements[0].position = 0.22
    col_ramp.color_ramp.elements[0].color = (0.09, 0.12, 0.13, 1.0)
    col_ramp.color_ramp.elements[1].position = 0.85
    col_ramp.color_ramp.elements[1].color = (0.31, 0.34, 0.33, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.05

    links.new(ao.outputs["AO"], col_ramp.inputs[0])
    links.new(col_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tc.outputs["Object"], wave.inputs["Vector"])
    links.new(tc.outputs["Object"], vor.inputs["Vector"])
    links.new(wave.outputs["Fac"], sa)
    links.new(vor.outputs["Fac"], sb)
    links.new(silt_out, bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_optical_pmma(
    name: str = "CastOpticalPMMA",
    face_tint=(0.74, 0.88, 0.90, 1.0),
    edge_tint=(0.24, 0.56, 0.62, 1.0),
    alpha_face: float = 0.08,
    alpha_edge: float = 0.56,
    roughness: float = 0.02,
):
    """Natural cast PMMA acrylic viewport shader: clear center window with authentic green-teal edge thickness."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Roughness", roughness)
    _set_input(bsdf, "IOR", 1.49)
    _set_input(bsdf, "Transmission Weight", 0.0)
    _set_input(bsdf, "Specular IOR Level", 0.85)
    _set_input(bsdf, "Coat Weight", 0.85)
    _set_input(bsdf, "Coat Roughness", 0.02)
    _set_input(bsdf, "Emission Strength", 0.0)

    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.30

    col_mix, ca, cb, col_out = _mix_rgba(nt, "MIX", 0.5)
    ca.default_value = _rgba(face_tint)
    cb.default_value = _rgba(edge_tint)
    links.new(lw.outputs["Facing"], col_mix.inputs[0])
    links.new(col_out, bsdf.inputs["Base Color"])

    _wire_3stop_alpha_ramp(
        nt,
        lw.outputs["Facing"],
        bsdf,
        alpha_face,
        min(1.0, alpha_face * 1.4),
        alpha_edge,
    )

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def make_deep_seawater(
    name: str = "DeepAbyssSeawater",
    center_tint=(0.015, 0.075, 0.13, 1.0),
    rim_tint=(0.05, 0.24, 0.34, 1.0),
    alpha_min: float = 0.14,
    alpha_max: float = 0.34,
):
    """Dark marine seawater shader with subtle internal ripple caustics (no bright neon cyan fog)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Roughness", 0.07)
    _set_input(bsdf, "IOR", 1.333)
    _set_input(bsdf, "Specular IOR Level", 0.65)
    _set_input(bsdf, "Coat Weight", 0.30)

    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.38

    col_mix, ca, cb, col_out = _mix_rgba(nt, "MIX", 0.5)
    ca.default_value = center_tint
    cb.default_value = rim_tint
    links.new(lw.outputs["Facing"], col_mix.inputs[0])
    links.new(col_out, bsdf.inputs["Base Color"])

    alpha_ramp = nodes.new("ShaderNodeValToRGB")
    alpha_ramp.color_ramp.elements[0].position = 0.0
    alpha_ramp.color_ramp.elements[0].color = (alpha_min, alpha_min, alpha_min, 1.0)
    alpha_ramp.color_ramp.elements[1].position = 0.88
    alpha_ramp.color_ramp.elements[1].color = (alpha_max, alpha_max, alpha_max, 1.0)
    links.new(lw.outputs["Facing"], alpha_ramp.inputs[0])
    links.new(alpha_ramp.outputs["Color"], bsdf.inputs["Alpha"])

    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4.5
    noise.inputs["Detail"].default_value = 4.0
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.07
    bump.inputs["Distance"].default_value = 0.015
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def make_aged_brass(name: str = "AgedInstrumentBrass"):
    """Patina-brushed submarine gauge bezel and manifold valve brass."""
    return make_textured_metal(
        name=name,
        base_color=(0.66, 0.49, 0.21, 1.0),
        metallic=0.92,
        roughness_min=0.22,
        roughness_max=0.44,
        bump_strength=0.05,
        scale=26.0,
    )


def make_volumetric_beam_cone(name: str = "FloodlightCone", color=(0.56, 0.84, 0.96, 1.0)):
    """Soft additive/blended light beam cone for submarine floodlights in deep water."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Base Color", (0.0, 0.0, 0.0, 1.0))
    _set_input(bsdf, "Emission Color", color)
    _set_input(bsdf, "Emission Strength", 0.65)
    _set_input(bsdf, "Specular IOR Level", 0.0)
    _set_input(bsdf, "Roughness", 1.0)

    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.55

    # Invert Facing so edges fade to 0 alpha softly while beam center glows faintly
    inv = nodes.new("ShaderNodeValToRGB")
    inv.color_ramp.elements[0].position = 0.0
    inv.color_ramp.elements[0].color = (0.12, 0.12, 0.12, 1.0)
    inv.color_ramp.elements[1].position = 0.72
    inv.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    links.new(lw.outputs["Facing"], inv.inputs[0])
    links.new(inv.outputs["Color"], bsdf.inputs["Alpha"])

    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def make_blueprint_test_deck(name: str = "EngineeringTestDeck"):
    """Dark slate engineering test-bay floor with crisp muted 0.25m & 1.0m coordinate lines."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Roughness", 0.48)
    _set_input(bsdf, "Specular IOR Level", 0.35)

    tc = nodes.new("ShaderNodeTexCoord")
    brick = nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 3.2
    brick.inputs["Mortar Size"].default_value = 0.015
    brick.inputs["Mortar Smooth"].default_value = 0.2
    brick.inputs["Color1"].default_value = (0.032, 0.044, 0.062, 1.0)
    brick.inputs["Color2"].default_value = (0.036, 0.049, 0.068, 1.0)
    brick.inputs["Mortar"].default_value = (0.095, 0.155, 0.22, 1.0)

    links.new(tc.outputs["Object"], brick.inputs["Vector"])
    links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_automotive_car_paint(
    name: str = "AutomotiveCarPaint",
    base_color=(0.68, 0.022, 0.030, 1.0),
    flop_scale: float = 0.42,
    metallic: float = 0.36,
    base_roughness: float = 0.22,
    coat_roughness: float = 0.022,
):
    """Multi-layer metallic clearcoat automotive paint with Fresnel flop, micro-flake sparkle & beveled edge catchlights."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    bsdf = nodes["Principled BSDF"]
    rgba = _rgba(base_color)
    flop_rgba = (rgba[0] * float(flop_scale), rgba[1] * float(flop_scale), rgba[2] * float(flop_scale), 1.0)

    _set_input(bsdf, "Metallic", float(metallic))
    _set_input(bsdf, "Specular IOR Level", 0.58)
    _set_input(bsdf, "Coat Weight", 1.0)
    _set_input(bsdf, "Coat IOR", 1.56)
    _set_input(bsdf, "Coat Roughness", float(coat_roughness))

    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.36

    col_mix, ca, cb, col_out = _mix_rgba(nt, "MIX", 0.5)
    ca.default_value = rgba
    cb.default_value = flop_rgba
    links.new(lw.outputs["Facing"], col_mix.inputs[0])
    links.new(col_out, bsdf.inputs["Base Color"])

    tc = nodes.new("ShaderNodeTexCoord")
    flake = nodes.new("ShaderNodeTexVoronoi")
    flake.inputs["Scale"].default_value = 620.0
    r_ramp = nodes.new("ShaderNodeValToRGB")
    r_lo = max(0.08, float(base_roughness) - 0.05)
    r_hi = min(0.55, float(base_roughness) + 0.07)
    r_ramp.color_ramp.elements[0].position = 0.2
    r_ramp.color_ramp.elements[0].color = (r_lo, r_lo, r_lo, 1.0)
    r_ramp.color_ramp.elements[1].position = 0.85
    r_ramp.color_ramp.elements[1].color = (r_hi, r_hi, r_hi, 1.0)

    bevel = nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = 0.004

    links.new(tc.outputs["Object"], flake.inputs["Vector"])
    links.new(flake.outputs["Distance"], r_ramp.inputs[0])
    links.new(r_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(bevel.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_anisotropic_brushed_metal(
    name: str = "BrushedMetal",
    preset: str = "chrome",
    base_color=None,
    roughness: float | None = None,
    anisotropic: float = 0.55,
):
    """Calibrated physical metal presets (chrome, aluminum, stainless, gunmetal, brass, copper) with bevel catchlights."""
    presets = {
        "chrome": ((0.86, 0.88, 0.91, 1.0), 0.06, 0.98),
        "aluminum": ((0.78, 0.80, 0.83, 1.0), 0.18, 0.94),
        "stainless": ((0.66, 0.69, 0.72, 1.0), 0.22, 0.94),
        "gunmetal": ((0.16, 0.19, 0.23, 1.0), 0.28, 0.90),
        "brass": ((0.82, 0.60, 0.24, 1.0), 0.20, 0.94),
        "copper": ((0.88, 0.44, 0.28, 1.0), 0.20, 0.94),
    }
    p_col, p_rough, p_met = presets.get(str(preset).lower(), presets["chrome"])
    final_col = _rgba(base_color) if base_color is not None else p_col
    final_rough = float(roughness) if roughness is not None else p_rough

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Base Color", final_col)
    _set_input(bsdf, "Metallic", p_met)
    _set_input(bsdf, "Anisotropic", float(anisotropic))

    tc = nodes.new("ShaderNodeTexCoord")
    mp = nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (220.0, 14.0, 220.0)
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.2
    noise.inputs["Detail"].default_value = 8.0

    r_ramp = nodes.new("ShaderNodeValToRGB")
    r_lo = max(0.02, final_rough - 0.03)
    r_hi = min(0.65, final_rough + 0.04)
    r_ramp.color_ramp.elements[0].position = 0.2
    r_ramp.color_ramp.elements[0].color = (r_lo, r_lo, r_lo, 1.0)
    r_ramp.color_ramp.elements[1].position = 0.8
    r_ramp.color_ramp.elements[1].color = (r_hi, r_hi, r_hi, 1.0)

    bevel = nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = 0.003

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.012
    bump.inputs["Distance"].default_value = 0.0008

    links.new(tc.outputs["Object"], mp.inputs["Vector"])
    links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], r_ramp.inputs[0])
    links.new(r_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bevel.outputs["Normal"], bump.inputs["Normal"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_tinted_automotive_glass(
    name: str = "TintedAutoGlass",
    tint=(0.10, 0.18, 0.22, 1.0),
    transmission: float = 0.74,
    ior: float = 1.52,
    roughness: float = 0.015,
):
    """Refractive tinted automotive windshield/cabin glass with dual CYCLES + EEVEE outputs."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links

    out_cycles = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None) or nodes.new("ShaderNodeOutputMaterial")
    out_cycles.target = "CYCLES"
    out_eevee = nodes.new("ShaderNodeOutputMaterial")
    out_eevee.target = "EEVEE"

    bsdf_cycles = nodes["Principled BSDF"]
    bsdf_eevee = nodes.new("ShaderNodeBsdfPrincipled")
    rgba = _rgba(tint)
    for bsdf in (bsdf_cycles, bsdf_eevee):
        _set_input(bsdf, "Base Color", rgba)
        _set_input(bsdf, "Roughness", float(roughness))
        _set_input(bsdf, "IOR", float(ior))
        _set_input(bsdf, "Specular IOR Level", 1.0)
        _set_input(bsdf, "Coat Weight", 0.75)
        _set_input(bsdf, "Coat Roughness", 0.01)

    _set_input(bsdf_cycles, "Transmission Weight", float(transmission))
    _set_input(bsdf_cycles, "Alpha", 1.0)
    links.new(bsdf_cycles.outputs["BSDF"], out_cycles.inputs["Surface"])

    _set_input(bsdf_eevee, "Transmission Weight", 0.0)
    lw = nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.30
    _wire_3stop_alpha_ramp(nt, lw.outputs["Facing"], bsdf_eevee, 0.24, 0.42, 0.78)
    links.new(bsdf_eevee.outputs["BSDF"], out_eevee.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    return mat


def make_vulcanized_tire_rubber(
    name: str = "VulcanizedTireRubber",
    base_color=(0.018, 0.020, 0.023, 1.0),
    dust_color=(0.44, 0.36, 0.26, 1.0),
    dust_amount: float = 0.14,
):
    """Deep carbon-black tire rubber with micro-grain, subtle road-dust crevices & beveled tread edges."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Metallic", 0.0)
    _set_input(bsdf, "Roughness", 0.48)
    _set_input(bsdf, "Specular IOR Level", 0.35)

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.06

    dust_ramp = nodes.new("ShaderNodeValToRGB")
    dust_ramp.color_ramp.elements[0].position = 0.0
    d_col = (
        _rgba(base_color)[0] * (1.0 - dust_amount) + _rgba(dust_color)[0] * dust_amount,
        _rgba(base_color)[1] * (1.0 - dust_amount) + _rgba(dust_color)[1] * dust_amount,
        _rgba(base_color)[2] * (1.0 - dust_amount) + _rgba(dust_color)[2] * dust_amount,
        1.0,
    )
    dust_ramp.color_ramp.elements[0].color = d_col
    dust_ramp.color_ramp.elements[1].position = 0.28
    dust_ramp.color_ramp.elements[1].color = _rgba(base_color)

    tc = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 260.0
    noise.inputs["Detail"].default_value = 8.0

    bevel = nodes.new("ShaderNodeBevel")
    bevel.samples = 4
    bevel.inputs["Radius"].default_value = 0.0025

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.025
    bump.inputs["Distance"].default_value = 0.001

    links.new(ao.outputs["AO"], dust_ramp.inputs[0])
    links.new(dust_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bevel.outputs["Normal"], bump.inputs["Normal"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_mineral_aggregate_stone(
    name: str = "MineralAggregateStone",
    palette: str = "river_pebble",
    base_color=None,
    roughness: float = 0.66,
):
    """Per-instance varied natural stone/pebble shader using ObjectInfo.Random + multi-scale mineral speckle."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    _set_input(bsdf, "Metallic", 0.0)

    obj_info = nodes.new("ShaderNodeObjectInfo")
    tc = nodes.new("ShaderNodeTexCoord")
    vor = nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 42.0
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 85.0
    noise.inputs["Detail"].default_value = 8.0

    # Combine ObjectInfo.Random with subtle spatial speckle for organic stone variation
    rand_mix = nodes.new("ShaderNodeMath")
    rand_mix.operation = "ADD"
    speck_mul = nodes.new("ShaderNodeMath")
    speck_mul.operation = "MULTIPLY"
    speck_mul.inputs[1].default_value = 0.16

    ramp = nodes.new("ShaderNodeValToRGB")
    elems = ramp.color_ramp.elements
    if str(palette).lower() == "quarry_granite":
        stops = [
            (0.0, (0.14, 0.16, 0.19, 1.0)),
            (0.28, (0.24, 0.26, 0.30, 1.0)),
            (0.55, (0.34, 0.36, 0.40, 1.0)),
            (0.80, (0.20, 0.23, 0.26, 1.0)),
            (1.0, (0.42, 0.43, 0.45, 1.0)),
        ]
    else:
        stops = [
            (0.0, (0.22, 0.21, 0.20, 1.0)),
            (0.24, (0.42, 0.31, 0.20, 1.0)),
            (0.50, (0.58, 0.46, 0.30, 1.0)),
            (0.76, (0.68, 0.58, 0.43, 1.0)),
            (1.0, (0.34, 0.35, 0.33, 1.0)),
        ]
    if base_color is not None:
        c = _rgba(base_color)
        stops = [(0.0, (c[0] * 0.72, c[1] * 0.72, c[2] * 0.72, 1.0)), (0.5, c), (1.0, (min(1.0, c[0] * 1.18), min(1.0, c[1] * 1.18), min(1.0, c[2] * 1.18), 1.0))]
    elems[0].position, elems[0].color = stops[0]
    elems[1].position, elems[1].color = stops[-1]
    for pos, col in stops[1:-1]:
        el = elems.new(pos)
        el.color = col

    r_ramp = nodes.new("ShaderNodeValToRGB")
    r_lo = max(0.25, float(roughness) - 0.10)
    r_hi = min(0.95, float(roughness) + 0.12)
    r_ramp.color_ramp.elements[0].position = 0.2
    r_ramp.color_ramp.elements[0].color = (r_lo, r_lo, r_lo, 1.0)
    r_ramp.color_ramp.elements[1].position = 0.8
    r_ramp.color_ramp.elements[1].color = (r_hi, r_hi, r_hi, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.004

    links.new(tc.outputs["Object"], vor.inputs["Vector"])
    links.new(tc.outputs["Object"], noise.inputs["Vector"])
    links.new(vor.outputs["Distance"], speck_mul.inputs[0])
    links.new(obj_info.outputs["Random"], rand_mix.inputs[0])
    links.new(speck_mul.outputs["Value"], rand_mix.inputs[1])
    links.new(rand_mix.outputs["Value"], ramp.inputs[0])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise.outputs["Fac"], r_ramp.inputs[0])
    links.new(r_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat
