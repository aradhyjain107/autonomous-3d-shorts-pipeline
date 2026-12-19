"""Blender 5.3 stage, lighting, world gradient, and render configuration."""

import math
import bpy


def clear_scene() -> None:
    """Reset the Blender scene completely."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_render_eevee(
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    samples: int = 32,
    motion_blur: bool = True,
    exposure: float = 0.18,
) -> None:
    """Configure Blender 5.3 EEVEE Next for crisp 9:16 Zack D. Films aesthetic."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 12  # Lossless fast zlib level 1 (~1MB/frame, zero pixel change)
    scene.render.use_overwrite = False
    scene.render.use_placeholder = True
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True

    scene.view_settings.view_transform = "AgX"
    for look_name in ("AgX - Punchy", "AgX - Medium High Contrast"):
        try:
            scene.view_settings.look = look_name
            break
        except Exception:
            continue
    scene.view_settings.exposure = exposure

    eevee = scene.eevee
    eevee.taa_render_samples = samples
    eevee.use_shadows = True
    eevee.use_raytracing = True
    eevee.use_fast_gi = True
    if hasattr(eevee, "volumetric_samples"):
        eevee.volumetric_samples = 48
    if hasattr(scene.render, "use_motion_blur"):
        scene.render.use_motion_blur = motion_blur
        scene.render.motion_blur_shutter = 0.45


def configure_render_cycles_gpu(
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    samples: int = 64,
    motion_blur: bool = True,
    exposure: float = 0.18,
) -> None:
    """Configure Blender 5.3 Cycles GPU (OptiX on Colab L4/T4, Metal on Mac) + OIDN for true refraction, GI & SSS."""
    configure_render_eevee(width=width, height=height, fps=fps, samples=24, motion_blur=motion_blur, exposure=exposure)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoiser"):
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass
    if hasattr(scene.cycles, "denoising_use_gpu"):
        try:
            scene.cycles.denoising_use_gpu = True
        except Exception:
            pass
    if hasattr(scene.cycles, "denoising_prefilter"):
        try:
            scene.cycles.denoising_prefilter = "ACCURATE"
        except Exception:
            pass
    if hasattr(scene.cycles, "use_auto_tile"):
        scene.cycles.use_auto_tile = True
    if hasattr(scene.cycles, "tile_size"):
        scene.cycles.tile_size = 2048
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 8
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "METAL", "CUDA"):
            try:
                prefs.compute_device_type = dev_type
                if dev_type == "METAL" and hasattr(prefs, "metalrt"):
                    try:
                        prefs.metalrt = "AUTO"
                    except Exception:
                        pass
                prefs.get_devices()
                matched = [d for d in prefs.devices if d.type == dev_type]
                if matched:
                    for d in prefs.devices:
                        d.use = (d.type == dev_type)
                    scene.cycles.device = "GPU"
                    break
            except Exception:
                continue
    except Exception:
        pass


def setup_hdri_world(
    hdri_id: str = "hdri_studio_small_09",
    strength: float = 1.15,
    rotation_z_deg: float = 0.0,
    camera_backdrop_color: tuple[float, float, float, float] | None = None,
    camera_backdrop_mix: float = 0.0,
    auto_hydrate: bool = True,
):
    """Configure photorealistic Cycles/EEVEE 2K HDRI image-based lighting (packed for Colab GPU).

    Defaults ``camera_backdrop_color=None, camera_backdrop_mix=0.0`` so camera rays render true
    per-station 3D diorama sets and lighting variation instead of flattening every shot onto a
    repeating baby-blue backdrop.
    """
    from pipeline.blender_lib.asset_library import _resolve_and_verify_manifest_file

    _entry, hdri_path = _resolve_and_verify_manifest_file("hdris", hdri_id, auto_hydrate=auto_hydrate)
    img = bpy.data.images.load(str(hdri_path), check_existing=True)
    if not img.packed_file:
        img.pack()
    assert img.packed_file is not None, f"Failed to pack HDRI image: {hdri_path}"

    world = bpy.data.worlds.new(f"HDRIWorld_{hdri_id}")
    world.use_nodes = True
    nt = world.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    bg_ibl = nodes.new("ShaderNodeBackground")
    bg_ibl.inputs["Strength"].default_value = float(strength)

    tc = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(float(rotation_z_deg)))
    env_tex = nodes.new("ShaderNodeTexEnvironment")
    env_tex.image = img

    links.new(tc.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
    links.new(env_tex.outputs["Color"], bg_ibl.inputs["Color"])

    if camera_backdrop_color is not None and camera_backdrop_mix > 0.0:
        # Glossy/diffuse/transmission rays get 100% real studio HDRI softboxes; camera rays get clean high-key backdrop
        lp = nodes.new("ShaderNodeLightPath")
        bg_cam = nodes.new("ShaderNodeBackground")
        bg_cam.inputs["Color"].default_value = camera_backdrop_color
        bg_cam.inputs["Strength"].default_value = max(0.95, float(strength) * 0.92)
        mul = nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = min(1.0, max(0.0, float(camera_backdrop_mix)))
        mix_sh = nodes.new("ShaderNodeMixShader")
        links.new(lp.outputs["Is Camera Ray"], mul.inputs[0])
        links.new(mul.outputs["Value"], mix_sh.inputs["Fac"])
        links.new(bg_ibl.outputs["Background"], mix_sh.inputs[1])
        links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
        links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    else:
        links.new(bg_ibl.outputs["Background"], out.inputs["Surface"])

    bpy.context.scene.world = world
    return world


def setup_zack_daylight_sky_world(
    hdri_id: str = "hdri_sunflowers_puresky",
    ibl_strength: float = 1.05,
    rotation_z_deg: float = 0.0,
    sun_energy: float = 4.2,
    sun_angle_deg: float = 1.8,
    sun_elevation_deg: float = 42.0,
    sun_azimuth_deg: float = 38.0,
    sky_mix: float = 0.45,
    auto_hydrate: bool = True,
):
    """Configure Zack D. Films cerulean daylight sky on camera rays + packed 2K HDRI IBL + crisp SUN lamp."""
    from pipeline.blender_lib.asset_library import _resolve_and_verify_manifest_file

    try:
        _entry, hdri_path = _resolve_and_verify_manifest_file("hdris", hdri_id, auto_hydrate=auto_hydrate)
    except Exception:
        _entry, hdri_path = _resolve_and_verify_manifest_file("hdris", "hdri_daylight_puresky", auto_hydrate=auto_hydrate)
    img = bpy.data.images.load(str(hdri_path), check_existing=True)
    if not img.packed_file:
        img.pack()
    assert img.packed_file is not None, f"Failed to pack HDRI image: {hdri_path}"

    world = bpy.data.worlds.new(f"ZackDaylight_{hdri_id}")
    world["is_zack_daylight_sky"] = True
    world.use_nodes = True
    nt = world.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    bg_ibl = nodes.new("ShaderNodeBackground")
    bg_ibl.inputs["Strength"].default_value = float(ibl_strength)

    tc = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(float(rotation_z_deg)))
    env_tex = nodes.new("ShaderNodeTexEnvironment")
    env_tex.image = img
    links.new(tc.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
    links.new(env_tex.outputs["Color"], bg_ibl.inputs["Color"])

    # Dedicated camera-ray sky calibrated to Zack D. Films' cerulean gradient (#64B4DF -> #88C9EB under AgX - Punchy)
    bg_sky = nodes.new("ShaderNodeBackground")
    bg_sky.inputs["Strength"].default_value = 2.15

    sep = nodes.new("ShaderNodeSeparateXYZ")
    mr = nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 0.45
    sky_ramp = nodes.new("ShaderNodeValToRGB")
    sky_ramp.color_ramp.interpolation = "EASE"
    elems = sky_ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = (0.095, 0.52, 0.96, 1.0)
    elems[1].position = 1.0
    elems[1].color = (0.008, 0.24, 0.72, 1.0)
    e_mid = elems.new(0.45)
    e_mid.color = (0.030, 0.38, 0.88, 1.0)

    # Subtle soft high-altitude cumulus wisps strictly above horizon (Z > 0.06)
    cloud_map = nodes.new("ShaderNodeMapping")
    cloud_map.inputs["Scale"].default_value = (1.8, 1.8, 5.5)
    cloud_noise = nodes.new("ShaderNodeTexNoise")
    cloud_noise.inputs["Scale"].default_value = 2.8
    cloud_noise.inputs["Detail"].default_value = 5.0
    cloud_noise.inputs["Roughness"].default_value = 0.52
    cloud_ramp = nodes.new("ShaderNodeValToRGB")
    cloud_ramp.color_ramp.elements[0].position = 0.56
    cloud_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    cloud_ramp.color_ramp.elements[1].position = 0.82
    cloud_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

    z_mask = nodes.new("ShaderNodeMapRange")
    z_mask.inputs["From Min"].default_value = 0.06
    z_mask.inputs["From Max"].default_value = 0.18
    mul_mask = nodes.new("ShaderNodeMath")
    mul_mask.operation = "MULTIPLY"
    mul_amt = nodes.new("ShaderNodeMath")
    mul_amt.operation = "MULTIPLY"
    mul_amt.inputs[1].default_value = 0.10

    mix_cloud = nodes.new("ShaderNodeMix")
    mix_cloud.data_type = "RGBA"
    mix_cloud.blend_type = "MIX"
    ca = next(s for s in mix_cloud.inputs if s.name == "A" and s.type == "RGBA")
    cb = next(s for s in mix_cloud.inputs if s.name == "B" and s.type == "RGBA")
    cb.default_value = (0.36, 0.66, 0.98, 1.0)
    cout = next(s for s in mix_cloud.outputs if s.type == "RGBA")

    links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    links.new(sep.outputs["Z"], mr.inputs["Value"])
    links.new(mr.outputs["Result"], sky_ramp.inputs[0])
    links.new(tc.outputs["Generated"], cloud_map.inputs["Vector"])
    links.new(cloud_map.outputs["Vector"], cloud_noise.inputs["Vector"])
    links.new(cloud_noise.outputs["Fac"], cloud_ramp.inputs[0])
    links.new(sep.outputs["Z"], z_mask.inputs["Value"])
    links.new(cloud_ramp.outputs["Color"], mul_mask.inputs[0])
    links.new(z_mask.outputs["Result"], mul_mask.inputs[1])
    links.new(mul_mask.outputs["Value"], mul_amt.inputs[0])
    links.new(mul_amt.outputs["Value"], mix_cloud.inputs[0])
    links.new(sky_ramp.outputs["Color"], ca)
    links.new(cout, bg_sky.inputs["Color"])

    lp = nodes.new("ShaderNodeLightPath")
    mix_sh = nodes.new("ShaderNodeMixShader")
    links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    links.new(bg_ibl.outputs["Background"], mix_sh.inputs[1])
    links.new(bg_sky.outputs["Background"], mix_sh.inputs[2])
    links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    bpy.context.scene.world = world

    # Crisp directional SUN lamp for sharp Zack outdoor contact shadows & specular car-paint glints
    sun_data = bpy.data.lights.new(name="ZackDaylightSun", type="SUN")
    sun_data.energy = float(sun_energy)
    sun_data.angle = math.radians(float(sun_angle_deg))
    sun_data.color = (1.0, 0.95, 0.87)
    sun_obj = bpy.data.objects.new("ZackDaylightSun", object_data=sun_data)
    sun_obj.location = (0.0, 0.0, 12.0)
    sun_obj.rotation_euler = (
        math.radians(90.0 - float(sun_elevation_deg)),
        0.0,
        math.radians(float(sun_azimuth_deg)),
    )
    bpy.context.scene.collection.objects.link(sun_obj)
    return world, sun_obj


def build_zack_highkey_cyclorama(
    name: str = "ZackSkyStudioWorld",
    sky_color=(0.30, 0.72, 0.87, 1.0),
    horizon_color=(0.56, 0.85, 0.95, 1.0),
    ground_bounce=(0.34, 0.42, 0.48, 1.0),
    world_strength: float = 1.28,
    center=(0.0, 0.0, 0.0),
    key_energy: float = 820.0,
):
    """High-key luminous Zack D. Films studio/daylight rig (mean luma 0.40..0.58, crisp specular pop)."""
    world = build_gradient_world(
        name=name,
        top_color=sky_color,
        horizon_color=horizon_color,
        bottom_color=ground_bounce,
        strength=world_strength,
    )
    lights = add_three_point_studio_lights(
        center=center,
        key_energy=key_energy,
        fill_energy=key_energy * 0.42,
        rim_energy=key_energy * 0.65,
    )
    return world, lights


def build_gradient_world(
    name: str = "StudioTealWorld",
    top_color=(0.06, 0.43, 0.56, 1.0),
    horizon_color=(0.24, 0.72, 0.84, 1.0),
    bottom_color=(0.04, 0.26, 0.36, 1.0),
    strength: float = 1.15,
):
    """Create a rich radial/vertical gradient world shader (Studio Teal or Deep Ocean)."""
    world = bpy.data.worlds.new(name)
    world.use_nodes = True
    nt = world.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputWorld")
    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength

    tc = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    elems = ramp.color_ramp.elements
    elems[0].position = 0.25
    elems[0].color = bottom_color
    elems[1].position = 0.55
    elems[1].color = horizon_color
    e_top = elems.new(0.88)
    e_top.color = top_color

    map_range = nodes.new("ShaderNodeMapRange")
    map_range.inputs["From Min"].default_value = -0.6
    map_range.inputs["From Max"].default_value = 0.8

    links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    links.new(sep.outputs["Z"], map_range.inputs["Value"])
    links.new(map_range.outputs["Result"], ramp.inputs[0])
    links.new(ramp.outputs["Color"], bg.inputs["Color"])
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    bpy.context.scene.world = world
    return world


def add_three_point_studio_lights(
    center=(0.0, 0.0, 0.0),
    key_energy: float = 550.0,
    fill_energy: float = 180.0,
    rim_energy: float = 420.0,
):
    """Add crisp Zack-style 3-point studio lighting around ``center``."""
    cx, cy, cz = center
    lights = []
    specs = [
        ("KeyLight", "AREA", (cx + 4.5, cy - 4.2, cz + 4.8), (math.radians(52), 0.0, math.radians(42)), key_energy, 3.2, (1.0, 0.97, 0.93)),
        ("FillLight", "AREA", (cx - 4.8, cy - 3.5, cz + 2.2), (math.radians(68), 0.0, math.radians(-52)), fill_energy, 4.5, (0.72, 0.92, 1.0)),
        ("RimLight", "AREA", (cx - 1.5, cy + 4.8, cz + 3.6), (math.radians(122), 0.0, math.radians(-162)), rim_energy, 2.8, (0.85, 0.97, 1.0)),
    ]
    for name, kind, loc, rot, energy, size, color in specs:
        ldata = bpy.data.lights.new(name=name, type=kind)
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        lobj.rotation_euler = rot
        bpy.context.scene.collection.objects.link(lobj)
        lights.append(lobj)
    return lights


def create_studio_backdrop_dome(
    name: str = "StudioTealBackdrop",
    location=(102.0, 7.5, -2.0),
    width: float = 140.0,
    height: float = 70.0,
    station_spacing: float = 22.0,
):
    """One seamless radial teal cyclorama wall with circular glow spots behind X=80, 102, 124."""
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=location, rotation=(math.radians(90), 0.0, 0.0))
    plane = bpy.context.active_object
    plane.name = name
    plane.scale = (width, height, 1.0)
    bpy.ops.object.transform_apply(scale=True)

    mat = bpy.data.materials.new(f"{name}_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 0.92

    tc = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")

    # Convert world/object coords reliably using explicit centers (X=80,102,124; Z=-2.0)
    # Apply plane transforms to identity before shader or use Position geometry directly:
    geom = nodes.new("ShaderNodeNewGeometry")

    sub_center_x = nodes.new("ShaderNodeMath")
    sub_center_x.operation = "SUBTRACT"
    sub_center_x.inputs[1].default_value = location[0]  # 102.0

    abs_x = nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    sub_sp = nodes.new("ShaderNodeMath")
    sub_sp.operation = "SUBTRACT"
    sub_sp.inputs[1].default_value = station_spacing
    abs_sub = nodes.new("ShaderNodeMath")
    abs_sub.operation = "ABSOLUTE"
    min_x = nodes.new("ShaderNodeMath")
    min_x.operation = "MINIMUM"

    sub_center_z = nodes.new("ShaderNodeMath")
    sub_center_z.operation = "SUBTRACT"
    sub_center_z.inputs[1].default_value = location[2]  # -2.0

    pow_x = nodes.new("ShaderNodeMath")
    pow_x.operation = "POWER"
    pow_x.inputs[1].default_value = 2.0
    pow_z = nodes.new("ShaderNodeMath")
    pow_z.operation = "POWER"
    pow_z.inputs[1].default_value = 2.0
    add_sq = nodes.new("ShaderNodeMath")
    add_sq.operation = "ADD"
    dist = nodes.new("ShaderNodeMath")
    dist.operation = "SQRT"

    map_r = nodes.new("ShaderNodeMapRange")
    map_r.inputs["From Min"].default_value = 0.0
    map_r.inputs["From Max"].default_value = 5.0

    grad = nodes.new("ShaderNodeValToRGB")
    grad.color_ramp.interpolation = "EASE"
    grad.color_ramp.elements[0].position = 0.0
    grad.color_ramp.elements[0].color = (0.075, 0.54, 0.74, 1.0)  # Luminous Zack turquoise center
    grad.color_ramp.elements[1].position = 0.92
    grad.color_ramp.elements[1].color = (0.008, 0.16, 0.25, 1.0)  # Deep studio teal corners

    links.new(geom.outputs["Position"], sep.inputs["Vector"])
    links.new(sep.outputs["X"], sub_center_x.inputs[0])
    links.new(sub_center_x.outputs["Value"], abs_x.inputs[0])
    links.new(abs_x.outputs["Value"], sub_sp.inputs[0])
    links.new(sub_sp.outputs["Value"], abs_sub.inputs[0])
    links.new(abs_x.outputs["Value"], min_x.inputs[0])
    links.new(abs_sub.outputs["Value"], min_x.inputs[1])

    links.new(sep.outputs["Z"], sub_center_z.inputs[0])
    links.new(min_x.outputs["Value"], pow_x.inputs[0])
    links.new(sub_center_z.outputs["Value"], pow_z.inputs[0])
    links.new(pow_x.outputs["Value"], add_sq.inputs[0])
    links.new(pow_z.outputs["Value"], add_sq.inputs[1])
    links.new(add_sq.outputs["Value"], dist.inputs[0])
    links.new(dist.outputs["Value"], map_r.inputs["Value"])
    links.new(map_r.outputs["Result"], grad.inputs[0])
    links.new(grad.outputs["Color"], emit.inputs["Color"])
    links.new(emit.outputs["Emission"], out.inputs["Surface"])

    plane.data.materials.append(mat)
    plane.visible_shadow = False
    return plane


def create_grounded_chamber_stage(
    name: str = "PressureBayStage",
    station_x_list=(80.0, 102.0, 124.0),
    wall_y: float = 5.4,
    floor_z: float = -2.25,
    wall_mat=None,
    floor_mat=None,
    rib_mat=None,
):
    """Build textured grounded submarine test-bay architecture (floor, curved steel ribs, lit bay wall)
    around studio stations so cutaways never float awkwardly in an empty featureless void."""
    from pipeline.blender_lib.materials import (
        make_painted_naval_hull,
        make_studio_matte_material,
        make_textured_metal,
    )

    if wall_mat is None:
        wall_mat = make_painted_naval_hull(
            f"{name}_Wall",
            base_color=(0.06, 0.24, 0.34, 1.0),
            grime_color=(0.02, 0.09, 0.14, 1.0),
            roughness_min=0.52,
            roughness_max=0.82,
            scale=6.5,
        )
    if floor_mat is None:
        floor_mat = make_studio_matte_material(
            f"{name}_Floor",
            color=(0.10, 0.14, 0.17, 1.0),
            roughness=0.62,
            metallic=0.18,
        )
    if rib_mat is None:
        rib_mat = make_textured_metal(
            f"{name}_Ribs",
            base_color=(0.07, 0.11, 0.15, 1.0),
            metallic=0.82,
            roughness_min=0.30,
            roughness_max=0.52,
        )

    objs = []
    min_x = min(station_x_list) - 14.0
    max_x = max(station_x_list) + 14.0
    span_w = max_x - min_x
    mid_x = 0.5 * (min_x + max_x)

    # Dark concrete / steel bay floor
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(mid_x, 0.8, floor_z))
    floor = bpy.context.active_object
    floor.name = f"{name}_DeckFloor"
    floor.scale = (span_w, 14.0, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    floor.data.materials.append(floor_mat)
    objs.append(floor)

    # Textured painted bulkhead back wall + vertical architectural ribs every 3.5m
    bpy.ops.mesh.primitive_plane_add(
        size=1.0, location=(mid_x, wall_y, floor_z + 7.5), rotation=(math.radians(90), 0.0, 0.0)
    )
    wall = bpy.context.active_object
    wall.name = f"{name}_BackBulkhead"
    wall.scale = (span_w, 16.0, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    wall.data.materials.append(wall_mat)
    objs.append(wall)

    x_cur = min_x + 2.0
    idx = 0
    while x_cur <= max_x - 2.0:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x_cur, wall_y - 0.18, floor_z + 6.5))
        rib = bpy.context.active_object
        rib.name = f"{name}_BulkheadRib_{idx:02d}"
        rib.scale = (0.24, 0.36, 13.0)
        bpy.ops.object.transform_apply(scale=True)
        rib.data.materials.append(rib_mat)
        objs.append(rib)
        x_cur += 3.5
        idx += 1

    # Subtle station-centered floor wash spotlights so every chamber feels atmospheric
    for si, sx in enumerate(station_x_list):
        ldata = bpy.data.lights.new(name=f"{name}_BaySpot_{si}", type="AREA")
        ldata.energy = 380.0
        ldata.size = 3.2
        ldata.color = (0.36, 0.84, 1.0)
        lobj = bpy.data.objects.new(ldata.name, object_data=ldata)
        lobj.location = (sx, wall_y - 1.6, floor_z + 5.8)
        lobj.rotation_euler = (math.radians(150), 0.0, 0.0)
        bpy.context.scene.collection.objects.link(lobj)
        objs.append(lobj)

    return objs


def add_targeted_light(
    name: str,
    kind: str,
    location,
    aim_at,
    energy: float,
    color=(1.0, 1.0, 1.0),
    size: float = 1.0,
    spot_deg: float = 48.0,
    spot_blend: float = 0.45,
):
    """Spawn a light at ``location`` aimed cleanly at world point ``aim_at``."""
    from mathutils import Vector

    ldata = bpy.data.lights.new(name=name, type=kind)
    ldata.energy = energy
    ldata.color = color
    if kind == "AREA":
        ldata.size = size
    elif kind == "POINT":
        ldata.shadow_soft_size = size
    elif kind == "SPOT":
        ldata.shadow_soft_size = size
        ldata.spot_size = math.radians(spot_deg)
        ldata.spot_blend = spot_blend

    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    lobj.location = Vector(location)
    direction = Vector(aim_at) - Vector(location)
    if direction.length > 1e-5:
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(lobj)
    return lobj


def set_abyssal_ocean_world(
    name: str = "AbyssalSlateWorld",
    strength: float = 0.44,
):
    """Dark midnight ocean/engineering slate world with zero washed-out neon teal blowout."""
    return build_gradient_world(
        name=name,
        top_color=(0.012, 0.032, 0.056, 1.0),
        horizon_color=(0.022, 0.068, 0.112, 1.0),
        bottom_color=(0.004, 0.012, 0.022, 1.0),
        strength=strength,
    )


def add_interior_cabin_lights(center=(0.0, 0.0, 0.0), prefix: str = "Cabin"):
    """High-contrast 5:1 warm tungsten cabin key + cool porthole rim lighting inside Krupp sphere."""
    cx, cy, cz = center
    return [
        # Warm 3000K overhead filament cage lamp illuminating crew faces and brass dials
        add_targeted_light(
            f"{prefix}_WarmOverhead",
            "POINT",
            (cx, cy - 0.12, cz + 0.72),
            (cx, cy + 0.12, cz + 0.15),
            energy=34.0,
            color=(1.0, 0.69, 0.34),
            size=0.08,
        ),
        # Subtle instrument console bounce fill onto crew chests/faces
        add_targeted_light(
            f"{prefix}_InstrumentBounce",
            "AREA",
            (cx, cy - 0.58, cz - 0.05),
            (cx, cy + 0.18, cz + 0.18),
            energy=7.5,
            color=(0.70, 0.86, 0.94),
            size=0.42,
        ),
        # Cool ocean backlight punching inward through conical acrylic viewport
        add_targeted_light(
            f"{prefix}_ViewportCoolRim",
            "SPOT",
            (cx, cy - 1.65, cz - 0.05),
            (cx, cy + 0.25, cz + 0.16),
            energy=95.0,
            color=(0.35, 0.74, 1.0),
            size=0.14,
            spot_deg=44.0,
            spot_blend=0.55,
        ),
    ]


def add_abyssal_exterior_lights(center=(40.0, 0.0, 0.0), prefix: str = "Abyss"):
    """Monumental dark-trench directional overhead fill + sharp hull separation rims."""
    cx, cy, cz = center
    return [
        add_targeted_light(
            f"{prefix}_DownwellKey",
            "AREA",
            (cx + 3.5, cy - 6.5, cz + 9.0),
            (cx, cy, cz - 0.5),
            energy=850.0,
            color=(0.45, 0.78, 0.98),
            size=5.5,
        ),
        add_targeted_light(
            f"{prefix}_WarmSpecKick",
            "AREA",
            (cx - 8.5, cy - 5.2, cz + 4.2),
            (cx, cy, cz - 0.6),
            energy=320.0,
            color=(0.98, 0.86, 0.72),
            size=3.2,
        ),
        add_targeted_light(
            f"{prefix}_SilhouetRim",
            "AREA",
            (cx + 1.5, cy + 8.5, cz + 5.0),
            (cx, cy, cz - 0.5),
            energy=620.0,
            color=(0.34, 0.76, 0.98),
            size=4.5,
        ),
    ]


def add_engineering_test_rig_lights(center=(80.0, 0.0, 0.0), prefix: str = "Rig"):
    """Crisp dark documentary workshop 3:1 contrast for cutaway, hydraulic press & viewport rigs."""
    cx, cy, cz = center
    return [
        add_targeted_light(
            f"{prefix}_WarmKey",
            "AREA",
            (cx + 2.8, cy - 3.4, cz + 3.6),
            (cx, cy, cz),
            energy=260.0,
            color=(1.0, 0.92, 0.82),
            size=2.2,
        ),
        add_targeted_light(
            f"{prefix}_CoolFill",
            "AREA",
            (cx - 3.6, cy - 2.8, cz + 1.4),
            (cx, cy, cz),
            energy=48.0,
            color=(0.42, 0.74, 0.98),
            size=3.0,
        ),
        add_targeted_light(
            f"{prefix}_EdgeRim",
            "AREA",
            (cx - 0.8, cy + 3.8, cz + 2.4),
            (cx, cy, cz),
            energy=240.0,
            color=(0.76, 0.90, 1.0),
            size=1.8,
        ),
    ]


def configure_camera_dof(
    cam_obj,
    focus_target=None,
    focus_distance: float | None = None,
    fstop: float = 2.8,
) -> None:
    """Enable optical shallow Depth-of-Field on ``cam_obj`` so backgrounds separate naturally like Zack D. Films."""
    if not cam_obj or not getattr(cam_obj, "data", None) or not hasattr(cam_obj.data, "dof"):
        return
    dof = cam_obj.data.dof
    dof.use_dof = True
    dof.aperture_fstop = float(fstop)
    if focus_target is not None:
        dof.focus_object = focus_target
    elif focus_distance is not None:
        dof.focus_distance = max(0.08, float(focus_distance))


ENVIRONMENT_THEMES: tuple[str, ...] = (
    "asphalt_street",
    "industrial_press_bay",
    "dark_macro_cyclorama",
    "workshop_brick_bench",
    "clinical_surgical_bay",
    "hangar_concrete_bay",
    "exterior_masonry_wall",
)


def build_beat_environment_set(
    name: str,
    theme: str = "dark_macro_cyclorama",
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    width: float = 12.0,
    depth: float = 10.0,
):
    """Build a self-contained, grounded 3D physical environment + dedicated 3-point lighting mood at ``origin``.

    Eliminates single-desk / flat-cyan monotony by giving each station (`x = 0, 35, 70, ...`) its own
    distinct surface materials, architectural backdrop, and key/fill/rim color-temperature contrast.
    Tags root empty with ``root["environment_theme"] = theme`` for deterministic ``scene_validator`` auditing.
    """
    from pipeline.blender_lib.asset_library import load_scanned_pbr_material
    from pipeline.blender_lib.materials import make_studio_matte_material, make_textured_metal
    from pipeline.blender_lib.uv_pbr import ensure_uv_unwrap, make_uv_masonry_brick_pbr, make_uv_wood_pbr

    theme_clean = str(theme or "dark_macro_cyclorama").strip().lower()
    if theme_clean not in ENVIRONMENT_THEMES:
        theme_clean = "dark_macro_cyclorama"

    ox, oy, oz = origin
    root = bpy.data.objects.new(f"{name}_EnvStage_{theme_clean}", None)
    root.location = (ox, oy, oz)
    root["environment_theme"] = theme_clean
    bpy.context.scene.collection.objects.link(root)

    def _box(part_name: str, loc, scale, mat, bevel_w: float = 0.01):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        o = bpy.context.active_object
        o.name = f"{name}_{part_name}"
        o.scale = scale
        bpy.ops.object.transform_apply(scale=True)
        o.parent = root
        o.location = loc
        ensure_uv_unwrap(o)
        o.data.materials.append(mat)
        if bevel_w > 0:
            bev = o.modifiers.new("Bevel", "BEVEL")
            bev.width = bevel_w
            bev.segments = 2
        return o

    if theme_clean == "asphalt_street":
        try:
            asphalt_mat = load_scanned_pbr_material("pbr_asphalt_street", uv_scale=(4.0, 4.0, 1.0))
        except Exception:
            asphalt_mat = make_studio_matte_material(f"{name}_Asphalt", color=(0.14, 0.15, 0.17, 1.0), roughness=0.86)
        try:
            curb_mat = load_scanned_pbr_material("pbr_cast_concrete", uv_scale=(3.0, 1.5, 1.0))
        except Exception:
            curb_mat = make_studio_matte_material(f"{name}_CurbConcrete", color=(0.56, 0.55, 0.52, 1.0), roughness=0.82)
        try:
            facade_mat = load_scanned_pbr_material("pbr_red_brick_wall", uv_scale=(3.5, 2.2, 1.0))
        except Exception:
            facade_mat = make_uv_masonry_brick_pbr(f"{name}_StreetBrick", brick_rgb=(0.42, 0.24, 0.18), uv_scale=(3.5, 2.2, 1.0))
        verge_mat = make_studio_matte_material(f"{name}_RoadsideVerge", color=(0.11, 0.26, 0.08, 1.0), roughness=0.86)
        line_mat = make_studio_matte_material(f"{name}_TrafficStripe", color=(0.95, 0.74, 0.12, 1.0), roughness=0.52)
        _box("RoadwayFloor", (0.0, 0.5, -0.06), (width, depth, 0.12), asphalt_mat, 0.005)
        _box("SidewalkCurb", (0.0, 2.4, 0.07), (width, 2.8, 0.16), curb_mat, 0.015)
        _box("RoadsideGreenVerge", (0.0, 4.4, 0.02), (width, 2.2, 0.10), verge_mat, 0.015)
        _box("LaneStripe", (0.0, -0.75, 0.003), (width * 0.65, 0.12, 0.006), line_mat, 0.001)
        _box("UrbanBackdropWall", (0.0, 3.8, 3.2), (width, 0.35, 6.6), facade_mat, 0.02)
        add_targeted_light(f"{name}_SunKey", "AREA", (ox + 4.2, oy - 4.5, oz + 5.8), (ox, oy, oz + 0.3), 920.0, (1.0, 0.95, 0.86), 2.8)
        add_targeted_light(f"{name}_SkyFill", "AREA", (ox - 4.5, oy - 3.2, oz + 3.4), (ox, oy, oz + 0.3), 320.0, (0.58, 0.80, 1.0), 4.8)
        add_targeted_light(f"{name}_StreetRim", "AREA", (ox - 1.2, oy + 3.2, oz + 3.0), (ox, oy, oz + 0.3), 480.0, (0.95, 0.92, 0.85), 2.5)

    elif theme_clean == "industrial_press_bay":
        try:
            steel_mat = load_scanned_pbr_material("pbr_machined_aluminum", uv_scale=(3.0, 3.0, 1.0))
        except Exception:
            try:
                steel_mat = load_scanned_pbr_material("pbr_brushed_steel", uv_scale=(3.0, 3.0, 1.0))
            except Exception:
                steel_mat = make_textured_metal(f"{name}_PressDeck", base_color=(0.18, 0.22, 0.27, 1.0), roughness_min=0.28, roughness_max=0.46)
        wall_mat = make_textured_metal(f"{name}_FactoryBulkhead", base_color=(0.05, 0.18, 0.29, 1.0), roughness_min=0.34, roughness_max=0.54)
        hazard_mat = make_studio_matte_material(f"{name}_SafetyAmber", color=(0.94, 0.58, 0.08, 1.0), roughness=0.38)
        _box("SteelPressFloor", (0.0, 0.4, -0.08), (width, depth, 0.16), steel_mat, 0.008)
        _box("FactoryBackWall", (0.0, 3.4, 3.0), (width, 0.30, 6.4), wall_mat, 0.015)
        _box("SafetyRailTrim", (0.0, 3.22, 0.42), (width, 0.08, 0.14), hazard_mat, 0.006)
        for ri, rx in enumerate((-3.6, -1.2, 1.2, 3.6)):
            _box(f"FactoryColumn_{ri}", (rx, 3.18, 3.0), (0.24, 0.28, 6.2), steel_mat, 0.01)
        add_targeted_light(f"{name}_BayOverheadKey", "AREA", (ox + 2.8, oy - 3.2, oz + 4.4), (ox, oy, oz + 0.3), 780.0, (1.0, 0.93, 0.82), 2.6)
        add_targeted_light(f"{name}_BayCoolFill", "AREA", (ox - 3.8, oy - 2.8, oz + 2.0), (ox, oy, oz + 0.2), 190.0, (0.36, 0.74, 1.0), 3.4)
        add_targeted_light(f"{name}_BaySteelRim", "AREA", (ox - 0.6, oy + 2.9, oz + 2.8), (ox, oy, oz + 0.3), 620.0, (0.56, 0.86, 1.0), 2.2)

    elif theme_clean == "workshop_brick_bench":
        try:
            brick_mat = load_scanned_pbr_material("pbr_red_brick_wall", uv_scale=(3.2, 2.0, 1.0))
        except Exception:
            brick_mat = make_uv_masonry_brick_pbr(f"{name}_ShopBrick", brick_rgb=(0.24, 0.15, 0.13), uv_scale=(3.2, 2.0, 1.0))
        try:
            bench_mat = load_scanned_pbr_material("pbr_oak_wood_fine", uv_scale=(2.0, 2.0, 1.0))
        except Exception:
            bench_mat = make_uv_wood_pbr(f"{name}_DarkShopWalnut", base_rgb=(0.22, 0.14, 0.09), grain_rgb=(0.10, 0.06, 0.04))
        peg_mat = make_textured_metal(f"{name}_PegboardSteel", base_color=(0.08, 0.19, 0.28, 1.0), roughness_min=0.32, roughness_max=0.52)
        _box("BenchSlab", (0.0, 0.15, -0.05), (width * 0.65, 2.4, 0.10), bench_mat, 0.008)
        _box("BrickBackWall", (0.0, 1.85, 2.4), (width * 0.85, 0.28, 5.2), brick_mat, 0.01)
        _box("ToolPegboard", (0.0, 1.68, 1.35), (width * 0.50, 0.05, 1.25), peg_mat, 0.006)
        add_targeted_light(f"{name}_ShopLampKey", "AREA", (ox + 1.8, oy - 2.4, oz + 3.0), (ox, oy, oz + 0.2), 540.0, (1.0, 0.89, 0.74), 1.8)
        add_targeted_light(f"{name}_ShopFill", "AREA", (ox - 2.8, oy - 2.2, oz + 1.6), (ox, oy, oz + 0.15), 145.0, (0.48, 0.76, 0.98), 2.6)
        add_targeted_light(f"{name}_ShopRim", "AREA", (ox + 0.4, oy + 1.4, oz + 2.2), (ox, oy, oz + 0.2), 340.0, (0.78, 0.92, 1.0), 1.6)

    elif theme_clean == "clinical_surgical_bay":
        tray_mat = make_textured_metal(f"{name}_SurgicalTraySteel", base_color=(0.74, 0.78, 0.82, 1.0), roughness_min=0.18, roughness_max=0.30)
        try:
            tile_mat = load_scanned_pbr_material("pbr_ceramic_tile", uv_scale=(3.5, 2.5, 1.0))
        except Exception:
            tile_mat = make_studio_matte_material(f"{name}_ClinicalWall", color=(0.76, 0.84, 0.88, 1.0), roughness=0.32, coat=0.25)
        _box("SurgicalDeck", (0.0, 0.2, -0.04), (width * 0.6, 2.6, 0.08), tray_mat, 0.008)
        _box("ClinicalBackWall", (0.0, 2.2, 2.4), (width * 0.8, 0.22, 5.2), tile_mat, 0.01)
        add_targeted_light(f"{name}_SurgicalDomeKey", "AREA", (ox + 1.6, oy - 2.6, oz + 3.6), (ox, oy, oz + 0.2), 820.0, (0.97, 0.99, 1.0), 3.0)
        add_targeted_light(f"{name}_SurgicalFill", "AREA", (ox - 2.8, oy - 2.0, oz + 2.0), (ox, oy, oz + 0.2), 290.0, (0.80, 0.93, 1.0), 3.4)
        add_targeted_light(f"{name}_SurgicalRim", "AREA", (ox, oy + 1.8, oz + 2.4), (ox, oy, oz + 0.2), 380.0, (0.88, 0.96, 1.0), 2.0)

    elif theme_clean == "hangar_concrete_bay":
        try:
            conc_mat = load_scanned_pbr_material("pbr_cast_concrete", uv_scale=(4.0, 4.0, 1.0))
        except Exception:
            conc_mat = make_studio_matte_material(f"{name}_HangarApron", color=(0.34, 0.36, 0.39, 1.0), roughness=0.72)
        beam_mat = make_textured_metal(f"{name}_HangarGirders", base_color=(0.10, 0.28, 0.42, 1.0), roughness_min=0.30, roughness_max=0.48)
        _box("HangarFloor", (0.0, 0.8, -0.10), (width * 1.3, depth * 1.2, 0.20), conc_mat, 0.01)
        _box("HangarBackWall", (0.0, 5.2, 4.0), (width * 1.3, 0.35, 8.4), beam_mat, 0.02)
        for gi, gx in enumerate((-4.8, -1.6, 1.6, 4.8)):
            _box(f"HangarGirder_{gi}", (gx, 4.95, 4.0), (0.32, 0.42, 8.2), beam_mat, 0.015)
        add_targeted_light(f"{name}_SkylightKey", "AREA", (ox + 3.5, oy - 4.8, oz + 6.5), (ox, oy, oz + 0.5), 1150.0, (0.96, 0.98, 1.0), 4.5)
        add_targeted_light(f"{name}_HangarFill", "AREA", (ox - 4.5, oy - 3.5, oz + 3.0), (ox, oy, oz + 0.4), 380.0, (0.56, 0.82, 1.0), 4.8)
        add_targeted_light(f"{name}_HangarRim", "AREA", (ox, oy + 4.2, oz + 4.5), (ox, oy, oz + 0.5), 680.0, (0.72, 0.90, 1.0), 3.2)

    elif theme_clean == "exterior_masonry_wall":
        try:
            stone_mat = load_scanned_pbr_material("pbr_red_brick_wall", uv_scale=(2.6, 1.8, 1.0))
        except Exception:
            stone_mat = make_uv_masonry_brick_pbr(f"{name}_ExteriorMasonry", brick_rgb=(0.48, 0.45, 0.41), mortar_rgb=(0.30, 0.29, 0.27), uv_scale=(2.6, 1.8, 1.0))
        try:
            sill_mat = load_scanned_pbr_material("pbr_cast_concrete", uv_scale=(3.0, 2.0, 1.0))
        except Exception:
            sill_mat = make_studio_matte_material(f"{name}_StoneSill", color=(0.38, 0.39, 0.41, 1.0), roughness=0.80)
        _box("ConcreteGround", (0.0, 0.2, -0.06), (width * 0.8, 3.6, 0.12), sill_mat, 0.01)
        _box("ExteriorWall", (0.0, 1.95, 2.5), (width * 0.85, 0.32, 5.2), stone_mat, 0.015)
        add_targeted_light(f"{name}_OutdoorKey", "AREA", (ox + 3.2, oy - 3.6, oz + 4.5), (ox, oy, oz + 0.25), 880.0, (0.96, 0.95, 0.90), 3.8)
        add_targeted_light(f"{name}_OvercastFill", "AREA", (ox - 3.4, oy - 2.5, oz + 2.8), (ox, oy, oz + 0.2), 340.0, (0.64, 0.82, 0.98), 4.2)
        add_targeted_light(f"{name}_OutdoorRim", "AREA", (ox - 0.8, oy + 1.5, oz + 2.6), (ox, oy, oz + 0.25), 420.0, (0.86, 0.93, 1.0), 2.2)

    else:
        # dark_macro_cyclorama: Smooth curved L-sweep petrol-teal infinity studio cove + anodized stage plinth
        import bmesh
        cove_mat = make_studio_matte_material(f"{name}_PetrolTealCove", color=(0.014, 0.058, 0.115, 1.0), roughness=0.58, metallic=0.04)
        plinth_mat = make_textured_metal(f"{name}_PetrolAnodizedDeck", base_color=(0.032, 0.088, 0.145, 1.0), roughness_min=0.26, roughness_max=0.40)

        cove_w = width * 1.15
        cove_d = depth * 1.10
        cove_h = 6.2
        bm = bmesh.new()
        r_fillet = 1.15
        y_front = -cove_d * 0.45
        y_back = cove_d * 0.36
        prof_yz = [(y_front, -0.02), (y_back - r_fillet, -0.02)]
        for si in range(1, 13):
            ang = -math.pi * 0.5 + (math.pi * 0.5) * (si / 12.0)
            prof_yz.append((y_back - r_fillet + r_fillet * math.cos(ang), r_fillet - 0.02 + r_fillet * math.sin(ang)))
        prof_yz.append((y_back, cove_h))
        rows = [[bm.verts.new(((-cove_w * 0.5) + cove_w * (xi / 8.0), py, pz)) for (py, pz) in prof_yz] for xi in range(9)]
        for xi in range(8):
            for pi in range(len(prof_yz) - 1):
                bm.faces.new([rows[xi][pi], rows[xi + 1][pi], rows[xi + 1][pi + 1], rows[xi][pi + 1]])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        cove_mesh = bpy.data.meshes.new(f"{name}_PetrolCoveMesh")
        bm.to_mesh(cove_mesh)
        bm.free()
        for p in cove_mesh.polygons:
            p.use_smooth = True
        cove_obj = bpy.data.objects.new(f"{name}_PetrolCoveSweep", cove_mesh)
        cove_obj.parent = root
        cove_obj.data.materials.append(cove_mat)
        bpy.context.scene.collection.objects.link(cove_obj)
        ensure_uv_unwrap(cove_obj)

        _box("MacroStageDeck", (0.0, 0.25, -0.045), (width * 0.68, 3.6, 0.09), plinth_mat, 0.01)
        _box("PetrolSideReturnL", (-cove_w * 0.48, 0.1, cove_h * 0.45), (0.20, cove_d, cove_h), cove_mat, 0.02)
        _box("PetrolSideReturnR", (cove_w * 0.48, 0.1, cove_h * 0.45), (0.20, cove_d, cove_h), cove_mat, 0.02)
        # Warm studio key + cool cerulean fill + crisp edge rim + radial cerulean cove wash behind subject
        add_targeted_light(f"{name}_MacroSoftboxKey", "AREA", (ox + 2.2, oy - 2.6, oz + 3.1), (ox, oy, oz + 0.25), 620.0, (1.0, 0.93, 0.82), 2.1)
        add_targeted_light(f"{name}_MacroFill", "AREA", (ox - 2.6, oy - 2.0, oz + 1.6), (ox, oy, oz + 0.20), 175.0, (0.34, 0.74, 1.0), 2.8)
        add_targeted_light(f"{name}_MacroRazorRim", "AREA", (ox - 0.4, oy + 1.8, oz + 2.3), (ox, oy, oz + 0.25), 520.0, (0.48, 0.84, 1.0), 1.8)
        add_targeted_light(f"{name}_CoveCeruleanWash", "SPOT", (ox, oy - 1.2, oz + 3.4), (ox, oy + y_back * 0.85, oz + 1.4), 560.0, (0.16, 0.66, 0.96), 1.4, spot_deg=62.0, spot_blend=0.75)

    return root
