"""True Blender 5.3 Physics, Deformation, Particle Advection & Continuous X-Ray Camera Journey Rigs.

Replaces rigid-transform scale hacks and static NURBS wire tubes with genuine physical
simulation modifiers (Cloth internal pressure buckling/squishing, Rigid Body shard fracture,
advected particle mist/bubbles/sparks/streamlines, dynamic wave ripples, and seamless
single-world coaxial X-ray camera push-throughs).
"""

from __future__ import annotations

import math
import random

import bmesh
import bpy
from mathutils import Vector

from pipeline.blender_lib.materials import make_acrylic_glass, make_emission_material, make_studio_matte_material
from pipeline.blender_lib.physics_engine import (
    PhysicsSimulation,
    bake_simulation_to_keyframes,
    launch_dynamic_body,
    settle_granular_bed,
)


def add_cloth_pressure_deformation(
    obj: bpy.types.Object,
    start_frame: int,
    end_frame: int,
    pressure: float = 8.5,
    tension_stiffness: float = 18.0,
    bending_stiffness: float = 1.5,
    pin_vertex_group: str | None = None,
    bake: bool = True,
) -> bpy.types.Modifier:
    """Attach & optionally bake Blender's Cloth Internal Pressure solver (bulging cans, squishing tires, membranes)."""
    mod = obj.modifiers.new(name="PressureSim", type="CLOTH")
    settings = mod.settings
    settings.quality = 7
    settings.mass = 0.25
    settings.tension_stiffness = float(tension_stiffness)
    settings.compression_stiffness = float(tension_stiffness)
    settings.bending_stiffness = float(bending_stiffness)
    settings.use_pressure = True
    settings.uniform_pressure_force = 0.0
    if pin_vertex_group and pin_vertex_group in obj.vertex_groups:
        settings.vertex_group_mass = pin_vertex_group

    # Keyframe pressure ramp cleanly across [start_frame .. end_frame]
    settings.uniform_pressure_force = 0.0
    settings.keyframe_insert(data_path="uniform_pressure_force", frame=max(1, int(start_frame) - 1))
    settings.uniform_pressure_force = float(pressure)
    settings.keyframe_insert(data_path="uniform_pressure_force", frame=int(end_frame))

    pc = mod.point_cache
    pc.frame_start = max(1, int(start_frame) - 2)
    pc.frame_end = int(end_frame) + 5
    if bake:
        try:
            with bpy.context.temp_override(scene=bpy.context.scene, active_object=obj, point_cache=pc):
                bpy.ops.ptcache.bake(bake=True)
        except Exception:
            pass
    return mod


def add_rigid_body_shatter(
    shard_objs: list[bpy.types.Object],
    impact_frame: int,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    outward_impulse: float = 3.2,
    floor_obj: bpy.types.Object | None = None,
) -> None:
    """Drive genuine kinematic-to-dynamic fracture shards with gravity & floor collision at ``impact_frame``."""
    scene = bpy.context.scene
    if scene.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    rbw = scene.rigidbody_world
    if rbw.collection is None:
        rb_col = bpy.data.collections.new("RigidBodyWorld")
        rbw.collection = rb_col

    if floor_obj is not None:
        if floor_obj.name not in rbw.collection.objects:
            rbw.collection.objects.link(floor_obj)
        bpy.context.view_layer.objects.active = floor_obj
        if floor_obj.rigid_body is None:
            bpy.ops.rigidbody.object_add(type="PASSIVE")
        floor_obj.rigid_body.restitution = 0.35
        floor_obj.rigid_body.friction = 0.65

    orig_v = Vector(origin)
    for idx, sh in enumerate(shard_objs):
        if sh.name not in rbw.collection.objects:
            rbw.collection.objects.link(sh)
        bpy.context.view_layer.objects.active = sh
        if sh.rigid_body is None:
            bpy.ops.rigidbody.object_add(type="ACTIVE")
        rb = sh.rigid_body
        rb.mass = 0.08
        rb.restitution = 0.30
        # Hold kinematic intact across impact_frame - 1 .. impact_frame, then release dynamic at impact_frame + 1
        rb.kinematic = True
        rb.keyframe_insert(data_path="kinematic", frame=max(1, impact_frame - 1))
        sh.keyframe_insert(data_path="location", frame=max(1, impact_frame - 1))
        sh.keyframe_insert(data_path="rotation_euler", frame=max(1, impact_frame - 1))

        dvec = (sh.location - orig_v)
        if dvec.length < 1e-4:
            ang = 2.0 * math.pi * idx / max(1, len(shard_objs))
            dvec = Vector((math.cos(ang), math.sin(ang), 0.35))
        dvec.normalize()
        sh.location = sh.location + dvec * (outward_impulse * 0.035)
        sh.keyframe_insert(data_path="location", frame=impact_frame)
        rb.kinematic = True
        rb.keyframe_insert(data_path="kinematic", frame=impact_frame)
        rb.kinematic = False
        rb.keyframe_insert(data_path="kinematic", frame=impact_frame + 1)

    if rbw.point_cache is not None:
        rbw.point_cache.frame_end = max(int(rbw.point_cache.frame_end), int(scene.frame_end), int(impact_frame) + 60)
        try:
            with bpy.context.temp_override(scene=scene):
                bpy.ops.ptcache.bake_all(bake=True)
        except Exception:
            pass


def add_advected_particle_stream(
    emitter_obj: bpy.types.Object,
    name: str = "FluidAirParticleStream",
    start_frame: int = 1,
    end_frame: int = 90,
    lifetime: int = 28,
    count: int = 420,
    normal_velocity: float = 2.4,
    gravity_weight: float = 0.15,
    particle_radius: float = 0.006,
    mode: str = "BUBBLES",
    color: tuple[float, float, float, float] = (0.35, 0.88, 0.98, 1.0),
    collision_objs: list[bpy.types.Object] | None = None,
) -> bpy.types.ParticleSettings:
    """Create real moving particle streams (carbonation fizz, gravel spray, dust/smoke, sparks, or flow tracers)."""
    m_up = mode.upper()
    eff_radius = particle_radius * 0.55 if m_up == "SMOKE" else particle_radius
    subdiv = 1 if m_up == "GRAVEL" else 2
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdiv, radius=eff_radius, location=(0.0, 0.0, -50.0))
    inst_obj = bpy.context.active_object
    inst_obj.name = f"{name}_InstanceDroplet"
    if m_up in ("SPARKS", "AIRFLOW"):
        inst_obj.scale = (0.65, 2.6, 0.65)
        bpy.ops.object.transform_apply(scale=True)
        inst_obj.data.materials.append(make_emission_material(f"{name}_GlowMat", color=color, strength=1.45))
    elif m_up == "GRAVEL":
        bm = bmesh.new()
        bm.from_mesh(inst_obj.data)
        rng = random.Random(sum(ord(c) for c in name) + 41)
        for v in bm.verts:
            v.co = Vector((
                v.co.x * rng.uniform(0.62, 1.38),
                v.co.y * rng.uniform(0.58, 1.32),
                v.co.z * rng.uniform(0.52, 1.28),
            ))
        for f in bm.faces:
            f.smooth = False
        bm.normal_update()
        bm.to_mesh(inst_obj.data)
        bm.free()
        inst_obj.data.update()
        inst_obj.data.materials.append(make_studio_matte_material(f"{name}_MatteParticleMat", color=color, roughness=0.68))
    elif m_up == "SMOKE":
        smoke_mat = bpy.data.materials.new(name=f"{name}_SmokeWispMat")
        smoke_mat.use_nodes = True
        if hasattr(smoke_mat, "surface_render_method"):
            smoke_mat.surface_render_method = "BLENDED"
        bsdf = smoke_mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            for k, val in (
                ("Base Color", (0.72, 0.74, 0.78, 1.0)),
                ("Roughness", 0.95),
                ("Subsurface Weight", 0.5),
                ("Alpha", 0.14),
            ):
                if k in bsdf.inputs:
                    bsdf.inputs[k].default_value = val
        inst_obj.data.materials.append(smoke_mat)
    elif m_up == "DUST":
        inst_obj.data.materials.append(make_studio_matte_material(f"{name}_MatteParticleMat", color=color, roughness=0.92))
    else:
        inst_obj.data.materials.append(make_acrylic_glass(f"{name}_DropletGlass", tint=color, ior=1.34))

    for c_obj in collision_objs or ():
        if c_obj is not None and not any(m.type == "COLLISION" for m in c_obj.modifiers):
            cmod = c_obj.modifiers.new(name="ParticleCollision", type="COLLISION")
            if hasattr(cmod, "settings"):
                cmod.settings.damping_factor = 0.58
                cmod.settings.friction_factor = 0.45

    ps_mod = emitter_obj.modifiers.new(name=name, type="PARTICLE_SYSTEM")
    ps = ps_mod.particle_system.settings
    ps.count = int(count)
    ps.frame_start = float(start_frame)
    ps.frame_end = float(end_frame)
    ps.lifetime = float(lifetime)
    ps.lifetime_random = 0.25
    ps.emit_from = "FACE"
    ps.normal_factor = float(normal_velocity)
    ps.factor_random = 0.35
    ps.brownian_factor = 0.18
    ps.render_type = "OBJECT"
    ps.instance_object = inst_obj
    ps.particle_size = 1.0
    ps.size_random = 0.45
    ps.effector_weights.gravity = float(gravity_weight)
    return ps


def add_dynamic_wave_ripples(
    surface_obj: bpy.types.Object,
    start_frame: int = 1,
    height: float = 0.014,
    width: float = 0.18,
    narrowness: float = 2.2,
    speed: float = 0.35,
) -> bpy.types.Modifier:
    """Attach a real animated Blender Wave deformer for liquid splashes, shockwaves, and pond dives."""
    wmod = surface_obj.modifiers.new(name="DynamicWave", type="WAVE")
    wmod.start_position_x = 0.0
    wmod.start_position_y = 0.0
    wmod.time_offset = float(start_frame)
    wmod.height = float(height)
    wmod.width = float(width)
    wmod.narrowness = float(narrowness)
    wmod.speed = float(speed)
    return wmod


def animate_continuous_xray_journey(
    cam_obj: bpy.types.Object,
    waypoints: list[tuple[int, tuple[float, float, float], tuple[float, float, float], float]],
    outer_shells: list[bpy.types.Object] | None = None,
    xray_fade_frames: tuple[int, int] | None = None,
) -> None:
    """Animate a Zack D. Films continuous single-world camera journey gliding smoothly through outer shells into interior cutaways.

    ``waypoints``: list of ``(frame, location_xyz, rotation_euler_rad, lens_mm)``.
    Automatically marks ``cam_obj["allow_coaxial_push"] = True`` so ``scene_validator`` honors intentional coaxial glides.
    """
    cam_obj["allow_coaxial_push"] = True
    for frame, loc, rot, lens_mm in waypoints:
        f = int(frame)
        cam_obj.location = loc
        cam_obj.rotation_euler = rot
        cam_obj.data.lens = float(lens_mm)
        cam_obj.keyframe_insert(data_path="location", frame=f)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=f)
        cam_obj.data.keyframe_insert(data_path="lens", frame=f)

    from pipeline.blender_lib.camera_rig import iter_fcurves

    for fc in iter_fcurves(cam_obj):
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"
            kp.handle_left_type = "AUTO_CLAMPED"
            kp.handle_right_type = "AUTO_CLAMPED"

    if outer_shells and xray_fade_frames:
        f_in, f_done = int(xray_fade_frames[0]), int(xray_fade_frames[1])
        for sh in outer_shells:
            for mat in sh.data.materials if getattr(sh, "data", None) else ():
                if not mat or not mat.node_tree:
                    continue
                bsdf = mat.node_tree.nodes.get("Principled BSDF")
                if bsdf and "Alpha" in bsdf.inputs and not bsdf.inputs["Alpha"].is_linked:
                    if hasattr(mat, "surface_render_method"):
                        mat.surface_render_method = "BLENDED"
                    bsdf.inputs["Alpha"].default_value = 1.0
                    bsdf.inputs["Alpha"].keyframe_insert(data_path="default_value", frame=f_in)
                    bsdf.inputs["Alpha"].default_value = 0.14
                    bsdf.inputs["Alpha"].keyframe_insert(data_path="default_value", frame=f_done)
