"""Real-World Newtonian Bullet Rigid-Body Physics Engine for Blender 5.3.

Provides deterministic gravity-driven granular bed settling (`g = -9.81 m/s^2`),
velocity/spin kinematic-to-dynamic handoffs, and memory-buffered ptcache-to-keyframe
baking so both random-access lookdev frames and headless Colab GPU shards render
exact simulated physics without mid-read point-cache invalidation.
"""

from __future__ import annotations

import bpy
from mathutils import Euler, Matrix, Vector

from pipeline.blender_lib.camera_rig import iter_fcurves, set_interpolation_for_range


class PhysicsSimulation:
    """Wrapper around Blender 5.3's C++ Bullet ``rigidbody_world`` solver."""

    def __init__(
        self,
        gravity_z: float = -9.81,
        substeps_per_frame: int = 20,
        solver_iterations: int = 30,
        collection_name: str = "PhysicsRigidBodies",
    ) -> None:
        self.scene = bpy.context.scene
        self.scene.use_gravity = True
        self.scene.gravity = Vector((0.0, 0.0, float(gravity_z)))

        if self.scene.rigidbody_world is None:
            bpy.ops.rigidbody.world_add()
        self.rbw = self.scene.rigidbody_world
        self.rbw.enabled = True
        self.rbw.substeps_per_frame = int(substeps_per_frame)
        self.rbw.solver_iterations = int(solver_iterations)
        self.rbw.use_split_impulse = True
        self.rbw.time_scale = 1.0

        rb_col = bpy.data.collections.get(collection_name)
        if rb_col is None:
            rb_col = bpy.data.collections.new(collection_name)
        self.rbw.collection = rb_col
        self.bodies: list[bpy.types.Object] = []

    def _ensure_in_collection(self, obj: bpy.types.Object) -> None:
        if obj.name not in self.rbw.collection.objects:
            self.rbw.collection.objects.link(obj)
        if obj not in self.bodies:
            self.bodies.append(obj)

    def add_passive_collider(
        self,
        obj: bpy.types.Object,
        shape: str = "BOX",
        friction: float = 0.75,
        restitution: float = 0.15,
        margin: float = 0.002,
    ) -> bpy.types.RigidBodyObject:
        """Register ``obj`` as a static ``PASSIVE`` Bullet collider."""
        self._ensure_in_collection(obj)
        if obj.rigid_body is None:
            bpy.context.view_layer.objects.active = obj
            bpy.ops.rigidbody.object_add(type="PASSIVE")
        rb = obj.rigid_body
        rb.type = "PASSIVE"
        rb.collision_shape = shape
        rb.friction = float(friction)
        rb.restitution = float(restitution)
        rb.use_margin = True
        rb.collision_margin = float(margin)
        return rb

    def add_active_body(
        self,
        obj: bpy.types.Object,
        mass_kg: float = 1.0,
        shape: str = "CONVEX_HULL",
        friction: float = 0.35,
        restitution: float = 0.15,
        linear_damping: float = 0.05,
        angular_damping: float = 0.10,
        margin: float = 0.001,
    ) -> bpy.types.RigidBodyObject:
        """Register ``obj`` as a dynamic ``ACTIVE`` Bullet rigid body with real mass in kg."""
        self._ensure_in_collection(obj)
        if obj.rigid_body is None:
            bpy.context.view_layer.objects.active = obj
            bpy.ops.rigidbody.object_add(type="ACTIVE")
        rb = obj.rigid_body
        rb.type = "ACTIVE"
        rb.kinematic = False
        rb.mass = max(0.01, float(mass_kg))
        rb.collision_shape = shape
        rb.friction = float(friction)
        rb.restitution = float(restitution)
        rb.linear_damping = float(linear_damping)
        rb.angular_damping = float(angular_damping)
        rb.use_margin = True
        rb.collision_margin = float(margin)
        return rb

    def add_kinematic_body(
        self,
        obj: bpy.types.Object,
        shape: str = "CONVEX_HULL",
        friction: float = 0.75,
        restitution: float = 0.15,
        mass_kg: float = 500.0,
    ) -> bpy.types.RigidBodyObject:
        """Register ``obj`` as a keyframe-driven ``ACTIVE`` kinematic body (for dynamic handoffs)."""
        rb = self.add_active_body(
            obj,
            mass_kg=mass_kg,
            shape=shape,
            friction=friction,
            restitution=restitution,
        )
        rb.kinematic = True
        return rb


def _write_local_transform(obj: bpy.types.Object, world_mat, dg) -> None:
    if obj.parent is not None:
        p_ev = obj.parent.evaluated_get(dg)
        local_mat = p_ev.matrix_world.inverted() @ world_mat
    else:
        local_mat = world_mat
    obj.location = local_mat.to_translation()
    obj.rotation_euler = local_mat.to_euler()


def settle_granular_bed(
    sim: PhysicsSimulation,
    dynamic_objs: list[bpy.types.Object],
    settle_frames: int = 65,
) -> None:
    """Pre-roll Bullet gravity settling so all granular stones start Frame 1 in physical contact."""
    if not dynamic_objs:
        return
    scene = sim.scene
    rbw = sim.rbw
    prev_start, prev_end = scene.frame_start, scene.frame_end

    scene.frame_start = 1
    scene.frame_end = int(settle_frames)
    rbw.point_cache.frame_start = 1
    rbw.point_cache.frame_end = int(settle_frames)

    with bpy.context.temp_override(scene=scene):
        bpy.ops.ptcache.free_bake_all()
        bpy.ops.ptcache.bake_all(bake=True)

    scene.frame_set(int(settle_frames))
    dg = bpy.context.evaluated_depsgraph_get()
    settled: list[tuple[bpy.types.Object, object]] = []
    for obj in dynamic_objs:
        ev = obj.evaluated_get(dg)
        settled.append((obj, ev.matrix_world.copy()))

    with bpy.context.temp_override(scene=scene):
        bpy.ops.ptcache.free_bake_all()

    dg_post = bpy.context.evaluated_depsgraph_get()
    for obj, wmat in settled:
        _write_local_transform(obj, wmat, dg_post)

    scene.frame_start = prev_start
    scene.frame_end = prev_end
    scene.frame_set(1)


def launch_dynamic_body(
    obj: bpy.types.Object,
    launch_frame: int,
    linear_velocity: tuple[float, float, float],
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    fps: float = 30.0,
) -> None:
    """Drive ``obj`` kinematically with exact velocity/spin up to ``launch_frame``, then release to Bullet."""
    if obj.rigid_body is None:
        raise ValueError(f"Object '{obj.name}' has no rigid_body; register it with PhysicsSimulation first.")
    rb = obj.rigid_body
    f_launch = max(3, int(launch_frame))
    f_pre = f_launch - 2
    dt = 2.0 / max(1.0, float(fps))

    end_loc = Vector(obj.location)
    end_rot = Vector(obj.rotation_euler)
    start_loc = end_loc - Vector(linear_velocity) * dt
    start_rot = end_rot - Vector(angular_velocity) * dt

    # Hold initial pose at frame 1 and f_pre - 1, sweep linearly f_pre..f_launch, release at f_launch + 1
    rb.kinematic = True
    rb.keyframe_insert(data_path="kinematic", frame=1)
    rb.keyframe_insert(data_path="kinematic", frame=f_launch)

    obj.location = start_loc
    obj.rotation_euler = Euler(start_rot)
    obj.keyframe_insert(data_path="location", frame=1)
    obj.keyframe_insert(data_path="rotation_euler", frame=1)
    if f_pre > 1:
        obj.keyframe_insert(data_path="location", frame=f_pre)
        obj.keyframe_insert(data_path="rotation_euler", frame=f_pre)

    obj.location = end_loc
    obj.rotation_euler = Euler(end_rot)
    obj.keyframe_insert(data_path="location", frame=f_launch)
    obj.keyframe_insert(data_path="rotation_euler", frame=f_launch)
    set_interpolation_for_range(obj, f_pre, f_launch, interp="LINEAR")

    rb.kinematic = False
    rb.keyframe_insert(data_path="kinematic", frame=f_launch + 1)


def bake_simulation_to_keyframes(
    sim: PhysicsSimulation,
    frame_start: int,
    frame_end: int,
    targets: list[bpy.types.Object] | None = None,
    step: int = 1,
    cleanup_rigidbody: bool = True,
) -> dict[str, int]:
    """Bake Bullet ptcache, sample all transforms in memory first, then write clean keyframes."""
    scene = sim.scene
    rbw = sim.rbw
    f0 = max(1, int(frame_start))
    f1 = max(f0 + 1, int(frame_end))
    step_i = max(1, int(step))
    target_objs = list(targets) if targets is not None else [o for o in sim.bodies if o.rigid_body and o.rigid_body.type == "ACTIVE"]

    scene.frame_start = min(scene.frame_start, f0)
    scene.frame_end = max(scene.frame_end, f1)
    rbw.point_cache.frame_start = f0
    rbw.point_cache.frame_end = f1

    with bpy.context.temp_override(scene=scene):
        bpy.ops.ptcache.free_bake_all()
        bpy.ops.ptcache.bake_all(bake=True)

    # CRITICAL: Read all evaluated transforms into memory BEFORE mutating any keyframes
    recorded: dict[str, list[tuple[int, Vector, Euler]]] = {o.name: [] for o in target_objs}
    frames = list(range(f0, f1 + 1, step_i))
    if frames[-1] != f1:
        frames.append(f1)

    for f in frames:
        scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        parent_inv_cache: dict[int, Matrix] = {}
        for obj in target_objs:
            ev = obj.evaluated_get(dg)
            wmat = ev.matrix_world
            parent = obj.parent
            if parent is not None:
                p_ptr = parent.as_pointer()
                pinv = parent_inv_cache.get(p_ptr)
                if pinv is None:
                    pinv = parent.evaluated_get(dg).matrix_world.inverted()
                    parent_inv_cache[p_ptr] = pinv
                lmat = pinv @ wmat
            else:
                lmat = wmat
            recorded[obj.name].append((f, lmat.to_translation().copy(), lmat.to_euler().copy()))

    with bpy.context.temp_override(scene=scene):
        bpy.ops.ptcache.free_bake_all()

    if cleanup_rigidbody:
        rb_col = rbw.collection if rbw is not None else None
        if scene.rigidbody_world is not None:
            with bpy.context.temp_override(scene=scene):
                try:
                    bpy.ops.rigidbody.world_remove()
                except Exception:
                    pass
        if rb_col is not None:
            try:
                bpy.data.collections.remove(rb_col)
            except Exception:
                pass

    total_kf = 0
    for obj in target_objs:
        samples = recorded.get(obj.name) or []
        if not samples:
            continue
        n_s = len(samples)
        f_first, loc_first, rot_first = samples[0]
        obj.location = loc_first
        obj.rotation_euler = rot_first
        obj.keyframe_insert(data_path="location", frame=f_first)
        obj.keyframe_insert(data_path="rotation_euler", frame=f_first)
        for fc in iter_fcurves(obj):
            dp = fc.data_path
            idx = fc.array_index
            if dp == "location" and idx in (0, 1, 2):
                fc.keyframe_points.clear()
                fc.keyframe_points.add(n_s)
                flat = [val for (fr, lc, _rt) in samples for val in (float(fr), float(lc[idx]))]
                fc.keyframe_points.foreach_set("co", flat)
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
                fc.update()
            elif dp == "rotation_euler" and idx in (0, 1, 2):
                fc.keyframe_points.clear()
                fc.keyframe_points.add(n_s)
                flat = [val for (fr, _lc, rt) in samples for val in (float(fr), float(rt[idx]))]
                fc.keyframe_points.foreach_set("co", flat)
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
                fc.update()
        total_kf += n_s

    return {"objects_baked": len(target_objs), "keyframes_written": total_kf}
