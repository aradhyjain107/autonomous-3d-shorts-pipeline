"""Dynamic Zack D. Films camera rig with push-ins, tracking, DOF, and whip moves."""

import bpy
from mathutils import Vector


FAR_PARKING_LOCATION = (500.0, 0.0, 0.0)


def iter_fcurves(obj):
    """Yield F-curves from a Blender object across Blender 5.x layered Actions and legacy Actions."""
    ad = getattr(obj, "animation_data", None)
    if not ad or not ad.action:
        return
    act = ad.action
    if hasattr(act, "fcurves"):
        yield from act.fcurves
        return
    for layer in getattr(act, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for cb in getattr(strip, "channelbags", ()):
                yield from cb.fcurves


def set_interpolation_for_range(
    obj,
    frame_start: int,
    frame_end: int,
    interp: str = "BEZIER",
    easing: str = "AUTO",
) -> None:
    """Set keyframe interpolation and easing on all F-curves within [frame_start, frame_end]."""
    for fc in iter_fcurves(obj):
        for kp in fc.keyframe_points:
            if frame_start <= kp.co.x <= frame_end:
                if interp == "EASE_OUT":
                    kp.interpolation = "QUAD"
                    kp.easing = "EASE_OUT"
                elif interp == "EASE_IN":
                    kp.interpolation = "QUAD"
                    kp.easing = "EASE_IN"
                else:
                    kp.interpolation = interp
                    if easing != "AUTO":
                        kp.easing = easing


def create_tracked_camera(
    name: str = "MainCamera",
    location=(0.0, -6.0, 1.0),
    target_location=(0.0, 0.0, 0.0),
    lens: float = 42.0,
    fstop: float = 2.8,
    use_dof: bool = True,
):
    """Create a camera + Empty look-at target with Track-To constraint and DOF."""
    target = bpy.data.objects.new(f"{name}_Target", None)
    target.empty_display_type = "PLAIN_AXES"
    target.location = target_location
    bpy.context.scene.collection.objects.link(target)

    cam_data = bpy.data.cameras.new(name=name)
    cam_data.lens = lens
    cam_data.clip_start = 0.02
    cam_data.clip_end = 400.0
    cam_data.dof.use_dof = use_dof
    cam_data.dof.focus_object = target
    cam_data.dof.aperture_fstop = fstop

    cam_obj = bpy.data.objects.new(name=name, object_data=cam_data)
    cam_obj.location = location
    bpy.context.scene.collection.objects.link(cam_obj)

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    bpy.context.scene.camera = cam_obj
    return cam_obj, target


def enforce_constant_cut_key(
    obj,
    frame: int,
    data_paths: tuple[str, ...] | None = ("location", "rotation_euler", "rotation_quaternion", "scale", "hide_render"),
) -> int:
    """Force CONSTANT interpolation at a cut frame across Blender 5.x layered Actions (prevents floating rigs/lights)."""
    updated = 0
    target_f = int(frame)
    for fc in iter_fcurves(obj):
        if data_paths is not None and fc.data_path not in data_paths:
            continue
        for kp in fc.keyframe_points:
            if round(kp.co.x) == target_f:
                kp.interpolation = "CONSTANT"
                updated += 1
    return updated


def park_object_off_set(
    obj,
    frame: int,
    far_loc: tuple[float, float, float] = FAR_PARKING_LOCATION,
) -> None:
    """Teleport an off-set object to FAR parking and hide from render with CONSTANT cut interpolation."""
    obj.location = Vector(far_loc)
    obj.keyframe_insert(data_path="location", frame=int(frame))
    obj.hide_render = True
    obj.keyframe_insert(data_path="hide_render", frame=int(frame))
    enforce_constant_cut_key(obj, int(frame), ("location", "hide_render"))


def attach_catchlight_to_camera(
    cam_obj,
    name: str | None = None,
    energy: float = 12.0,
    size: float = 0.14,
    offset_local: tuple[float, float, float] = (0.12, 0.08, -0.06),
    color: tuple[float, float, float] = (1.0, 0.98, 0.95),
):
    """Attach a tiny lens-adjacent CatchCam area light for live eye glints without double-shadows."""
    light_name = name or f"{cam_obj.name}_CatchCam"
    light_data = bpy.data.lights.new(name=light_name, type="AREA")
    light_data.energy = float(energy)
    light_data.size = float(size)
    light_data.color = tuple(float(c) for c in color[:3])
    if hasattr(light_data, "use_shadow"):
        light_data.use_shadow = False
    light_obj = bpy.data.objects.new(name=light_name, object_data=light_data)
    bpy.context.scene.collection.objects.link(light_obj)
    light_obj.parent = cam_obj
    light_obj.location = Vector(offset_local)
    return light_obj


def keyframe_camera_shot(
    cam_obj,
    target_obj,
    frame_start: int,
    frame_end: int,
    cam_start,
    cam_end,
    tgt_start,
    tgt_end,
    lens_start: float | None = None,
    lens_end: float | None = None,
    interp: str = "BEZIER",
    whip_in: bool = False,
    constant_cut_in: bool = False,
) -> None:
    """Keyframe a dynamic camera move across [frame_start, frame_end]."""
    cam_obj.location = Vector(cam_start)
    target_obj.location = Vector(tgt_start)
    cam_obj.keyframe_insert(data_path="location", frame=frame_start)
    target_obj.keyframe_insert(data_path="location", frame=frame_start)

    if whip_in and frame_end - frame_start > 8:
        mid_f = frame_start + 4
        cam_obj.location = Vector(cam_start).lerp(Vector(cam_end), 0.28)
        target_obj.location = Vector(tgt_start).lerp(Vector(tgt_end), 0.28)
        cam_obj.keyframe_insert(data_path="location", frame=mid_f)
        target_obj.keyframe_insert(data_path="location", frame=mid_f)

    cam_obj.location = Vector(cam_end)
    target_obj.location = Vector(tgt_end)
    cam_obj.keyframe_insert(data_path="location", frame=frame_end)
    target_obj.keyframe_insert(data_path="location", frame=frame_end)

    if lens_start is not None:
        cam_obj.data.lens = lens_start
        cam_obj.data.keyframe_insert(data_path="lens", frame=frame_start)
        cam_obj.data.lens = lens_end if lens_end is not None else lens_start
        cam_obj.data.keyframe_insert(data_path="lens", frame=frame_end)

    set_interpolation_for_range(cam_obj, frame_start, frame_end, interp=interp)
    set_interpolation_for_range(target_obj, frame_start, frame_end, interp=interp)
    if constant_cut_in and frame_start > 1:
        enforce_constant_cut_key(cam_obj, frame_start - 1)
        enforce_constant_cut_key(target_obj, frame_start - 1)


def add_subtle_handheld_shake(cam_obj, amplitude: float = 0.012, scale: float = 14.0) -> None:
    """Add subtle organic micro-drift to camera location via Noise modifier."""
    for fc in iter_fcurves(cam_obj):
        if fc.data_path == "location":
            mod = fc.modifiers.new(type="NOISE")
            mod.scale = scale
            mod.strength = amplitude
            mod.phase = float(fc.array_index * 17 + 5)


def add_impact_camera_shake(
    cam_obj,
    target_obj,
    frame_impact: int,
    magnitude: float = 0.08,
    duration_frames: int = 10,
) -> None:
    """Apply decaying physical impact tremor directly onto target look-at around an impact beat."""
    import math

    base = Vector(target_obj.location)
    # Capture interpolated locations cleanly across burst window before modifying
    scene = bpy.context.scene
    orig_points = {}
    for df in range(duration_frames + 1):
        f = frame_impact + df
        scene.frame_set(f)
        orig_points[f] = Vector(target_obj.location)

    for df in range(duration_frames + 1):
        f = frame_impact + df
        decay = math.exp(-df / max(1.0, duration_frames * 0.35))
        jitter = Vector(
            (
                magnitude * decay * math.sin(df * 2.4),
                magnitude * 0.4 * decay * math.cos(df * 3.1),
                magnitude * decay * math.cos(df * 2.7),
            )
        )
        target_obj.location = orig_points[f] + jitter
        target_obj.keyframe_insert(data_path="location", frame=f)
    set_interpolation_for_range(target_obj, frame_impact, frame_impact + duration_frames, interp="LINEAR")
