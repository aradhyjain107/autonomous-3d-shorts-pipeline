"""Blender 5.3 Compositor setup for crisp Zack D. Films studio glow and subtle vignette."""

import bpy


def setup_zack_compositor(
    glare_strength: float = 0.20,
    vignette_strength: float = 0.08,
    saturation: float = 1.08,
) -> None:
    """Attach a Blender 5.3 Compositing Node Group with split-tone grading, chroma boost, Fog Glow & petrol-teal vignette."""
    scene = bpy.context.scene
    ng = bpy.data.node_groups.new("ZackDFilmsCompositor", "CompositorNodeTree")
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositing_node_group = ng

    nodes = ng.nodes
    links = ng.links

    rl = nodes.new("CompositorNodeRLayers")

    # Subtle Zack split-tone: cool cerulean shadow lift + warm sunlit highlight pop
    cb = nodes.new("CompositorNodeColorBalance")
    cb.inputs[1].default_value = 0.50  # Factor
    cb.inputs[4].default_value = (0.986, 0.998, 1.022, 1.0)  # Color Lift
    cb.inputs[6].default_value = (0.996, 1.000, 1.004, 1.0)  # Color Gamma
    cb.inputs[8].default_value = (1.026, 1.008, 0.976, 1.0)  # Color Gain

    hs = nodes.new("CompositorNodeHueSat")
    hs.inputs["Saturation"].default_value = float(saturation)
    hs.inputs["Value"].default_value = 1.01

    glare = nodes.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = "Fog Glow"
    glare.inputs["Quality"].default_value = "Medium"
    # Aligned with selective cutaway/X-ray/spark emission range (0.95..1.75) so highlights actually bloom
    glare.inputs["Threshold"].default_value = 0.95
    glare.inputs["Strength"].default_value = glare_strength
    glare.inputs["Size"].default_value = 0.65

    # Subtle edge vignette drawing attention cleanly toward center 3D subject
    mask = nodes.new("CompositorNodeEllipseMask")
    mask.inputs["Position"].default_value = (0.5, 0.5)
    mask.inputs["Size"].default_value = (0.86, 0.88)

    blur = nodes.new("CompositorNodeBlur")
    blur.inputs["Size"].default_value = (220.0, 260.0)

    # Darken corners into deep petrol-cerulean (zero muddy grey) via Mix Multiply
    vig_mix = nodes.new("ShaderNodeMix")
    vig_mix.data_type = "RGBA"
    vig_mix.blend_type = "MULTIPLY"
    vig_mix.inputs[0].default_value = vignette_strength
    a_sock = next(s for s in vig_mix.inputs if s.name == "A" and s.type == "RGBA")
    b_sock = next(s for s in vig_mix.inputs if s.name == "B" and s.type == "RGBA")
    out_rgba = next(s for s in vig_mix.outputs if s.type == "RGBA")

    tone_map = nodes.new("ShaderNodeMix")
    tone_map.data_type = "RGBA"
    tone_map.blend_type = "MIX"
    ta = next(s for s in tone_map.inputs if s.name == "A" and s.type == "RGBA")
    tb = next(s for s in tone_map.inputs if s.name == "B" and s.type == "RGBA")
    tout = next(s for s in tone_map.outputs if s.type == "RGBA")
    ta.default_value = (0.09, 0.24, 0.36, 1.0)
    tb.default_value = (1.0, 1.0, 1.0, 1.0)

    out_node = nodes.new("NodeGroupOutput")

    links.new(rl.outputs["Image"], cb.inputs["Image"])
    links.new(cb.outputs["Image"], hs.inputs["Image"])
    links.new(hs.outputs["Image"], glare.inputs["Image"])
    links.new(mask.outputs["Mask"], blur.inputs["Image"])
    links.new(blur.outputs["Image"], tone_map.inputs[0])
    links.new(glare.outputs["Image"], a_sock)
    links.new(tout, b_sock)
    links.new(out_rgba, out_node.inputs["Image"])
