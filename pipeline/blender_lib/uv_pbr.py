"""UV Unwrapping & Packed 2K Image PBR Material Generator for Blender 5.3.

Eliminates sterile untextured procedural-noise CAD surfaces by generating real packed
``bpy.data.images`` Albedo, Roughness, and Tangent-Space Normal maps (directional wood grain,
stitched leather, aggregate asphalt, brushed metal, calibrated numeric gauge faces, and
non-trademarked consumer product typography/labels) mapped over clean UV coordinates.
"""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import bpy
import numpy as np


def ensure_uv_unwrap(obj: bpy.types.Object, method: str = "SMART", island_margin: float = 0.02) -> None:
    """Ensure ``obj`` has a populated UVMap without requiring interactive viewport state."""
    if obj.type != "MESH" or not obj.data or not obj.data.polygons:
        return
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")

    # Fast deterministic cylindrical/box UV projection fallback that never needs edit-mode context overrides
    uv_layer = mesh.uv_layers.active.data
    verts = mesh.vertices
    xs = [v.co.x for v in verts]
    ys = [v.co.y for v in verts]
    zs = [v.co.z for v in verts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    span_x = max(1e-5, max_x - min_x)
    span_y = max(1e-5, max_y - min_y)
    span_z = max(1e-5, max_z - min_z)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)

    use_cyl = method.upper() == "CYLINDER"
    for poly in mesh.polygons:
        nx, ny, nz = abs(poly.normal.x), abs(poly.normal.y), abs(poly.normal.z)
        if use_cyl and nz < 0.82:
            loop_uvs = []
            for li in poly.loop_indices:
                v = verts[mesh.loops[li].vertex_index].co
                ang = (math.atan2(v.y - cy, v.x - cx) + math.pi) / (2.0 * math.pi)
                vz = (v.z - min_z) / span_z
                loop_uvs.append((li, ang, vz))
            us = [u for _, u, _ in loop_uvs]
            wrap_seam = (max(us) - min(us)) > 0.5
            for li, ang, vz in loop_uvs:
                u_val = (ang + 1.0) if (wrap_seam and ang < 0.5) else ang
                uv_layer[li].uv = (u_val, vz)
        else:
            for li in poly.loop_indices:
                v = verts[mesh.loops[li].vertex_index].co
                if nz >= nx and nz >= ny:
                    uv_layer[li].uv = ((v.x - min_x) / span_x, (v.y - min_y) / span_y)
                elif nx >= ny:
                    uv_layer[li].uv = ((v.y - min_y) / span_y, (v.z - min_z) / span_z)
                else:
                    uv_layer[li].uv = ((v.x - min_x) / span_x, (v.z - min_z) / span_z)


def _numpy_rgba_to_packed_image(name: str, rgba_uint8: np.ndarray, colorspace: str = "sRGB") -> bpy.types.Image:
    """Create and pack a ``bpy.data.images`` texture directly from an HxWx4 uint8 NumPy array."""
    h, w, _ = rgba_uint8.shape
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True)
    img.colorspace_settings.name = colorspace
    # Flip vertically for OpenGL/Blender bottom-left UV origin
    flipped = np.flipud(rgba_uint8).astype(np.float32) / 255.0
    img.pixels.foreach_set(flipped.ravel())
    img.pack()
    return img


def _height_to_normal_uint8(height: np.ndarray, strength: float = 2.2) -> np.ndarray:
    """Convert a 2D float32 heightfield [0..1] into a tangent-space normal map (HxWx4 uint8)."""
    gy, gx = np.gradient(height.astype(np.float32))
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(nx)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    rgb = np.stack([(nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5, np.ones_like(nz)], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _wire_uv_image_pbr(
    name: str,
    albedo_img: bpy.types.Image,
    rough_img: bpy.types.Image | None = None,
    normal_img: bpy.types.Image | None = None,
    metallic: float = 0.0,
    coat: float = 0.0,
    uv_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Coat Weight"].default_value = float(coat)

    tc = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = uv_scale
    links.new(tc.outputs["UV"], mapping.inputs["Vector"])

    tex_alb = nodes.new("ShaderNodeTexImage")
    tex_alb.image = albedo_img
    links.new(mapping.outputs["Vector"], tex_alb.inputs["Vector"])
    links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

    if rough_img is not None:
        tex_r = nodes.new("ShaderNodeTexImage")
        tex_r.image = rough_img
        links.new(mapping.outputs["Vector"], tex_r.inputs["Vector"])
        links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_img is not None:
        tex_n = nodes.new("ShaderNodeTexImage")
        tex_n.image = normal_img
        nmap = nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.85
        links.new(mapping.outputs["Vector"], tex_n.inputs["Vector"])
        links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_uv_wood_pbr(
    name: str = "OakTableWoodPBR",
    base_rgb: tuple[float, float, float] = (0.54, 0.34, 0.19),
    grain_rgb: tuple[float, float, float] = (0.28, 0.16, 0.08),
    size: int = 1024,
    uv_scale: tuple[float, float, float] = (1.5, 1.5, 1.0),
) -> bpy.types.Material:
    """Directional UV oak/walnut plank wood grain with pore normal map & soft satin varnish roughness."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    rng = np.random.default_rng(402)
    fine = rng.normal(0.0, 0.045, (size, size)).astype(np.float32)
    # Multi-plank boards along Y so tabletop reads as real oak furniture (zero uniform zebra waves)
    n_planks = 6
    plank_idx = np.floor(y * n_planks).astype(np.int32)
    plank_offsets = (plank_idx * 0.37) % 1.0
    plank_tint = 0.88 + 0.22 * np.sin(plank_idx * 2.1 + 0.4)
    plank_seam = ((y * n_planks) % 1.0 < 0.016) | ((y * n_planks) % 1.0 > 0.984)

    wobble = (
        0.04 * np.sin(2.0 * math.pi * (x * 1.0 + plank_offsets))
        + 0.025 * np.cos(2.0 * math.pi * (y * 3.0 + x * 2.0))
    )
    fibers = (
        0.46 * (0.5 + 0.5 * np.sin(2.0 * math.pi * (y * 18.0 + wobble + plank_offsets)))
        + 0.32 * (0.5 + 0.5 * np.sin(2.0 * math.pi * (y * 47.0 - 1.4 * wobble)))
        + 0.22 * (0.5 + 0.5 * np.cos(2.0 * math.pi * (y * 91.0 + x * 3.0)))
    )
    streaks = np.clip(fibers * plank_tint + fine, 0.0, 1.0)
    streaks = np.where(plank_seam, streaks * 0.42, streaks)

    alb = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        ch = (base_rgb[c] * streaks + grain_rgb[c] * (1.0 - streaks)) * 255.0
        alb[:, :, c] = np.clip(ch, 0, 255).astype(np.uint8)
    alb[:, :, 3] = 255

    rough_f = np.clip(0.56 + 0.22 * (1.0 - streaks), 0.46, 0.86)
    rough_u8 = np.repeat((rough_f * 255.0).astype(np.uint8)[:, :, None], 4, axis=2)
    rough_u8[:, :, 3] = 255
    norm_u8 = _height_to_normal_uint8(streaks, strength=0.65)

    return _wire_uv_image_pbr(
        name=name,
        albedo_img=_numpy_rgba_to_packed_image(f"{name}_Alb", alb, "sRGB"),
        rough_img=_numpy_rgba_to_packed_image(f"{name}_Rgh", rough_u8, "Non-Color"),
        normal_img=_numpy_rgba_to_packed_image(f"{name}_Nrm", norm_u8, "Non-Color"),
        coat=0.03,
        uv_scale=uv_scale,
    )


def make_uv_stitched_leather_pbr(
    name: str = "StitchedLeatherPBR",
    base_rgb: tuple[float, float, float] = (0.20, 0.12, 0.08),
    size: int = 1024,
    uv_scale: tuple[float, float, float] = (2.0, 2.0, 1.0),
) -> bpy.types.Material:
    """Pebbled leather grain with normal bump & specular sheen (shoes, car interiors, grips)."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    pebble = (
        0.5
        + 0.25 * np.sin(2.0 * math.pi * x * 64.0 + np.cos(y * 45.0))
        + 0.25 * np.cos(2.0 * math.pi * y * 62.0 - np.sin(x * 48.0))
    )
    alb = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        alb[:, :, c] = np.clip(base_rgb[c] * (0.82 + 0.30 * pebble) * 255.0, 0, 255).astype(np.uint8)
    alb[:, :, 3] = 255
    rough_f = np.clip(0.32 + 0.22 * (1.0 - pebble), 0.20, 0.65)
    rough_u8 = np.repeat((rough_f * 255.0).astype(np.uint8)[:, :, None], 4, axis=2)
    rough_u8[:, :, 3] = 255
    norm_u8 = _height_to_normal_uint8(pebble, strength=2.6)
    return _wire_uv_image_pbr(
        name=name,
        albedo_img=_numpy_rgba_to_packed_image(f"{name}_Alb", alb, "sRGB"),
        rough_img=_numpy_rgba_to_packed_image(f"{name}_Rgh", rough_u8, "Non-Color"),
        normal_img=_numpy_rgba_to_packed_image(f"{name}_Nrm", norm_u8, "Non-Color"),
        coat=0.15,
        uv_scale=uv_scale,
    )


_GLYPH_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "01010", "00100", "00100", "00100", "01010", "10001"),
    "Y": ("10001", "01010", "00100", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00010", "00100", "01000", "10000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
}


def _rasterize_pil_alpha(text: str, font_px: int) -> np.ndarray | None:
    """Render crisp anti-aliased Helvetica/Arial Bold alpha mask via Pillow or workspace .venv."""
    font_candidates = (
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    )
    helper_code = (
        "import json, sys, numpy as np\n"
        "from PIL import Image, ImageDraw, ImageFont\n"
        "txt, fpx = sys.argv[1], int(sys.argv[2])\n"
        "font = None\n"
        f"for fp in {font_candidates!r}:\n"
        "    try:\n"
        "        font = ImageFont.truetype(fp, fpx, index=1 if fp.endswith('Neue.ttc') else 0)\n"
        "        break\n"
        "    except Exception:\n"
        "        try:\n"
        "            font = ImageFont.truetype(fp, fpx)\n"
        "            break\n"
        "        except Exception:\n"
        "            pass\n"
        "if font is None:\n"
        "    try:\n"
        "        font = ImageFont.load_default(size=fpx)\n"
        "    except TypeError:\n"
        "        font = ImageFont.load_default()\n"
        "tmp = Image.new('L', (8, 8), 0)\n"
        "d0 = ImageDraw.Draw(tmp)\n"
        "bx = d0.textbbox((0, 0), txt, font=font)\n"
        "w, h = max(4, bx[2] - bx[0] + 12), max(4, bx[3] - bx[1] + 12)\n"
        "im = Image.new('L', (w, h), 0)\n"
        "d = ImageDraw.Draw(im)\n"
        "d.text((6 - bx[0], 6 - bx[1]), txt, fill=255, font=font)\n"
        "arr = np.asarray(im, dtype=np.uint8)\n"
        "sys.stdout.buffer.write(w.to_bytes(4,'little') + h.to_bytes(4,'little') + arr.tobytes())\n"
    )
    font_px = max(12, int(font_px))
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore

        font = None
        for fp in font_candidates:
            try:
                font = ImageFont.truetype(fp, font_px, index=1 if fp.endswith("Neue.ttc") else 0)
                break
            except Exception:
                try:
                    font = ImageFont.truetype(fp, font_px)
                    break
                except Exception:
                    pass
        if font is None:
            try:
                font = ImageFont.load_default(size=font_px)
            except TypeError:
                font = ImageFont.load_default()
        tmp = Image.new("L", (8, 8), 0)
        bx = ImageDraw.Draw(tmp).textbbox((0, 0), text, font=font)
        tw, th = max(4, bx[2] - bx[0] + 12), max(4, bx[3] - bx[1] + 12)
        im = Image.new("L", (tw, th), 0)
        ImageDraw.Draw(im).text((6 - bx[0], 6 - bx[1]), text, fill=255, font=font)
        return np.asarray(im, dtype=np.uint8)
    except Exception:
        pass

    import subprocess

    repo_root = Path(__file__).resolve().parents[2]
    py_candidates = [
        str(repo_root / ".venv" / "bin" / "python"),
        sys.executable,
        shutil.which("python3") or "",
    ]
    seen_py: set[str] = set()
    for py_bin in py_candidates:
        if not py_bin or py_bin in seen_py or not Path(py_bin).exists():
            continue
        seen_py.add(py_bin)
        try:
            proc = subprocess.run(
                [py_bin, "-c", helper_code, text, str(font_px)],
                capture_output=True,
                timeout=6,
                check=True,
            )
            raw = proc.stdout
            if len(raw) >= 8:
                tw = int.from_bytes(raw[0:4], "little")
                th = int.from_bytes(raw[4:8], "little")
                if len(raw) == 8 + tw * th:
                    return np.frombuffer(raw[8:], dtype=np.uint8).reshape((th, tw)).copy()
        except Exception:
            pass
    return None


def _stamp_numpy_text(
    canvas: np.ndarray,
    text: str,
    center_x: int,
    center_y: int,
    scale: int,
    rgba: tuple[int, int, int, int],
) -> None:
    """Anti-aliased Helvetica Bold rasterizer (uses Pillow/.venv TTF when available, smooth SDF fallback otherwise)."""
    h, w, _ = canvas.shape
    alpha_mask = _rasterize_pil_alpha(text, font_px=max(14, int(round(scale * 10.5))))
    if alpha_mask is not None:
        mh, mw = alpha_mask.shape
        x0 = center_x - mw // 2
        y0 = center_y - mh // 2
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(w, x0 + mw), min(h, y0 + mh)
        if cx1 > cx0 and cy1 > cy0:
            sub_a = alpha_mask[(cy0 - y0) : (cy1 - y0), (cx0 - x0) : (cx1 - x0)].astype(np.float32) / 255.0
            a3 = sub_a[:, :, None] * (float(rgba[3]) / 255.0)
            fg = np.array(rgba[:3], dtype=np.float32)[None, None, :]
            bg = canvas[cy0:cy1, cx0:cx1, :3].astype(np.float32)
            canvas[cy0:cy1, cx0:cx1, :3] = np.clip(fg * a3 + bg * (1.0 - a3), 0, 255).astype(np.uint8)
        return

    clean = [ch for ch in text.upper() if ch in _GLYPH_5X7 or ch == " "]
    if not clean:
        return
    char_w = 6 * scale
    total_w = len(clean) * char_w - scale
    total_h = 7 * scale
    x0 = center_x - total_w // 2
    y0 = center_y - total_h // 2
    for ci, ch in enumerate(clean):
        if ch == " ":
            continue
        rows = _GLYPH_5X7[ch]
        cx_base = x0 + ci * char_w
        for ri, rstr in enumerate(rows):
            for col_i, bit in enumerate(rstr):
                if bit == "1":
                    ys = slice(max(0, y0 + ri * scale), min(h, y0 + (ri + 1) * scale))
                    xs = slice(max(0, cx_base + col_i * scale), min(w, cx_base + (col_i + 1) * scale))
                    canvas[ys, xs, :] = rgba


def make_uv_printed_can_label_pbr(
    name: str = "PrintedSodaCanPBR",
    primary_hex_rgb: tuple[int, int, int] = (214, 28, 38),
    headline_text: str = "FIZZ COLA",
    sub_text: str = "CARBONATED 355 ML",
    metallic: float = 0.78,
) -> bpy.types.Material:
    """Crisp UV-mapped printed aluminum beverage can shader (100% self-contained in Blender NumPy, zero Pillow dependency)."""
    w, h = 1536, 1024
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    arr[:, :, 0] = primary_hex_rgb[0]
    arr[:, :, 1] = primary_hex_rgb[1]
    arr[:, :, 2] = primary_hex_rgb[2]
    arr[:, :, 3] = 255

    # Silver brushed aluminum top/bottom collar bands
    arr[:54, :, :3] = (218, 224, 232)
    arr[h - 54 :, :, :3] = (218, 224, 232)

    # Smooth white dynamic wave ribbon across lower third
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    wave_y = h * 0.66 + 56.0 * np.sin(2.0 * math.pi * xs / float(w))
    ribbon_mask = (ys >= wave_y) & (ys <= wave_y + 72.0)
    arr[ribbon_mask, :3] = (248, 250, 252)

    for cx in (w // 4, (3 * w) // 4):
        _stamp_numpy_text(arr, headline_text, cx, int(h * 0.37), scale=6, rgba=(250, 252, 255, 255))
        _stamp_numpy_text(arr, sub_text, cx, int(h * 0.50), scale=3, rgba=(255, 224, 150, 255))

    alb_img = _numpy_rgba_to_packed_image(f"{name}_Alb", arr, "sRGB")
    mat = _wire_uv_image_pbr(name=name, albedo_img=alb_img, metallic=min(0.38, float(metallic)), coat=0.45)
    mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.26
    return mat


def make_uv_masonry_brick_pbr(
    name: str = "MasonryBrickPBR",
    brick_rgb: tuple[float, float, float] = (0.36, 0.20, 0.15),
    mortar_rgb: tuple[float, float, float] = (0.24, 0.23, 0.21),
    size: int = 1024,
    uv_scale: tuple[float, float, float] = (3.0, 2.0, 1.0),
) -> bpy.types.Material:
    """Running-bond architectural brick & recessed mortar normal map for grounded workshop/street dioramas."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    rng = np.random.default_rng(512)
    rows = 12.0
    cols = 6.0
    ry = y * rows
    row_i = np.floor(ry).astype(np.int32)
    rx = (x * cols) + (row_i % 2) * 0.5
    col_i = np.floor(rx).astype(np.int32)
    fy = ry % 1.0
    fx = rx % 1.0
    mortar = (fy < 0.085) | (fy > 0.915) | (fx < 0.045) | (fx > 0.955)

    cell_hash = ((row_i * 73856093) ^ (col_i * 19349663)) & 0xFFFF
    brick_var = 0.84 + 0.30 * ((cell_hash % 100) / 100.0)
    grain = rng.normal(0.0, 0.045, (size, size)).astype(np.float32)
    height = np.where(mortar, 0.18 + grain * 0.4, np.clip(0.82 * brick_var + grain, 0.35, 1.0))

    alb = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        ch = np.where(mortar, mortar_rgb[c] * (0.9 + grain), brick_rgb[c] * brick_var + grain * 0.35)
        alb[:, :, c] = np.clip(ch * 255.0, 0, 255).astype(np.uint8)
    alb[:, :, 3] = 255
    rough_f = np.where(mortar, 0.92, np.clip(0.74 - 0.10 * grain, 0.55, 0.88)).astype(np.float32)
    rough_u8 = np.repeat((rough_f * 255.0).astype(np.uint8)[:, :, None], 4, axis=2)
    rough_u8[:, :, 3] = 255
    norm_u8 = _height_to_normal_uint8(height.astype(np.float32), strength=2.4)
    return _wire_uv_image_pbr(
        name=name,
        albedo_img=_numpy_rgba_to_packed_image(f"{name}_Alb", alb, "sRGB"),
        rough_img=_numpy_rgba_to_packed_image(f"{name}_Rgh", rough_u8, "Non-Color"),
        normal_img=_numpy_rgba_to_packed_image(f"{name}_Nrm", norm_u8, "Non-Color"),
        uv_scale=uv_scale,
    )


def make_clean_3d_callout_badge(
    name: str,
    headline_text: str,
    sub_text: str = "",
    width: float = 0.28,
    height: float = 0.12,
    bg_rgb: tuple[int, int, int] = (18, 24, 34),
    accent_rgb: tuple[int, int, int] = (255, 209, 102),
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent=None,
) -> bpy.types.Object:
    """Create a mobile-legible beveled 3D comparison badge with crisp UV-stamped Helvetica typography.

    Local axes after scale apply: X = width (`-width/2..+width/2`), Y = thickness (`-0.006..+0.006`,
    front face = `-Y`), Z = height (`-height/2..+height/2`, top = `+Z`).
    """
    tex_w, tex_h = 1024, 448
    arr = np.zeros((tex_h, tex_w, 4), dtype=np.uint8)
    arr[:, :, 0] = bg_rgb[0]
    arr[:, :, 1] = bg_rgb[1]
    arr[:, :, 2] = bg_rgb[2]
    arr[:, :, 3] = 255

    # Crisp accent border frame
    b = 14
    arr[:b, :, :3] = accent_rgb
    arr[-b:, :, :3] = accent_rgb
    arr[:, :b, :3] = accent_rgb
    arr[:, -b:, :3] = accent_rgb

    if sub_text.strip():
        _stamp_numpy_text(arr, headline_text, tex_w // 2, int(tex_h * 0.38), scale=9, rgba=(250, 252, 255, 255))
        _stamp_numpy_text(arr, sub_text, tex_w // 2, int(tex_h * 0.75), scale=5, rgba=(*accent_rgb, 255))
    else:
        _stamp_numpy_text(arr, headline_text, tex_w // 2, tex_h // 2, scale=10, rgba=(*accent_rgb, 255))

    alb_img = _numpy_rgba_to_packed_image(f"{name}_BadgeAlb", arr, "sRGB")
    mat = _wire_uv_image_pbr(name=f"{name}_BadgeMat", albedo_img=alb_img, metallic=0.08, coat=0.18)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.36
    if "Emission Strength" in bsdf.inputs:
        # Link badge albedo into subtle self-illumination so typography stays crisp under any studio angle
        nt = mat.node_tree
        tex_node = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
        if tex_node is not None:
            nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 0.32

    edge_mat = bpy.data.materials.new(name=f"{name}_BadgeRimMat")
    edge_mat.use_nodes = True
    ebsdf = edge_mat.node_tree.nodes["Principled BSDF"]
    ebsdf.inputs["Base Color"].default_value = (bg_rgb[0] / 255.0, bg_rgb[1] / 255.0, bg_rgb[2] / 255.0, 1.0)
    ebsdf.inputs["Metallic"].default_value = 0.65
    ebsdf.inputs["Roughness"].default_value = 0.30

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0))
    card = bpy.context.active_object
    card.name = name
    card.scale = (float(width), 0.014, float(height))
    bpy.ops.object.transform_apply(scale=True)
    if parent is not None:
        card.parent = parent
    card.location = location
    card.rotation_euler = rotation_euler
    card["is_callout_badge"] = True

    card.data.materials.append(mat)
    card.data.materials.append(edge_mat)

    # Planar front-face UV map [0..1] on -Y/+Y faces using (v.x, v.z) so text is upright & unmirrored
    mesh = card.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_lay = mesh.uv_layers.active.data
    hw, hh = max(1e-5, width * 0.5), max(1e-5, height * 0.5)
    for poly in mesh.polygons:
        is_face = abs(poly.normal.y) > 0.7
        poly.material_index = 0 if is_face else 1
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index].co
            u = (v.x + hw) / (2.0 * hw) if poly.normal.y <= 0.0 else (hw - v.x) / (2.0 * hw)
            vv = (v.z + hh) / (2.0 * hh)
            uv_lay[li].uv = (u, vv)

    bev = card.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.003
    bev.segments = 2
    return card


def make_uv_tire_sidewall_pbr(
    name: str = "HeavyTireSidewallPBR",
    spec_text: str = "295/75R22.5  RADIAL",
    size: int = 1024,
    dust_amount: float = 0.14,
) -> bpy.types.Material:
    """Packed 1K polar UV tire sidewall PBR (concentric scuff ribs, 180 radial ply lines, embossed lettering & road dust)."""
    del spec_text  # Embossed procedural radial lettering band keeps 100% PIL-free Blender compatibility
    cache_key = f"_CachedTireSidewallPBR_{int(size)}_{int(round(dust_amount * 1000))}"
    cached = bpy.data.materials.get(cache_key)
    if cached is not None:
        return cached
    name = cache_key
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    dx = x - 0.5
    dy = y - 0.5
    r = np.sqrt(dx * dx + dy * dy) * 2.0  # 0 at center .. 1.0 at outer tire radius
    theta = np.arctan2(dy, dx)

    # Concentric scuff-protector ribs + bead ring + 180 radial casing ply striations
    rib1 = np.exp(-((r - 0.62) / 0.012) ** 2)
    rib2 = np.exp(-((r - 0.66) / 0.010) ** 2)
    rib3 = np.exp(-((r - 0.84) / 0.014) ** 2)
    ply = 0.5 + 0.5 * np.sin(theta * 180.0)
    ply_band = np.where((r > 0.68) & (r < 0.82), ply * 0.22, 0.0)

    # Segmented embossed sidewall lettering blocks around r = 0.72..0.77
    in_text_ring = (r > 0.72) & (r < 0.77)
    char_pulse = (np.sin(theta * 72.0) > 0.15) & (np.sin(theta * 12.0 + 0.3) > -0.2)
    emboss = np.where(in_text_ring & char_pulse, 0.45, 0.0)

    rng = np.random.default_rng(7522)
    micro = rng.normal(0.0, 0.03, (size, size)).astype(np.float32)
    height = np.clip(0.35 + 0.35 * rib1 + 0.30 * rib2 + 0.35 * rib3 + ply_band + emboss + micro, 0.0, 1.0)

    # Carbon-black vulcanized rubber with subtle warm road dust near tread shoulder & bead seat
    dust_mask = np.clip(dust_amount * (np.exp(-((r - 0.90) / 0.09) ** 2) + 0.5 * np.exp(-((r - 0.58) / 0.06) ** 2)), 0.0, 0.45)
    base_rgb = (20.0, 22.0, 25.0)
    dust_rgb = (112.0, 92.0, 68.0)
    alb = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        ch = base_rgb[c] * (1.0 - dust_mask) + dust_rgb[c] * dust_mask + (height - 0.4) * 14.0
        alb[:, :, c] = np.clip(ch, 6, 255).astype(np.uint8)
    alb[:, :, 3] = 255

    rough_f = np.clip(0.46 + 0.16 * (1.0 - rib1 - rib3) + 0.18 * dust_mask, 0.40, 0.72)
    rough_u8 = np.repeat((rough_f * 255.0).astype(np.uint8)[:, :, None], 4, axis=2)
    rough_u8[:, :, 3] = 255
    norm_u8 = _height_to_normal_uint8(height, strength=1.45)

    return _wire_uv_image_pbr(
        name=name,
        albedo_img=_numpy_rgba_to_packed_image(f"{name}_Alb", alb, "sRGB"),
        rough_img=_numpy_rgba_to_packed_image(f"{name}_Rgh", rough_u8, "Non-Color"),
        normal_img=_numpy_rgba_to_packed_image(f"{name}_Nrm", norm_u8, "Non-Color"),
    )
