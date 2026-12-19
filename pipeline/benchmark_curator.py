"""Curate anti-jitter 1080x1920 multi-category Judge benchmark frames from Zack D. Films Shorts."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote_plus

from pipeline.config import CAPTION_STYLE, DRIVE_SHORTS_ROOT, ROOT_DIR

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

FRAMES_DIR = ROOT_DIR / "research" / "frames"
FULLRES_DIR = FRAMES_DIR / "fullres"
SHEET_PATH = FRAMES_DIR / "judge_benchmark_sheet.jpg"
MANIFEST_PATH = FRAMES_DIR / "benchmark_manifest.json"

LEGACY_LOWRES_FILES = (
    "dgt_12.png",
    "dgt_19.png",
    "gax_08.png",
    "knu_18.png",
    "myj_04.png",
)

CURATED_BENCHMARK_SPECS: list[dict] = [
    {
        "filename": "01_dgt_glass_grenade_macro.png",
        "video_id": "D_Gtwf9ISPI",
        "t_win": (2.4, 3.8),
        "category": "Optical Glass & Surface Detail",
        "note": "Settled macro of F-1 grenade inside thick refractive glass cup with crisp metal lever & hand grip",
    },
    {
        "filename": "02_dgt_cup_wall_cutaway.png",
        "video_id": "D_Gtwf9ISPI",
        "t_win": (6.2, 8.8),
        "category": "Mechanical Cross-Section Cutaway",
        "note": "Clean glass cup cutaway holding striker lever in place with clear foreground-background depth",
    },
    {
        "filename": "03_myj_rolligon_truck_hero.png",
        "video_id": "Myjedyp5Iwo",
        "t_win": (1.4, 3.3),
        "category": "Multi-Part Vehicle & Exterior",
        "note": "Settled 3/4 hero shot of vintage steel truck grille, cab, headlights, and wide roller tires",
    },
    {
        "filename": "04_myj_workshop_roller_bag.png",
        "video_id": "Myjedyp5Iwo",
        "t_win": (16.2, 18.2),
        "category": "Grounded Workshop Diorama",
        "note": "Brick mechanical workshop interior with pegboard tools, workbench, and large rubber roller bag",
    },
    {
        "filename": "05_0bz_wall_outlet_room_cutaway.png",
        "video_id": "0BZ1C83I2R4",
        "t_win": (1.3, 4.2),
        "category": "Architectural Cutaway Diorama",
        "note": "Drywall and brick cross-section opening into grounded miniature interior room",
    },
    {
        "filename": "06_0bz_generator_xray_coils.png",
        "video_id": "0BZ1C83I2R4",
        "t_win": (13.5, 17.5),
        "category": "Translucent X-Ray Mechanism",
        "note": "Translucent generator housing revealing internal copper coils, rotor shaft, and current pathways",
    },
    {
        "filename": "07_zuq_radial_engine_hangar.png",
        "video_id": "zUQy8nzZKss",
        "t_win": (0.3, 2.5),
        "category": "Complex Multi-Part Engineering",
        "note": "Sculpted radial/turboprop engine cutaway inside fighter nose cone in lit aircraft hangar",
    },
    {
        "filename": "08_zuq_fighter_hangar_wide.png",
        "video_id": "zUQy8nzZKss",
        "t_win": (3.8, 6.2),
        "category": "Vehicle Scale & Lighting",
        "note": "Full metallic XF-84H fighter aircraft and propeller assembly inside hangar with volumetric lighting",
    },
    {
        "filename": "09_bmv_matchbox_camera_mechanism.png",
        "video_id": "BmVz7QMOg3c",
        "t_win": (20.5, 23.8),
        "category": "Everyday Mechanical Assembly",
        "note": "Crisp multi-part small optical/mechanical device construction and material separation",
    },
    {
        "filename": "10_fxi_1800s_movie_machine_gears.png",
        "video_id": "fXI5GUXXn4I",
        "t_win": (6.8, 8.2),
        "category": "Intricate Gear & Housing Craft",
        "note": "Detailed vintage mechanical viewing machine with distinct metal springs, shafts, and housing plates",
    },
    {
        "filename": "11_knu_tabletop_jars_ladle_macro.png",
        "video_id": "KNUvtyqbqDc",
        "t_win": (1.2, 8.8),
        "category": "Studio Tabletop & PBR Materials",
        "note": "Settled macro of glass jars, stainless ladle/spoon, and sauce/sugar without motion blur or shirt logos",
    },
    {
        "filename": "12_gax_heron_anatomy_surface.png",
        "video_id": "gAxnLDUTPm4",
        "t_win": (8.2, 11.8),
        "category": "Organic & Anatomical Detail",
        "note": "Settled wildlife/anatomical frame showing sculpted feather, beak, and organic shading",
    },
]


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.parent / f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, path)


def _download_1080p_short(video_id: str, out_dir: Path) -> Path:
    """Download native 1080x1920 video-only stream via yt-dlp into ``out_dir``."""
    yt_dlp_bin = shutil.which("yt-dlp") or "/opt/homebrew/bin/yt-dlp"
    url = f"https://www.youtube.com/shorts/{video_id}"
    out_tmpl = str(out_dir / f"{video_id}.%(ext)s")
    primary_fmt = "137/248/270/399/bestvideo[width=1080][height=1920]"
    fallback_fmt = "bestvideo[height=1080]/bestvideo[height>=1080]"
    try:
        subprocess.run(
            [
                yt_dlp_bin,
                "-f",
                primary_fmt,
                "-o",
                out_tmpl,
                "--no-playlist",
                "--quiet",
                url,
            ],
            check=True,
            timeout=120,
        )
    except subprocess.CalledProcessError:
        subprocess.run(
            [
                yt_dlp_bin,
                "-f",
                fallback_fmt,
                "-o",
                out_tmpl,
                "--no-playlist",
                "--quiet",
                url,
            ],
            check=True,
            timeout=120,
        )
    matches = sorted(out_dir.glob(f"{video_id}.*"))
    if not matches:
        raise FileNotFoundError(f"yt-dlp produced no file for {video_id}")
    vid_path = matches[0]

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(vid_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    streams = json.loads(probe.stdout).get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream in downloaded {vid_path}")
    w, h = int(streams[0]["width"]), int(streams[0]["height"])
    if (w, h) != (1080, 1920):
        raise RuntimeError(f"Expected 1080x1920 for {video_id}, got {w}x{h}")
    return vid_path


def _read_png_dimensions(png_path: Path) -> tuple[int, int]:
    """Read (width, height) from a PNG IHDR chunk using pure Python stdlib (Blender-safe)."""
    with png_path.open("rb") as fh:
        header = fh.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG header: {png_path}")
    w, h = struct.unpack(">II", header[16:24])
    return int(w), int(h)


def _hero_gray_crop(png_path: Path) -> Any:
    """Load upper hero crop (y=96..1300, x=60..1020) as float32 grayscale [0, 1]."""
    import numpy as np
    from PIL import Image

    im = Image.open(png_path).convert("L")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr[96:1300, 60:1020]


def select_sharpest_settled_frame(
    video_path: Path,
    t_win: tuple[float, float],
    avoid_timestamps: list[float] | None = None,
    min_spacing_s: float = 2.0,
    sample_fps: float = 12.0,
) -> dict:
    """Extract frames at ``sample_fps`` across ``t_win`` and pick the sharpest, lowest-jitter settled 1080x1920 frame."""
    import numpy as np

    t0, t1 = float(t_win[0]), float(t_win[1])
    avoid = avoid_timestamps or []

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{t0:.3f}",
                "-to",
                f"{t1:.3f}",
                "-i",
                str(video_path),
                "-vf",
                f"fps={sample_fps}",
                str(tmp_dir / "cand_%04d.png"),
            ],
            check=True,
            timeout=90,
        )
        pngs = sorted(tmp_dir.glob("cand_*.png"))
        if len(pngs) < 3:
            raise RuntimeError(f"Too few frames extracted ({len(pngs)}) for {video_path.name} in [{t0}, {t1}]")

        crops = [_hero_gray_crop(p) for p in pngs]
        strict_candidates: list[dict] = []
        relaxed_candidates: list[dict] = []

        for idx in range(1, len(pngs) - 1):
            ts = t0 + (idx / sample_fps)
            if any(abs(ts - prev_t) < min_spacing_s for prev_t in avoid):
                continue

            g = crops[idx]
            luma = float(np.mean(g))
            contrast_std = float(np.std(g))

            center = g[1:-1, 1:-1]
            lap = -4.0 * center + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
            lap_var = float(np.var(lap))

            jitter_prev = float(np.mean(np.abs(g - crops[idx - 1])))
            jitter_next = float(np.mean(np.abs(crops[idx + 1] - g)))
            temporal_jitter = 0.5 * (jitter_prev + jitter_next)

            quality_score = lap_var / ((1.0 + 22.0 * temporal_jitter) ** 1.5)
            rec = {
                "png_path": pngs[idx],
                "timestamp_s": round(ts, 3),
                "laplacian_var": round(lap_var, 6),
                "temporal_jitter": round(temporal_jitter, 5),
                "luma": round(luma, 3),
                "contrast_std": round(contrast_std, 3),
                "quality_score": round(quality_score, 6),
            }
            relaxed_candidates.append(rec)
            if 0.12 <= luma <= 0.85 and contrast_std >= 0.07:
                strict_candidates.append(rec)

        pool = strict_candidates or relaxed_candidates
        if not pool:
            raise RuntimeError(f"No valid settled frames passed luma/contrast/spacing gates in [{t0}, {t1}] for {video_path.name}")

        best = max(pool, key=lambda c: c["quality_score"])
        best_bytes = best["png_path"].read_bytes()
        return {
            **{k: v for k, v in best.items() if k != "png_path"},
            "png_bytes": best_bytes,
            "candidates_evaluated": len(pool),
            "used_relaxed_luma": not bool(strict_candidates),
        }


def _wrap_text(draw: Any, text: str, font: Any, max_w: int, max_lines: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines - 1:
                break
    if cur and len(lines) < max_lines:
        rem = " ".join([cur] + words[sum(len(l.split()) for l in lines) + len(cur.split()):])
        while len(rem) > 4 and draw.textlength(rem, font=font) > max_w:
            rem = rem[:-4].rstrip() + "..."
        lines.append(rem)
    return lines


def _strip_non_bmp(text: str) -> str:
    """Strip supplementary-plane emojis so Pillow TrueType fonts never render missing-glyph tofu boxes."""
    return re.sub(r"\s+", " ", "".join(ch for ch in (text or "") if ord(ch) <= 0xFFFF)).strip()


def build_benchmark_sheet(
    records: list[dict],
    out_jpg: Path = SHEET_PATH,
    frames_dir: Path = FULLRES_DIR,
    cols: int = 4,
    banner_title: str | None = None,
    banner_subtitle: str | None = None,
) -> Path:
    """Compile curated 1080x1920 benchmark frames into a labeled contact sheet (4x3 global or 3x3 per-episode)."""
    from PIL import Image, ImageDraw, ImageFont

    rows = max(1, math.ceil(len(records) / max(1, cols)))
    tile_w = 450
    tile_h = 800
    header_h = 158
    banner_h = 88
    pad = 14
    cell_h = header_h + tile_h

    sheet_w = cols * (tile_w + pad) + pad
    sheet_h = banner_h + rows * (cell_h + pad) + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (10, 14, 20))
    draw = ImageDraw.Draw(sheet)

    font_path = CAPTION_STYLE.get("font_path", "/System/Library/Fonts/Avenir Next.ttc")
    try:
        f_banner = ImageFont.truetype(font_path, 24, index=int(CAPTION_STYLE.get("font_index", 8)))
        f_sub = ImageFont.truetype(font_path, 15, index=0)
        f_title = ImageFont.truetype(font_path, 17, index=int(CAPTION_STYLE.get("font_index", 8)))
        f_body = ImageFont.truetype(font_path, 14, index=0)
    except Exception:
        f_banner = f_sub = f_title = f_body = ImageFont.load_default()

    b_title = _strip_non_bmp(
        banner_title or "ZACK D. FILMS JUDGE BENCHMARK SUITE (ANTI-JITTER 1080x1920, 8 SHORTS / 5 CATEGORIES)"
    )
    b_sub = _strip_non_bmp(
        banner_subtitle
        or (
            "Settled high-sharpness frames selected at 12fps (max Laplacian variance / temporal jitter) - "
            "calibrate 3D craft, cutaways, materials & dioramas."
        )
    )
    draw.rectangle([pad, pad, sheet_w - pad, banner_h - 2], fill=(19, 27, 38), outline=(255, 209, 102), width=2)
    draw.text((pad + 14, pad + 8), b_title[:115], font=f_banner, fill=(255, 209, 102))
    draw.text((pad + 14, pad + 44), b_sub[:145], font=f_sub, fill=(186, 218, 244))

    for idx, rec in enumerate(records):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = banner_h + pad + r * (cell_h + pad)

        draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(20, 27, 37), outline=(60, 78, 98), width=2)
        draw.text((x0 + 10, y0 + 8), f"#{idx + 1:02d} {_strip_non_bmp(rec['category'])[:36]}", font=f_title, fill=(255, 209, 102))

        badge = f"{rec['video_id']} @ {rec['timestamp_s']:.2f}s | {rec['width']}x{rec['height']}"
        draw.text((x0 + 10, y0 + 34), badge, font=f_body, fill=(125, 211, 252))

        metrics_txt = f"Sharp(Lap): {rec['laplacian_var']:.5f} | Jitter: {rec['temporal_jitter']:.4f} | Luma: {rec['luma']:.2f}"
        draw.text((x0 + 10, y0 + 55), metrics_txt, font=f_body, fill=(148, 226, 168))

        note_lines = _wrap_text(draw, _strip_non_bmp(rec["note"]), f_body, tile_w - 20, 3)
        for li, ln in enumerate(note_lines):
            draw.text((x0 + 10, y0 + 80 + li * 21), ln, font=f_body, fill=(236, 241, 247))

        img = Image.open(frames_dir / rec["filename"]).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(img, (x0, y0 + header_h))

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, quality=92)
    return out_jpg


def curate_benchmark_suite(specs: list[dict] = CURATED_BENCHMARK_SPECS) -> dict:
    """Download native 1080x1920 Shorts once per video_id, extract anti-jitter frames, clean legacy frames, and build sheet."""
    FULLRES_DIR.mkdir(parents=True, exist_ok=True)

    for old_name in LEGACY_LOWRES_FILES:
        old_p = FULLRES_DIR / old_name
        if old_p.exists():
            old_p.unlink()

    records: list[dict] = []
    used_timestamps_by_vid: dict[str, list[float]] = {}

    with tempfile.TemporaryDirectory() as td:
        vid_cache_dir = Path(td)
        unique_vids = list(dict.fromkeys(s["video_id"] for s in specs))
        vid_paths = {vid: _download_1080p_short(vid, vid_cache_dir) for vid in unique_vids}

        for spec in specs:
            vid = spec["video_id"]
            avoid = used_timestamps_by_vid.setdefault(vid, [])
            picked = select_sharpest_settled_frame(vid_paths[vid], spec["t_win"], avoid_timestamps=avoid, min_spacing_s=2.0)
            avoid.append(picked["timestamp_s"])

            out_png = FULLRES_DIR / spec["filename"]
            out_png.write_bytes(picked["png_bytes"])
            w, h = _read_png_dimensions(out_png)
            if (w, h) != (1080, 1920):
                raise RuntimeError(f"Saved frame {out_png} has unexpected resolution {w}x{h}")

            records.append(
                {
                    "filename": spec["filename"],
                    "rel_path": f"research/frames/fullres/{spec['filename']}",
                    "video_id": vid,
                    "category": spec["category"],
                    "note": spec["note"],
                    "t_win": list(spec["t_win"]),
                    "width": w,
                    "height": h,
                    "timestamp_s": picked["timestamp_s"],
                    "laplacian_var": picked["laplacian_var"],
                    "temporal_jitter": picked["temporal_jitter"],
                    "luma": picked["luma"],
                    "contrast_std": picked["contrast_std"],
                    "quality_score": picked["quality_score"],
                    "candidates_evaluated": picked["candidates_evaluated"],
                }
            )

    sheet_path = build_benchmark_sheet(records, SHEET_PATH)
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "resolution": "1080x1920",
        "frame_count": len(records),
        "sheet_path": "research/frames/judge_benchmark_sheet.jpg",
        "selection_formula": "laplacian_var / ((1.0 + 22.0 * temporal_jitter) ** 1.5) over y=[96,1300], x=[60,1020] at 12fps",
        "frames": records,
    }
    _atomic_write_json(MANIFEST_PATH, manifest)
    return {
        "frame_count": len(records),
        "sheet_path": str(sheet_path),
        "manifest_path": str(MANIFEST_PATH),
    }


_DOMAIN_SEARCH_HINTS: list[tuple[tuple[str, ...], list[str]]] = [
    (("golf", "ball", "dimple", "dimples", "club", "tee", "baseball", "tennis", "bowling"), ["golf", "ball", "tennis", "bowling", "spin"]),
    (("airflow", "aerodynamic", "aerodynamics", "drag", "boundary", "wake", "wind", "turbulence", "streamline"), ["airplane", "train", "wind", "jet"]),
    (("airplane", "jet", "plane", "wing", "aviation", "cockpit", "runway"), ["airplane", "plane", "jet", "helicopter"]),
    (("train", "rail", "locomotive", "shinkansen", "subway", "track", "kingfisher"), ["train", "subway", "tunnel", "bird"]),
    (("manhole", "sewer", "street", "road", "asphalt", "tire", "wheel", "truck", "axle"), ["manhole", "street", "truck", "car", "road", "wheel"]),
    (("submarine", "ocean", "sea", "water", "pressure", "hull", "implosion", "diving"), ["submarine", "underwater", "ocean", "ship"]),
    (("grenade", "bullet", "gun", "explosive", "blast", "shrapnel", "armor"), ["bullet", "grenade", "kevlar", "explosion"]),
    (("glass", "cup", "jar", "bottle", "mirror", "lens", "window"), ["glass", "window", "bottle", "mirror"]),
    (("anatomy", "human", "body", "bone", "brain", "heart", "skin", "eye", "ear"), ["human body", "skull", "heart", "surgery"]),
    (("food", "sugar", "milk", "meat", "kitchen", "oven", "toaster"), ["food", "toaster", "kitchen", "candy"]),
    (("building", "bridge", "tower", "elevator", "crane", "concrete"), ["elevator", "bridge", "building", "crane"]),
]

_TITLE_STOPWORDS = {
    "a", "an", "and", "the", "of", "in", "on", "at", "to", "for", "with", "why",
    "how", "what", "when", "where", "who", "which", "does", "do", "did", "is",
    "are", "was", "were", "have", "has", "had", "would", "could", "should",
    "actually", "really", "work", "works", "happen", "happens", "make", "makes",
    "this", "that", "these", "those", "your", "you", "they", "them", "from",
}

_GENERIC_MODIFIER_WORDS = {
    "round", "square", "circular", "shaped", "like", "cone", "cones", "tiny",
    "huge", "blunt", "sharp", "flat", "smooth", "rough", "deep", "series",
    "duck", "bill", "constant", "width", "load", "distribution", "entry",
    "portal", "turbulent", "boundary", "layer", "layers", "geometry",
}

_COMPOUND_PART_WORDS = {
    "cover", "covers", "nose", "noses", "hole", "holes", "shield", "shields",
    "head", "heads", "lid", "lids", "bar", "bars", "collar", "collars",
}

_ZONE_LABELS = (
    ("Zone 1: Hook & Hero Reveal", "Opening hook framing, clean subject silhouette, studio staging & lighting"),
    ("Zone 2: Mechanism & Cutaway", "Cross-section / cutaway geometry, multi-part craft & physics clarity"),
    ("Zone 3: Finale & Studio Master", "Resolved composition, tactile PBR roughness/specularity & backdrop depth"),
)


def _content_tokens(text: str) -> list[str]:
    from pipeline.reference_engine import STOPWORDS

    raw = re.findall(r"[a-z0-9]+", (text or "").lower())
    out: list[str] = []
    for tok in raw:
        if len(tok) < 3 or tok in STOPWORDS or tok in _TITLE_STOPWORDS:
            continue
        if tok not in out:
            out.append(tok)
    return out


def _stem_token(tok: str) -> str:
    if len(tok) >= 5 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) >= 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is", "as")):
        return tok[:-1]
    return tok


def extract_episode_theme_queries(script: dict) -> list[str]:
    """Derive 6-10 concise Zack D. Films channel search queries from an episode's topic, title, and beats."""
    from pipeline.reference_engine import extract_subject_queries_from_script

    title = str(script.get("title", "") or "")
    topic = str(script.get("topic", "") or "")
    visual_style = str(script.get("visual_style", "") or "")

    beat_chunks: list[str] = [title, topic, visual_style]
    for beat in script.get("beats", []) or []:
        if not isinstance(beat, dict):
            continue
        vs = beat.get("visual_spec", {}) or {}
        hero_subjs = vs.get("hero_subjects") or []
        if isinstance(hero_subjs, list):
            beat_chunks.extend(str(s) for s in hero_subjs if s)
        beat_chunks.extend(
            [
                str(vs.get("hero_subject", "") or ""),
                str(vs.get("hero_action", "") or ""),
                str(vs.get("setting", "") or ""),
                str(vs.get("physics_or_action", "") or ""),
                str(beat.get("text", "") or ""),
            ]
        )

    all_tokens = _content_tokens(" ".join(beat_chunks))
    raw_title_tokens = _content_tokens(f"{title} {topic}")
    title_nouns = [t for t in raw_title_tokens if t not in _GENERIC_MODIFIER_WORDS and _stem_token(t) not in _GENERIC_MODIFIER_WORDS]
    title_stems_set = {_stem_token(t) for t in raw_title_tokens}
    is_bullet_train = "bullet" in title_stems_set and "train" in title_stems_set

    queries: list[str] = []

    def _add(q: str) -> None:
        cleaned = re.sub(r"\s+", " ", q.strip().lower())
        if not cleaned or len(cleaned) < 3 or cleaned in _GENERIC_MODIFIER_WORDS:
            return
        if is_bullet_train and cleaned == "bullet":
            return
        if cleaned not in queries:
            queries.append(cleaned)

    # 1. Core title bigram + primary standalone concrete head nouns (highest recall on @ZackDFilms/search)
    if len(raw_title_tokens) >= 2:
        _add(f"{_stem_token(raw_title_tokens[0])} {_stem_token(raw_title_tokens[1])}")
        _add(f"{raw_title_tokens[0]} {raw_title_tokens[1]}")
    for tok in title_nouns[:3]:
        st = _stem_token(tok)
        if tok not in _COMPOUND_PART_WORDS and st not in _COMPOUND_PART_WORDS:
            _add(st)

    subject_plans = extract_subject_queries_from_script(script)
    subj_tokens: list[str] = []
    for item in subject_plans[:4]:
        for raw_q in (item.get("queries") or ([item["query"]] if item.get("query") else []))[:1]:
            subj_tokens.extend(t for t in _content_tokens(str(raw_q)) if t not in _GENERIC_MODIFIER_WORDS)

    # 2. Domain/mechanism analogy terms ranked by title & subject overlap so primary domain always leads
    anchor_set = (set(title_nouns) | {_stem_token(t) for t in title_nouns} | set(subj_tokens) | {_stem_token(t) for t in subj_tokens}) - (
        {"bullet"} if is_bullet_train else set()
    )
    title_only_stems = ({_stem_token(t) for t in title_nouns} | set(title_nouns)) - ({"bullet"} if is_bullet_train else set())
    scored_domains: list[tuple[int, int, list[str]]] = []
    for triggers, hints in _DOMAIN_SEARCH_HINTS:
        t_hits = len(title_only_stems.intersection(triggers))
        a_hits = len(anchor_set.intersection(triggers))
        if a_hits > 0:
            scored_domains.append((t_hits, a_hits, hints))
    scored_domains.sort(key=lambda x: (x[0], x[1]), reverse=True)
    for _th, _ah, hints in scored_domains[:2]:
        for h in hints:
            _add(h)

    # 3. Top subject queries mined from visual_spec hero_subjects
    for item in subject_plans[:3]:
        qs = item.get("queries") or ([item["query"]] if item.get("query") else [])
        for raw_q in qs[:1]:
            q_toks = [t for t in _content_tokens(str(raw_q)) if t not in _GENERIC_MODIFIER_WORDS]
            if q_toks:
                _add(" ".join(q_toks[-2:] if len(q_toks) >= 2 else q_toks))

    # 4. Remaining salient content tokens from settings/physics
    for tok in all_tokens:
        if len(queries) >= 12:
            break
        st = _stem_token(tok)
        if st not in _GENERIC_MODIFIER_WORDS and st not in _COMPOUND_PART_WORDS:
            _add(st)

    return queries[:10]


def _score_short_candidate(
    video_id: str,
    title: str,
    url: str,
    view_count: int,
    episode_title: str,
    episode_tokens: set[str],
    title_tokens: set[str],
    episode_is_fiction: bool,
) -> tuple[bool, float, list[str]]:
    """Return (is_valid, relevance_score, matched_keywords) applying style/safety/overlap gates."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id or ""):
        return False, 0.0, []
    if url and "/shorts/" not in url:
        return False, 0.0, []

    cand_low = (title or "").lower()
    if not episode_is_fiction and any(tag in cand_low for tag in ("(fiction)", "(urban legend)", "urban legend)")):
        return False, 0.0, []

    cand_tokens = set(_content_tokens(title))
    if not cand_tokens:
        return False, 0.0, []

    cand_stems = ({_stem_token(t) for t in cand_tokens} | cand_tokens) - _GENERIC_MODIFIER_WORDS
    title_stems = ({_stem_token(t) for t in title_tokens} | title_tokens) - _GENERIC_MODIFIER_WORDS - _COMPOUND_PART_WORDS
    episode_stems = ({_stem_token(t) for t in episode_tokens} | episode_tokens) - _GENERIC_MODIFIER_WORDS - _COMPOUND_PART_WORDS

    if "bullet" in title_stems and "train" in title_stems:
        if "bullet" in cand_stems and "train" not in cand_stems:
            cand_stems = cand_stems - {"bullet"}
        title_stems = title_stems - {"bullet"}
        episode_stems = episode_stems - {"bullet"}

    raw_ep_title_stems = {_stem_token(t) for t in _content_tokens(episode_title)}
    raw_cand_title_stems = {_stem_token(t) for t in cand_tokens}
    if raw_ep_title_stems and len(raw_ep_title_stems) >= 3:
        overlap_ratio = len(raw_cand_title_stems.intersection(raw_ep_title_stems)) / len(raw_ep_title_stems)
        if overlap_ratio >= 0.85:
            return False, 0.0, []
    if episode_title.strip().lower() == (title or "").strip().lower():
        return False, 0.0, []

    exact_hits = sorted(cand_stems.intersection(episode_stems))
    title_hits = sorted(cand_stems.intersection(title_stems))
    prefix_hits: list[str] = []
    for ct in cand_tokens:
        if (
            ct in _GENERIC_MODIFIER_WORDS
            or ct in _COMPOUND_PART_WORDS
            or len(ct) < 4
            or ct in exact_hits
            or _stem_token(ct) in exact_hits
        ):
            continue
        if any(ct[:4] == et[:4] for et in episode_stems if len(et) >= 4):
            prefix_hits.append(ct)

    if not title_hits and not exact_hits and not prefix_hits:
        return False, 0.0, []

    score = 4.0 * len(title_hits) + 2.2 * len(exact_hits) + 1.2 * len(prefix_hits)
    # Mild visual/engineering boost & popularity tie-breaker
    for boost_tok in ("work", "works", "inside", "how", "why", "cut", "pressure", "speed"):
        if boost_tok in cand_low:
            score += 0.35
    if view_count > 0:
        score += min(1.5, math.log10(max(10, view_count)) * 0.18)

    matched = list(dict.fromkeys(title_hits + exact_hits + prefix_hits))
    return True, round(score, 3), matched


def _load_local_zack_catalog() -> list[dict]:
    """Load deduplicated Zack D. Films catalog from Drive Topic_Research and CURATED_BENCHMARK_SPECS."""
    by_id: dict[str, dict] = {}
    tr_dir = DRIVE_SHORTS_ROOT / "03_Research_Library" / "Topic_Research"

    for fname in ("shorts_recent_60.json", "shorts_mid_500.json", "shorts_old_1100.json"):
        p = tr_dir / fname
        if not p.exists():
            continue
        try:
            items = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            vid = str(item.get("id") or "").strip()
            if not vid:
                continue
            url = str(item.get("url") or f"https://www.youtube.com/shorts/{vid}")
            by_id.setdefault(
                vid,
                {
                    "video_id": vid,
                    "title": str(item.get("title") or vid),
                    "url": url,
                    "view_count": int(item.get("view_count") or 0),
                    "match_source": "local_topic_research_catalog",
                    "matched_query": "catalog",
                },
            )

    txt_150 = tr_dir / "channel_shorts_150.txt"
    if txt_150.exists():
        for line in txt_150.read_text(encoding="utf-8").splitlines():
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 2:
                continue
            vid = parts[0]
            title = parts[1]
            try:
                views = int(parts[2]) if len(parts) > 2 else 0
            except ValueError:
                views = 0
            by_id.setdefault(
                vid,
                {
                    "video_id": vid,
                    "title": title,
                    "url": f"https://www.youtube.com/shorts/{vid}",
                    "view_count": views,
                    "match_source": "local_topic_research_catalog",
                    "matched_query": "catalog",
                },
            )

    # Always include verified global 1080p Shorts as final catalog entries
    for spec in CURATED_BENCHMARK_SPECS:
        vid = spec["video_id"]
        if vid not in by_id:
            by_id[vid] = {
                "video_id": vid,
                "title": f"{spec['category']} ({vid})",
                "url": f"https://www.youtube.com/shorts/{vid}",
                "view_count": 1_000_000,
                "match_source": "global_curated_fallback",
                "matched_query": spec["category"],
            }
    return list(by_id.values())


def discover_theme_matched_zack_shorts(script: dict, max_shorts: int = 3) -> list[dict]:
    """Find ranked Zack D. Films Shorts matched to an episode's topic/theme (Live channel search + local catalog)."""
    episode_title = str(script.get("title", "") or "")
    episode_is_fiction = any(tag in episode_title.lower() for tag in ("fiction", "urban legend"))
    queries = extract_episode_theme_queries(script)

    episode_tokens = set(_content_tokens(" ".join(queries + [episode_title, str(script.get("topic", "") or "")])))
    title_tokens = set(_content_tokens(episode_title))

    yt_dlp_bin = shutil.which("yt-dlp") or "/opt/homebrew/bin/yt-dlp"
    candidates_by_id: dict[str, dict] = {}

    # Tier 1: Live YouTube search scoped strictly to @ZackDFilms channel
    for query in queries[:6]:
        search_url = f"https://www.youtube.com/@ZackDFilms/search?query={quote_plus(query)}"
        try:
            proc = subprocess.run(
                [
                    yt_dlp_bin,
                    "--flat-playlist",
                    "--playlist-end",
                    "6",
                    "--dump-json",
                    "--no-warnings",
                    search_url,
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode != 0:
                continue
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except Exception:
                    continue
                vid = str(item.get("id") or "").strip()
                cand_title = str(item.get("title") or "").strip()
                url = str(item.get("url") or item.get("webpage_url") or "")
                views = int(item.get("view_count") or 0)
                ok, score, matched = _score_short_candidate(
                    vid, cand_title, url, views, episode_title, episode_tokens, title_tokens, episode_is_fiction
                )
                if not ok:
                    continue
                prev = candidates_by_id.get(vid)
                if prev is None or score > prev["relevance_score"]:
                    candidates_by_id[vid] = {
                        "video_id": vid,
                        "title": cand_title,
                        "url": url or f"https://www.youtube.com/shorts/{vid}",
                        "view_count": views,
                        "relevance_score": score,
                        "matched_keywords": matched,
                        "match_source": "youtube_channel_search",
                        "matched_query": query,
                    }
        except Exception:
            continue

    # Tier 2 & 3: Augment/fallback from Drive Topic_Research & global curated baseline
    for item in _load_local_zack_catalog():
        vid = item["video_id"]
        ok, score, matched = _score_short_candidate(
            vid,
            item["title"],
            item["url"],
            int(item.get("view_count") or 0),
            episode_title,
            episode_tokens,
            title_tokens,
            episode_is_fiction,
        )
        if not ok:
            continue
        prev = candidates_by_id.get(vid)
        if prev is None or score > prev["relevance_score"]:
            candidates_by_id[vid] = {
                **item,
                "relevance_score": score,
                "matched_keywords": matched,
            }

    ranked = sorted(
        candidates_by_id.values(),
        key=lambda c: (c["relevance_score"], c.get("view_count", 0)),
        reverse=True,
    )
    # Return extra backup candidates so download/stream edge cases on 1 Short never stall curation
    return ranked[: max(max_shorts * 3, 9)]


def _probe_video_duration_s(video_path: Path) -> float:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    return float(probe.stdout.strip())


def extract_settled_zone_frames_from_short(
    video_path: Path,
    video_meta: dict,
    short_rank_idx: int,
    frames_dir: Path,
    zones: int = 3,
) -> list[dict]:
    """Extract 1 anti-jitter 1080x1920 settled frame from each narrative zone of a Zack D. Films Short."""
    dur_s = _probe_video_duration_s(video_path)
    t_start = 0.7 if dur_s > 6.0 else max(0.2, dur_s * 0.1)
    t_end = min(dur_s - 0.5, max(4.0, dur_s - 2.6)) if dur_s > 4.5 else max(t_start + 1.5, dur_s - 0.3)
    span = max(1.5, t_end - t_start)
    zone_len = span / max(1, zones)

    vid = video_meta["video_id"]
    records: list[dict] = []
    used_ts: list[float] = []

    for z_idx in range(zones):
        z0 = t_start + z_idx * zone_len + 0.12
        z1 = min(t_end, t_start + (z_idx + 1) * zone_len - 0.12)
        if z1 - z0 < 0.8:
            z0 = max(t_start, t_start + z_idx * zone_len)
            z1 = min(t_end, z0 + max(1.0, zone_len))

        picked = select_sharpest_settled_frame(
            video_path,
            (z0, z1),
            avoid_timestamps=used_ts,
            min_spacing_s=1.2,
            sample_fps=8.0,
        )
        used_ts.append(picked["timestamp_s"])

        fname = f"bench_{short_rank_idx + 1:02d}_{vid}_z{z_idx + 1}.png"
        out_png = frames_dir / fname
        out_png.write_bytes(picked["png_bytes"])
        w, h = _read_png_dimensions(out_png)
        if (w, h) != (1080, 1920):
            raise RuntimeError(f"Saved frame {out_png} has unexpected resolution {w}x{h}")

        z_label, z_note = _ZONE_LABELS[z_idx] if z_idx < len(_ZONE_LABELS) else (f"Zone {z_idx + 1}", "Settled frame")
        short_title = str(video_meta.get("title") or vid)
        records.append(
            {
                "filename": fname,
                "rel_path": f"build/benchmarks/frames/{fname}",
                "video_id": vid,
                "short_title": short_title,
                "category": f"{z_label}",
                "note": f"[{short_title[:58]}] {z_note}",
                "zone_index": z_idx + 1,
                "t_win": [round(z0, 2), round(z1, 2)],
                "width": w,
                "height": h,
                "timestamp_s": picked["timestamp_s"],
                "laplacian_var": picked["laplacian_var"],
                "temporal_jitter": picked["temporal_jitter"],
                "luma": picked["luma"],
                "contrast_std": picked["contrast_std"],
                "quality_score": picked["quality_score"],
                "candidates_evaluated": picked["candidates_evaluated"],
            }
        )
    return records


def validate_episode_benchmarks(episode_dir: Path) -> dict:
    """Pure-stdlib (Blender-safe) verification that an episode's theme-matched benchmark suite is valid."""
    bench_dir = episode_dir / "build" / "benchmarks"
    sheet_p = bench_dir / "episode_benchmark_sheet.jpg"
    manifest_p = bench_dir / "episode_benchmark_manifest.json"
    frames_dir = bench_dir / "frames"
    script_p = episode_dir / "script.json"

    errors: list[str] = []
    warnings: list[str] = []

    if not sheet_p.exists() or sheet_p.stat().st_size < 10_000:
        errors.append(f"Missing or incomplete per-episode benchmark sheet: {sheet_p}. Run --curate-benchmarks.")
    if not manifest_p.exists():
        errors.append(f"Missing per-episode benchmark manifest: {manifest_p}. Run --curate-benchmarks.")
        return {
            "passed": False,
            "errors": errors,
            "warnings": warnings,
            "frame_count": 0,
            "matched_short_count": 0,
            "sheet_path": str(sheet_p),
            "manifest_path": str(manifest_p),
        }

    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Unparseable benchmark manifest {manifest_p}: {exc}")
        return {
            "passed": False,
            "errors": errors,
            "warnings": warnings,
            "frame_count": 0,
            "matched_short_count": 0,
            "sheet_path": str(sheet_p),
            "manifest_path": str(manifest_p),
        }

    if script_p.exists():
        try:
            script = json.loads(script_p.read_text(encoding="utf-8"))
            expected_title = str(script.get("title") or "").strip()
            manifest_title = str(manifest.get("episode_title") or "").strip()
            if expected_title and manifest_title and expected_title != manifest_title:
                errors.append(
                    f"Stale episode benchmark manifest for '{manifest_title}' != script title '{expected_title}'. Re-run --curate-benchmarks."
                )
        except Exception:
            pass

    matched_shorts = manifest.get("matched_shorts", []) or []
    frames = manifest.get("frames", []) or []
    if len(matched_shorts) < 2:
        errors.append(f"Expected >= 2 theme-matched Zack D. Films Shorts in manifest, found {len(matched_shorts)}")
    if len(frames) < 6:
        errors.append(f"Expected >= 6 anti-jitter 1080x1920 benchmark frames in manifest, found {len(frames)}")

    valid_frames = 0
    for rec in frames:
        fname = str(rec.get("filename") or "")
        fpath = frames_dir / fname
        if not fname or not fpath.exists():
            errors.append(f"Missing benchmark frame listed in manifest: {fpath}")
            continue
        try:
            w, h = _read_png_dimensions(fpath)
            if (w, h) != (1080, 1920):
                errors.append(f"Benchmark frame {fname} has resolution {w}x{h} != 1080x1920")
                continue
            valid_frames += 1
        except Exception as exc:
            errors.append(f"Corrupt PNG benchmark frame {fname}: {exc}")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "frame_count": valid_frames,
        "matched_short_count": len(matched_shorts),
        "sheet_path": str(sheet_p),
        "manifest_path": str(manifest_p),
    }


def curate_episode_benchmark_suite(episode_dir: Path, force: bool = False, max_shorts: int = 3) -> dict:
    """Dynamically discover theme-matched Zack D. Films Shorts for ``episode_dir`` and build a 3x3 1080x1920 sheet."""
    script_p = episode_dir / "script.json"
    if not script_p.exists():
        raise FileNotFoundError(f"Missing script.json in {episode_dir} — generate episode script before curating benchmarks.")

    script = json.loads(script_p.read_text(encoding="utf-8"))
    bench_dir = episode_dir / "build" / "benchmarks"
    frames_dir = bench_dir / "frames"
    sheet_p = bench_dir / "episode_benchmark_sheet.jpg"
    manifest_p = bench_dir / "episode_benchmark_manifest.json"

    if not force:
        existing_check = validate_episode_benchmarks(episode_dir)
        if existing_check.get("passed"):
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            return {
                "cached": True,
                "episode_id": script.get("episode_id", episode_dir.name),
                "matched_short_count": len(manifest.get("matched_shorts", [])),
                "matched_shorts": manifest.get("matched_shorts", []),
                "frame_count": existing_check["frame_count"],
                "sheet_path": str(sheet_p),
                "manifest_path": str(manifest_p),
            }

    queries = extract_episode_theme_queries(script)
    ranked_candidates = discover_theme_matched_zack_shorts(script, max_shorts=max_shorts)
    if not ranked_candidates:
        raise RuntimeError(f"Could not discover any Zack D. Films benchmark candidates for {episode_dir.name}")

    bench_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = bench_dir / f"frames_staging_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    chosen_shorts: list[dict] = []
    all_records: list[dict] = []
    download_errors: list[str] = []

    try:
        with tempfile.TemporaryDirectory() as td:
            vid_cache_dir = Path(td)
            for cand in ranked_candidates:
                if len(chosen_shorts) >= max_shorts:
                    break
                vid = cand["video_id"]
                try:
                    vid_path = _download_1080p_short(vid, vid_cache_dir)
                    recs = extract_settled_zone_frames_from_short(vid_path, cand, len(chosen_shorts), staging_dir, zones=3)
                    chosen_shorts.append(cand)
                    all_records.extend(recs)
                except Exception as exc:
                    download_errors.append(f"{vid}: {exc}")
                    continue

        if not all_records or len(chosen_shorts) < 2:
            raise RuntimeError(
                f"Episode benchmark extraction failed ({len(chosen_shorts)}/{max_shorts} shorts succeeded). Errors: {download_errors}"
            )

        backup_dir = bench_dir / f"frames_old_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        if frames_dir.exists():
            os.replace(frames_dir, backup_dir)
        os.replace(staging_dir, frames_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    ep_title = str(script.get("title") or episode_dir.name)
    shorts_summary = " | ".join(f"{s['video_id']}: {s['title'][:28]}" for s in chosen_shorts)
    build_benchmark_sheet(
        all_records,
        out_jpg=sheet_p,
        frames_dir=frames_dir,
        cols=3,
        banner_title=f"EPISODE THEME BENCHMARK: {ep_title.upper()}",
        banner_subtitle=f"Matched Zack D. Films Shorts ({len(chosen_shorts)}x3 settled 1080x1920 frames) - {shorts_summary}",
    )

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "episode_id": script.get("episode_id", episode_dir.name),
        "episode_title": ep_title,
        "episode_topic": script.get("topic", ""),
        "theme_queries": queries,
        "matched_shorts": chosen_shorts,
        "download_skipped": download_errors,
        "resolution": "1080x1920",
        "frame_count": len(all_records),
        "sheet_path": "build/benchmarks/episode_benchmark_sheet.jpg",
        "baseline_fallback_sheet": "research/frames/judge_benchmark_sheet.jpg",
        "selection_formula": "laplacian_var / ((1.0 + 22.0 * temporal_jitter) ** 1.5) over y=[96,1300], x=[60,1020] at 8fps across 3 narrative zones",
        "frames": all_records,
    }
    _atomic_write_json(manifest_p, manifest)

    return {
        "cached": False,
        "episode_id": manifest["episode_id"],
        "theme_queries": queries,
        "matched_short_count": len(chosen_shorts),
        "matched_shorts": chosen_shorts,
        "frame_count": len(all_records),
        "sheet_path": str(sheet_p),
        "manifest_path": str(manifest_p),
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Curate anti-jitter 1080x1920 Zack D. Films Judge benchmarks.")
    parser.add_argument("--episode-dir", type=Path, default=None, help="Episode directory containing script.json")
    parser.add_argument("--force", action="store_true", help="Rebuild cached benchmarks even if valid")
    parser.add_argument("--global-suite", action="store_true", help="Rebuild global research/frames suite")
    args = parser.parse_args()

    if args.episode_dir is not None and not args.global_suite:
        print(json.dumps(curate_episode_benchmark_suite(args.episode_dir, force=args.force), indent=2))
    else:
        print(json.dumps(curate_benchmark_suite(), indent=2))


if __name__ == "__main__":
    _cli()
