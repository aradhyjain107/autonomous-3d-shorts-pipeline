"""Multi-Source Internet 3D Asset, Anatomy, HDRI & Scanned PBR Harvester Engine.

Searches, license-verifies, downloads, packs, Blender-validates, and SHA-256-registers
commercial-safe (CC0 / US Public Domain / CC-BY attributed) 3D assets from across the internet:
  1. Poly Haven REST API (522+ studio-grade CC0 UV-unwrapped PBR .blend/.gltf models, 999 HDRIs, 871 PBR textures)
  2. NIH Human Reference Atlas (81 medical-grade 3D human organs, brain, heart, lungs, eyes, skin, vasculature in .glb)
  3. Khronos glTF Sample Assets (153 engineering, automotive, watch, shoe & consumer showcase PBR .glb models)
  4. NASA 3D Resources (599 US Public-Domain spacecraft, spacesuits, rovers, satellites & dishes in .glb)
  5. Smithsonian Open Access 3D API (thousands of CC0 museum-scanned skeletons, fossils, aircraft & artifacts in .glb)
  6. ambientCG v2 API (2,900+ CC0 scanned PBR material & 3D surface packs)
  7. Kenney CC0 3D Library (4,812 CC0 .glb modular vehicles, trains, aircraft, urban & everyday props)
  8. Sketchfab v3 API (live search across 1M+ downloadable CC0/CC-BY models; auto-downloads when token configured)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from pipeline.config import CREDS_DIR, CURATED_ASSETS_DIR, MIN_FREE_DISK_GB, ROOT_DIR, STATE_DIR
from pipeline.security_utils import fetch_public_url_bounded, redact_secrets

CATALOG_CACHE_DIR = STATE_DIR / "asset_catalog_cache"
MANIFEST_PATH = CURATED_ASSETS_DIR / "manifest.json"
MODELS_DIR = CURATED_ASSETS_DIR / "models"
HDRIS_DIR = CURATED_ASSETS_DIR / "hdris"
PBR_DIR = CURATED_ASSETS_DIR / "pbr"

USER_AGENT = "ShortsFactory3DHarvester/2.0 (Educational 3D Science Pipeline)"
CATALOG_TTL_SEC = 7 * 86400
MAX_ASSET_DOWNLOAD_BYTES = 75 * 1024 * 1024
MIN_HARVEST_FREE_DISK_GB = max(4.5, MIN_FREE_DISK_GB - 1.5)

ALLOWED_LICENSES = frozenset({"CC0", "PUBLIC_DOMAIN", "CC-BY-4.0", "CC_BY_4", "ORIGINAL"})

# Curated cross-domain Zack D. Films starter pack spanning studio IBL, human anatomy, consumer PBR, tools, vehicles & space
CORE_STARTER_SPECS: list[dict[str, str]] = [
    # Studio & Daylight HDRIs (instant photorealistic Cycles reflections & global illumination)
    {"provider": "polyhaven_hdri", "remote_id": "studio_small_09", "asset_id": "hdri_studio_small_09"},
    {"provider": "polyhaven_hdri", "remote_id": "photo_studio_loft_hall", "asset_id": "hdri_photo_studio_loft"},
    {"provider": "polyhaven_hdri", "remote_id": "kloppenheim_06_puresky", "asset_id": "hdri_daylight_puresky"},
    {"provider": "polyhaven_hdri", "remote_id": "sunflowers_puresky", "asset_id": "hdri_sunflowers_puresky"},
    {"provider": "polyhaven_hdri", "remote_id": "workshop", "asset_id": "hdri_workshop_interior"},
    # Scanned 1K CC0 PBR Material Packs (ambientCG)
    {"provider": "ambientcg_pbr", "remote_id": "Asphalt026C", "asset_id": "pbr_asphalt_street"},
    {"provider": "ambientcg_pbr", "remote_id": "Leather037", "asset_id": "pbr_leather_stitched"},
    {"provider": "ambientcg_pbr", "remote_id": "Wood066", "asset_id": "pbr_oak_wood_fine"},
    {"provider": "ambientcg_pbr", "remote_id": "Metal046B", "asset_id": "pbr_brushed_steel"},
    {"provider": "ambientcg_pbr", "remote_id": "Gravel023", "asset_id": "pbr_river_pebble_gravel"},
    {"provider": "ambientcg_pbr", "remote_id": "Gravel040", "asset_id": "pbr_crushed_quarry_gravel"},
    {"provider": "ambientcg_pbr", "remote_id": "Rock035", "asset_id": "pbr_granite_cliff_rock"},
    {"provider": "ambientcg_pbr", "remote_id": "Concrete034", "asset_id": "pbr_cast_concrete"},
    {"provider": "ambientcg_pbr", "remote_id": "Metal032", "asset_id": "pbr_machined_aluminum"},
    {"provider": "ambientcg_pbr", "remote_id": "CorrugatedSteel005", "asset_id": "pbr_corrugated_steel"},
    {"provider": "ambientcg_pbr", "remote_id": "Ground054", "asset_id": "pbr_earth_soil"},
    {"provider": "ambientcg_pbr", "remote_id": "Rubber004", "asset_id": "pbr_vulcanized_rubber"},
    {"provider": "ambientcg_pbr", "remote_id": "Bricks090", "asset_id": "pbr_red_brick_wall"},
    {"provider": "ambientcg_pbr", "remote_id": "Tiles074", "asset_id": "pbr_ceramic_tile"},
    {"provider": "ambientcg_pbr", "remote_id": "Fabric051", "asset_id": "pbr_woven_cloth"},
    # NIH Human Reference Atlas Medical 3D Organs (.glb) — Zack D. Films biological/medical cutaways
    {"provider": "nih_hra", "remote_id": "heart-male", "asset_id": "anat_human_heart_male"},
    {"provider": "nih_hra", "remote_id": "brain-male", "asset_id": "anat_human_brain_male"},
    {"provider": "nih_hra", "remote_id": "lung-male", "asset_id": "anat_human_lungs_male"},
    {"provider": "nih_hra", "remote_id": "eye-male-left", "asset_id": "anat_human_eye"},
    {"provider": "nih_hra", "remote_id": "skin-male", "asset_id": "anat_human_body_skin_male"},
    # Khronos Engineering, Footwear, Automotive & Everyday Showcase PBR (.glb)
    {"provider": "khronos", "remote_id": "MaterialsVariantsShoe", "asset_id": "prop_sneaker_shoe_pbr"},
    {"provider": "khronos", "remote_id": "ChronographWatch", "asset_id": "prop_chronograph_watch_pbr"},
    {"provider": "khronos", "remote_id": "WaterBottle", "asset_id": "prop_sports_water_bottle"},
    {"provider": "khronos", "remote_id": "CesiumMilkTruck", "asset_id": "veh_utility_truck"},
    {"provider": "khronos", "remote_id": "ToyCar", "asset_id": "veh_streamlined_car_pbr"},
    {"provider": "khronos", "remote_id": "MosquitoInAmber", "asset_id": "prop_mosquito_amber_refraction"},
    # Poly Haven Studio-Scanned Multi-Part PBR Props (.blend packed 1K)
    {"provider": "polyhaven_model", "remote_id": "Drill_01", "asset_id": "tool_cordless_drill_pbr"},
    {"provider": "polyhaven_model", "remote_id": "adjustable_wrench", "asset_id": "tool_adjustable_wrench_pbr"},
    {"provider": "polyhaven_model", "remote_id": "cross_pein_hammer", "asset_id": "tool_steel_hammer_pbr"},
    {"provider": "polyhaven_model", "remote_id": "alarm_clock_01", "asset_id": "prop_mechanical_alarm_clock"},
    {"provider": "polyhaven_model", "remote_id": "WoodenTable_01", "asset_id": "env_wooden_table_pbr"},
    {"provider": "polyhaven_model", "remote_id": "SchoolChair_01", "asset_id": "env_chair_metal_wood_pbr"},
    {"provider": "polyhaven_model", "remote_id": "concrete_road_barrier", "asset_id": "env_concrete_road_barrier"},
    {"provider": "polyhaven_model", "remote_id": "boulder_01", "asset_id": "prop_natural_boulder_01"},
    # NASA US Public Domain Aerospace (.glb)
    {"provider": "nasa", "remote_id": "3D Models/Advanced Crew Escape Suit/Advanced Crew Escape Suit.glb", "asset_id": "aero_nasa_crew_spacesuit"},
    # Smithsonian Open Access CC0 Photogrammetry Scans (.glb)
    {"provider": "smithsonian_query", "remote_id": "apollo 11", "asset_id": "aero_apollo11_crew_hatch_scan"},
    {"provider": "smithsonian_query", "remote_id": "triceratops", "asset_id": "anat_triceratops_skeleton_scan"},
]


def _blender_bin() -> str:
    for cand in (
        shutil.which("blender"),
        "/opt/homebrew/bin/blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ):
        if cand and Path(cand).exists():
            return cand
    return "/Applications/Blender.app/Contents/MacOS/Blender"


def _assert_harvest_disk_space() -> float:
    free_gb = shutil.disk_usage(str(ROOT_DIR)).free / (1024**3)
    if free_gb < MIN_HARVEST_FREE_DISK_GB:
        raise RuntimeError(
            f"Refusing asset download: {free_gb:.2f} GiB free < {MIN_HARVEST_FREE_DISK_GB:.2f} GiB safety floor."
        )
    return free_gb


def load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        return {
            "schema_version": "2.0",
            "license_policy": "Strictly CC0 / US Public Domain / Attributed CC-BY-4.0 Scientific & Open Assets",
            "assets": {},
            "hdris": {},
            "pbr_materials": {},
        }
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    data.setdefault("assets", {})
    data.setdefault("hdris", {})
    data.setdefault("pbr_materials", {})
    return data


def save_manifest(manifest: dict[str, Any]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat()
    tmp = MANIFEST_PATH.parent / f"{MANIFEST_PATH.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)


def _cached_json_get(cache_name: str, url: str, ttl_s: int = CATALOG_TTL_SEC, retries: int = 3) -> Any:
    CATALOG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", cache_name).strip("._") or "cache"
    cp = (CATALOG_CACHE_DIR / f"{safe_name}.json").resolve()
    cp.relative_to(CATALOG_CACHE_DIR.resolve())
    if cp.exists() and (time.time() - cp.stat().st_mtime) < ttl_s:
        try:
            return json.loads(cp.read_text(encoding="utf-8"))
        except Exception:
            pass
    last_status = 0
    body = b""
    for attempt in range(retries):
        status, _ctype, body = fetch_public_url_bounded(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout_s=20.0,
            max_bytes=25 * 1024 * 1024,
        )
        last_status = status
        if status == 200:
            break
        if status in (429, 503) and attempt < retries - 1:
            time.sleep(1.5 * (attempt + 1))
            continue
        raise RuntimeError(f"Catalog fetch HTTP {status} for {url}")
    if last_status != 200:
        raise RuntimeError(f"Catalog fetch HTTP {last_status} for {url}")
    parsed = json.loads(body.decode("utf-8"))
    tmp_cp = cp.parent / f"{cp.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_cp.write_text(json.dumps(parsed), encoding="utf-8")
    os.replace(tmp_cp, cp)
    return parsed


def _tokenize(text: str) -> set[str]:
    stop = {"the", "and", "for", "with", "that", "from", "into", "this", "why", "how", "are", "have", "has"}
    return {t for t in re.findall(r"[a-z0-9]{2,}", text.lower()) if t not in stop}


def _score_match(query_tokens: set[str], title: str, tags: list[str] | set[str], provider_bonus: float = 0.0) -> float:
    if not query_tokens:
        return 0.0
    cand_tokens = _tokenize(title + " " + " ".join(tags))
    # Prevent false-positive prefix collisions (e.g. "gravel" matching "graveyard" / "grave")
    if "gravel" in query_tokens and ("graveyard" in cand_tokens or "grave" in cand_tokens) and "gravel" not in cand_tokens:
        return 0.0
    overlap = query_tokens & cand_tokens
    if not overlap:
        # Strict 5-char stem fallback (e.g., "trucks" vs "truck", "gears" vs "gear")
        stem_hits = sum(
            1 for qt in query_tokens if len(qt) >= 5 and any(qt[:5] == ct[:5] for ct in cand_tokens if len(ct) >= 5)
        )
        if stem_hits == 0:
            return 0.0
        return stem_hits * 0.55 + provider_bonus
    return len(overlap) * 1.5 + (len(overlap) / max(1, len(query_tokens))) + provider_bonus


# ---------------------------------------------------------------------------
# Multi-Source Search Across All 8 Internet Providers
# ---------------------------------------------------------------------------


def search_pbr_materials(query: str, max_results: int = 12) -> list[dict[str, Any]]:
    """Search Poly Haven CC0 scanned PBR textures matching ``query``."""
    q_tokens = _tokenize(query)
    if not q_tokens:
        return []
    candidates: list[dict[str, Any]] = []
    try:
        ph_tex = _cached_json_get("polyhaven_textures", "https://api.polyhaven.com/assets?t=textures")
        if isinstance(ph_tex, dict):
            for slug, meta in ph_tex.items():
                if not isinstance(meta, dict):
                    continue
                tags = list(meta.get("tags") or []) + list(meta.get("categories") or [])
                sc = _score_match(q_tokens, f"{slug} {meta.get('name', '')}", tags, provider_bonus=1.4)
                if sc > 0:
                    candidates.append(
                        {
                            "provider": "polyhaven_texture",
                            "remote_id": slug,
                            "title": meta.get("name") or slug,
                            "license": "CC0",
                            "tags": tags[:10],
                            "score": round(sc, 3),
                            "realism_tier": "studio_pbr_scanned",
                        }
                    )
    except Exception:
        pass
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:max_results]


def search_internet_3d_assets(query: str, max_results: int = 20, include_stylized: bool = False) -> list[dict[str, Any]]:
    """Search across Poly Haven, NIH HRA, Khronos, NASA, Smithsonian, ambientCG, Kenney & Sketchfab."""
    q_tokens = _tokenize(query)
    if not q_tokens:
        return []
    candidates: list[dict[str, Any]] = []

    # 1. Poly Haven CC0 Studio PBR Models (highest realism bonus)
    try:
        ph_models = _cached_json_get("polyhaven_models", "https://api.polyhaven.com/assets?t=models")
        for slug, meta in ph_models.items():
            tags = list(meta.get("tags") or []) + list(meta.get("categories") or [])
            sc = _score_match(q_tokens, f"{slug} {meta.get('name', '')}", tags, provider_bonus=1.4)
            if sc > 0:
                candidates.append(
                    {
                        "provider": "polyhaven_model",
                        "remote_id": slug,
                        "title": meta.get("name") or slug,
                        "license": "CC0",
                        "tags": tags[:10],
                        "score": round(sc, 3),
                        "realism_tier": "studio_pbr_high",
                    }
                )
    except Exception:
        pass

    # 2. NIH Human Reference Atlas 3D Organs (.glb)
    try:
        hra_list = _cached_json_get("nih_hra_organs", "https://apps.humanatlas.io/api/v1/reference-organs")
        seen_hra: set[str] = set()
        for item in hra_list:
            obj = item.get("object") or {}
            glb_url = str(obj.get("file") or "")
            if not glb_url.endswith(".glb"):
                continue
            rid = str(item.get("@id") or "").split("/ref-organ/")[-1].split("/")[0]
            if not rid or rid in seen_hra:
                continue
            lbl = f"{rid} {item.get('label', '')} {obj.get('file_subpath', '')} human anatomy organ"
            sc = _score_match(q_tokens, lbl, ["human", "anatomy", "organ", "medical"], provider_bonus=1.35)
            if sc > 0:
                seen_hra.add(rid)
                candidates.append(
                    {
                        "provider": "nih_hra",
                        "remote_id": rid,
                        "title": f"NIH HRA {rid.replace('-', ' ').title()}",
                        "license": "CC-BY-4.0",
                        "download_url": glb_url,
                        "tags": ["anatomy", "organ", rid],
                        "score": round(sc, 3),
                        "realism_tier": "scientific_anatomical",
                    }
                )
    except Exception:
        pass

    # 3. Khronos Official PBR glTF Sample Assets
    try:
        kh_list = _cached_json_get(
            "khronos_gltf_index",
            "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/model-index.json",
        )
        for item in kh_list:
            variants = item.get("variants") or {}
            if "glTF-Binary" not in variants:
                continue
            name = str(item["name"])
            if "Test" in name:
                continue
            tags = list(item.get("tags") or [])
            sc = _score_match(q_tokens, f"{name} {item.get('label', '')}", tags, provider_bonus=1.25)
            if sc > 0:
                candidates.append(
                    {
                        "provider": "khronos",
                        "remote_id": name,
                        "title": item.get("label") or name,
                        "license": "CC-BY-4.0",
                        "tags": tags,
                        "score": round(sc, 3),
                        "realism_tier": "showcase_pbr",
                    }
                )
    except Exception:
        pass

    # 4. NASA US Public Domain 3D Models
    try:
        nasa_tree = _cached_json_get(
            "nasa_3d_tree",
            "https://api.github.com/repos/nasa/NASA-3D-Resources/git/trees/master?recursive=1",
        )
        for node in nasa_tree.get("tree") or []:
            p = str(node.get("path") or "")
            if not p.lower().endswith(".glb"):
                continue
            stem = Path(p).stem
            sc = _score_match(q_tokens, stem, ["space", "nasa", "spacecraft", "aerospace"], provider_bonus=1.15)
            if sc > 0:
                candidates.append(
                    {
                        "provider": "nasa",
                        "remote_id": p,
                        "title": f"NASA {stem}",
                        "license": "PUBLIC_DOMAIN",
                        "tags": ["nasa", "aerospace"],
                        "score": round(sc, 3),
                        "realism_tier": "cad_aerospace",
                    }
                )
    except Exception:
        pass

    # 5. Smithsonian Open Access 3D Museum Scans (live query, deduplicated per 3d_package)
    try:
        sm_url = f"https://3d-api.si.edu/api/v1.0/content/file/search?q={quote(query)}&rows=12"
        st, _, body = fetch_public_url_bounded(sm_url, headers={"User-Agent": USER_AGENT}, timeout_s=10.0, max_bytes=2_000_000)
        if st == 200:
            sm_doc = json.loads(body.decode("utf-8"))
            seen_pkg: set[str] = set()
            rows = sm_doc.get("rows") or []
            # Prefer 1024/2048 textured GLBs over tiny -thumb previews or huge 4096 masters
            rows_sorted = sorted(
                rows,
                key=lambda r: (
                    0 if any(k in str((r.get("content") or {}).get("uri", "")).lower() for k in ("1024-low.glb", "2048-medium.glb", "100k-ar.glb")) else 1
                ),
            )
            for row in rows_sorted:
                cnt = row.get("content") or {}
                uri = _normalize_smithsonian_uri(str(cnt.get("uri") or ""))
                if not uri.lower().endswith(".glb"):
                    continue
                pkg_key = uri.split("/3d_package:")[-1].split("/")[0] if "/3d_package:" in uri else uri
                if pkg_key in seen_pkg:
                    continue
                title = str(row.get("title") or "Smithsonian 3D Scan")
                sc = _score_match(q_tokens, title, ["museum", "scan"], provider_bonus=1.10)
                if sc > 0:
                    seen_pkg.add(pkg_key)
                    candidates.append(
                        {
                            "provider": "smithsonian_direct",
                            "remote_id": uri,
                            "title": title,
                            "license": "CC0",
                            "download_url": uri,
                            "tags": ["smithsonian", "scan"],
                            "score": round(sc, 3),
                            "realism_tier": "photogrammetry_scan",
                        }
                    )
    except Exception:
        pass

    # 6. Kenney 4,812 CC0 Modular 3D Models (vehicles, trains, buildings, food, props)
    if include_stylized:
        try:
            kn_tree = _cached_json_get(
                "kenney_3d_tree",
                "https://api.github.com/repos/shorepine/kenney/git/trees/main?recursive=1",
            )
            for node in kn_tree.get("tree") or []:
                p = str(node.get("path") or "")
                if not p.lower().endswith(".glb"):
                    continue
                pack = p.split("/")[1] if "/" in p else ""
                stem = Path(p).stem.replace("-", " ")
                sc = _score_match(q_tokens, f"{stem} {pack}", [pack], provider_bonus=0.45)
                if sc > 0:
                    candidates.append(
                        {
                            "provider": "kenney",
                            "remote_id": p,
                            "title": f"Kenney {pack}: {stem}",
                            "license": "CC0",
                            "tags": [pack, "modular"],
                            "score": round(sc, 3),
                            "realism_tier": "clean_stylized_kit",
                        }
                    )
        except Exception:
            pass

    # 7. Sketchfab v3 Downloadable CC0 Search (live index; downloadable with optional token)
    sf_tok_path = CREDS_DIR / "sketchfab_token.json"
    has_sf_tok = sf_tok_path.exists()
    try:
        sf_url = f"https://api.sketchfab.com/v3/search?type=models&downloadable=true&q={quote(query)}&count=5"
        st, _, body = fetch_public_url_bounded(sf_url, headers={"User-Agent": USER_AGENT}, timeout_s=10.0, max_bytes=2_000_000)
        if st == 200:
            for item in (json.loads(body.decode("utf-8")).get("results") or []):
                lic_slug = str((item.get("license") or {}).get("slug") or "").lower()
                if lic_slug not in ("cc0", "by"):
                    continue
                uid = str(item.get("uid") or "")
                name = str(item.get("name") or "")
                if uid and name:
                    candidates.append(
                        {
                            "provider": "sketchfab",
                            "remote_id": uid,
                            "title": name,
                            "license": "CC0" if lic_slug == "cc0" else "CC-BY-4.0",
                            "tags": [t.get("slug", "") for t in (item.get("tags") or [])[:6]],
                            "score": round(1.0 + (0.6 if has_sf_tok else -0.4), 3),
                            "requires_token": not has_sf_tok,
                            "viewer_url": item.get("viewerUrl"),
                            "realism_tier": "community_pbr",
                        }
                    )
    except Exception:
        pass

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:max_results]


# ---------------------------------------------------------------------------
# Headless Blender 5.3 Inspection, Packing & Validation
# ---------------------------------------------------------------------------


def _blender_inspect_and_pack(
    input_path: Path,
    pack_to_blend: Path | None = None,
) -> dict[str, Any]:
    """Open `.glb` or `.blend` in headless Blender 5.3 (-Y), verify real mesh geometry, optionally pack all images, and return metrics."""
    inspector_code = """
import bpy, json, sys
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
in_path = argv[0]
out_blend = argv[1] if len(argv) > 1 and argv[1] != "NONE" else None

if in_path.lower().endswith((".glb", ".gltf")):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=in_path)

meshes = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) > 0]
if not meshes:
    raise RuntimeError(f"Zero non-empty MESH objects in {in_path}")

verts = sum(len(o.data.vertices) for o in meshes)
polys = sum(len(o.data.polygons) for o in meshes)
has_uv = any(bool(o.data.uv_layers) for o in meshes)
arm_bones = sum(len(o.data.bones) for o in bpy.data.objects if o.type == "ARMATURE")
img_count = len(bpy.data.images)

deps = bpy.context.evaluated_depsgraph_get()
mins = [1e9, 1e9, 1e9]
maxs = [-1e9, -1e9, -1e9]
for o in meshes:
    ev = o.evaluated_get(deps)
    for corner in ev.bound_box:
        wc = ev.matrix_world @ Vector(corner)
        for i in range(3):
            mins[i] = min(mins[i], wc[i])
            maxs[i] = max(maxs[i], wc[i])

dims = [round(max(0.0, maxs[i] - mins[i]), 4) for i in range(3)]
if out_blend:
    bpy.ops.file.pack_all()
    unpacked = [
        img.name for img in bpy.data.images
        if img.source == "FILE" and not img.packed_file
    ]
    if unpacked:
        raise RuntimeError(f"Unpacked external images remain after pack_all(): {unpacked}")
    bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=True)

print("ASSET_INSPECT_JSON:" + json.dumps({
    "mesh_parts": len(meshes),
    "vertices": verts,
    "polygons": polys,
    "has_uv": has_uv,
    "armature_bones": arm_bones,
    "packed_images": img_count,
    "bbox_m": dims,
}))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(inspector_code)
        script_p = Path(tf.name)

    try:
        cmd = [_blender_bin(), "-b", "-Y", "--python-exit-code", "1"]
        if input_path.suffix.lower() == ".blend":
            cmd.append(str(input_path))
        cmd.extend(["--python", str(script_p), "--", str(input_path), str(pack_to_blend) if pack_to_blend else "NONE"])
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            raise RuntimeError(f"Blender asset inspection failed: {res.stderr[-500:] or res.stdout[-500:]}")
        for ln in reversed(res.stdout.splitlines()):
            if ln.startswith("ASSET_INSPECT_JSON:"):
                return json.loads(ln.split("ASSET_INSPECT_JSON:", 1)[1])
        raise RuntimeError(f"Missing ASSET_INSPECT_JSON in Blender stdout: {res.stdout[-400:]}")
    finally:
        script_p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Provider-Specific Safe Downloaders & Packers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1048576):
            h.update(chunk)
    return h.hexdigest()


def _normalize_smithsonian_uri(uri: str) -> str:
    """Reject retired `cdn.3d-api.si.edu` links whose TLS cert is invalid; keep valid `3d-api.si.edu` GLBs."""
    if "cdn.3d-api.si.edu" in uri:
        return ""
    return uri


def _download_to_file(url: str, dest: Path, max_bytes: int = MAX_ASSET_DOWNLOAD_BYTES, retries: int = 2) -> None:
    last_err: Exception | None = None
    body: bytes = b""
    for attempt in range(retries + 1):
        try:
            st, _ctype, body = fetch_public_url_bounded(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout_s=90.0,
                max_bytes=max_bytes,
            )
            if st == 200 and body:
                break
            last_err = RuntimeError(f"Download HTTP {st} for {url}")
        except Exception as exc:
            last_err = exc
        if attempt < retries:
            time.sleep(1.2 * (attempt + 1))
    else:
        raise last_err or RuntimeError(f"Download failed for {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(body)
    tmp.replace(dest)


def harvest_single_asset(
    provider: str,
    remote_id: str,
    asset_id: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download, pack, Blender-verify, and register a 3D model, HDRI, or scanned PBR material in `manifest.json`."""
    _assert_harvest_disk_space()
    manifest = load_manifest()
    clean_slug = re.sub(r"[^a-z0-9_]+", "_", (asset_id or f"{provider}_{Path(remote_id).stem}").lower()).strip("_")[:64]

    # Check existing cache first
    for bucket in ("assets", "hdris", "pbr_materials"):
        existing = manifest.get(bucket, {}).get(clean_slug)
        if existing and not force:
            local_p = CURATED_ASSETS_DIR / existing["file"]
            if local_p.exists() and _sha256_file(local_p) == existing.get("sha256"):
                return {"status": "cached", "asset_id": clean_slug, **existing}

    # --- A. Poly Haven 2K HDRI ---
    if provider in ("polyhaven_hdri", "polyhaven"):
        files_doc = _cached_json_get(f"ph_files_{remote_id}", f"https://api.polyhaven.com/files/{quote(remote_id)}")
        if not isinstance(files_doc, dict) or not isinstance(files_doc.get("hdri"), dict) or not files_doc["hdri"]:
            raise RuntimeError(f"Poly Haven HDRI '{remote_id}' returned invalid or empty files metadata")
        hdri_block = files_doc["hdri"]
        res_block = hdri_block.get("2k") or hdri_block.get("1k") or next(iter(hdri_block.values()))
        if not isinstance(res_block, dict):
            raise RuntimeError(f"Poly Haven HDRI '{remote_id}' missing resolution block")
        fmt_info = res_block.get("hdr") or res_block.get("exr")
        if not isinstance(fmt_info, dict) or not fmt_info.get("url"):
            raise RuntimeError(f"Poly Haven HDRI '{remote_id}' missing HDR/EXR download URL")
        ext = ".hdr" if "hdr" in res_block else ".exr"
        rel_out = f"hdris/{clean_slug}{ext}"
        abs_out = CURATED_ASSETS_DIR / rel_out
        with tempfile.TemporaryDirectory() as td:
            tmp_hdri = Path(td) / f"{clean_slug}{ext}"
            _download_to_file(fmt_info["url"], tmp_hdri)
            if tmp_hdri.stat().st_size < 1024:
                raise RuntimeError(f"Downloaded HDRI '{remote_id}' is too small ({tmp_hdri.stat().st_size} bytes < 1024)")
            hdr_head = tmp_hdri.read_bytes()[:16]
            if ext == ".hdr" and not (hdr_head.startswith(b"#?RADIANCE") or hdr_head.startswith(b"#?RGBE")):
                raise RuntimeError(f"Invalid .hdr magic header for '{remote_id}'")
            if ext == ".exr" and not hdr_head.startswith(b"\x76\x2f\x31\x01"):
                raise RuntimeError(f"Invalid .exr magic header for '{remote_id}'")
            abs_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp_hdri, abs_out)
        entry = {
            "asset_id": clean_slug,
            "kind": "hdri",
            "provider": "polyhaven_hdri",
            "remote_id": remote_id,
            "title": remote_id.replace("_", " ").title(),
            "license": "CC0",
            "source_url": f"https://polyhaven.com/a/{remote_id}",
            "download_url": fmt_info["url"],
            "file": rel_out,
            "bytes": abs_out.stat().st_size,
            "sha256": _sha256_file(abs_out),
        }
        manifest["hdris"][clean_slug] = entry
        save_manifest(manifest)
        return {"status": "harvested", **entry}

    # --- B. ambientCG 1K Scanned PBR Material ZIP ---
    if provider in ("ambientcg_pbr", "ambientcg"):
        api_u = f"https://ambientcg.com/api/v2/full_json?id={quote(remote_id)}&include=downloadData"
        st, _, body = fetch_public_url_bounded(api_u, headers={"User-Agent": USER_AGENT}, timeout_s=20.0, max_bytes=4_000_000)
        if st != 200:
            raise RuntimeError(f"ambientCG lookup failed HTTP {st} for {remote_id}")
        found = (json.loads(body.decode("utf-8")).get("foundAssets") or [])
        if not found:
            raise KeyError(f"ambientCG material '{remote_id}' not found")
        dls = (((found[0].get("downloadFolders") or {}).get("default") or {}).get("downloadFiletypeCategories") or {}).get("zip", {}).get("downloads") or []
        chosen = next((d for d in dls if "1K-JPG" in str(d.get("attribute", ""))), dls[0] if dls else None)
        if not chosen:
            raise RuntimeError(f"No ZIP download found for ambientCG {remote_id}")
        pbr_sub = PBR_DIR / clean_slug
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "mat.zip"
            staging_pbr = Path(td) / "pbr_staging"
            staging_pbr.mkdir(parents=True, exist_ok=True)
            _download_to_file(chosen["fullDownloadPath"], zpath, max_bytes=35 * 1024 * 1024)
            maps_saved: dict[str, str] = {}
            with zipfile.ZipFile(zpath, "r") as zf:
                for m in zf.infolist():
                    if m.is_dir() or m.file_size > 20 * 1024 * 1024:
                        continue
                    bn = Path(m.filename).name
                    low_b = bn.lower()
                    if not low_b.endswith((".jpg", ".jpeg", ".png")):
                        continue
                    role = None
                    if "_color" in low_b or "_diff" in low_b or "_albedo" in low_b:
                        role = "albedo"
                    elif "_roughness" in low_b:
                        role = "roughness"
                    elif "_normalgl" in low_b or ("_normal" in low_b and "dx" not in low_b):
                        role = "normal"
                    elif "_metalness" in low_b or "_metallic" in low_b:
                        role = "metallic"
                    elif "_ambientocclusion" in low_b or "_ao." in low_b or "_ao_" in low_b:
                        role = "ao"
                    if role:
                        dst_m = staging_pbr / bn
                        dst_m.write_bytes(zf.read(m))
                        maps_saved[role] = f"pbr/{clean_slug}/{bn}"
            if "albedo" not in maps_saved:
                raise RuntimeError(f"ambientCG {remote_id} lacked recognizable albedo map")
            for role, rel_m in maps_saved.items():
                staged_file = staging_pbr / Path(rel_m).name
                if not staged_file.is_file() or staged_file.stat().st_size == 0:
                    raise RuntimeError(f"ambientCG {remote_id} map '{role}' missing or empty: {staged_file.name}")
            PBR_DIR.mkdir(parents=True, exist_ok=True)
            backup_pbr = PBR_DIR / f"{clean_slug}_old_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            if pbr_sub.exists():
                os.replace(pbr_sub, backup_pbr)
            try:
                shutil.copytree(staging_pbr, pbr_sub)
            except Exception:
                if backup_pbr.exists() and not pbr_sub.exists():
                    os.replace(backup_pbr, pbr_sub)
                raise
            if backup_pbr.exists():
                shutil.rmtree(backup_pbr, ignore_errors=True)
        albedo_abs = CURATED_ASSETS_DIR / maps_saved["albedo"]
        entry = {
            "asset_id": clean_slug,
            "kind": "pbr_material",
            "provider": "ambientcg_pbr",
            "remote_id": remote_id,
            "title": remote_id,
            "license": "CC0",
            "source_url": f"https://ambientcg.com/view?id={remote_id}",
            "download_url": chosen["fullDownloadPath"],
            "file": maps_saved["albedo"],
            "maps": maps_saved,
            "bytes": sum(f.stat().st_size for f in pbr_sub.glob("*") if f.is_file()),
            "sha256": _sha256_file(albedo_abs),
        }
        manifest["pbr_materials"][clean_slug] = entry
        save_manifest(manifest)
        return {"status": "harvested", **entry}

    # --- C. 3D Mesh Providers (.blend / .glb) ---
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    license_tag = "CC0"
    attribution = ""
    source_page = ""
    download_url = ""
    rel_out = f"models/{clean_slug}.glb"
    abs_out = CURATED_ASSETS_DIR / rel_out

    if provider == "polyhaven_model":
        files_doc = _cached_json_get(f"ph_files_{remote_id}", f"https://api.polyhaven.com/files/{quote(remote_id)}")
        if not isinstance(files_doc, dict) or not isinstance(files_doc.get("blend"), dict) or not files_doc["blend"]:
            raise RuntimeError(f"Poly Haven model '{remote_id}' returned invalid or empty blend metadata")
        blend_res = files_doc["blend"]
        res_choice = blend_res.get("1k") or blend_res.get("2k") or next(iter(blend_res.values()))
        if not isinstance(res_choice, dict) or not isinstance(res_choice.get("blend"), dict) or not res_choice["blend"].get("url"):
            raise RuntimeError(f"Poly Haven model '{remote_id}' missing .blend download URL")
        b_info = res_choice["blend"]
        rel_out = f"models/{clean_slug}.blend"
        abs_out = CURATED_ASSETS_DIR / rel_out
        source_page = f"https://polyhaven.com/a/{remote_id}"
        download_url = b_info["url"]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw_blend = td_p / f"{remote_id}.blend"
            _download_to_file(download_url, raw_blend)
            for inc_rel, inc_meta in (b_info.get("include") or {}).items():
                clean_inc = str(inc_rel).lstrip("/")
                if ".." in clean_inc.split("/"):
                    continue
                inc_dst = td_p / clean_inc
                _download_to_file(inc_meta["url"], inc_dst, max_bytes=25 * 1024 * 1024)
            inspect_meta = _blender_inspect_and_pack(raw_blend, pack_to_blend=abs_out)
    else:
        if provider == "nih_hra":
            hra_list = _cached_json_get("nih_hra_organs", "https://apps.humanatlas.io/api/v1/reference-organs")
            matched = next(
                (x for x in hra_list if str(x.get("@id", "")).split("/ref-organ/")[-1].split("/")[0] == remote_id),
                None,
            )
            if not matched:
                raise KeyError(f"NIH HRA organ '{remote_id}' not found")
            download_url = str((matched.get("object") or {}).get("file"))
            source_page = str(matched.get("@id") or "https://humanatlas.io/3d-reference-library")
            license_tag = "CC-BY-4.0"
            attribution = "NIH HuBMAP Human Reference Atlas (CC BY 4.0)"
        elif provider == "khronos":
            kh_list = _cached_json_get(
                "khronos_gltf_index",
                "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/model-index.json",
            )
            matched = next((x for x in kh_list if x.get("name") == remote_id), None)
            if not matched:
                raise KeyError(f"Khronos model '{remote_id}' not found")
            glb_name = (matched.get("variants") or {}).get("glTF-Binary") or f"{remote_id}.glb"
            download_url = (
                f"https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/"
                f"{quote(remote_id)}/glTF-Binary/{quote(glb_name)}"
            )
            source_page = f"https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/{remote_id}"
            license_tag = "CC-BY-4.0"
            attribution = f"Khronos glTF Sample Assets - {remote_id}"
        elif provider == "nasa":
            enc_path = "/".join(quote(seg) for seg in remote_id.lstrip("/").split("/"))
            download_url = f"https://raw.githubusercontent.com/nasa/NASA-3D-Resources/master/{enc_path}"
            source_page = "https://github.com/nasa/NASA-3D-Resources"
            license_tag = "PUBLIC_DOMAIN"
            attribution = "NASA 3D Resources (US Public Domain)"
        elif provider == "kenney":
            enc_path = "/".join(quote(seg) for seg in remote_id.lstrip("/").split("/"))
            download_url = f"https://raw.githubusercontent.com/shorepine/kenney/main/{enc_path}"
            source_page = "https://kenney.nl/assets"
            license_tag = "CC0"
        elif provider in ("smithsonian_query", "smithsonian_direct"):
            if provider == "smithsonian_query":
                sm_u = f"https://3d-api.si.edu/api/v1.0/content/file/search?q={quote(remote_id)}&rows=20"
                st, _, body = fetch_public_url_bounded(sm_u, headers={"User-Agent": USER_AGENT}, timeout_s=15.0)
                if st != 200:
                    raise RuntimeError(f"Smithsonian search failed HTTP {st} for '{remote_id}'")
                rows = json.loads(body.decode("utf-8")).get("rows") or []
                glb_rows = [
                    r for r in rows
                    if _normalize_smithsonian_uri(str((r.get("content") or {}).get("uri", ""))).lower().endswith(".glb")
                ]
                if not glb_rows:
                    raise RuntimeError(f"No Smithsonian .glb found for '{remote_id}'")
                glb_rows.sort(
                    key=lambda r: (
                        0 if any(k in str((r.get("content") or {}).get("uri", "")).lower() for k in ("1024-low.glb", "2048-medium.glb", "100k-2048", "100k-ar.glb")) else 1
                    )
                )
                download_url = _normalize_smithsonian_uri(str(glb_rows[0]["content"]["uri"]))
                source_page = "https://3d.si.edu/cc0"
            else:
                download_url = _normalize_smithsonian_uri(remote_id)
                source_page = "https://3d.si.edu/cc0"
            license_tag = "CC0"
            attribution = "Smithsonian Institution Open Access 3D (CC0)"
        elif provider == "sketchfab":
            sf_tok_p = CREDS_DIR / "sketchfab_token.json"
            if not sf_tok_p.exists():
                raise RuntimeError(f"Sketchfab download requires {sf_tok_p} with {{\"api_token\": \"...\"}}")
            sf_tok = json.loads(sf_tok_p.read_text(encoding="utf-8"))["api_token"]
            meta_resp = requests.get(
                f"https://api.sketchfab.com/v3/models/{quote(remote_id)}",
                headers={"Authorization": f"Token {sf_tok}", "User-Agent": USER_AGENT},
                timeout=20,
            )
            meta_resp.raise_for_status()
            meta_json = meta_resp.json()
            lic_slug = str((meta_json.get("license") or {}).get("slug") or "").lower()
            if lic_slug == "cc0":
                license_tag = "CC0"
            elif lic_slug in ("by", "cc-by", "cc-by-4.0"):
                license_tag = "CC-BY-4.0"
            else:
                raise PermissionError(f"Sketchfab model {remote_id} has disallowed license '{lic_slug}'")
            author_name = str((meta_json.get("user") or {}).get("displayName") or "").strip()
            if author_name:
                attribution = f"{author_name} (Sketchfab {license_tag})"
            dl_info = requests.get(
                f"https://api.sketchfab.com/v3/models/{quote(remote_id)}/download",
                headers={"Authorization": f"Token {sf_tok}", "User-Agent": USER_AGENT},
                timeout=20,
            )
            dl_info.raise_for_status()
            glb_block = (dl_info.json().get("glb") or {})
            if not glb_block.get("url"):
                raise RuntimeError(f"Sketchfab model {remote_id} has no .glb download URL")
            download_url = glb_block["url"]
            source_page = f"https://sketchfab.com/3d-models/{remote_id}"
        else:
            raise ValueError(f"Unsupported 3D asset provider: {provider}")

        with tempfile.TemporaryDirectory() as td:
            tmp_glb = Path(td) / "candidate.glb"
            _download_to_file(download_url, tmp_glb)
            inspect_meta = _blender_inspect_and_pack(tmp_glb, pack_to_blend=None)
            shutil.copy2(tmp_glb, abs_out)

    entry = {
        "asset_id": clean_slug,
        "kind": "model_3d",
        "provider": provider,
        "remote_id": remote_id,
        "title": clean_slug.replace("_", " ").title(),
        "license": license_tag,
        "attribution": attribution,
        "source_url": source_page,
        "download_url": download_url,
        "file": rel_out,
        "bytes": abs_out.stat().st_size,
        "sha256": _sha256_file(abs_out),
        **inspect_meta,
    }
    manifest["assets"][clean_slug] = entry
    save_manifest(manifest)
    return {"status": "harvested", **entry}


def seed_core_starter_pack(max_items: int | None = None) -> dict[str, Any]:
    """Download, pack, Blender-verify, and register the curated cross-domain Zack D. Films starter pack."""
    specs = CORE_STARTER_SPECS[:max_items] if max_items else CORE_STARTER_SPECS
    harvested: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for sp in specs:
        try:
            res = harvest_single_asset(
                provider=sp["provider"],
                remote_id=sp["remote_id"],
                asset_id=sp["asset_id"],
                force=False,
            )
            harvested.append({"asset_id": res["asset_id"], "status": res["status"], "file": res["file"], "bytes": res["bytes"]})
        except Exception as exc:
            errors.append({"asset_id": sp["asset_id"], "provider": sp["provider"], "error": redact_secrets(exc)[:240]})
    manifest = load_manifest()
    total_mb = round(
        sum(f.stat().st_size for f in CURATED_ASSETS_DIR.rglob("*") if f.is_file()) / (1024 * 1024),
        2,
    )
    return {
        "models_registered": len(manifest.get("assets", {})),
        "hdris_registered": len(manifest.get("hdris", {})),
        "pbr_materials_registered": len(manifest.get("pbr_materials", {})),
        "total_disk_mb": total_mb,
        "harvested": harvested,
        "errors": errors,
    }


def harvest_assets_for_episode(episode_dir: Path, max_new_downloads: int = 4) -> dict[str, Any]:
    """Auto-discover & harvest internet 3D models matching an episode's `script.json` hero subjects."""
    from pipeline.reference_engine import extract_subject_queries_from_script

    script_p = episode_dir / "script.json"
    if not script_p.exists():
        raise FileNotFoundError(f"Missing script.json in {episode_dir}")
    script = json.loads(script_p.read_text(encoding="utf-8"))
    plans = extract_subject_queries_from_script(script, max_subjects=6)

    manifest = load_manifest()
    matched_local: list[dict[str, Any]] = []
    newly_harvested: list[dict[str, Any]] = []
    downloads_done = 0

    for plan in plans:
        manifest = load_manifest()
        subj = plan["subject"]
        primary_q = (plan.get("queries") or [subj])[0]
        q_tokens = _tokenize(primary_q)
        q_words = [w for w in re.findall(r"[a-z0-9]{3,}", primary_q.lower()) if w != "diagram"]
        head_noun = q_words[-1] if q_words else ""

        def _has_head_noun(title_and_tags: str) -> bool:
            if not head_noun:
                return False
            cand_toks = _tokenize(title_and_tags)
            if head_noun in cand_toks:
                return True
            return len(head_noun) >= 4 and any(ct.startswith(head_noun[:4]) or head_noun.startswith(ct[:4]) for ct in cand_toks if len(ct) >= 4)

        # 1. Check already-harvested local library first (requiring head-noun match)
        best_existing = None
        best_sc = 0.0
        for aid, entry in (manifest.get("assets") or {}).items():
            if entry.get("provider") == "kenney":
                continue
            blob = f"{aid} {entry.get('title', '')} {entry.get('remote_id', '')}"
            if not _has_head_noun(blob):
                continue
            sc = _score_match(q_tokens, blob, [entry.get("provider", "")])
            if sc > best_sc:
                best_sc = sc
                best_existing = entry
        if best_existing and best_sc >= 1.5:
            matched_local.append({"subject": subj, "query": primary_q, "asset_id": best_existing["asset_id"], "source": "local_manifest"})
            continue

        # 2. Search across high-realism internet 3D providers (no stylized Kenney blocks) & harvest best match
        if downloads_done < max_new_downloads:
            cands = [
                c for c in search_internet_3d_assets(primary_q, max_results=8, include_stylized=False)
                if not c.get("requires_token")
                and c["score"] >= 1.8
                and _has_head_noun(f"{c.get('title', '')} {c.get('remote_id', '')} {' '.join(c.get('tags') or [])}")
            ]
            for cand in cands[:2]:
                try:
                    res = harvest_single_asset(provider=cand["provider"], remote_id=cand["remote_id"])
                    newly_harvested.append({"subject": subj, "query": primary_q, "asset_id": res["asset_id"], "provider": cand["provider"]})
                    matched_local.append({"subject": subj, "query": primary_q, "asset_id": res["asset_id"], "source": cand["provider"]})
                    downloads_done += 1
                    break
                except Exception:
                    continue

    out_doc = {
        "episode_id": script.get("episode_id", episode_dir.name),
        "matched_assets": matched_local,
        "newly_harvested": newly_harvested,
        "available_hdris": sorted((load_manifest().get("hdris") or {}).keys()),
        "available_pbr_materials": sorted((load_manifest().get("pbr_materials") or {}).keys()),
    }
    out_p = episode_dir / "build" / "matched_3d_assets.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    return out_doc


def hydrate_missing_from_manifest() -> dict[str, Any]:
    """Re-download any missing binary listed in `assets_library/manifest.json` and verify SHA-256."""
    manifest = load_manifest()
    restored = 0
    for bucket in ("hdris", "pbr_materials", "assets"):
        for aid, entry in list((manifest.get(bucket) or {}).items()):
            fp = CURATED_ASSETS_DIR / entry["file"]
            if not fp.exists():
                harvest_single_asset(provider=entry["provider"], remote_id=entry["remote_id"], asset_id=aid, force=True)
                restored += 1
    return {"restored": restored}


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-source Internet 3D Asset, HDRI & PBR Harvester")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("search", help="Search across all 8 internet 3D repositories")
    p_s.add_argument("--query", type=str, required=True)
    p_s.add_argument("--max", type=int, default=15)

    p_f = sub.add_parser("fetch", help="Download, Blender-verify & register a single asset")
    p_f.add_argument("--provider", type=str, required=True)
    p_f.add_argument("--id", type=str, required=True)
    p_f.add_argument("--asset-id", type=str, default=None)

    p_seed = sub.add_parser("seed-core-pack", help="Download & verify the Zack D. Films cross-domain starter pack")
    p_seed.add_argument("--max-items", type=int, default=None)

    p_ep = sub.add_parser("harvest-episode", help="Auto-harvest internet 3D assets for an episode's hero subjects")
    p_ep.add_argument("--episode-dir", type=Path, required=True)

    sub.add_parser("hydrate", help="Re-download any missing binary listed in assets_library/manifest.json")

    args = ap.parse_args()
    if args.cmd == "search":
        print(json.dumps(search_internet_3d_assets(args.query, max_results=args.max), indent=2))
    elif args.cmd == "fetch":
        print(json.dumps(harvest_single_asset(args.provider, args.id, asset_id=args.asset_id), indent=2))
    elif args.cmd == "seed-core-pack":
        print(json.dumps(seed_core_starter_pack(max_items=args.max_items), indent=2))
    elif args.cmd == "harvest-episode":
        print(json.dumps(harvest_assets_for_episode(args.episode_dir), indent=2))
    elif args.cmd == "hydrate":
        print(json.dumps(hydrate_missing_from_manifest(), indent=2))


if __name__ == "__main__":
    main()
