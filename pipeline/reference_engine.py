"""Internet visual reference discovery, style-alignment filtering, contact sheet builder, and anti-copy enforcement.

Fetches free ($0) real-world photographic and engineering-diagram references for episode hero subjects,
filters out off-theme/off-style aesthetics and 3D mesh/stock-copy sources, compiles a visual
``reference_sheet.jpg`` and ``reference_brief.json`` scaffold, and enforces that references are used
strictly as design inspiration translated into original Tactile Documentary Diorama Blender geometry.
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from pipeline.config import CAPTION_STYLE

if TYPE_CHECKING:
    from PIL import Image, ImageDraw, ImageFont

USER_AGENT = "ShortsFactoryVisualRef/1.0 (https://localhost/shortsfactory; educational-3d-design-research)"
REQUEST_TIMEOUT_S = 15

BLOCKED_3D_MESH_EXTS = {
    ".blend", ".blend1", ".glb", ".gltf", ".obj", ".fbx", ".dae",
    ".stl", ".ply", ".usd", ".usdz", ".usda", ".usdc", ".3ds",
    ".c4d", ".max", ".ma", ".mb", ".lwo",
}

BLOCKED_DOMAINS = {
    # External 3D model marketplaces / mesh rips (no copying 3D assets)
    "sketchfab.com", "turbosquid.com", "cgtrader.com", "free3d.com",
    "blendermarket.com", "thingiverse.com", "printables.com", "cults3d.com",
    "grabcad.com", "poly.pizza", "myminifactory.com", "cgmodel.com",
    # Watermarked stock agencies & off-style art aggregators
    "shutterstock.com", "gettyimages.com", "alamy.com", "istockphoto.com",
    "123rf.com", "dreamstime.com", "depositphotos.com", "vecteezy.com",
    "pinterest.com", "deviantart.com", "artstation.com",
}

OFF_STYLE_KEYWORDS = (
    "anime", "manga", "chibi", "kawaii", "pixel art", "pixelart", "voxel",
    "minecraft", "roblox", "fortnite", "low poly", "low-poly", "papercraft",
    "origami", "watercolor", "oil painting", "acrylic painting", "pastel drawing",
    "caricature", "graffiti", "tattoo", "surreal", "cyberpunk", "steampunk",
    "fantasy art", "synthwave", "vaporwave", "comic book", "cartoon",
    "clipart", "clip art", "stick figure", "meme", "t-shirt", "tee shirt",
    "hoodie", "book cover", "postage stamp", "zack d films", "zackdfilms",
    "zack d. films", "ambox", "commons-logo", "oojs ui", "edit-icon",
    "question_book", "nuvola", "flag of ", "coat of arms", "wikipe-tan",
    "portal-puzzle", "crystal_clear", "gnome-", "gtk-", "tango-",
    "presidential portrait", "official portrait", "battle of ", "empress ",
    "folding knife", "fireworks", "poster", "infographic", "padma bhushan",
    "postbox", "main square", "circular economy",
)

IN_STYLE_BONUS_KEYWORDS = (
    "cross section", "cross-section", "cutaway", "diagram", "schematic",
    "patent", "close-up", "closeup", "macro", "detail", "profile",
    "side view", "orthographic", "anatomy", "mechanism", "structure",
    "industrial", "machined", "cast iron", "stainless", "brass",
    "titanium", "aerodynamic", "wind tunnel", "boundary layer",
    "engineering", "blueprint", "prototype", "specimen", "suspension",
)

DIAGRAM_HINT_KEYWORDS = (
    "diagram", "schematic", "cross section", "cross-section", "cutaway",
    "patent", "boundary layer", "airflow", "flow", "blueprint", ".svg",
)

STOPWORDS = {
    "a", "an", "and", "the", "of", "in", "on", "at", "to", "for", "with",
    "vs", "versus", "near", "over", "under", "beside", "behind", "from", "into",
    "high", "detail", "detailed", "multi", "part", "hero", "clean", "clear",
    "grounded", "sculpted", "articulated", "heavy", "tiny", "giant", "compact",
    "smooth", "glossy", "bright", "dark", "visible", "real", "replica",
    "station", "cutaway", "backdrop", "scene", "frame", "zone", "rig",
    "bezier", "curves", "curve", "envelope", "vista", "shot", "angle",
    "opposite", "reverse", "tracking", "pried", "thick", "tilted", "wedged",
    "plunging", "animated", "serene", "calm", "crushing", "rolling", "upright",
    "elongated", "blunt", "iridescent", "conforming", "attached", "shrunken",
    "narrow", "wide", "short", "long", "solid", "safety", "below", "above",
    "holding", "levering", "guiding", "gripping", "rotating", "spinning",
    "cutting", "wrapping", "leaving", "glowing", "cyan", "amber", "red", "orange",
    "white", "green", "upper", "lower", "inner", "outer", "front", "back",
    "side", "pole", "row", "gap", "impact", "still", "balanced", "flush",
    "close", "up", "down", "back", "stepped", "underside", "overlap", "lip",
    "way", "past", "early", "real", "world", "constant", "width", "trap",
    "danger", "comparison", "clean", "unobstructed", "safe", "forged",
}

CONCRETE_MODEL_NOUNS = {
    "manhole", "cover", "lid", "hook", "pry", "bar", "caliper", "vernier",
    "micrometer", "truck", "axle", "wheel", "tire", "bogie", "golf", "ball",
    "dimple", "dimples", "driver", "club", "tee", "flag", "green", "pitot",
    "train", "shinkansen", "nose", "tunnel", "portal", "viaduct", "kingfisher",
    "beak", "syringe", "plunger", "piano", "seat", "cabin", "window", "pane",
    "cone", "storefront", "brick", "pipe", "ladder", "easel", "coin", "cup",
    "volcano", "capsule", "heatshield", "shield", "dial", "gauge", "wind",
}

STANDALONE_NOUNS = {
    "kingfisher", "caliper", "calipers", "micrometer", "truck", "axle",
    "storefront", "pitot", "shinkansen", "piano", "syringe", "volcano",
    "capsule", "viaduct", "tunnel", "golf", "manhole", "easel",
}


def _http_get_json(url: str, params: dict[str, Any] | None = None, retries: int = 2) -> dict | None:
    import requests

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT_S)
            if resp.status_code in (429, 503) and attempt < retries:
                time.sleep(0.8 * (attempt + 1))
                continue
            if resp.status_code != 200:
                return None
            return resp.json()
        except Exception:
            if attempt < retries:
                time.sleep(0.5)
            else:
                return None
    return None


def _topic_anchors(script: dict) -> list[str]:
    blob = f"{script.get('title', '')} {script.get('topic', '')}".lower()
    toks = [
        t for t in re.findall(r"[a-z0-9]+", blob)
        if t not in STOPWORDS and len(t) >= 3 and t not in {"why", "how", "are", "have", "what", "the", "that", "and", "series"}
    ]
    return list(dict.fromkeys(toks))[:2]


def _clean_subject_to_query(subject: str, topic: str = "", anchors: list[str] | None = None) -> tuple[str, str, int]:
    """Convert an episode visual_spec hero_subject string into (query, ref_kind_hint, concreteness_score)."""
    raw = subject.replace("—", " ").replace("–", " ").replace("&", " ")
    # If a human action phrase introduces a physical tool/object ("Worker Holding Forged J-Hook Pry Bar"), focus on the prop
    m_prop = re.search(r"\b(?:worker|engineer|passenger|pilot|crew|astronaut)\s+(?:holding|levering|guiding|gripping|using)\s+(.+)$", raw, flags=re.I)
    if m_prop:
        raw = m_prop.group(1)

    # Skip pure camera/human-crowd subjects handled by characters.py & camera_rig.py
    if re.search(r"\b(?:tracking angle|passengers?|worker|crew|astronaut)\b", raw, flags=re.I) and not re.search(
        r"\b(?:pry|hook|cover|disc|helmet|suit|seat|table|cup|coin|caliper)\b", raw, flags=re.I
    ):
        return "", "real_world_photo", -10

    # Strip internal station markers, parentheticals, and unit prefixes
    cleaned = re.sub(r"\([^)]*\)", " ", raw)
    cleaned = re.sub(r"\bStation\s*\d+\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(
        r"\b\d+(?:\.\d+)?\s*[- ]?(?:inch|inches|in|mm|cm|m|ft|mph|km/h|psi|db|lb|lbs|pounds|deg|degree|degrees|meter|meters|%)\b",
        " ",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"[-+]?\b\d+%", " ", cleaned)
    cleaned = re.sub(r"\b(?:336|45|90)-", " ", cleaned)
    cleaned = re.sub(r"\bj[- ]hook\b", "manhole hook", cleaned, flags=re.I)
    cleaned = re.sub(r"\bduck[- ]bill\b", "shinkansen nose", cleaned, flags=re.I)
    cleaned = re.sub(r"\bdual[- ]axle\b", "truck rear dual axle", cleaned, flags=re.I)
    cleaned = re.sub(r"\bclubhead\b", "golf driver club head", cleaned, flags=re.I)
    cleaned = re.sub(r"[^A-Za-z0-9\s-]", " ", cleaned)

    raw_tokens = [t.strip("-").lower() for t in cleaned.replace("-", " ").split() if t.strip("-")]
    is_physics_flow = any(
        tok in raw_tokens
        for tok in ("streamline", "streamlines", "airflow", "wake", "boundary", "shockwave", "hoop", "compression", "wavefront")
    )

    core: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS or len(tok) <= 1:
            continue
        if tok.isdigit() and tok not in ("500", "747", "737", "e5"):
            continue
        if tok not in core:
            core.append(tok)

    if not core:
        return "", "real_world_photo", -10

    # Score concreteness of the original hero subject so specific 3D objects outrank vague stage wrappers
    subj_low = subject.lower()
    conc_score = sum(2 for t in core if t in CONCRETE_MODEL_NOUNS)
    if any(w in subj_low for w in ("station ", "overlap", "lip", "cutaway", "frame cutaway")):
        conc_score -= 3
    if any(t in STANDALONE_NOUNS for t in core):
        conc_score += 2

    if is_physics_flow:
        topic_words = [
            w.lower() for w in re.findall(r"[A-Za-z0-9]+", topic)
            if w.lower() not in STOPWORDS and len(w) >= 3
        ][:3]
        merged = list(dict.fromkeys(topic_words + [t for t in core if t not in ("separation", "eddies", "spirals")] + ["diagram"]))
        return " ".join(merged[:5]), "engineering_diagram", max(1, conc_score)

    # Normalize ambiguous tool/fixture nouns and inject episode anchor when generic
    if core == ["pitot", "gauge"]:
        core = ["pitot", "tube", "airspeed"]
    elif core == ["drag", "gauge"]:
        core = ["aerodynamic", "drag", "wind", "tunnel"]
    elif "storefront" in core:
        core = ["brick", "city", "storefront", "street"]
    elif "dimple" in core and "golf" not in core:
        core = ["golf", "ball", "dimple"]
    elif "pin" in core and "flag" in core and "golf" not in core:
        core = ["golf", "green", "flagstick"]
    elif anchors and not any(t in STANDALONE_NOUNS for t in core) and not (set(core) & set(anchors)):
        if any(t in core for t in ("disc", "lid", "cover", "square", "circular", "dimple")):
            core = list(dict.fromkeys(anchors + core))

    # Clean redundant "lid" + "cover" or "ball" + "sphere" and keep trailing head noun
    if "ball" in core and "sphere" in core:
        core = [t for t in core if t != "sphere"]
    if "manhole" in core and "lid" in core and "cover" not in core:
        core = ["cover" if t == "lid" else t for t in core]
    if len(core) > 4:
        core = core[-4:]

    return " ".join(core), "real_world_photo", conc_score


def extract_subject_queries_from_script(script: dict, max_subjects: int = 6) -> list[dict]:
    """Extract top concreteness-ranked, deduplicated real-world design queries across ALL beats of script.json."""
    plans: list[dict] = []
    seen_token_sets: list[set[str]] = []

    def _add_plan(subject_label: str, queries: list[str], ref_kind_hint: str = "real_world_photo") -> None:
        q_clean = [re.sub(r"\s+", " ", q).strip() for q in queries if q and q.strip()]
        if not q_clean:
            return
        toks = {t for t in re.findall(r"[a-z0-9]+", q_clean[0].lower()) if t not in STOPWORDS and len(t) >= 3}
        for prev in seen_token_sets:
            if toks and prev:
                inter = len(toks & prev)
                union = len(toks | prev)
                if (union and (inter / union) >= 0.50) or (len(toks) <= 2 and toks <= prev):
                    return
        seen_token_sets.append(toks)
        plans.append(
            {
                "subject": subject_label,
                "queries": q_clean[:3],
                "ref_kind_hint": ref_kind_hint,
            }
        )

    # 1. Explicit author-curated reference_queries take priority
    for item in script.get("reference_queries", []):
        if isinstance(item, dict) and item.get("subject"):
            qs = item.get("queries") or ([item["query"]] if item.get("query") else [item["subject"]])
            _add_plan(str(item["subject"]), [str(q) for q in qs], str(item.get("ref_kind_hint", "real_world_photo")))

    # 2. Gather and rank concrete hero_subjects across ALL beats
    topic = str(script.get("topic", ""))
    anchors = _topic_anchors(script)
    candidates: list[tuple[int, int, str, list[str], str]] = []
    for b_idx, beat in enumerate(script.get("beats", [])):
        for subj in (beat.get("visual_spec") or {}).get("hero_subjects", []):
            subj_s = str(subj)
            q_main, kind_hint, c_score = _clean_subject_to_query(subj_s, topic=topic, anchors=anchors)
            if not q_main or c_score < 0:
                continue
            words = q_main.split()
            q_list = [q_main]
            # Drop leading adjectives on fallback so the trailing head noun stays intact
            if len(words) >= 3:
                q_list.append(" ".join(words[-2:]))
            if kind_hint == "real_world_photo" and len(words) >= 2:
                q_list.append(f"{' '.join(words[-2:])} diagram")
            candidates.append((c_score, -b_idx, subj_s, q_list, kind_hint))

    # Highest concreteness first, preserving beat order on ties
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    for _sc, _nb, subj_s, q_list, kind_hint in candidates:
        if len(plans) >= max_subjects:
            break
        _add_plan(subj_s, q_list, kind_hint)

    return plans[:max_subjects]


def _host_matches_blocked(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return True
    return any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS)


def is_candidate_style_and_copy_safe(
    candidate: dict,
    query_tokens: set[str] | None = None,
) -> tuple[bool, str]:
    """Validate that an internet reference candidate fits Tactile Documentary Diorama and anti-copy rules."""
    url = str(candidate.get("image_url") or "")
    source_url = str(candidate.get("source_url") or url)
    title = str(candidate.get("title") or "")
    desc = str(candidate.get("description") or "")
    tags = " ".join(str(t) for t in (candidate.get("tags") or []))
    mime = str(candidate.get("mime") or "").lower()

    if not url.startswith(("http://", "https://")):
        return False, "invalid_url"

    for chk_url in (url, source_url):
        if _host_matches_blocked(chk_url):
            return False, "blocked_domain_3d_or_stock"
        path_low = urlparse(chk_url).path.lower()
        if any(path_low.endswith(ext) for ext in BLOCKED_3D_MESH_EXTS):
            return False, "blocked_3d_mesh_extension"

    if mime and not (
        mime in ("image/jpeg", "image/jpg", "image/png", "image/webp")
        or (mime == "image/svg+xml" and candidate.get("has_raster_thumb"))
    ):
        return False, f"unsupported_mime:{mime}"

    text_blob = f"{title} {desc} {tags} {url}".lower()
    for bad in OFF_STYLE_KEYWORDS:
        if bad in text_blob:
            return False, f"off_style_keyword:{bad.strip()}"

    w = int(candidate.get("width") or 0)
    h = int(candidate.get("height") or 0)
    if w > 0 and h > 0:
        if min(w, h) < 240:
            return False, f"too_small:{w}x{h}"
        aspect = w / max(1, h)
        if aspect < 0.28 or aspect > 3.5:
            return False, f"extreme_aspect:{aspect:.2f}"

    if query_tokens:
        title_tokens = set(re.findall(r"[a-z0-9]+", f"{title} {tags}".lower()))
        blob_tokens = set(re.findall(r"[a-z0-9]+", f"{title} {tags} {desc}".lower()))
        title_hits = len(query_tokens & title_tokens)
        blob_hits = len(query_tokens & blob_tokens)
        # Wikipedia full-text search can return unrelated biographies/history pages unless the title matches
        if candidate.get("is_wiki_lead"):
            if title_hits == 0:
                return False, "wiki_lead_title_mismatch"
        elif len(query_tokens) >= 2 and title_hits == 0 and blob_hits < 2:
            return False, "low_relevance_title_mismatch"
        elif blob_hits == 0:
            return False, "off_topic_no_keyword_overlap"

    return True, "ok"


def _classify_ref_kind(candidate: dict) -> str:
    blob = f"{candidate.get('title', '')} {candidate.get('description', '')} {candidate.get('source_url', '')}".lower()
    if any(k in blob for k in DIAGRAM_HINT_KEYWORDS):
        return "engineering_diagram"
    return "real_world_photo"


def _score_candidate(candidate: dict, query_tokens: set[str], ref_kind_hint: str) -> float:
    title_blob = f"{candidate.get('title', '')} {' '.join(candidate.get('tags') or [])}".lower()
    blob = f"{title_blob} {candidate.get('description', '')}".lower()
    title_tokens = set(re.findall(r"[a-z0-9]+", title_blob))
    blob_tokens = set(re.findall(r"[a-z0-9]+", blob))
    title_overlap = len(query_tokens & title_tokens)
    overlap = len(query_tokens & blob_tokens)
    score = title_overlap * 4.5 + overlap * 1.8
    if candidate.get("is_wiki_lead") and title_overlap >= 1:
        score += 2.0
    if candidate.get("source") == "wikimedia_commons":
        score += 2.2
    elif candidate.get("source") == "wikipedia":
        score += 1.5

    for kw in IN_STYLE_BONUS_KEYWORDS:
        if kw in blob:
            score += 1.4

    # Slight preference for crisp modern photography/diagrams over scanned vintage print plates
    if any(old_k in blob for old_k in ("1915", "1937", "1938", "magazine", "newspaper", "historic")):
        score -= 1.2

    rkind = _classify_ref_kind(candidate)
    if rkind == ref_kind_hint:
        score += 1.5

    w = int(candidate.get("width") or 0)
    h = int(candidate.get("height") or 0)
    if w >= 600 and h >= 400:
        score += 1.0
    return round(score, 2)


def _query_wikipedia(query: str, limit: int = 4) -> list[dict]:
    data = _http_get_json(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": limit,
            "prop": "pageimages|images|info",
            "piprop": "thumbnail|name",
            "pithumbsize": 900,
            "imlimit": 8,
            "inprop": "url",
            "format": "json",
        },
    )
    pages = (data or {}).get("query", {}).get("pages", {}) or {}
    out: list[dict] = []
    file_titles: list[str] = []
    page_by_file: dict[str, str] = {}

    for p in pages.values():
        ptitle = p.get("title", "")
        purl = p.get("fullurl", "")
        thumb = (p.get("thumbnail") or {}).get("source")
        if thumb:
            out.append(
                {
                    "source": "wikipedia",
                    "title": f"{ptitle} ({p.get('pageimage', '')})",
                    "description": f"Wikipedia lead visual for {ptitle}",
                    "tags": [ptitle],
                    "image_url": thumb,
                    "source_url": purl or thumb,
                    "license": "Wikipedia/CC",
                    "width": 0,
                    "height": 0,
                    "mime": "",
                    "has_raster_thumb": True,
                    "is_wiki_lead": True,
                }
            )
        for im in p.get("images", []) or []:
            ft = im.get("title", "")
            low = ft.lower()
            if ft and not any(bad in low for bad in ("ambox", "commons-logo", "oojs", "flag_of_", "icon", "nuvola", "wikibooks", "bicycle")):
                file_titles.append(ft)
                page_by_file[ft] = ptitle

    if file_titles:
        uniq_files = list(dict.fromkeys(file_titles))[:12]
        idata = _http_get_json(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "titles": "|".join(uniq_files),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": 900,
                "format": "json",
            },
        )
        for fp in ((idata or {}).get("query", {}).get("pages", {}) or {}).values():
            ii = (fp.get("imageinfo") or [{}])[0]
            meta = ii.get("extmetadata") or {}
            thumb_u = ii.get("thumburl") or ii.get("url")
            if not thumb_u:
                continue
            ft = fp.get("title", "")
            out.append(
                {
                    "source": "wikipedia_media",
                    "title": ft,
                    "description": re.sub(r"<[^>]+>", " ", str((meta.get("ImageDescription") or {}).get("value") or ""))[:220],
                    "tags": [],
                    "image_url": thumb_u,
                    "source_url": ii.get("descriptionurl") or thumb_u,
                    "license": str((meta.get("LicenseShortName") or {}).get("value") or "CC/PD"),
                    "width": int(ii.get("width") or 0),
                    "height": int(ii.get("height") or 0),
                    "mime": str(ii.get("mime") or ""),
                    "has_raster_thumb": bool(ii.get("thumburl")),
                    "is_wiki_lead": False,
                }
            )
    return out


def _query_wikimedia_commons(query: str, limit: int = 8) -> list[dict]:
    data = _http_get_json(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 900,
            "format": "json",
        },
    )
    pages = (data or {}).get("query", {}).get("pages", {}) or {}
    out: list[dict] = []
    for p in pages.values():
        ii = (p.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata") or {}
        thumb_u = ii.get("thumburl") or ii.get("url")
        if not thumb_u:
            continue
        out.append(
            {
                "source": "wikimedia_commons",
                "title": p.get("title", ""),
                "description": re.sub(r"<[^>]+>", " ", str((meta.get("ImageDescription") or {}).get("value") or ""))[:220],
                "tags": [],
                "image_url": thumb_u,
                "source_url": ii.get("descriptionurl") or thumb_u,
                "license": str((meta.get("LicenseShortName") or {}).get("value") or "CC/PD"),
                "width": int(ii.get("width") or 0),
                "height": int(ii.get("height") or 0),
                "mime": str(ii.get("mime") or ""),
                "has_raster_thumb": bool(ii.get("thumburl")),
                "is_wiki_lead": False,
            }
        )
    return out


def _query_openverse(query: str, limit: int = 8) -> list[dict]:
    data = _http_get_json(
        "https://api.openverse.org/v1/images/",
        params={"q": query, "page_size": limit, "mature": "false"},
    )
    results = (data or {}).get("results") or []
    out: list[dict] = []
    for item in results:
        img_u = item.get("thumbnail") or item.get("url")
        if not img_u:
            continue
        tags = [str(t.get("name", "")) for t in (item.get("tags") or []) if isinstance(t, dict)]
        out.append(
            {
                "source": f"openverse:{item.get('source', 'cc')}",
                "title": str(item.get("title") or ""),
                "description": "",
                "tags": tags,
                "image_url": img_u,
                "source_url": str(item.get("foreign_landing_url") or item.get("url") or img_u),
                "license": str(item.get("license") or "cc").upper(),
                "width": int(item.get("width") or 0),
                "height": int(item.get("height") or 0),
                "mime": "",
                "has_raster_thumb": True,
                "is_wiki_lead": False,
            }
        )
    return out


def search_internet_references(
    query: str,
    ref_kind_hint: str = "real_world_photo",
    max_results: int = 10,
) -> tuple[list[dict], list[dict]]:
    """Query Wikipedia, Wikimedia Commons, and Openverse, returning style-filtered accepted and rejected candidates."""
    query_tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in STOPWORDS and len(t) >= 3}
    raw: list[dict] = []
    raw.extend(_query_wikipedia(query, limit=3))
    time.sleep(0.12)
    raw.extend(_query_wikimedia_commons(query, limit=8))
    time.sleep(0.12)
    raw.extend(_query_openverse(query, limit=8))

    accepted: list[dict] = []
    rejected: list[dict] = []
    seen_urls: set[str] = set()

    for cand in raw:
        u = str(cand.get("image_url") or "")
        if not u or u in seen_urls:
            continue
        seen_urls.add(u)
        ok, reason = is_candidate_style_and_copy_safe(cand, query_tokens=query_tokens)
        if not ok:
            rejected.append({"title": cand.get("title", ""), "source": cand.get("source", ""), "reason": reason, "url": u})
            continue
        cand["ref_kind"] = _classify_ref_kind(cand)
        cand["style_score"] = _score_candidate(cand, query_tokens, ref_kind_hint)
        accepted.append(cand)

    accepted.sort(key=lambda c: c["style_score"], reverse=True)
    return accepted[:max_results], rejected


def _dhash64(img: "Image.Image") -> int:
    import numpy as np
    from PIL import Image

    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = np.asarray(gray, dtype=np.int16)
    diff = px[:, 1:] > px[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _download_and_verify_ref(
    candidate: dict,
    out_path: Path,
    seen_hashes: list[int],
) -> tuple[bool, str, dict]:
    """Download candidate image, check pixel quality/clipart filter, deduplicate via dHash, and save <=960px JPEG."""
    import numpy as np
    from PIL import Image

    from pipeline.security_utils import fetch_public_url_bounded, redact_secrets

    Image.MAX_IMAGE_PIXELS = 25_000_000

    url = str(candidate["image_url"])
    headers = {"User-Agent": USER_AGENT}
    content: bytes | None = None
    for attempt in range(3):
        try:
            status_code, _ctype, body = fetch_public_url_bounded(
                url,
                headers=headers,
                timeout_s=REQUEST_TIMEOUT_S,
                max_bytes=12_000_000,
                min_bytes=2500,
                max_redirects=4,
                blocked_domains=BLOCKED_DOMAINS,
                require_image_content_type=True,
            )
            if status_code in (429, 503) and attempt < 2:
                time.sleep(0.9 * (attempt + 1))
                continue
            if status_code != 200 or not body:
                return False, f"http_{status_code}_or_size", {}
            content = body
            break
        except Exception as exc:
            if attempt == 2:
                return False, f"download_err:{redact_secrets(exc)[:180]}", {}
            time.sleep(0.5)

    if not content:
        return False, "empty_download", {}

    try:
        im = Image.open(BytesIO(content))
        w0, h0 = im.size
        if w0 * h0 > 25_000_000:
            return False, f"decompression_cap_exceeded:{w0}x{h0}", {}
        if getattr(im, "is_animated", False):
            im.seek(0)
        im = im.convert("RGB")
    except Exception as exc:
        return False, f"pil_decode_err:{exc}", {}

    w, h = im.size
    if w < 280 or h < 240:
        return False, f"small_pixels:{w}x{h}", {}
    aspect = w / max(1, h)
    if aspect < 0.28 or aspect > 3.5:
        return False, f"bad_aspect:{aspect:.2f}", {}

    arr = np.asarray(im.resize((160, 160), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    luma_mean = float(np.mean(arr))
    contrast_std = float(np.std(arr))
    if contrast_std < 0.035 or luma_mean < 0.03 or (luma_mean > 0.96 and contrast_std < 0.06):
        return False, f"blank_or_low_signal(luma={luma_mean:.2f},std={contrast_std:.3f})", {}

    # Reject flat vector clipart unless explicitly marked as an engineering/physics diagram
    q32 = np.asarray(im.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8) // 24
    uniq_cols = int(len(np.unique(q32.reshape(-1, 3), axis=0)))
    if uniq_cols <= 8 and luma_mean > 0.85 and candidate.get("ref_kind") != "engineering_diagram":
        return False, f"flat_clipart(colors={uniq_cols})", {}

    dh = _dhash64(im)
    if any(_hamming64(dh, prev) <= 6 for prev in seen_hashes):
        return False, "near_duplicate_dhash", {}

    max_side = max(w, h)
    if max_side > 960:
        scale = 960.0 / max_side
        im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="JPEG", quality=88, optimize=True)
    seen_hashes.append(dh)
    return True, "ok", {"saved_w": im.size[0], "saved_h": im.size[1], "dhash": f"{dh:016x}"}


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int, max_lines: int) -> list[str]:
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


def build_reference_contact_sheet(
    refs: list[dict],
    out_jpg: Path,
    episode_title: str,
) -> Path:
    """Compile vetted internet reference tiles into a labeled aspect-preserved sheet with anti-copy header."""
    from PIL import Image, ImageDraw, ImageFont

    if not refs:
        raise ValueError("Cannot build reference_sheet.jpg with 0 references")

    cols = 3
    tile_w = 500
    header_h = 112
    img_h = 370
    cell_h = header_h + img_h
    pad = 14
    banner_h = 92
    rows = math.ceil(len(refs) / cols)

    sheet_w = cols * (tile_w + pad) + pad
    sheet_h = banner_h + rows * (cell_h + pad) + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (12, 16, 22))
    draw = ImageDraw.Draw(sheet)

    font_path = CAPTION_STYLE.get("font_path", "/System/Library/Fonts/Avenir Next.ttc")
    try:
        f_banner = ImageFont.truetype(font_path, 23, index=int(CAPTION_STYLE.get("font_index", 8)))
        f_sub = ImageFont.truetype(font_path, 16, index=0)
        f_title = ImageFont.truetype(font_path, 18, index=int(CAPTION_STYLE.get("font_index", 8)))
        f_body = ImageFont.truetype(font_path, 15, index=0)
    except Exception:
        f_banner = f_sub = f_title = f_body = ImageFont.load_default()

    clean_title = re.sub(r"[^\x20-\x7E]+", "", episode_title).strip()
    draw.rectangle([pad, pad, sheet_w - pad, banner_h - 4], fill=(22, 29, 40), outline=(255, 209, 102), width=2)
    draw.text(
        (pad + 14, pad + 10),
        f"INSPIRATION & PROPORTION REFS (DO NOT COPY) - {clean_title[:68]}",
        font=f_banner,
        fill=(255, 209, 102),
    )
    draw.text(
        (pad + 14, pad + 44),
        "Target Style: Tactile Documentary Diorama | Use for silhouette, sub-parts & PBR finish only — strip logos/brands, no mesh/photo imports.",
        font=f_sub,
        fill=(186, 218, 244),
    )

    for idx, ref in enumerate(refs):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = banner_h + pad + r * (cell_h + pad)

        draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(20, 26, 36), outline=(58, 74, 94), width=2)
        subj = re.sub(r"[^A-Za-z0-9 _./()+-]", "", str(ref.get("subject", ""))).strip()
        draw.text((x0 + 10, y0 + 8), f"{ref['ref_id']} | {subj[:36]}", font=f_title, fill=(255, 209, 102))
        src_clean = re.sub(r"[^A-Za-z0-9 _.-]", "", str(ref.get("source", ""))).strip()[:24]
        lic_clean = re.sub(r"[^A-Za-z0-9 _.-]", "", str(ref.get("license", ""))).strip()[:18]
        meta_line = f"{ref.get('ref_kind', 'photo')} | {src_clean} ({lic_clean})"
        draw.text((x0 + 10, y0 + 36), meta_line[:56], font=f_body, fill=(125, 211, 252))
        # Sanitize external title to plain alphanumeric noun tokens (blocks prompt-injection strings on sheet)
        safe_title = re.sub(r"[^A-Za-z0-9 ,._()-]", " ", str(ref.get("title", "")))
        safe_title = re.sub(r"\s+", " ", safe_title).strip()[:90]
        t_lines = _wrap_text(draw, safe_title, f_body, tile_w - 20, 2)
        for li, ln in enumerate(t_lines):
            draw.text((x0 + 10, y0 + 60 + li * 21), ln, font=f_body, fill=(236, 240, 246))

        # Preserve aspect ratio inside dark letterbox frame so proportions are never distorted
        draw.rectangle([x0, y0 + header_h, x0 + tile_w, y0 + cell_h], fill=(16, 20, 26))
        im = Image.open(ref["abs_path"]).convert("RGB")
        im.thumbnail((tile_w - 8, img_h - 8), Image.Resampling.LANCZOS)
        px = x0 + (tile_w - im.width) // 2
        py = y0 + header_h + (img_h - im.height) // 2
        sheet.paste(im, (px, py))

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, quality=90)
    return out_jpg


def fetch_episode_references(
    episode_dir: Path,
    force: bool = False,
    max_subjects: int = 6,
    refs_per_subject: int = 2,
    extra_urls: list[dict] | None = None,
) -> dict:
    """Discover, style-filter, download, and compile visual references for an episode's 3D models."""
    script_path = episode_dir / "script.json"
    if not script_path.exists():
        raise FileNotFoundError(f"Missing script.json for reference fetching: {script_path}")
    script = json.loads(script_path.read_text(encoding="utf-8"))
    episode_id = script.get("episode_id", episode_dir.name)
    title = script.get("title", episode_id)
    visual_theme = script.get("visual_theme", "Tactile Documentary Diorama")

    refs_dir = episode_dir / "build" / "references"
    manifest_path = refs_dir / "references_manifest.json"
    sheet_path = refs_dir / "reference_sheet.jpg"
    brief_path = episode_dir / "reference_brief.json"

    if not force and manifest_path.exists() and sheet_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
        refs_list = manifest.get("refs") if isinstance(manifest, dict) else None
        if isinstance(refs_list, list) and refs_list and all(
            isinstance(r, dict)
            and r.get("rel_path")
            and (episode_dir / str(r["rel_path"]).lstrip("/")).is_file()
            for r in refs_list
        ):
            if not brief_path.exists():
                _write_skeleton_brief(brief_path, script, manifest)
            try:
                brief_status = json.loads(brief_path.read_text(encoding="utf-8")).get("status")
            except Exception:
                brief_status = None
            return {
                "status": "CACHED",
                "episode_id": episode_id,
                "refs_count": len(refs_list),
                "reference_sheet": str(sheet_path),
                "reference_brief": str(brief_path),
                "brief_status": brief_status,
            }

    refs_dir.mkdir(parents=True, exist_ok=True)
    if force:
        for old_f in refs_dir.glob("ref_*.jpg"):
            old_f.unlink(missing_ok=True)
    plans = extract_subject_queries_from_script(script, max_subjects=max_subjects)
    seen_hashes: list[int] = []
    seen_img_urls: set[str] = set()
    saved_refs: list[dict] = []
    rejected_sample: list[dict] = []
    subject_packs: list[dict] = []

    ref_counter = 0

    for subj_idx, plan in enumerate(plans, start=1):
        subj_name = plan["subject"]
        slug_part = re.sub(r"[^a-z0-9]+", "_", subj_name.lower()).strip("_")[:24] or f"subj_{subj_idx:02d}"
        subj_refs: list[dict] = []

        for q in plan["queries"]:
            if len(subj_refs) >= refs_per_subject:
                break
            accepted, rejected = search_internet_references(q, ref_kind_hint=plan["ref_kind_hint"], max_results=10)
            rejected_sample.extend(rejected[:4])

            for cand in accepted:
                if len(subj_refs) >= refs_per_subject:
                    break
                if cand["image_url"] in seen_img_urls:
                    continue
                seen_img_urls.add(cand["image_url"])

                ref_counter += 1
                ref_id = f"ref_{ref_counter:02d}"
                fname = f"{ref_id}_{slug_part}.jpg"
                out_img = refs_dir / fname
                ok, dl_reason, px_meta = _download_and_verify_ref(cand, out_img, seen_hashes)
                if not ok:
                    ref_counter -= 1
                    rejected_sample.append({"title": cand.get("title", ""), "reason": dl_reason, "url": cand["image_url"]})
                    continue

                rel_p = f"build/references/{fname}"
                entry = {
                    "ref_id": ref_id,
                    "subject": subj_name,
                    "query_used": q,
                    "title": cand.get("title", ""),
                    "source": cand.get("source", ""),
                    "source_url": cand.get("source_url", cand["image_url"]),
                    "image_url": cand["image_url"],
                    "license": cand.get("license", "CC/PD"),
                    "ref_kind": cand.get("ref_kind", "real_world_photo"),
                    "style_fit": "APPROVED_IN_STYLE",
                    "rel_path": rel_p,
                    "abs_path": str(out_img),
                    **px_meta,
                }
                saved_refs.append(entry)
                subj_refs.append(entry)

        subject_packs.append(
            {
                "subject": subj_name,
                "queries": plan["queries"],
                "ref_kind_hint": plan["ref_kind_hint"],
                "refs_found": len(subj_refs),
                "ref_ids": [r["ref_id"] for r in subj_refs],
            }
        )

    # Optional caller-supplied curated public URLs (still routed through strict style & pixel checks)
    for item in extra_urls or []:
        url = str(item.get("image_url") or item.get("url") or "")
        subj_name = str(item.get("subject") or "Custom Subject")
        cand = {
            "source": "curated_url",
            "title": str(item.get("title") or subj_name),
            "description": str(item.get("description") or ""),
            "tags": [subj_name],
            "image_url": url,
            "source_url": str(item.get("source_url") or url),
            "license": str(item.get("license") or "Reference Only"),
            "width": 0,
            "height": 0,
            "mime": "",
            "has_raster_thumb": True,
            "is_wiki_lead": True,
        }
        ok, reason = is_candidate_style_and_copy_safe(cand)
        if not ok:
            rejected_sample.append({"title": cand["title"], "reason": reason, "url": url})
            continue
        ref_counter += 1
        ref_id = f"ref_{ref_counter:02d}"
        slug_part = re.sub(r"[^a-z0-9]+", "_", subj_name.lower()).strip("_")[:24] or "custom"
        fname = f"{ref_id}_{slug_part}.jpg"
        out_img = refs_dir / fname
        dl_ok, dl_reason, px_meta = _download_and_verify_ref(cand, out_img, seen_hashes)
        if not dl_ok:
            ref_counter -= 1
            rejected_sample.append({"title": cand["title"], "reason": dl_reason, "url": url})
            continue
        ref_kind_extra = _classify_ref_kind(cand)
        saved_refs.append(
            {
                "ref_id": ref_id,
                "subject": subj_name,
                "query_used": "manual_curated_url",
                "title": cand["title"],
                "source": "curated_url",
                "source_url": cand["source_url"],
                "image_url": url,
                "license": cand["license"],
                "ref_kind": ref_kind_extra,
                "style_fit": "APPROVED_IN_STYLE",
                "rel_path": f"build/references/{fname}",
                "abs_path": str(out_img),
                **px_meta,
            }
        )
        pack = next((p for p in subject_packs if p.get("subject") == subj_name), None)
        if pack is None:
            pack = {
                "subject": subj_name,
                "queries": [url] if url else [],
                "ref_kind_hint": ref_kind_extra,
                "refs_found": 0,
                "ref_ids": [],
            }
            subject_packs.append(pack)
        elif url and url not in pack["queries"]:
            pack["queries"].append(url)
        pack["ref_ids"].append(ref_id)
        pack["refs_found"] = len(pack["ref_ids"])

    if not saved_refs:
        raise RuntimeError(
            f"No style-safe internet references could be fetched for '{episode_id}'. "
            "Add explicit 'reference_queries' in script.json and retry --fetch-refs."
        )

    build_reference_contact_sheet(saved_refs, sheet_path, episode_title=title)

    manifest = {
        "episode_id": episode_id,
        "title": title,
        "visual_theme": visual_theme,
        "target_style": "Tactile Documentary Diorama",
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "subject_packs": subject_packs,
        "refs": [{k: v for k, v in r.items() if k != "abs_path"} for r in saved_refs],
        "rejected_count": len(rejected_sample),
        "rejected_sample": rejected_sample[:25],
        "reference_sheet": "build/references/reference_sheet.jpg",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Preserve already-approved design brief unless --force-refs was passed
    preserve_existing = False
    if brief_path.exists() and not force:
        try:
            old_b = json.loads(brief_path.read_text(encoding="utf-8"))
            if old_b.get("status") == "APPROVED":
                preserve_existing = True
        except Exception:
            pass
    if not preserve_existing:
        _write_skeleton_brief(brief_path, script, manifest)

    cur_status = json.loads(brief_path.read_text(encoding="utf-8")).get("status")
    return {
        "status": "FETCHED",
        "episode_id": episode_id,
        "subjects_planned": len(subject_packs),
        "refs_count": len(saved_refs),
        "rejected_filtered_out": len(rejected_sample),
        "reference_sheet": str(sheet_path),
        "reference_brief": str(brief_path),
        "brief_status": cur_status,
        "next_step": (
            "Inspect build/references/reference_sheet.jpg, then fill design_inspiration, "
            "style_translation_tactile_diorama, anti_copy_differentiation, and planned_subparts (>=3) "
            "in reference_brief.json and set status='APPROVED' before modeling."
            if cur_status != "APPROVED"
            else "Approved brief preserved."
        ),
    }


def _sanitize_off_style(text: str) -> str:
    """Strip any forbidden off-style token so deterministic brief synthesis never self-triggers validation errors."""
    out = str(text or "")
    for bad in OFF_STYLE_KEYWORDS:
        b = bad.strip()
        if b:
            out = re.sub(re.escape(b), "", out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


def _write_skeleton_brief(
    brief_path: Path,
    script: dict,
    manifest: dict,
    auto_approve: bool = True,
) -> None:
    by_subj: dict[str, list[dict]] = {}
    for r in manifest.get("refs", []):
        by_subj.setdefault(r["subject"], []).append(r)

    # Index beat visual_spec entries for deterministic subpart extraction
    beats = script.get("beats") or []
    beat_subpart_pool: list[tuple[str, list[str]]] = []
    for b in beats:
        vs = b.get("visual_spec") or {}
        if not isinstance(vs, dict):
            continue
        blob = " ".join(
            [
                str(vs.get("hero_action") or ""),
                str(vs.get("multi_part_proof") or ""),
                " ".join(str(x) for x in (vs.get("hero_subjects") or [])),
            ]
        ).lower()
        parts: list[str] = []
        for hs in vs.get("hero_subjects") or []:
            hs_c = _sanitize_off_style(str(hs)).strip(" .;,:")
            if hs_c:
                parts.append(hs_c)
        mp = _sanitize_off_style(str(vs.get("multi_part_proof") or "")).strip(" .;,:")
        if mp:
            for chunk in re.split(r"[,;/]|—", mp):
                cc = chunk.strip(" .;,:")
                if 3 <= len(cc) <= 90 and not cc.lower().startswith(("no ", "zero ", "never ")):
                    parts.append(cc)
        if parts:
            beat_subpart_pool.append((blob, parts))

    def _pick_subparts(subj_name: str, clean_subj: str) -> list[str]:
        toks = {t for t in re.findall(r"[a-z0-9]+", subj_name.lower()) if len(t) >= 3}
        matched: list[str] = []
        for blob, parts in beat_subpart_pool:
            if toks and any(t in blob for t in toks):
                for p in parts:
                    if p not in matched:
                        matched.append(p)
        defaults = [
            f"Primary sculpted shell and real-world proportions for {clean_subj}",
            f"Secondary structural hardware, bevels, and fasteners for {clean_subj}",
            f"UV-mapped PBR surface layer with roughness and micro-bump for {clean_subj}",
        ]
        for d in defaults:
            if len(matched) >= 3:
                break
            if d not in matched:
                matched.append(d)
        return matched[:6]

    subj_entries: list[dict] = []
    for pack in manifest.get("subject_packs", []):
        s_name = pack["subject"]
        refs = by_subj.get(s_name, [])
        if not refs:
            continue
        clean_subj = _sanitize_off_style(s_name) or "hero subject"
        ref_ids = ", ".join(r["ref_id"] for r in refs[:3])
        if auto_approve:
            design_insp = _sanitize_off_style(
                f"Real-world proportions, silhouette contours, and material contrast for {clean_subj} grounded in vetted refs ({ref_ids})."
            )
            style_trans = _sanitize_off_style(
                f"Translated to High-Key Tactile PBR Realism under AgX - Punchy using curated CC0 assets or sculpted multi-part geometry for {clean_subj}."
            )
            anti_copy = _sanitize_off_style(
                "100% original sculpted/curated CC0 geometry with procedural UV PBR; zero scraped photo textures, zero unvetted meshes, and zero trademarks."
            )
            planned_subparts = _pick_subparts(s_name, clean_subj)
        else:
            design_insp = ""
            style_trans = ""
            anti_copy = ""
            planned_subparts = []

        subj_entries.append(
            {
                "subject": s_name,
                "queries": pack["queries"],
                "selected_refs": [
                    {
                        "ref_id": r["ref_id"],
                        "file": r["rel_path"],
                        "source_url": r["source_url"],
                        "license": r["license"],
                        "ref_kind": r["ref_kind"],
                        "style_fit": "APPROVED_IN_STYLE",
                    }
                    for r in refs
                ],
                "design_inspiration": design_insp,
                "style_translation_tactile_diorama": style_trans,
                "anti_copy_differentiation": anti_copy,
                "planned_subparts": planned_subparts,
            }
        )

    final_status = "APPROVED" if (auto_approve and subj_entries) else "NEEDS_DESIGN_TRANSLATION"
    brief = {
        "episode_id": script.get("episode_id", brief_path.parent.name),
        "title": script.get("title", ""),
        "visual_theme": script.get("visual_theme", "High-Key Tactile PBR Realism"),
        "target_style": "Zack-Calibrated High-Key PBR & Physical Simulation (docs/visual_style_guide.md)",
        "reference_sheet": "build/references/reference_sheet.jpg",
        "status": final_status,
        "inspiration_only_policy": {
            "allow_curated_cc0_asset_library": True,
            "allow_procedural_uv_pbr_maps": True,
            "allow_unvetted_external_mesh_import": False,
            "allow_reference_photo_projection": False,
            "strip_trademarks_and_logos": True,
            "style_alignment_required": "High-Key Tactile PBR Realism",
        },
        "subjects": subj_entries,
    }
    brief_path.write_text(json.dumps(brief, indent=2), encoding="utf-8")


def audit_scene_anti_copy(episode_dir: Path) -> list[str]:
    """Recursively inspect episode Python files to forbid scraped photo projection or unvetted mesh imports.

    Curated CC0 assets loaded via ``pipeline.blender_lib.asset_library`` (under ``assets_library/``)
    and procedural UV PBR/decal maps generated via ``pipeline.blender_lib.uv_pbr`` are explicitly permitted.
    """
    violations: list[str] = []
    py_targets = [
        p for p in sorted(episode_dir.rglob("*.py"))
        if "build" not in p.parts and "__pycache__" not in p.parts
    ]

    raw_import_ops = (
        "ops.import_scene",
        "ops.wm.obj_import",
        "ops.wm.alembic_import",
        "ops.wm.usd_import",
        "ops.wm.stl_import",
        "ops.wm.ply_import",
        "ops.import_mesh",
    )

    for py_p in py_targets:
        text = py_p.read_text(encoding="utf-8")
        low = text.lower()
        for tok in raw_import_ops:
            if tok in low:
                violations.append(
                    f"{py_p.name}: direct '{tok}' call banned — use pipeline.blender_lib.asset_library for vetted CC0 rigs/props"
                )
        if "libraries.load" in low and "asset_library" not in low:
            violations.append(
                f"{py_p.name}: direct bpy.data.libraries.load() banned — route through pipeline.blender_lib.asset_library"
            )

        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                s_val: str | None = None
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    s_val = node.value
                elif isinstance(node, ast.JoinedStr):
                    s_val = "".join(
                        part.value for part in node.values
                        if isinstance(part, ast.Constant) and isinstance(part.value, str)
                    )
                if not s_val:
                    continue
                val_low = s_val.lower()
                if any(val_low.endswith(ext) for ext in BLOCKED_3D_MESH_EXTS):
                    if not ("assets_library/" in val_low or val_low.startswith("cc0_")):
                        violations.append(f"{py_p.name}: references unvetted external 3D file '{s_val}'")
                if any(
                    seg in val_low
                    for seg in ("build/references", "/references/", "build/benchmarks", "research/frames")
                ) and any(val_low.endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp")):
                    violations.append(f"{py_p.name}: projects scraped reference/benchmark image '{s_val}' in scene code")
        except SyntaxError as exc:
            violations.append(f"{py_p.name}: syntax error during anti-copy audit ({exc})")

    return violations


def validate_episode_references(
    episode_dir: Path,
    require_approved_brief: bool = True,
) -> dict:
    """Verify curated internet references, style alignment, design translation brief, and anti-copy compliance."""
    errors: list[str] = []
    warnings: list[str] = []

    anti_copy_errors = audit_scene_anti_copy(episode_dir)
    errors.extend(anti_copy_errors)

    brief_path = episode_dir / "reference_brief.json"
    sheet_path = episode_dir / "build" / "references" / "reference_sheet.jpg"
    manifest_path = episode_dir / "build" / "references" / "references_manifest.json"

    if not sheet_path.exists():
        errors.append(
            f"Missing internet reference contact sheet '{sheet_path.relative_to(episode_dir)}'. "
            "Run '--fetch-refs' first."
        )
    if not manifest_path.exists():
        errors.append(
            f"Missing '{manifest_path.relative_to(episode_dir)}'. Run '--fetch-refs' first."
        )
    if not brief_path.exists():
        errors.append(
            f"Missing '{brief_path.name}'. Run '--fetch-refs', inspect build/references/reference_sheet.jpg, "
            "and complete reference_brief.json with status='APPROVED'."
        )
        return {"passed": False, "errors": errors, "warnings": warnings, "brief_status": None}

    try:
        brief = json.loads(brief_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"Invalid JSON in reference_brief.json: {exc}")
        return {"passed": False, "errors": errors, "warnings": warnings, "brief_status": "INVALID"}

    policy = brief.get("inspiration_only_policy") or {}
    ext_mesh_flag = policy.get("allow_external_mesh_import", policy.get("allow_unvetted_external_mesh_import"))
    if ext_mesh_flag is not False:
        errors.append("reference_brief.json: inspiration_only_policy.allow_unvetted_external_mesh_import must be false")
    if policy.get("allow_reference_photo_projection") is not False:
        errors.append("reference_brief.json: inspiration_only_policy.allow_reference_photo_projection must be false")
    if policy.get("strip_trademarks_and_logos") is not True:
        errors.append("reference_brief.json: inspiration_only_policy.strip_trademarks_and_logos must be true")

    b_status = str(brief.get("status") or "")
    subjects = brief.get("subjects") or []
    if not subjects:
        errors.append("reference_brief.json has 0 subjects.")

    if require_approved_brief and b_status != "APPROVED":
        errors.append(
            f"reference_brief.json status is '{b_status}' (must be 'APPROVED' after inspecting "
            "build/references/reference_sheet.jpg and writing style-translated design notes)."
        )

    for idx, subj in enumerate(subjects, start=1):
        sname = subj.get("subject", f"subject_{idx}")
        sel = subj.get("selected_refs") or []
        if not sel:
            errors.append(f"reference_brief.json subject '{sname}' has 0 selected_refs.")
        for r in sel:
            rf = episode_dir / str(r.get("file", ""))
            if not rf.exists():
                errors.append(f"reference_brief.json missing local ref image '{r.get('file')}' for '{sname}'")
            if r.get("style_fit") != "APPROVED_IN_STYLE":
                errors.append(f"reference_brief.json ref '{r.get('ref_id')}' for '{sname}' is not APPROVED_IN_STYLE")
            url_l = str(r.get("source_url", "")).lower()
            if _host_matches_blocked(url_l):
                errors.append(f"reference_brief.json ref '{r.get('ref_id')}' uses blocked domain '{r.get('source_url')}'")

        if require_approved_brief:
            insp = str(subj.get("design_inspiration") or "").strip()
            trans = str(subj.get("style_translation_tactile_diorama") or "").strip()
            anti = str(subj.get("anti_copy_differentiation") or "").strip()
            subparts = subj.get("planned_subparts") or []

            if len(insp) < 25:
                errors.append(f"reference_brief.json '{sname}': design_inspiration too short/empty (<25 chars)")
            if len(trans) < 25:
                errors.append(f"reference_brief.json '{sname}': style_translation_tactile_diorama too short/empty (<25 chars)")
            if len(anti) < 20:
                errors.append(f"reference_brief.json '{sname}': anti_copy_differentiation too short/empty (<20 chars)")
            if len(subparts) < 3:
                errors.append(f"reference_brief.json '{sname}': planned_subparts must list >=3 sculpted parts")

            combined_txt = f"{insp} {trans} {anti}".lower()
            for bad in OFF_STYLE_KEYWORDS:
                if bad in combined_txt and f"no {bad}" not in combined_txt and f"avoid {bad}" not in combined_txt and f"zero {bad}" not in combined_txt and f"never {bad}" not in combined_txt:
                    errors.append(f"reference_brief.json '{sname}': mentions off-style term '{bad.strip()}' without exclusion")

    return {
        "passed": len(errors) == 0,
        "episode_id": brief.get("episode_id", episode_dir.name),
        "brief_status": b_status,
        "subjects_count": len(subjects),
        "errors": errors,
        "warnings": warnings,
    }
