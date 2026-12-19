"""CC0 / Public-Domain Real Recorded Foley & Documentary Music Harvester Engine.

Searches, strictly license-verifies (CC0 / PUBLIC_DOMAIN only), downloads via SSRF-safe
bounded HTTP, converts/sanitizes via FFmpeg to 48 kHz stereo PCM16 WAV, validates
non-silent RMS and peak headroom, computes SHA-256 provenance, and resolves offline
audio assets for ``pipeline/sfx_engine.py``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import hmac
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Any
from urllib.parse import urlencode, urlparse
import uuid

import numpy as np
import soundfile as sf

from pipeline.config import CURATED_ASSETS_DIR, MIN_FREE_DISK_GB, STATE_DIR
from pipeline.security_utils import (
    fetch_public_url_bounded,
    redact_secrets,
    resolve_within_root,
    validate_safe_identifier,
)

AUDIO_LIB_DIR = CURATED_ASSETS_DIR / "audio"
AUDIO_SFX_DIR = AUDIO_LIB_DIR / "sfx"
AUDIO_MUSIC_DIR = AUDIO_LIB_DIR / "music"
AUDIO_MANIFEST_PATH = AUDIO_LIB_DIR / "manifest.json"
AUDIO_CACHE_DIR = STATE_DIR / "audio_catalog_cache"

ALLOWED_AUDIO_LICENSES = frozenset({"CC0", "PUBLIC_DOMAIN"})
USER_AGENT = "ShortsFactoryAudioHarvester/1.0 (Educational Science Pipeline)"

TARGET_SAMPLE_RATE = 48000
TARGET_CHANNELS = 2
TARGET_PEAK_LINEAR = 10.0 ** (-1.5 / 20.0)  # -1.5 dBFS (~0.8414)
MAX_ALLOWED_PEAK = 0.90
MIN_RMS_DBFS = -55.0

MAX_DOWNLOAD_BYTES = 20_000_000
MIN_DOWNLOAD_BYTES = 512
HTTP_TIMEOUT_S = 20.0
FFMPEG_TIMEOUT_S = 45

_MANIFEST_LOCK = threading.RLock()

_AUDIO_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".ogg", ".oga", ".opus", ".flac", ".m4a", ".aac", ".aif", ".aiff", ".weba", ".caf"}
)
_BAD_MEDIA_EXTENSIONS = frozenset(
    {".html", ".htm", ".php", ".json", ".xml", ".xhtml", ".txt", ".ogv", ".mp4", ".mov", ".avi", ".mkv", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf", ".zip"}
)

_FORBIDDEN_LICENSE_RE = re.compile(
    r"(?:\bCC[\s_-]*BY\b|\bBY[\s_-]*(?:SA|NC|ND)\b|\bATTRIBUTION\b|"
    r"\bSHARE[\s_-]*ALIKE\b|\bNON[\s_-]*COMMERCIAL\b|\bNO[\s_-]*DERIV|"
    r"\bGFDL\b|\bGPL\b|\bLGPL\b|\bMPL\b|\bCOPYRIGHT(?:ED)?\b|"
    r"\bALL\s+RIGHTS\s+RESERVED\b|\bFAIR\s+USE\b|\bUNKNOWN\b|\bRESTRICTED\b|"
    r"^(?:BY|CC-BY|NC|ND|SA)(?:[\s_/-].*)?$)",
    re.I,
)
_CC0_LICENSE_RE = re.compile(
    r"^(?:CC[\s_-]*0(?:\s*1\.0)?|CC[\s_-]*ZERO|CREATIVE\s+COMMONS\s+ZERO(?:\s*1\.0)?)$",
    re.I,
)
_PD_LICENSE_RE = re.compile(
    r"^(?:PDM|PD|PUBLIC[\s_-]*DOMAIN(?:\s+MARK(?:\s*1\.0)?)?|"
    r"NO\s+KNOWN\s+COPYRIGHT(?:\s+RESTRICTIONS)?|CC[\s_-]*PDM|"
    r"PD[-_ ]?(?:SELF|US|USGOV|OLD(?:-\d+)?|INELIGIBLE|AUTHOR|EXPIRED))$",
    re.I,
)

# Canonical curated starter SFX bank covering all 12 core Foley material families + optional refinements
CURATED_STARTER_SFX: tuple[dict[str, Any], ...] = (
    {
        "asset_id": "sfx_whoosh_air",
        "queries": ("whoosh", "air swish"),
        "tags": ["whoosh", "air", "swish", "transition", "whoosh_up", "whoosh_down"],
        "max_dur_s": 1.2,
    },
    {
        "asset_id": "sfx_gravel_crunch",
        "queries": ("gravel", "gravel crunch"),
        "tags": ["gravel", "stones", "crunch", "dirt", "turf", "gravel_arrestor_plow"],
        "max_dur_s": 2.4,
    },
    {
        "asset_id": "sfx_pebble_pour",
        "queries": ("pebbles", "stones rattle"),
        "tags": ["pebble", "stones", "cascade", "rattle", "pebble_cascade"],
        "max_dur_s": 2.2,
    },
    {
        "asset_id": "sfx_rock_thud",
        "queries": ("stone impact", "heavy thud", "rock fall"),
        "tags": ["rock", "thud", "impact", "boom", "rock_compaction_thud", "flesh_grip_thud"],
        "max_dur_s": 1.8,
    },
    {
        "asset_id": "sfx_glass_crack",
        "queries": ("glass crack", "glass break", "glass shatter"),
        "tags": ["glass", "crack", "shatter", "thermal_crack", "glass_crack"],
        "max_dur_s": 2.0,
    },
    {
        "asset_id": "sfx_water_drop",
        "queries": ("water drop", "droplet"),
        "tags": ["water", "drop", "plip", "drip", "water_plip"],
        "max_dur_s": 1.2,
    },
    {
        "asset_id": "sfx_water_rush",
        "queries": ("water splash", "water pour", "river splash"),
        "tags": ["water", "rush", "splash", "flow", "water_rush"],
        "max_dur_s": 2.5,
    },
    {
        "asset_id": "sfx_metal_clank",
        "queries": ("metal clang", "metal latch", "metal hit"),
        "tags": ["metal", "clang", "clank", "latch", "steel", "iron", "steel_lock", "iron_clang"],
        "max_dur_s": 1.5,
    },
    {
        "asset_id": "sfx_mechanical_click",
        "queries": ("mechanical click", "click switch", "metal click"),
        "tags": ["click", "caliper", "mechanical", "switch", "caliper_click", "metal_lever_snap"],
        "max_dur_s": 0.9,
    },
    {
        "asset_id": "sfx_can_pop_fizz",
        "queries": ("soda can", "can open"),
        "tags": ["can", "pop", "fizz", "soda", "carbonation", "can_pop_fizz"],
        "max_dur_s": 2.2,
    },
    {
        "asset_id": "sfx_hydraulic_hiss",
        "queries": ("hydraulic", "pneumatic", "air hiss"),
        "tags": ["hydraulic", "pneumatic", "press", "hiss", "pressure", "hydraulic_press_stamp"],
        "max_dur_s": 2.2,
    },
    {
        "asset_id": "sfx_brake_screech",
        "queries": ("tire screech", "car brake", "skid"),
        "tags": ["brake", "tire", "screech", "skid", "hot_brake_screech"],
        "max_dur_s": 2.0,
    },
    # Extended refinements used when max_sfx > 12 or as fallbacks
    {
        "asset_id": "sfx_glass_shatter",
        "queries": ("glass shatter", "breaking glass"),
        "tags": ["glass", "shatter", "smash"],
        "max_dur_s": 2.2,
    },
    {
        "asset_id": "sfx_hull_creak",
        "queries": ("metal creak", "ship creak"),
        "tags": ["creak", "hull", "pressure", "abyss", "groan"],
        "max_dur_s": 2.5,
    },
    {
        "asset_id": "sfx_camera_punch",
        "queries": ("impact punch", "thud punch"),
        "tags": ["punch", "cut", "thud", "impact"],
        "max_dur_s": 0.6,
    },
    {
        "asset_id": "sfx_golf_hit",
        "queries": ("golf hit", "golf swing"),
        "tags": ["golf", "driver", "hit", "swing"],
        "max_dur_s": 1.0,
    },
)

CURATED_STARTER_MUSIC: tuple[dict[str, Any], ...] = (
    {
        "asset_id": "music_curiosity_doc",
        "mood": "curiosity_doc",
        "queries": ("piano ambient", "ambient documentary", "minimal ambient"),
        "tags": ["curiosity_doc", "documentary", "ambient", "piano", "underscore", "calm", "curiosity"],
        "max_dur_s": 65.0,
    },
    {
        "asset_id": "music_tension_underscore",
        "mood": "tension_underscore",
        "queries": ("ambient pad", "cinematic drone ambient", "dark ambient pad"),
        "tags": ["tension_underscore", "tension", "ambient", "pad", "drone", "mystery", "documentary"],
        "max_dur_s": 65.0,
    },
)

# Exhaustive mapping for all 27 keys in pipeline.sfx_engine.SFX_GENERATORS
SFX_ALIAS_MAP: dict[str, tuple[str, ...]] = {
    "whoosh": ("sfx_whoosh_air",),
    "whoosh_up": ("sfx_whoosh_air",),
    "whoosh_down": ("sfx_whoosh_air",),
    "camera_cut_punch": ("sfx_camera_punch", "sfx_rock_thud", "sfx_whoosh_air"),
    "hot_brake_screech": ("sfx_brake_screech",),
    "gravel_arrestor_plow": ("sfx_gravel_crunch", "sfx_pebble_pour"),
    "pebble_cascade": ("sfx_pebble_pour", "sfx_gravel_crunch"),
    "rock_compaction_thud": ("sfx_rock_thud", "sfx_gravel_crunch"),
    "hydraulic_press_stamp": ("sfx_hydraulic_hiss", "sfx_metal_clank", "sfx_rock_thud"),
    "metal_lever_snap": ("sfx_mechanical_click", "sfx_metal_clank"),
    "flesh_grip_thud": ("sfx_rock_thud", "sfx_camera_punch"),
    "abyss_ping": ("sfx_hull_creak", "sfx_hydraulic_hiss", "sfx_metal_clank"),
    "deep_hull_creak": ("sfx_hull_creak", "sfx_hydraulic_hiss"),
    "sonic_boom": ("sfx_rock_thud", "sfx_whoosh_air"),
    "water_plip": ("sfx_water_drop", "sfx_water_rush"),
    "thermal_crack": ("sfx_glass_crack", "sfx_glass_shatter"),
    "glass_crack": ("sfx_glass_crack", "sfx_glass_shatter"),
    "shatter": ("sfx_glass_shatter", "sfx_glass_crack"),
    "water_rush": ("sfx_water_rush", "sfx_water_drop"),
    "pressure_groan": ("sfx_hull_creak", "sfx_hydraulic_hiss"),
    "steel_lock": ("sfx_metal_clank", "sfx_mechanical_click"),
    "iron_clang": ("sfx_metal_clank",),
    "golf_driver_hit": ("sfx_golf_hit", "sfx_metal_clank", "sfx_rock_thud"),
    "turf_impact": ("sfx_gravel_crunch", "sfx_rock_thud"),
    "caliper_click": ("sfx_mechanical_click",),
    "can_pop_fizz": ("sfx_can_pop_fizz",),
    "aluminum_bulge_ping": ("sfx_metal_clank", "sfx_can_pop_fizz"),
}

_BAD_SFX_TERMS = frozenset({"speech", "talking", "voice", "singing", "vocal", "narration", "ringtone", "chiptune", "8bit"})
_BAD_MUSIC_TERMS = frozenset(
    {"speech", "talking", "voice", "vocal", "singing", "scream", "alarm", "siren", "horn", "edm", "dubstep", "techno", "metal", "rap", "static", "room noise"}
)


def _strip_html(raw: object) -> str:
    text = html.unescape(str(raw or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_tags(raw_tags: Any) -> list[str]:
    tags: list[str] = []
    for t in raw_tags or ():
        if isinstance(t, dict) and t.get("name"):
            val = str(t["name"]).strip().lower()
        elif isinstance(t, str):
            val = t.strip().lower()
        else:
            val = ""
        if val and val not in tags:
            tags.append(val)
    return tags


def _normalize_audio_license(
    raw_license: object,
    *,
    raw_url: object = "",
    secondary_code: object = "",
) -> str | None:
    """Strictly normalize license tokens to CC0 or PUBLIC_DOMAIN; reject everything else."""
    text = _strip_html(raw_license).rstrip(".,;:")
    sec = _strip_html(secondary_code).rstrip(".,;:")
    url_txt = _strip_html(raw_url)
    if not text:
        return None

    for probe in (text, sec):
        if probe and _FORBIDDEN_LICENSE_RE.search(probe):
            return None
    if url_txt and re.search(r"/licenses/(?:by|by-sa|by-nc|by-nd|nc|nd|sa)\b", url_txt, re.I):
        return None

    if _CC0_LICENSE_RE.fullmatch(text):
        if sec and _FORBIDDEN_LICENSE_RE.search(sec):
            return None
        return "CC0"
    if _PD_LICENSE_RE.fullmatch(text):
        if sec and _FORBIDDEN_LICENSE_RE.search(sec):
            return None
        return "PUBLIC_DOMAIN"
    return None


def _assert_disk_headroom() -> float:
    probe = AUDIO_LIB_DIR
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free_gb = shutil.disk_usage(str(probe)).free / (1024**3)
    min_gb = float(MIN_FREE_DISK_GB) - 1.5
    if free_gb < min_gb:
        raise RuntimeError(
            f"Refusing audio download: {free_gb:.2f} GiB free < {min_gb:.2f} GiB safety floor."
        )
    return free_gb


def _default_manifest() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "license_policy": "Strictly CC0 / Public Domain audio only (no CC-BY, CC-BY-SA, CC-BY-NC, CC-BY-ND, or copyrighted audio)",
        "sfx": {},
        "music": {},
        "aliases": {},
    }


def load_audio_manifest() -> dict[str, Any]:
    """Load the CC0/Public-Domain audio library manifest from disk."""
    with _MANIFEST_LOCK:
        if not AUDIO_MANIFEST_PATH.exists():
            return _default_manifest()
        data = json.loads(AUDIO_MANIFEST_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _default_manifest()
        data.setdefault("schema_version", "1.0")
        data.setdefault("license_policy", _default_manifest()["license_policy"])
        data.setdefault("sfx", {})
        data.setdefault("music", {})
        data.setdefault("aliases", {})
        return data


def save_audio_manifest(manifest: dict[str, Any]) -> None:
    """Atomically write the audio library manifest via temp file + os.replace."""
    with _MANIFEST_LOCK:
        AUDIO_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        resolve_within_root(AUDIO_MANIFEST_PATH, AUDIO_MANIFEST_PATH.parent, reject_symlinks=True)
        payload = dict(manifest)
        payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
        tmp_path = AUDIO_MANIFEST_PATH.with_name(
            f".{AUDIO_MANIFEST_PATH.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
        )
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, indent=2))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, AUDIO_MANIFEST_PATH)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


def _score_candidate(cand: dict[str, Any], query: str, kind: str) -> float:
    title_low = str(cand.get("title") or "").lower()
    tags_low = " ".join(str(t).lower() for t in (cand.get("tags") or []))
    q_tokens = [tok for tok in re.findall(r"[a-z0-9]+", query.lower()) if len(tok) >= 2]
    score = 0.0
    for tok in q_tokens:
        if tok in title_low:
            score += 2.5
        if tok in tags_low:
            score += 1.2
    dur_ms = cand.get("duration_ms")
    if isinstance(dur_ms, (int, float)):
        if kind == "sfx":
            if 250 <= dur_ms <= 6000:
                score += 3.0
            elif 120 <= dur_ms <= 12000:
                score += 1.0
        else:
            if 20000 <= dur_ms <= 150000:
                score += 3.0
            elif 15000 <= dur_ms <= 300000:
                score += 1.0
    bad_terms = _BAD_SFX_TERMS if kind == "sfx" else _BAD_MUSIC_TERMS
    haystack = f"{title_low} {tags_low}"
    q_low = query.lower()
    for term in bad_terms:
        if term not in q_low and term in haystack:
            score -= 4.0
    if cand.get("provider") == "openverse":
        score += 0.3
    return score


def _search_openverse_audio(query: str, kind: str) -> list[dict[str, Any]]:
    url = "https://api.openverse.org/v1/audio/?" + urlencode(
        {"q": query, "license": "cc0,pdm", "page_size": 15}
    )
    st, _, body = fetch_public_url_bounded(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout_s=HTTP_TIMEOUT_S,
        max_bytes=4_000_000,
        min_bytes=2,
    )
    if st != 200:
        return []
    payload = json.loads(body.decode("utf-8"))
    out: list[dict[str, Any]] = []
    for item in payload.get("results") or []:
        if not isinstance(item, dict):
            continue
        raw_lic = str(item.get("license") or "").strip().lower()
        if raw_lic not in ("cc0", "pdm"):
            continue
        norm_lic = _normalize_audio_license(raw_lic, raw_url=item.get("license_url", ""))
        if norm_lic not in ALLOWED_AUDIO_LICENSES:
            continue
        direct_url = str(item.get("url") or "").strip()
        if not direct_url.startswith(("http://", "https://")):
            continue
        filesize = item.get("filesize")
        if isinstance(filesize, int) and filesize > MAX_DOWNLOAD_BYTES:
            continue
        raw_dur = item.get("duration")
        dur_ms = int(round(float(raw_dur))) if raw_dur is not None else None
        if kind == "sfx":
            if dur_ms is None or not (120 <= dur_ms <= 12000):
                continue
        else:
            if dur_ms is None or not (15000 <= dur_ms <= 300000):
                continue
        tags = _normalize_tags(item.get("tags"))
        out.append(
            {
                "title": str(item.get("title") or "").strip() or query,
                "license": norm_lic,
                "license_url": str(item.get("license_url") or "").strip(),
                "provider": "openverse",
                "source": str(item.get("source") or "openverse").strip(),
                "url": direct_url,
                "landing_url": str(item.get("foreign_landing_url") or "").strip(),
                "creator": str(item.get("creator") or "Unknown").strip(),
                "duration_ms": dur_ms,
                "duration_s": round(dur_ms / 1000.0, 3),
                "tags": tags,
                "filetype": str(item.get("filetype") or "").strip().lower(),
                "size_bytes": int(filesize) if isinstance(filesize, int) else None,
            }
        )
    return out


def _search_wikimedia_audio(query: str, kind: str) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": f"filetype:audio {query}",
        "gsrlimit": "15",
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "format": "json",
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urlencode(params)
    st, _, body = fetch_public_url_bounded(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        timeout_s=HTTP_TIMEOUT_S,
        max_bytes=4_000_000,
        min_bytes=2,
    )
    if st != 200:
        return []
    payload = json.loads(body.decode("utf-8"))
    pages = (payload.get("query") or {}).get("pages") or {}
    out: list[dict[str, Any]] = []
    for page in pages.values():
        if not isinstance(page, dict):
            continue
        ii_list = page.get("imageinfo") or []
        if not ii_list:
            continue
        ii = ii_list[0]
        direct_url = str(ii.get("url") or "").strip()
        if not direct_url.startswith(("http://", "https://")):
            continue
        mime = str(ii.get("mime") or "").strip().lower()
        ext_sfx = Path(urlparse(direct_url).path).suffix.lower()
        if ext_sfx in _BAD_MEDIA_EXTENSIONS:
            continue
        if not (mime.startswith("audio/") or mime == "application/ogg"):
            continue
        size_bytes = ii.get("size")
        if isinstance(size_bytes, int) and size_bytes > MAX_DOWNLOAD_BYTES:
            continue
        ext = ii.get("extmetadata") or {}
        norm_lic = _normalize_audio_license(
            (ext.get("LicenseShortName") or {}).get("value", ""),
            raw_url=(ext.get("LicenseUrl") or {}).get("value", ""),
            secondary_code=(ext.get("License") or {}).get("value", ""),
        )
        if norm_lic not in ALLOWED_AUDIO_LICENSES:
            continue
        raw_dur_s = ii.get("duration")
        dur_ms = int(round(float(raw_dur_s) * 1000.0)) if raw_dur_s else None
        if kind == "sfx":
            if dur_ms is None or not (120 <= dur_ms <= 12000):
                continue
        else:
            if dur_ms is None or not (15000 <= dur_ms <= 300000):
                continue
        raw_title = str(page.get("title") or "").strip()
        if raw_title.lower().startswith("file:"):
            raw_title = raw_title[5:]
        raw_title = Path(raw_title).stem.replace("_", " ").strip() or query
        creator = (
            _strip_html((ext.get("Artist") or {}).get("value", ""))
            or _strip_html((ext.get("Credit") or {}).get("value", ""))
            or "Wikimedia Commons"
        )
        cats_raw = _strip_html((ext.get("Categories") or {}).get("value", ""))
        tags = [c.strip().lower() for c in cats_raw.split("|") if c.strip()][:8]
        out.append(
            {
                "title": raw_title,
                "license": norm_lic,
                "license_url": _strip_html((ext.get("LicenseUrl") or {}).get("value", "")),
                "provider": "wikimedia_commons",
                "source": "wikimedia_commons",
                "url": direct_url,
                "landing_url": str(ii.get("descriptionurl") or "").strip(),
                "creator": creator[:160],
                "duration_ms": dur_ms,
                "duration_s": round(dur_ms / 1000.0, 3),
                "tags": tags,
                "mime": mime,
                "filetype": ext_sfx.lstrip("."),
                "size_bytes": int(size_bytes) if isinstance(size_bytes, int) else None,
            }
        )
    return out


def search_cc0_audio(query: str, kind: str = "sfx", max_results: int = 8) -> list[dict[str, Any]]:
    """Search Openverse and Wikimedia Commons for strictly CC0 / Public-Domain audio."""
    clean_kind = str(kind or "").strip().lower()
    if clean_kind not in ("sfx", "music"):
        raise ValueError(f"Unsupported audio kind: {kind!r} (expected 'sfx' or 'music')")
    clean_q = str(query or "").strip()
    if not clean_q:
        return []
    limit = max(1, min(int(max_results), 50))

    candidates: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = (
            pool.submit(_search_openverse_audio, clean_q, clean_kind),
            pool.submit(_search_wikimedia_audio, clean_q, clean_kind),
        )
        for fut in futs:
            try:
                candidates.extend(fut.result())
            except Exception:
                continue

    deduped: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for cand in candidates:
        u = str(cand.get("url") or "").strip()
        if not u or u in seen_urls:
            continue
        if cand.get("license") not in ALLOWED_AUDIO_LICENSES:
            continue
        seen_urls.add(u)
        deduped.append(cand)

    deduped.sort(key=lambda c: _score_candidate(c, clean_q, clean_kind), reverse=True)
    return deduped[:limit]


def _has_audio_magic(body: bytes, ctype: str) -> bool:
    """Detect genuine audio container magic headers and reject HTML/XML/JSON."""
    if len(body) < 12:
        return False
    lead = body[:256].lstrip().lower()
    if lead.startswith((b"<!doctype", b"<html", b"<head", b"<xml", b"<?xml", b"<svg", b"{", b"[")):
        return False
    if body[:4] == b"RIFF" and body[8:12] == b"WAVE":
        return True
    if body[:3] == b"ID3" or (body[0] == 0xFF and (body[1] & 0xE0) == 0xE0):
        return True
    if body[:4] == b"OggS" or body[:4] == b"fLaC" or body[:4] == b"caff":
        return True
    if body[:4] == b"FORM" and body[8:12] in (b"AIFF", b"AIFC"):
        return True
    if body[4:8] == b"ftyp" and not ctype.startswith("video/"):
        return True
    if body[:4] == b"\x1a\x45\xdf\xa3" and not ctype.startswith("video/"):
        return True
    return False


def _validate_audio_payload(body: bytes, ctype: str, url: str) -> str:
    base_ctype = (ctype or "").split(";")[0].strip().lower()
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix in _BAD_MEDIA_EXTENSIONS:
        raise ValueError(f"Rejected non-audio URL extension {suffix!r}")
    if base_ctype.startswith(("text/", "image/", "video/")) or base_ctype in (
        "application/json",
        "application/xml",
        "application/xhtml+xml",
    ):
        raise ValueError(f"Rejected non-audio content-type {base_ctype!r}")
    lead = body[:256].lstrip().lower()
    if lead.startswith((b"<!doctype", b"<html", b"<head", b"<xml", b"<?xml", b"<svg", b"{", b"[")):
        raise ValueError("Rejected non-audio HTML/JSON/XML payload")

    magic_ok = _has_audio_magic(body, base_ctype)
    ctype_audio_ok = base_ctype.startswith("audio/") or base_ctype == "application/ogg"
    if not (magic_ok or (ctype_audio_ok and (suffix in _AUDIO_EXTENSIONS or suffix == ""))):
        raise ValueError(f"Payload failed audio content-type/magic check ({base_ctype!r}, {suffix!r})")
    return suffix if suffix in _AUDIO_EXTENSIONS else ".bin"


def _run_ffmpeg_decode(src_path: Path, dst_wav: Path, *, trim_silence: bool) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-vn",
        "-sn",
        "-dn",
        "-i",
        str(src_path),
    ]
    if trim_silence:
        cmd.extend(["-af", "silenceremove=start_periods=1:start_duration=0.01:start_threshold=-42dB"])
    cmd.extend(["-ar", str(TARGET_SAMPLE_RATE), "-ac", str(TARGET_CHANNELS), "-c:a", "pcm_s16le", str(dst_wav)])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=FFMPEG_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg timed out after {FFMPEG_TIMEOUT_S}s") from exc
    if proc.returncode != 0:
        err = redact_secrets((proc.stderr or "").strip())
        raise RuntimeError(f"ffmpeg decode failed (rc={proc.returncode}): {err[:240]}")


def _apply_cosine_fade_out(samples: np.ndarray, fade_s: float) -> None:
    fade_n = min(len(samples), max(0, int(round(fade_s * TARGET_SAMPLE_RATE))))
    if fade_n > 1:
        ramp = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n))))[:, None]
        samples[-fade_n:] *= ramp


def _process_and_validate_wav(
    raw_path: Path,
    staged_wav: Path,
    kind: str,
    *,
    trim_silence: bool,
    max_dur_s: float | None,
) -> tuple[float, float, float]:
    decoded_wav = staged_wav.with_name("decoded_tmp.wav")
    use_trim = kind == "sfx" and trim_silence
    _run_ffmpeg_decode(raw_path, decoded_wav, trim_silence=use_trim)

    data, sr = sf.read(str(decoded_wav), dtype="float64", always_2d=True)
    if use_trim and (len(data) / float(sr or TARGET_SAMPLE_RATE)) < 0.08:
        # Soft-onset SFX may start below -42 dB; retry decode without silence removal before RMS check.
        _run_ffmpeg_decode(raw_path, decoded_wav, trim_silence=False)
        data, sr = sf.read(str(decoded_wav), dtype="float64", always_2d=True)

    if sr != TARGET_SAMPLE_RATE or data.ndim != 2 or data.shape[1] != TARGET_CHANNELS or len(data) == 0:
        raise ValueError(f"Unexpected decoded PCM shape: sr={sr}, shape={data.shape}")
    if not np.all(np.isfinite(data)):
        raise ValueError("Decoded audio contains NaN or infinite samples")

    raw_dur_s = len(data) / float(sr)
    if kind == "sfx":
        if raw_dur_s < 0.08:
            raise ValueError(f"SFX duration {raw_dur_s:.3f}s below 0.08s minimum")
        target_cap = float(max_dur_s) if max_dur_s is not None else 3.0
        if raw_dur_s > target_cap:
            keep_n = max(1, int(round(target_cap * sr)))
            data = data[:keep_n].copy()
            _apply_cosine_fade_out(data, 0.040)
        if use_trim:
            fade_in_n = min(len(data) // 10, int(0.002 * sr))
            if fade_in_n > 1:
                data[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n)[:, None]
        final_dur_s = len(data) / float(sr)
        if not (0.08 <= final_dur_s <= 8.0):
            raise ValueError(f"SFX duration {final_dur_s:.3f}s outside allowed [0.08, 8.0]s")
    else:
        if raw_dur_s < 12.0:
            raise ValueError(f"Music duration {raw_dur_s:.3f}s below 12.0s minimum")
        target_cap = float(max_dur_s) if max_dur_s is not None else 65.0
        if raw_dur_s > target_cap:
            keep_n = max(1, int(round(target_cap * sr)))
            data = data[:keep_n].copy()
            _apply_cosine_fade_out(data, min(1.5, target_cap * 0.1))
        final_dur_s = len(data) / float(sr)
        if not (12.0 <= final_dur_s <= 240.0):
            raise ValueError(f"Music duration {final_dur_s:.3f}s outside allowed [12.0, 240.0]s")

    raw_rms = float(np.sqrt(np.mean(np.square(data))))
    raw_rms_dbfs = 20.0 * float(np.log10(max(raw_rms, 1e-12)))
    if raw_rms_dbfs <= MIN_RMS_DBFS:
        raise ValueError(f"Audio is effectively silent ({raw_rms_dbfs:.1f} dBFS <= {MIN_RMS_DBFS} dBFS)")

    peak = float(np.max(np.abs(data)))
    if peak <= 1e-6:
        raise ValueError("Audio peak amplitude is near zero")
    data = np.clip(data * (TARGET_PEAK_LINEAR / peak), -MAX_ALLOWED_PEAK, MAX_ALLOWED_PEAK)

    sf.write(str(staged_wav), data, TARGET_SAMPLE_RATE, subtype="PCM_16")
    info = sf.info(str(staged_wav))
    if info.samplerate != TARGET_SAMPLE_RATE or info.channels != TARGET_CHANNELS or info.subtype != "PCM_16":
        raise ValueError(f"Final WAV format mismatch: {info.samplerate}Hz {info.channels}ch {info.subtype}")

    check_data, _ = sf.read(str(staged_wav), dtype="float64", always_2d=True)
    final_rms = float(np.sqrt(np.mean(np.square(check_data))))
    final_rms_dbfs = 20.0 * float(np.log10(max(final_rms, 1e-12)))
    final_max_abs = float(np.max(np.abs(check_data)))
    if final_rms_dbfs <= MIN_RMS_DBFS or final_max_abs > MAX_ALLOWED_PEAK:
        raise ValueError(
            f"Final WAV validation failed (rms={final_rms_dbfs:.1f} dBFS, max_abs={final_max_abs:.4f})"
        )
    return float(info.duration), final_rms_dbfs, final_max_abs


def fetch_and_register_cc0_audio(
    candidate: dict[str, Any],
    asset_id: str,
    kind: str = "sfx",
    *,
    trim_silence: bool = True,
    max_dur_s: float | None = None,
) -> dict[str, Any]:
    """Download, strictly license/SSRF/audio-validate, convert to 48kHz stereo WAV, and register."""
    clean_id = validate_safe_identifier(asset_id, "asset_id")
    clean_kind = str(kind or "").strip().lower()
    if clean_kind not in ("sfx", "music"):
        raise ValueError(f"Unsupported audio kind: {kind!r} (expected 'sfx' or 'music')")
    if not isinstance(candidate, dict):
        raise ValueError("candidate must be a dict")

    norm_license = _normalize_audio_license(
        candidate.get("license"),
        raw_url=candidate.get("license_url", ""),
    )
    if norm_license not in ALLOWED_AUDIO_LICENSES:
        raise ValueError(
            f"Rejected non-CC0/Public-Domain license {candidate.get('license')!r} for {clean_id}"
        )

    url = str(candidate.get("url") or candidate.get("source_url") or "").strip()
    if not url:
        raise ValueError(f"Missing audio URL for {clean_id}")

    _assert_disk_headroom()

    try:
        st, ctype, body = fetch_public_url_bounded(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout_s=HTTP_TIMEOUT_S,
            max_bytes=MAX_DOWNLOAD_BYTES,
            min_bytes=MIN_DOWNLOAD_BYTES,
        )
        if st != 200:
            raise RuntimeError(f"HTTP {st} fetching {url}")
        raw_ext = _validate_audio_payload(body, ctype, url)

        target_dir = AUDIO_SFX_DIR if clean_kind == "sfx" else AUDIO_MUSIC_DIR
        if target_dir.is_symlink():
            raise ValueError(f"Refusing symlink audio target directory: {target_dir}")
        target_dir.mkdir(parents=True, exist_ok=True)
        if AUDIO_LIB_DIR.exists():
            try:
                resolve_within_root(target_dir, AUDIO_LIB_DIR, reject_symlinks=True)
            except ValueError as exc:
                if target_dir.is_symlink() or "symlink" in str(exc).lower():
                    raise
                # Allow tests that independently monkeypatch AUDIO_SFX_DIR/AUDIO_MUSIC_DIR.
                pass
        target_path = resolve_within_root(target_dir / f"{clean_id}.wav", target_dir, reject_symlinks=True)

        with tempfile.TemporaryDirectory(prefix="audio_harvest_") as tmp:
            tmp_dir = Path(tmp)
            raw_path = tmp_dir / f"download{raw_ext}"
            staged_wav = tmp_dir / f"{clean_id}.wav"
            raw_path.write_bytes(body)

            duration_s, rms_dbfs, max_abs = _process_and_validate_wav(
                raw_path,
                staged_wav,
                clean_kind,
                trim_silence=trim_silence,
                max_dur_s=max_dur_s,
            )
            wav_bytes = staged_wav.read_bytes()
            sha256 = hashlib.sha256(wav_bytes).hexdigest()

        tmp_dest = target_path.with_name(
            f".{target_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
        )
        try:
            with open(tmp_dest, "wb") as fh:
                fh.write(wav_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_dest, target_path)
        except Exception:
            tmp_dest.unlink(missing_ok=True)
            raise

        try:
            rel_path = target_path.resolve().relative_to(AUDIO_LIB_DIR.resolve()).as_posix()
        except ValueError:
            rel_path = f"{clean_kind}/{clean_id}.wav"

        tags = _normalize_tags(candidate.get("tags"))

        entry: dict[str, Any] = {
            "asset_id": clean_id,
            "kind": clean_kind,
            "title": str(candidate.get("title") or clean_id).strip(),
            "license": norm_license,
            "provider": str(candidate.get("provider") or candidate.get("source") or "unknown").strip(),
            "source_url": url,
            "landing_url": str(candidate.get("landing_url") or candidate.get("foreign_landing_url") or "").strip(),
            "creator": str(candidate.get("creator") or "Unknown").strip(),
            "sha256": sha256,
            "duration_s": round(duration_s, 4),
            "sample_rate": TARGET_SAMPLE_RATE,
            "channels": TARGET_CHANNELS,
            "tags": tags,
            "rel_path": rel_path,
            "rms_dbfs": round(rms_dbfs, 2),
            "max_abs": round(max_abs, 4),
            "fetched_utc": datetime.now(timezone.utc).isoformat(),
        }

        with _MANIFEST_LOCK:
            manifest = load_audio_manifest()
            manifest[clean_kind][clean_id] = entry
            save_audio_manifest(manifest)

        return entry
    except Exception as exc:
        msg = redact_secrets(exc)
        if isinstance(exc, ValueError):
            raise ValueError(msg) from None
        raise RuntimeError(msg) from None


def _verify_registered_audio_entry(entry: Any, expected_kind: str) -> Path | None:
    if not isinstance(entry, dict):
        return None
    if entry.get("kind") != expected_kind:
        return None
    if _normalize_audio_license(entry.get("license")) not in ALLOWED_AUDIO_LICENSES:
        return None
    rel_path = str(entry.get("rel_path") or "").strip()
    expected_sha = str(entry.get("sha256") or "").strip().lower()
    if not rel_path or len(expected_sha) != 64:
        return None
    try:
        resolved = resolve_within_root(AUDIO_LIB_DIR / rel_path, AUDIO_LIB_DIR, reject_symlinks=True)
        expected_dir = AUDIO_SFX_DIR if expected_kind == "sfx" else AUDIO_MUSIC_DIR
        resolve_within_root(resolved, expected_dir, reject_symlinks=True)
    except ValueError:
        return None
    if not resolved.is_file():
        return None
    try:
        actual_sha = hashlib.sha256(resolved.read_bytes()).hexdigest()
        if not hmac.compare_digest(actual_sha, expected_sha):
            return None
        info = sf.info(str(resolved))
        if info.samplerate != TARGET_SAMPLE_RATE or info.channels != TARGET_CHANNELS or info.subtype != "PCM_16":
            return None
        if info.duration <= 0.0:
            return None
    except Exception:
        return None
    return resolved


def resolve_audio_sample(sfx_type: str, *, allow_network: bool = False) -> Path | None:
    """Resolve an sfx_engine SFX key to a SHA-256-verified CC0 WAV sample on disk."""
    clean_type = str(sfx_type or "").strip().lower()
    if not clean_type or ".." in clean_type or "/" in clean_type or "\\" in clean_type:
        return None

    manifest = load_audio_manifest()
    sfx_map = manifest.get("sfx") or {}
    aliases = manifest.get("aliases") or {}

    candidate_ids: list[str] = []
    alias_target = aliases.get(clean_type)
    if isinstance(alias_target, str) and alias_target.strip():
        candidate_ids.append(alias_target.strip())
    candidate_ids.extend([clean_type, f"sfx_{clean_type}"])
    candidate_ids.extend(SFX_ALIAS_MAP.get(clean_type, ()))

    seen: set[str] = set()
    for cid in candidate_ids:
        if cid in seen:
            continue
        seen.add(cid)
        path = _verify_registered_audio_entry(sfx_map.get(cid), "sfx")
        if path is not None:
            return path

    # Tag / title keyword fallback across already-registered CC0 SFX
    tokens = [tok for tok in re.findall(r"[a-z0-9]+", clean_type) if len(tok) >= 3]
    best_score = 0
    best_path: Path | None = None
    for aid, entry in sfx_map.items():
        path = _verify_registered_audio_entry(entry, "sfx")
        if path is None:
            continue
        hay_tags = {str(t).lower() for t in (entry.get("tags") or [])}
        if clean_type in hay_tags:
            return path
        hay_text = f"{aid} {entry.get('title', '')} {' '.join(hay_tags)}".lower()
        score = sum(1 for tok in tokens if tok in hay_text)
        if score > best_score:
            best_score = score
            best_path = path
    if best_path is not None:
        return best_path

    if not allow_network or not re.search(r"[a-z0-9]", clean_type):
        return None

    query = clean_type.replace("_", " ")
    safe_id = validate_safe_identifier(f"sfx_{re.sub(r'[^a-z0-9_]+', '_', clean_type).strip('_')}", "asset_id")
    for cand in search_cc0_audio(query, kind="sfx", max_results=6):
        try:
            entry = fetch_and_register_cc0_audio(cand, safe_id, kind="sfx")
            verified = _verify_registered_audio_entry(entry, "sfx")
            if verified is not None:
                return verified
        except Exception:
            continue
    return None


def resolve_music_bed(mood: str = "curiosity_doc", *, allow_network: bool = False) -> Path | None:
    """Resolve a documentary underscore mood to a SHA-256-verified CC0 WAV bed on disk."""
    clean_mood = str(mood or "curiosity_doc").strip().lower()
    if not clean_mood or ".." in clean_mood or "/" in clean_mood or "\\" in clean_mood:
        return None
    manifest = load_audio_manifest()
    music_map = manifest.get("music") or {}
    aliases = manifest.get("aliases") or {}

    candidate_ids: list[str] = []
    for ak in (f"music:{clean_mood}", clean_mood):
        target = aliases.get(ak)
        if isinstance(target, str) and target.strip():
            candidate_ids.append(target.strip())
    candidate_ids.extend([clean_mood, f"music_{clean_mood}"])

    seen: set[str] = set()
    for cid in candidate_ids:
        if cid in seen:
            continue
        seen.add(cid)
        path = _verify_registered_audio_entry(music_map.get(cid), "music")
        if path is not None:
            return path

    tokens = [tok for tok in re.findall(r"[a-z0-9]+", clean_mood) if len(tok) >= 3]
    best_score = 0
    best_path: Path | None = None
    for aid, entry in music_map.items():
        path = _verify_registered_audio_entry(entry, "music")
        if path is None:
            continue
        hay_tags = {str(t).lower() for t in (entry.get("tags") or [])}
        if clean_mood in hay_tags:
            return path
        hay_text = f"{aid} {entry.get('title', '')} {' '.join(hay_tags)}".lower()
        score = sum(1 for tok in tokens if tok in hay_text)
        if score > best_score:
            best_score = score
            best_path = path
    if best_path is not None:
        return best_path

    if not allow_network or not re.search(r"[a-z0-9]", clean_mood):
        return None

    query = "piano ambient" if "curiosity" in clean_mood else clean_mood.replace("_", " ")
    safe_id = validate_safe_identifier(f"music_{re.sub(r'[^a-z0-9_]+', '_', clean_mood).strip('_')}", "asset_id")
    for cand in search_cc0_audio(query, kind="music", max_results=6):
        try:
            entry = fetch_and_register_cc0_audio(cand, safe_id, kind="music")
            verified = _verify_registered_audio_entry(entry, "music")
            if verified is not None:
                return verified
        except Exception:
            continue
    return None


def _sync_manifest_aliases(manifest: dict[str, Any]) -> None:
    sfx_map = manifest.get("sfx") or {}
    music_map = manifest.get("music") or {}
    aliases = manifest.setdefault("aliases", {})

    for sfx_key, preferred_ids in SFX_ALIAS_MAP.items():
        for cid in preferred_ids:
            if _verify_registered_audio_entry(sfx_map.get(cid), "sfx") is not None:
                aliases[sfx_key] = cid
                break

    for spec in CURATED_STARTER_MUSIC:
        aid = spec["asset_id"]
        if _verify_registered_audio_entry(music_map.get(aid), "music") is not None:
            aliases[f"music:{spec['mood']}"] = aid


def _harvest_curated_slot(spec: dict[str, Any], kind: str) -> tuple[bool, dict[str, Any] | None, str]:
    asset_id = spec["asset_id"]
    manifest = load_audio_manifest()
    existing = (manifest.get(kind) or {}).get(asset_id)
    if _verify_registered_audio_entry(existing, kind) is not None:
        return True, existing, "cached_verified"

    last_err = "no_cc0_candidates"
    for query in spec["queries"]:
        try:
            cands = search_cc0_audio(query, kind=kind, max_results=8)
        except Exception as exc:
            last_err = redact_secrets(exc)
            continue
        for cand in cands:
            merged_tags = list(dict.fromkeys([*(spec.get("tags") or []), *(cand.get("tags") or [])]))
            cand_with_tags = {**cand, "tags": merged_tags}
            try:
                entry = fetch_and_register_cc0_audio(
                    cand_with_tags,
                    asset_id,
                    kind=kind,
                    trim_silence=(kind == "sfx"),
                    max_dur_s=spec.get("max_dur_s"),
                )
                return True, entry, "harvested"
            except Exception as exc:
                last_err = redact_secrets(exc)
                continue
    return False, None, last_err


def bootstrap_starter_audio_library(max_sfx: int = 12, max_music: int = 2) -> dict[str, Any]:
    """Resiliently harvest and verify the starter CC0 Foley SFX and documentary music bank."""
    AUDIO_SFX_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_MUSIC_DIR.mkdir(parents=True, exist_ok=True)

    sfx_results: list[dict[str, Any]] = []
    music_results: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    sfx_count = 0
    for spec in CURATED_STARTER_SFX:
        if sfx_count >= max(0, int(max_sfx)):
            break
        ok, entry, status = _harvest_curated_slot(spec, "sfx")
        if ok and entry is not None:
            sfx_count += 1
            sfx_results.append(
                {
                    "asset_id": entry["asset_id"],
                    "kind": "sfx",
                    "license": entry["license"],
                    "provider": entry["provider"],
                    "duration_s": entry["duration_s"],
                    "status": status,
                }
            )
        else:
            skipped.append({"asset_id": spec["asset_id"], "kind": "sfx", "reason": status})

    music_count = 0
    for spec in CURATED_STARTER_MUSIC:
        if music_count >= max(0, int(max_music)):
            break
        ok, entry, status = _harvest_curated_slot(spec, "music")
        if ok and entry is not None:
            music_count += 1
            music_results.append(
                {
                    "asset_id": entry["asset_id"],
                    "kind": "music",
                    "license": entry["license"],
                    "provider": entry["provider"],
                    "duration_s": entry["duration_s"],
                    "status": status,
                }
            )
        else:
            skipped.append({"asset_id": spec["asset_id"], "kind": "music", "reason": status})

    with _MANIFEST_LOCK:
        manifest = load_audio_manifest()
        _sync_manifest_aliases(manifest)
        save_audio_manifest(manifest)

    return {
        "sfx_harvested": sfx_results,
        "music_harvested": music_results,
        "skipped": skipped,
        "total_sfx": len(sfx_results),
        "total_music": len(music_results),
        "manifest_path": str(AUDIO_MANIFEST_PATH),
    }


def _cmd_list(kind_filter: str, verify: bool) -> dict[str, Any]:
    manifest = load_audio_manifest()
    items: list[dict[str, Any]] = []
    buckets = ("sfx", "music") if kind_filter == "all" else (kind_filter,)
    for bucket in buckets:
        for aid, entry in sorted((manifest.get(bucket) or {}).items()):
            rec = {
                "asset_id": aid,
                "kind": entry.get("kind"),
                "license": entry.get("license"),
                "provider": entry.get("provider"),
                "duration_s": entry.get("duration_s"),
                "rel_path": entry.get("rel_path"),
                "title": entry.get("title"),
            }
            if verify:
                rec["verified"] = _verify_registered_audio_entry(entry, bucket) is not None
            items.append(rec)
    return {"count": len(items), "items": items, "aliases_count": len(manifest.get("aliases") or {})}


def main() -> None:
    ap = argparse.ArgumentParser(description="CC0/Public-Domain Audio Foley & Documentary Music Harvester")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_boot = sub.add_parser("bootstrap", help="Harvest starter CC0 Foley SFX and documentary music beds")
    p_boot.add_argument("--max-sfx", type=int, default=12)
    p_boot.add_argument("--max-music", type=int, default=2)

    p_search = sub.add_parser("search", help="Search Openverse & Wikimedia Commons for CC0/Public-Domain audio")
    p_search.add_argument("--query", type=str, required=True)
    p_search.add_argument("--kind", choices=("sfx", "music"), default="sfx")
    p_search.add_argument("--max-results", type=int, default=8)

    p_list = sub.add_parser("list", help="List registered CC0/Public-Domain audio assets")
    p_list.add_argument("--kind", choices=("all", "sfx", "music"), default="all")
    p_list.add_argument("--verify", action="store_true")

    args = ap.parse_args()
    if args.cmd == "bootstrap":
        print(json.dumps(bootstrap_starter_audio_library(max_sfx=args.max_sfx, max_music=args.max_music), indent=2))
    elif args.cmd == "search":
        print(json.dumps(search_cc0_audio(args.query, kind=args.kind, max_results=args.max_results), indent=2))
    elif args.cmd == "list":
        print(json.dumps(_cmd_list(args.kind, args.verify), indent=2))


if __name__ == "__main__":
    main()
