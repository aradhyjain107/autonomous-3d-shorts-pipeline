"""Master pipeline configuration aligned to Zack D. Films forensic specs."""

import os
import shutil
from pathlib import Path

ROOT_DIR = Path(os.environ.get("SHORTS_ROOT_DIR") or Path(__file__).resolve().parent.parent)
PIPELINE_DIR = ROOT_DIR / "pipeline"
EPISODES_DIR = ROOT_DIR / "episodes"
ASSETS_DIR = ROOT_DIR / "assets"
CURATED_ASSETS_DIR = ROOT_DIR / "assets_library"
VOICE_ASSETS_DIR = ASSETS_DIR / "voice"
STATE_DIR = ROOT_DIR / "state"
COMPOSIO_TARGETS_FILE = STATE_DIR / "composio_targets.json"
LOCK_FILE = STATE_DIR / "factory.lock"
PENDING_YT_FILE = STATE_DIR / "pending_youtube_uploads.json"
PUBLISH_QUEUE_FILE = STATE_DIR / "publish_queue.json"
DAILY_REVIEWS_DIR = STATE_DIR / "daily_reviews"
PATCH_BACKUPS_DIR = STATE_DIR / "patch_backups"
CREDS_DIR = ROOT_DIR / "credentials"

GOOGLE_DRIVE_MOUNT = Path(os.environ.get("SHORTS_GOOGLE_DRIVE_MOUNT") or (Path.home() / "GoogleDrive" / "My Drive"))
DRIVE_SHORTS_ROOT = GOOGLE_DRIVE_MOUNT / "ShortsFactory"

VENV_PYTHON = ROOT_DIR / ".venv" / "bin" / "python"
WHISPER_CLI = Path(
    shutil.which("whisper")
    or "/Library/Frameworks/Python.framework/Versions/3.13/bin/whisper"
)

# Dual-Engine Blender 5.3 Render Specification:
# Production renders run CYCLES GPU (OptiX on Colab L4/T4, Metal on Mac) with OIDN denoising
# for true IOR glass refraction, multi-bounce GI, and SSS skin; EEVEE remains available via SHORTS_RENDER_ENGINE=BLENDER_EEVEE.
RENDER_SPEC = {
    "engine": (os.environ.get("SHORTS_RENDER_ENGINE") or "CYCLES").strip().upper(),
    "width": 1080,
    "height": 1920,
    "fps": 30,
    "cycles_samples": 64,
    "cycles_lookdev_samples": 32,
    "cycles_adaptive_threshold": 0.02,
    "cycles_max_bounces": 6,
    "use_denoising": True,
    "samples_render": 24,
    "samples_lookdev": 24,
    "ao_samples": 8,
    "use_raytracing": True,
    "use_fast_gi": True,
    "use_motion_blur": True,
    "motion_blur_shutter": 0.45,
}

# Video / Delivery Targets (9:16 vertical unified master for YouTube Shorts & Instagram Reels)
VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
VIDEO_FPS = 30
VIDEO_CODEC = "libx264"
VIDEO_CRF = 18
VIDEO_PRESET = "medium"

# Audio Mastering Targets (unified dual-platform punch: YouTube Shorts native -14 LUFS, clean dynamics)
AUDIO_SAMPLE_RATE = 48000
TARGET_LUFS = -14.0
TARGET_LRA = 5.0
TARGET_TP = -1.0

# Dual-Platform Publish Window & Anti-Cannibalization Spacing (18:30–20:30 IST / 08:00–10:00 ET)
PUBLISH_SCHEDULE_SPEC = {
    "window_start_hour_ist": 18,
    "window_start_minute_ist": 30,
    "window_end_hour_ist": 20,
    "window_end_minute_ist": 30,
    "preferred_hour_ist": 18,
    "preferred_minute_ist": 30,
    "min_inter_post_hours": 20.0,
    "timezone_ist": "Asia/Kolkata",
    "equivalent_et_window": "08:00-10:00 ET",
}

# Disk Safety Guard (blocks full multi-frame Blender renders on low APFS headroom)
MIN_FREE_DISK_GB = 6.0

# Narrator Voice Profile (Full-precision bf16 Kokoro studio deadpan narrator + zero-dead-air pacing)
VOICE_TTS_MODEL = "mlx-community/Kokoro-82M-bf16"
VOICE_STUDIO_PACK = VOICE_ASSETS_DIR / "studio_deadpan_voice.safetensors"
VOICE_CUSTOM_REF_WAV = VOICE_ASSETS_DIR / "custom_studio_narrator.wav"
VOICE_ANCHOR_WAV = VOICE_ASSETS_DIR / "narrator_anchor.wav"
VOICE_ANCHOR_TEXT = (
    "Flip a sealed soda can upside down, and you will spot a deep curved dome pressed into the base. "
    "Inside a hot car, carbonation climbs toward ninety P S I, nearly three times a car tire. "
    "Just like a stone arch, that inward curve channels force straight into the thick outer rim."
)
VOICE_DESIGN_PROMPT = (
    "Tight, grounded, slightly deadpan American male science & engineering narrator (~118-132 Hz median F0); "
    "crisp natural consonants, downward declarative statement endings, rhythmic pacing, and zero dead air."
)
VOICE_PAUSE_SPEC = {
    "focus_pause_s": (0.02, 0.05),      # Tight micro-emphasis pocket without stalling rhythm
    "clause_pause_s": (0.02, 0.05),     # Seamless visual-cut breath inside or across clauses
    "sentence_pause_s": (0.03, 0.07),   # Combined with ~75ms consonant release pad => ~0.11s crisp breath
    "act_pivot_pause_s": (0.05, 0.09),  # Combined with ~75ms pad => ~0.14s act turn (zero dead air)
    "room_tone_dbfs": -60.0,            # Ultra-clean vocal booth floor
}

# Original Channel Caption System (calibrated >=3.3% of 1920px height, YT/IG mobile safe zone)
CAPTION_STYLE = {
    "font_path": "/System/Library/Fonts/Avenir Next.ttc",
    "font_index": 8,  # Avenir Next Heavy
    "font_name": "Avenir Next",
    "font_size": 76,  # ~66px rendered glyph box on 1080x1920 (~3.4% height)
    "bold": 1,
    "primary_colour": "&H00F7F9FC",
    "outline_colour": "&H000B0E14",
    "back_colour": "&H90000000",
    "accent_rgba": (255, 209, 102, 255),  # #FFD166 Warm Amber key-fact emphasis
    "primary_rgba": (247, 249, 252, 255),  # #F7F9FC Off-White
    "stroke_rgba": (11, 14, 20, 255),  # #0B0E14 Dark Charcoal
    "outline": 6.0,
    "shadow": 2.4,
    "alignment": 2,
    "center_y_pct": 72.5,  # 1392px center on 1080x1920 (clears Shorts & Reels bottom UI)
    "strip_height": 340,
    "margin_v": 528,
    "margin_l": 120,
    "margin_r": 120,
    "max_words_per_chunk": 3,
    "max_chars_per_line": 18,
}
