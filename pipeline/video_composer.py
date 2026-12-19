"""FFmpeg video mastering: PNG frames + voice + Foley SFX + sidechain-ducked bed + ASS captions."""

import os
import subprocess
from pathlib import Path

from pipeline.config import (
    AUDIO_SAMPLE_RATE,
    CAPTION_STYLE,
    MIN_FREE_DISK_GB,
    TARGET_LRA,
    TARGET_LUFS,
    TARGET_TP,
    VIDEO_CODEC,
    VIDEO_CRF,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_PRESET,
)


def assert_disk_headroom(
    target_dir: Path,
    min_free_gb: float = MIN_FREE_DISK_GB,
    missing_frames_estimate: int | None = None,
) -> float:
    """Block heavy renders if APFS free space falls below safe headroom (scales fairly on small resumed tails)."""
    import shutil

    eff_min_gb = float(min_free_gb)
    if missing_frames_estimate is not None and missing_frames_estimate < 120:
        eff_min_gb = max(0.65, min(eff_min_gb, 0.55 + (max(0, int(missing_frames_estimate)) * 0.002)))
    elif missing_frames_estimate is not None and missing_frames_estimate < 250:
        eff_min_gb = max(1.4, min(eff_min_gb, 1.2 + (max(0, int(missing_frames_estimate)) * 0.002)))

    target = Path(target_dir)
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(str(target))
    free_gb = usage.free / (1024**3)
    if free_gb < eff_min_gb:
        raise RuntimeError(
            f"Insufficient disk space ({free_gb:.2f} GB free < {eff_min_gb:.2f} GB required) before render."
        )
    return free_gb


def build_audio_mix_filter_complex(
    duration_sec: float,
    voice_idx: int = 1,
    sfx_idx: int = 2,
    bed_idx: int = 3,
    out_label: str = "aout",
) -> str:
    """Build unified FFmpeg mastering filter_complex shared identically by preview and final MP4 master."""
    dur_s = f"{max(0.05, float(duration_sec)):.3f}"
    sr = int(AUDIO_SAMPLE_RATE)
    return (
        f"[{voice_idx}:a]highpass=f=75,aresample={sr},aformat=sample_rates={sr}:channel_layouts=stereo,"
        f"apad=whole_dur={dur_s},asplit=3[vm][vsx][vsb];"
        f"[{sfx_idx}:a]aresample={sr},aformat=sample_rates={sr}:channel_layouts=stereo,"
        f"volume=0.82,apad=whole_dur={dur_s}[sfx_pad];"
        f"[sfx_pad][vsx]sidechaincompress=threshold=0.06:ratio=2.0:attack=12:release=160[sxk];"
        f"[{bed_idx}:a]aresample={sr},aformat=sample_rates={sr}:channel_layouts=stereo,"
        f"highpass=f=65,lowpass=f=4800,equalizer=f=130:t=q:w=1.2:g=-2.5,"
        f"equalizer=f=2800:t=q:w=1.0:g=-4.5,volume=0.10,apad=whole_dur={dur_s}[bed_pad];"
        f"[bed_pad][vsb]sidechaincompress=threshold=0.035:ratio=3.0:attack=20:release=420[bdk];"
        f"[vm][sxk][bdk]amix=inputs=3:duration=first:normalize=0,"
        f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP}:LRA={TARGET_LRA}:linear=true,"
        r"aeval=if(isnan(val(0))\,0\,val(0))|if(isnan(val(1))\,0\,val(1)):c=stereo,"
        f"aresample={sr},alimiter=limit=0.891:level=0:attack=5:release=60[{out_label}]"
    )


def master_episode_video(
    frames_pattern: str,
    voice_wav: Path,
    sfx_wav: Path,
    bed_wav: Path,
    captions_concat: Path,
    out_mp4: Path,
    duration_sec: float,
) -> Path:
    """Assemble final 9:16 MP4 at calibrated documentary LUFS with dynamic mobile-safe caption Y."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    strip_h = int(CAPTION_STYLE.get("strip_height", 340))
    center_y_px = (float(CAPTION_STYLE.get("center_y_pct", 72.5)) / 100.0) * VIDEO_HEIGHT
    overlay_y = max(0, min(VIDEO_HEIGHT - strip_h, int(round(center_y_px - strip_h * 0.5))))

    # Unified mastering chain: -14.0 LUFS / LRA 5.0 / TP -1.0 with sidechain ducking and voice-pocket EQ
    audio_fc = build_audio_mix_filter_complex(
        duration_sec=duration_sec,
        voice_idx=1,
        sfx_idx=2,
        bed_idx=3,
        out_label="aout",
    )
    filter_complex = (
        f"{audio_fc};"
        f"[0:v]fps={VIDEO_FPS},format=rgb24[vbase];"
        f"[4:v]fps={VIDEO_FPS},format=rgba[cap];"
        f"[vbase][cap]overlay=0:{overlay_y}:eof_action=pass:format=rgb,format=yuv420p[vout]"
    )

    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(VIDEO_FPS),
        "-i",
        frames_pattern,
        "-i",
        str(voice_wav),
        "-i",
        str(sfx_wav),
        "-i",
        str(bed_wav),
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(captions_concat),
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-t",
        f"{duration_sec:.3f}",
        "-c:v",
        VIDEO_CODEC,
        "-preset",
        VIDEO_PRESET,
        "-crf",
        str(VIDEO_CRF),
        "-profile:v",
        "high",
        "-level",
        "4.1",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(VIDEO_FPS),
        "-bf",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ac",
        "2",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(tmp_mp4),
    ]
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_mp4, out_mp4)
    except Exception:
        tmp_mp4.unlink(missing_ok=True)
        raise
    return out_mp4


def remux_episode_audio(
    existing_mp4: Path,
    voice_wav: Path,
    sfx_wav: Path,
    bed_wav: Path,
    out_mp4: Path,
    duration_sec: float,
) -> Path:
    """Losslessly copy video from ``existing_mp4`` (-c:v copy) and mux freshly mastered audio via unified filter_complex."""
    if not Path(existing_mp4).exists():
        raise FileNotFoundError(f"Cannot remux audio: existing master MP4 not found: {existing_mp4}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    audio_fc = build_audio_mix_filter_complex(
        duration_sec=duration_sec,
        voice_idx=1,
        sfx_idx=2,
        bed_idx=3,
        out_label="aout",
    )
    tmp_mp4 = out_mp4.with_suffix(".remux.tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(existing_mp4),
        "-i",
        str(voice_wav),
        "-i",
        str(sfx_wav),
        "-i",
        str(bed_wav),
        "-filter_complex",
        audio_fc,
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-t",
        f"{duration_sec:.3f}",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-ac",
        "2",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(tmp_mp4),
    ]
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_mp4, out_mp4)
    except Exception:
        tmp_mp4.unlink(missing_ok=True)
        raise
    return out_mp4
