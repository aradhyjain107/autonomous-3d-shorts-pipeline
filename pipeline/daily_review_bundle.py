"""Evening review bundle generator: extracts 1fps qa_sheet, 4 key stills, audio stats & full telemetry."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from pipeline.config import DAILY_REVIEWS_DIR, EPISODES_DIR, STATE_DIR
from pipeline.qa_auditor import check_visual_diversity_1fps, make_qa_contact_sheet, probe_video_metrics
from pipeline.topic_engine import load_history
from pipeline.upgrade_engine import pull_post_upload_metrics, sync_analytics_snapshot_to_drive

IST = ZoneInfo("Asia/Kolkata")


def _probe_audio_silences(mp4_path: Path) -> dict:
    """Measure LUFS, LRA, Peak, and pause gaps >= 0.18s cleanly from retained master MP4."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(mp4_path),
        "-filter_complex",
        "ebur128=peak=true,silencedetect=noise=-35dB:d=0.18",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
    log = res.stderr
    lufs = lra = peak = None
    for pat, key in (
        (r"I:\s*([-\d.]+)\s*LUFS", "lufs"),
        (r"LRA:\s*([-\d.]+)\s*LU", "lra"),
        (r"Peak:\s*([-\d.]+)\s*dBFS", "peak"),
    ):
        matches = re.findall(pat, log)
        if matches:
            val = float(matches[-1])
            if key == "lufs":
                lufs = val
            elif key == "lra":
                lra = val
            else:
                peak = val
    silences = []
    for st, en, dur in re.findall(
        r"silence_start:\s*([0-9.]+).*?silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)",
        log,
        flags=re.S,
    ):
        silences.append({"start_s": float(st), "end_s": float(en), "duration_s": float(dur)})
    return {"lufs": lufs, "lra": lra, "peak_dbfs": peak, "pauses_ge_018s": silences}


def _extract_key_stills(mp4_path: Path, out_dir: Path, duration_s: float) -> list[str]:
    """Extract 4 representative 1080x1920 stills (hook, pivot, climax, payoff) for Argon vision audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    marks = [
        ("still_01_hook.png", min(1.5, max(0.3, duration_s * 0.04))),
        ("still_02_pivot.png", round(duration_s * 0.30, 2)),
        ("still_03_climax.png", round(duration_s * 0.65, 2)),
        ("still_04_payoff.png", max(duration_s - 2.2, duration_s * 0.90)),
    ]
    saved = []
    for name, ts in marks:
        out_p = out_dir / name
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(mp4_path),
                "-frames:v",
                "1",
                str(out_p),
            ],
            check=True,
            timeout=30,
        )
        saved.append(str(out_p))
    return saved


def _parse_iso_ts(ts_str: str | None) -> float:
    if not ts_str:
        return 0.0
    try:
        return datetime.fromisoformat(str(ts_str).replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def _collect_published_episodes(days_window: int = 5, require_platform_id: bool = False) -> list[dict]:
    """Identify distinct uploaded episodes in the last `days_window` days (plus active master MP4s)."""
    hist = load_history()
    by_ep: dict[str, dict] = {}
    cutoff = datetime.now(timezone.utc).timestamp() - days_window * 86400

    for up in hist.get("uploads", []):
        if up.get("dry_run"):
            continue
        ts_str = up.get("timestamp")
        rt_str = up.get("youtube_retried_utc")
        ts_val = _parse_iso_ts(ts_str)
        rt_val = _parse_iso_ts(rt_str)
        ts = max(ts_val, rt_val)
        eff_ts_str = rt_str if rt_val > ts_val else ts_str
        if ts < cutoff:
            continue
        v_raw = Path(str(up.get("video", "")))
        ep_slug = v_raw.parent.name if v_raw.parent.name not in (".", "") else v_raw.stem.replace("_master", "")
        local_mp4 = EPISODES_DIR / ep_slug / f"{ep_slug}_master.mp4"
        if not local_mp4.exists() and v_raw.exists():
            local_mp4 = v_raw

        yt = (up.get("platforms") or {}).get("youtube") or {}
        ig = (up.get("platforms") or {}).get("instagram") or {}
        if require_platform_id and not (yt.get("video_id") or ig.get("media_id")):
            continue

        entry = by_ep.setdefault(
            ep_slug,
            {
                "episode_id": ep_slug,
                "title": up.get("title", ""),
                "master_mp4": str(local_mp4),
                "youtube_video_id": None,
                "youtube_url": None,
                "instagram_media_id": None,
                "instagram_permalink": None,
                "upload_timestamp_utc": eff_ts_str,
            },
        )
        if eff_ts_str and ts > _parse_iso_ts(entry.get("upload_timestamp_utc")):
            entry["upload_timestamp_utc"] = eff_ts_str
        if yt.get("video_id"):
            entry["youtube_video_id"] = yt["video_id"]
            entry["youtube_url"] = yt.get("url")
        if ig.get("media_id"):
            entry["instagram_media_id"] = ig["media_id"]
            entry["instagram_permalink"] = ig.get("permalink")

    return list(by_ep.values())


def _extract_ig_watch_s(ig_metrics: dict) -> float | None:
    if "avg_watch_time_s" in ig_metrics and ig_metrics["avg_watch_time_s"] is not None:
        return float(ig_metrics["avg_watch_time_s"])
    raw_ms = ig_metrics.get("ig_reels_avg_watch_time")
    if raw_ms is None:
        return None
    val = float(raw_ms)
    return val / 1000.0 if val > 300.0 else val


def _check_episode_development(ep_id: str, live: dict, prev_ep: dict) -> list[str]:
    """Return concrete significant-development reasons for an already-reviewed episode."""
    reasons: list[str] = []
    yt = live.get("youtube") or {}
    ya = live.get("youtube_analytics") or {}
    ig = live.get("instagram") or {}
    ig_m = ig.get("metrics") or {}

    prev_yt = prev_ep.get("youtube") or {}
    prev_ig = prev_ep.get("instagram") or {}

    cur_yt_views = int(yt.get("view_count") or 0) if yt.get("status") == "ok" else None
    prev_yt_views = int(prev_yt.get("views") or 0) if prev_yt.get("views") is not None else None
    cur_ig_views = int(ig_m.get("views") or 0) if ig.get("status") == "ok" else None
    prev_ig_views = int(prev_ig.get("views") or 0) if prev_ig.get("views") is not None else None

    for plat, cur_v, prev_v in (("YT", cur_yt_views, prev_yt_views), ("IG", cur_ig_views, prev_ig_views)):
        if cur_v is None:
            continue
        if prev_v is None:
            prev_v = 0
        dv = cur_v - prev_v
        rel = dv / max(1, prev_v) if prev_v >= 100 else 0.0
        if dv >= 2500 or (dv >= 1000 and (prev_v < 100 or rel >= 0.25)):
            reasons.append(f"{ep_id}:{plat}_views_surge(+{dv}, {prev_v}->{cur_v})")
        for m in (5000, 10000, 25000, 50000, 100000):
            if prev_v < m <= cur_v:
                reasons.append(f"{ep_id}:{plat}_milestone_{m}({cur_v})")
                break

    # Delayed YouTube Analytics v2 rows appearing for the first time
    cur_ana_rows = len(((ya.get("data") or {}).get("rows") or []))
    prev_had_0_rows = str(prev_yt.get("analytics_v2_status") or "").endswith("0_rows")
    if cur_ana_rows > 0 and prev_had_0_rows:
        reasons.append(f"{ep_id}:yt_analytics_v2_rows_arrived({cur_ana_rows})")

    # Meaningful comments/shares/saves or total engagement surge
    cur_yt_comm = int(yt.get("comment_count") or 0) if yt.get("comment_count") is not None else 0
    prev_yt_comm = int(prev_yt.get("comments") or 0)
    cur_yt_likes = int(yt.get("like_count") or 0) if yt.get("like_count") is not None else 0
    prev_yt_likes = int(prev_yt.get("likes") or 0)

    d_ig_intent = (
        max(0, int(ig_m.get("comments") or 0) - int(prev_ig.get("comments") or 0))
        + max(0, int(ig_m.get("shares") or 0) - int(prev_ig.get("shares") or 0))
        + max(0, int(ig_m.get("saved") or 0) - int(prev_ig.get("saved") or 0))
    ) if ig.get("status") == "ok" else 0
    d_comm_intent = max(0, cur_yt_comm - prev_yt_comm) + d_ig_intent
    d_yt_react = max(0, cur_yt_likes - prev_yt_likes) + max(0, cur_yt_comm - prev_yt_comm)
    d_ig_inter = (
        max(0, int(ig_m.get("total_interactions") or 0) - int(prev_ig.get("total_interactions") or 0))
        if ig.get("status") == "ok" and prev_ig.get("total_interactions") is not None
        else 0
    )
    if d_comm_intent >= 5:
        reasons.append(f"{ep_id}:high_intent_engagement(+{d_comm_intent} comments/shares/saves)")
    elif max(d_yt_react, d_ig_inter) >= 15:
        reasons.append(f"{ep_id}:engagement_surge(+{max(d_yt_react, d_ig_inter)} interactions)")

    # Significant IG Reels retention / skip-rate inflection (min 200 views to filter early noise)
    if cur_ig_views is not None and cur_ig_views >= 200 and ig.get("status") == "ok":
        cur_skip = ig_m.get("reels_skip_rate")
        prev_skip = prev_ig.get("reels_skip_rate_3s_pct", prev_ig.get("reels_skip_rate"))
        if cur_skip is not None and prev_skip is not None and abs(float(cur_skip) - float(prev_skip)) >= 3.0:
            reasons.append(f"{ep_id}:ig_skip_rate_shift({float(prev_skip):.1f}%->{float(cur_skip):.1f}%)")
        cur_ws = _extract_ig_watch_s(ig_m)
        prev_ws = _extract_ig_watch_s(prev_ig)
        if cur_ws is not None and prev_ws is not None and abs(cur_ws - prev_ws) >= 2.0:
            reasons.append(f"{ep_id}:ig_watch_time_shift({prev_ws:.1f}s->{cur_ws:.1f}s)")

    return reasons


def _fetch_and_sync_telemetry(
    episodes: list[dict],
    date_str: str,
    use_cache: bool = True,
    max_cache_age_s: int = 1800,
) -> tuple[dict[str, dict], dict, dict]:
    review_dir = DAILY_REVIEWS_DIR / date_str
    review_dir.mkdir(parents=True, exist_ok=True)
    cache_p = review_dir / "live_telemetry_cache.json"
    if use_cache and cache_p.exists():
        age_s = datetime.now(timezone.utc).timestamp() - cache_p.stat().st_mtime
        if 0 <= age_s <= max_cache_age_s:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if all(ep["episode_id"] in cached.get("by_ep", {}) for ep in episodes):
                return cached["by_ep"], cached["yt_all"], cached["ig_all"]

    by_ep: dict[str, dict] = {}
    yt_all: dict = {}
    ig_all: dict = {}
    for ep in episodes:
        ep_id = ep["episode_id"]
        metrics_live = pull_post_upload_metrics(
            youtube_video_id=ep.get("youtube_video_id"),
            instagram_media_id=ep.get("instagram_media_id"),
        )
        by_ep[ep_id] = metrics_live
        yt_all[ep_id] = {
            "public": metrics_live.get("youtube"),
            "analytics": metrics_live.get("youtube_analytics"),
        }
        ig_all[ep_id] = metrics_live.get("instagram")

    cache_p.write_text(
        json.dumps({"date_ist": date_str, "by_ep": by_ep, "yt_all": yt_all, "ig_all": ig_all}, indent=2),
        encoding="utf-8",
    )
    try:
        sync_analytics_snapshot_to_drive(date_str, yt_all, ig_all)
    except Exception:
        pass
    return by_ep, yt_all, ig_all


def evaluate_council_trigger(date_str: str | None = None, days_window: int = 14) -> dict:
    """Zero-LLM gate: invoke Argon Council ONLY on new uploads OR significant page telemetry developments."""
    if not date_str:
        date_str = datetime.now(IST).strftime("%Y-%m-%d")

    review_dir = DAILY_REVIEWS_DIR / date_str
    review_dir.mkdir(parents=True, exist_ok=True)
    handoff_p = DAILY_REVIEWS_DIR / "latest_handoff.json"
    handoff = json.loads(handoff_p.read_text(encoding="utf-8")) if handoff_p.exists() else {}
    telem_summary = handoff.get("telemetry_summary") or {}
    last_fetched_ts = _parse_iso_ts(telem_summary.get("fetched_utc"))
    reviewed_eps = set(handoff.get("episodes_reviewed") or [])
    prev_eps = telem_summary.get("episodes") or {}

    episodes = _collect_published_episodes(days_window=days_window, require_platform_id=True)
    if not episodes:
        gate = {
            "date_ist": date_str,
            "checked_utc": datetime.now(timezone.utc).isoformat(),
            "invoke_council": False,
            "reasons": ["no_published_episodes_found"],
            "new_uploads": [],
            "significant_developments": [],
            "episodes_checked": [],
        }
        (review_dir / "council_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
        return gate

    by_ep, _, _ = _fetch_and_sync_telemetry(episodes, date_str, use_cache=False)

    new_uploads: list[str] = []
    significant_devs: list[str] = []
    prev_subs = telem_summary.get("youtube_channel_subscribers")
    max_cur_subs: int | None = None

    for ep in episodes:
        ep_id = ep["episode_id"]
        up_ts = _parse_iso_ts(ep.get("upload_timestamp_utc"))
        live = by_ep[ep_id]
        yt_subs = (live.get("youtube") or {}).get("channel_follower_count")
        if yt_subs is not None:
            max_cur_subs = max(int(yt_subs), max_cur_subs or 0)

        is_unreviewed = ep_id not in reviewed_eps and ep_id not in prev_eps
        uploaded_after_council = last_fetched_ts > 0 and up_ts > last_fetched_ts
        if is_unreviewed or uploaded_after_council:
            new_uploads.append(ep_id)
        elif ep_id in prev_eps:
            significant_devs.extend(_check_episode_development(ep_id, live, prev_eps[ep_id]))

    if prev_subs is not None and max_cur_subs is not None and (max_cur_subs - int(prev_subs)) >= 10:
        significant_devs.append(f"channel:yt_subscribers_surge({prev_subs}->{max_cur_subs})")

    reasons: list[str] = []
    if new_uploads:
        reasons.append(f"new_uploads({len(new_uploads)}): {', '.join(new_uploads)}")
    if significant_devs:
        reasons.extend(significant_devs)
    invoke = bool(new_uploads or significant_devs)
    if not invoke:
        reasons.append("no_new_uploads_and_no_significant_telemetry_developments")

    gate = {
        "date_ist": date_str,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "last_council_fetched_utc": telem_summary.get("fetched_utc"),
        "invoke_council": invoke,
        "reasons": reasons,
        "new_uploads": new_uploads,
        "significant_developments": significant_devs,
        "episodes_checked": [e["episode_id"] for e in episodes],
    }
    (review_dir / "council_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    return gate


def build_evening_review_bundle(date_str: str | None = None, days_window: int = 14) -> dict:
    """Prepare complete temporary inspection bundle & live telemetry for the nightly Argon Council."""
    if not date_str:
        date_str = datetime.now(IST).strftime("%Y-%m-%d")

    review_dir = DAILY_REVIEWS_DIR / date_str
    bundle_root = review_dir / "bundle"
    bundle_root.mkdir(parents=True, exist_ok=True)

    episodes = _collect_published_episodes(days_window=days_window, require_platform_id=True)
    by_ep, _, _ = _fetch_and_sync_telemetry(episodes, date_str, use_cache=True)
    results: list[dict] = []

    for ep in episodes:
        ep_id = ep["episode_id"]
        ep_bundle = bundle_root / ep_id
        ep_bundle.mkdir(parents=True, exist_ok=True)
        mp4 = Path(ep["master_mp4"])
        metrics_live = by_ep[ep_id]

        probe = {}
        stills = []
        qa_sheet = None
        if mp4.exists():
            probe = probe_video_metrics(mp4)
            probe.update(check_visual_diversity_1fps(mp4))
            probe["audio_detail"] = _probe_audio_silences(mp4)
            qa_sheet = str(make_qa_contact_sheet(mp4, ep_bundle / "qa_sheet.jpg", fps=1.0))
            stills = _extract_key_stills(mp4, ep_bundle, duration_s=float(probe["duration_s"]))

        # Pull lightweight script/fact-check/qa metadata from saved metadata dir or live episode dir
        meta_dir = DAILY_REVIEWS_DIR / "metadata" / ep_id
        ep_src_dir = EPISODES_DIR / ep_id
        context_docs = {}
        for doc_name in (
            "script.json",
            "fact_check.md",
            "reference_brief.json",
            "episode_benchmark_manifest.json",
            "qa_report.json",
            "beat_timings.json",
        ):
            for cand in (
                ep_src_dir / doc_name,
                ep_src_dir / "build" / doc_name,
                ep_src_dir / "build" / "benchmarks" / doc_name,
                meta_dir / doc_name,
            ):
                if cand.exists():
                    dest = ep_bundle / doc_name
                    shutil.copy2(cand, dest)
                    context_docs[doc_name] = str(dest)
                    break

        ep_summary = {
            **ep,
            "telemetry": metrics_live,
            "video_audio_probe": probe,
            "qa_sheet": qa_sheet,
            "stills": stills,
            "context_docs": context_docs,
        }
        (ep_bundle / "telemetry.json").write_text(json.dumps(ep_summary, indent=2), encoding="utf-8")
        results.append(ep_summary)

    manifest_out = {
        "date_ist": date_str,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "episode_count": len(results),
        "episodes": results,
    }
    (review_dir / "bundle_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    return manifest_out


def prune_review_bundle_images(date_str: str | None = None) -> dict:
    """Delete temporary extracted stills & contact sheets once Argon reports have finalized."""
    if not date_str:
        date_str = datetime.now(IST).strftime("%Y-%m-%d")
    bundle_root = DAILY_REVIEWS_DIR / date_str / "bundle"
    removed = 0
    freed_bytes = 0
    if bundle_root.exists():
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            for f in bundle_root.rglob(ext):
                freed_bytes += f.stat().st_size
                f.unlink()
                removed += 1
    return {"date_ist": date_str, "removed_images": removed, "freed_bytes": freed_bytes}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Nightly Argon Council trigger gate & review bundle")
    parser.add_argument("--check-trigger", action="store_true", help="Poll telemetry and check if Argon Council is needed")
    parser.add_argument("--build-bundle", action="store_true", help="Build full evening bundle with qa_sheet & stills")
    parser.add_argument("--prune", action="store_true", help="Delete temporary review bundle PNG/JPG files")
    parser.add_argument("--date", default=None, help="IST YYYY-MM-DD override")
    args = parser.parse_args()

    if args.check_trigger:
        print(json.dumps(evaluate_council_trigger(date_str=args.date), indent=2))
    elif args.build_bundle:
        print(json.dumps(build_evening_review_bundle(date_str=args.date), indent=2))
    elif args.prune:
        print(json.dumps(prune_review_bundle_images(date_str=args.date), indent=2))
    else:
        parser.print_help()
