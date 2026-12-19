"""Autonomous experiment log, zero-quota telemetry aggregator, analytics sync & YT quota retry queue."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from pipeline.composio_client import execute_tool, has_active_connection, resolve_account_selector
from pipeline.config import (
    CREDS_DIR,
    DRIVE_SHORTS_ROOT,
    GOOGLE_DRIVE_MOUNT,
    PENDING_YT_FILE,
    STATE_DIR,
)

EXPERIMENTS_FILE = STATE_DIR / "experiments.json"
LA_TZ = ZoneInfo("America/Los_Angeles")


def load_experiments() -> dict:
    if not EXPERIMENTS_FILE.exists():
        return {"experiments": [], "active_standards": {}}
    return json.loads(EXPERIMENTS_FILE.read_text(encoding="utf-8"))


def save_experiments(data: dict) -> None:
    EXPERIMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = EXPERIMENTS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, EXPERIMENTS_FILE)


def log_experiment(
    experiment_id: str,
    episode_id: str,
    hypothesis: str,
    changes: list[str],
    judge_verdict: str,
    judge_scores: dict[str, float],
    qa_metrics: dict | None = None,
    learnings: str = "",
) -> dict:
    """Append or update an iteration experiment with Judge scores and measured telemetry."""
    data = load_experiments()
    entry = {
        "experiment_id": experiment_id,
        "episode_id": episode_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": hypothesis,
        "changes": changes,
        "judge_verdict": judge_verdict,
        "judge_scores": judge_scores,
        "qa_metrics": qa_metrics or {},
        "learnings": learnings,
    }
    exps = [e for e in data.get("experiments", []) if e.get("experiment_id") != experiment_id]
    exps.append(entry)
    data["experiments"] = exps
    save_experiments(data)
    return entry


def fetch_youtube_public_stats(youtube_video_id: str) -> dict:
    """Pull public YT Shorts stats & metadata via yt-dlp with 0 Data API quota cost."""
    yt_dlp_bin = shutil.which("yt-dlp") or "/opt/homebrew/bin/yt-dlp"
    url = f"https://youtube.com/shorts/{youtube_video_id}"
    try:
        res = subprocess.run(
            [yt_dlp_bin, "--skip-download", "--dump-json", url],
            capture_output=True,
            text=True,
            timeout=45,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {"status": "error", "provider": "yt_dlp", "detail": res.stderr.strip()[:400]}
        d = json.loads(res.stdout)
        return {
            "status": "ok",
            "provider": "yt_dlp_zero_quota",
            "video_id": youtube_video_id,
            "title": d.get("title"),
            "description": d.get("description"),
            "tags": d.get("tags") or [],
            "duration": d.get("duration"),
            "view_count": d.get("view_count") or 0,
            "like_count": d.get("like_count") or 0,
            "comment_count": d.get("comment_count") or 0,
            "channel_follower_count": d.get("channel_follower_count"),
            "upload_date": d.get("upload_date"),
        }
    except Exception as exc:
        from pipeline.security_utils import redact_secrets

        return {"status": "error", "provider": "yt_dlp", "detail": redact_secrets(exc)[:400]}


def fetch_youtube_analytics(
    youtube_video_id: str | None = None,
    yt_account: str | None = None,
    days_back: int = 14,
) -> dict:
    """Query YouTube Analytics v2 API (separate from Data API quota) including engagedViews & traffic sources."""
    from pipeline.security_utils import redact_secrets

    if not has_active_connection("youtube"):
        return {"status": "pending_user_auth"}
    try:
        acct = resolve_account_selector("youtube", yt_account)
        today_la = datetime.now(LA_TZ).date()
        start_d = (today_la - timedelta(days=days_back)).isoformat()
        end_d = (today_la + timedelta(days=1)).isoformat()
        core_metrics = (
            "views,estimatedMinutesWatched,averageViewDuration,"
            "averageViewPercentage,likes,comments,shares,subscribersGained"
        )
        rich_metrics = core_metrics + ",engagedViews"
        payload = {
            "ids": "channel==MINE",
            "startDate": start_d,
            "endDate": end_d,
            "metrics": rich_metrics,
            "dimensions": "video",
            "maxResults": 25,
            "sort": "-views",
        }
        if youtube_video_id:
            payload["filters"] = f"video=={youtube_video_id}"
        try:
            res = execute_tool("YOUTUBE_QUERY_ANALYTICS", data=payload, account=acct, timeout=90)
        except Exception:
            payload["metrics"] = core_metrics
            res = execute_tool("YOUTUBE_QUERY_ANALYTICS", data=payload, account=acct, timeout=90)

        traffic_sources = None
        if youtube_video_id:
            try:
                ts_payload = {
                    "ids": "channel==MINE",
                    "startDate": start_d,
                    "endDate": end_d,
                    "metrics": "views,estimatedMinutesWatched",
                    "dimensions": "insightTrafficSourceType",
                    "filters": f"video=={youtube_video_id}",
                    "sort": "-views",
                }
                ts_res = execute_tool("YOUTUBE_QUERY_ANALYTICS", data=ts_payload, account=acct, timeout=60)
                traffic_sources = ts_res.get("data")
            except Exception:
                traffic_sources = None

        return {
            "status": "ok",
            "provider": "youtube_analytics_v2",
            "account": acct,
            "data": res.get("data"),
            "traffic_sources": traffic_sources,
            "log_id": res.get("logId"),
        }
    except Exception as exc:
        return {"status": "error", "provider": "youtube_analytics_v2", "detail": redact_secrets(exc)[:400]}


def fetch_instagram_insights(instagram_media_id: str, ig_account: str | None = None) -> dict:
    """Pull complete Instagram Reels Insights without leaking OAuth tokens in URLs or exception logs."""
    from urllib.parse import urlencode
    from pipeline.security_utils import redact_secrets, validate_numeric_id

    try:
        clean_media_id = validate_numeric_id(instagram_media_id, "instagram_media_id")
    except ValueError as exc:
        return {"status": "error", "detail": str(exc)}

    ig_cfg_path = CREDS_DIR / "instagram_config.json"
    metrics = [
        "views",
        "reach",
        "likes",
        "comments",
        "shares",
        "saved",
        "total_interactions",
        "ig_reels_video_view_total_time",
        "ig_reels_avg_watch_time",
        "reels_skip_rate",
    ]
    extra_conversion_metrics = ["follows", "profile_visits"]
    if has_active_connection("instagram"):
        try:
            acct = resolve_account_selector("instagram", ig_account)
            res = execute_tool(
                "INSTAGRAM_GET_IG_MEDIA_INSIGHTS",
                data={"ig_media_id": clean_media_id, "metric": metrics},
                account=acct,
                timeout=90,
            )
            flat: dict[str, float | int] = {}
            for item in (res.get("data") or {}).get("data") or []:
                vals = item.get("values") or []
                if item.get("name") and vals:
                    flat[item["name"]] = vals[0].get("value")
            try:
                conv_res = execute_tool(
                    "INSTAGRAM_GET_IG_MEDIA_INSIGHTS",
                    data={"ig_media_id": clean_media_id, "metric": extra_conversion_metrics},
                    account=acct,
                    timeout=45,
                )
                for item in (conv_res.get("data") or {}).get("data") or []:
                    vals = item.get("values") or []
                    if item.get("name") and vals:
                        flat[item["name"]] = vals[0].get("value")
            except Exception:
                pass
            return {
                "status": "ok",
                "provider": "composio",
                "account": acct,
                "metrics": flat,
                "raw": res.get("data"),
                "log_id": res.get("logId"),
            }
        except Exception as exc:
            return {"status": "error", "provider": "composio", "detail": redact_secrets(exc)[:400]}
    if ig_cfg_path.exists():
        try:
            cfg = json.loads(ig_cfg_path.read_text(encoding="utf-8"))
            query = urlencode({"metric": ",".join(metrics)})
            req = urllib.request.Request(
                f"https://graph.facebook.com/v22.0/{clean_media_id}/insights?{query}",
                headers={"Authorization": f"Bearer {cfg['access_token']}"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_data = json.loads(resp.read().decode("utf-8"))
                flat_g: dict[str, float | int] = {}
                for item in raw_data.get("data") or []:
                    vals = item.get("values") or []
                    if item.get("name") and vals:
                        flat_g[item["name"]] = vals[0].get("value")
                return {"status": "ok", "provider": "meta_graph", "metrics": flat_g, "raw": raw_data}
        except Exception as exc:
            return {"status": "error", "provider": "meta_graph", "detail": redact_secrets(exc)[:400]}
    return {"status": "pending_user_auth"}


def pull_post_upload_metrics(
    youtube_video_id: str | None = None,
    instagram_media_id: str | None = None,
    yt_account: str | None = None,
    ig_account: str | None = None,
) -> dict:
    """Pull zero-Data-API-quota YouTube metrics + complete Instagram Reels Insights."""
    out: dict = {
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "youtube": {"status": "skipped"},
        "youtube_analytics": {"status": "skipped"},
        "instagram": {"status": "skipped"},
    }
    if youtube_video_id:
        out["youtube"] = fetch_youtube_public_stats(youtube_video_id)
        out["youtube_analytics"] = fetch_youtube_analytics(youtube_video_id, yt_account=yt_account)
    if instagram_media_id:
        out["instagram"] = fetch_instagram_insights(instagram_media_id, ig_account=ig_account)
    return out


def next_youtube_quota_reset_utc() -> str:
    """Compute exact next midnight in America/Los_Angeles (DST-safe across spring/fall transitions)."""
    from datetime import time as dt_time

    tomorrow_la = datetime.now(LA_TZ).date() + timedelta(days=1)
    next_mid_la = datetime.combine(tomorrow_la, dt_time(0, 5), tzinfo=LA_TZ)
    return next_mid_la.astimezone(timezone.utc).isoformat()


def load_pending_youtube_uploads() -> list[dict]:
    if not PENDING_YT_FILE.exists():
        return []
    return json.loads(PENDING_YT_FILE.read_text(encoding="utf-8"))


def save_pending_youtube_uploads(items: list[dict]) -> None:
    PENDING_YT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PENDING_YT_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
    tmp.replace(PENDING_YT_FILE)


def queue_pending_youtube_upload(payload: dict) -> dict:
    """Persist quota-blocked YouTube upload idempotently until America/Los_Angeles reset."""
    items = load_pending_youtube_uploads()
    key = str(Path(payload["video_path"]).resolve())
    items = [x for x in items if str(Path(x["video_path"]).resolve()) != key]
    entry = {
        **payload,
        "video_path": key,
        "queued_utc": datetime.now(timezone.utc).isoformat(),
        "retry_after_utc": next_youtube_quota_reset_utc(),
    }
    items.append(entry)
    save_pending_youtube_uploads(items)
    return entry


def _record_retried_youtube_upload_in_history(video_path: Path, title: str, yt_res: dict) -> None:
    """Ensure quota-retried YouTube uploads write their video_id back into topics_history.json."""
    from pipeline.topic_engine import load_history, save_history

    hist = load_history()
    target_name = video_path.name
    patched = False
    for up in reversed(hist.get("uploads", [])):
        if up.get("dry_run"):
            continue
        if Path(str(up.get("video", ""))).name == target_name:
            up.setdefault("platforms", {})["youtube"] = yt_res
            up["youtube_retried_utc"] = datetime.now(timezone.utc).isoformat()
            patched = True
            break
    if not patched:
        hist.setdefault("uploads", []).append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "video": str(video_path),
                "title": title,
                "dry_run": False,
                "platforms": {"youtube": yt_res},
            }
        )
    save_history(hist)


def retry_pending_youtube_uploads(account_selector: str | None = None) -> list[dict]:
    """Retry any queued YouTube uploads whose America/Los_Angeles reset window has elapsed."""
    from pipeline.security_utils import redact_secrets
    from pipeline.uploaders.publish_daily import _find_prior_upload
    from pipeline.uploaders.youtube_upload import upload_youtube_short

    items = load_pending_youtube_uploads()
    if not items:
        return []

    now_utc = datetime.now(timezone.utc)
    remaining: list[dict] = []
    outcomes: list[dict] = []

    for idx, item in enumerate(items):
        vpath = Path(item["video_path"])
        try:
            prior = _find_prior_upload(vpath, "youtube")
            if prior:
                outcomes.append({"video_path": str(vpath), "status": "already_uploaded", **prior})
                continue
            retry_raw = item.get("retry_after_utc")
            try:
                retry_at = datetime.fromisoformat(str(retry_raw).replace("Z", "+00:00")) if retry_raw else now_utc
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
            except (ValueError, TypeError):
                retry_at = now_utc
            if not vpath.exists():
                outcomes.append({"video_path": str(vpath), "status": "missing_file"})
                continue
            if now_utc < retry_at:
                remaining.append(item)
                outcomes.append({"video_path": str(vpath), "status": "waiting_reset", "retry_after_utc": item.get("retry_after_utc")})
                continue
            try:
                res = upload_youtube_short(
                    video_path=vpath,
                    title=item["title"],
                    description=item.get("description", ""),
                    tags=item.get("tags"),
                    privacy_status=item.get("privacy_status", "public"),
                    account_selector=account_selector or item.get("account"),
                    dry_run=False,
                )
                _record_retried_youtube_upload_in_history(vpath, item["title"], res)
                outcomes.append({"video_path": str(vpath), "status": "uploaded", **res})
            except Exception as exc:
                clean_err = redact_secrets(exc)[:300]
                msg = clean_err.lower()
                if "quotaexceeded" in msg or "403" in msg or "quota" in msg:
                    item["retry_after_utc"] = next_youtube_quota_reset_utc()
                    item["last_error"] = clean_err
                    remaining.append(item)
                    outcomes.append({"video_path": str(vpath), "status": "requeued_quota"})
                else:
                    item["last_error"] = clean_err
                    remaining.append(item)
                    outcomes.append({"video_path": str(vpath), "status": "error", "detail": clean_err})
        finally:
            save_pending_youtube_uploads(remaining + items[idx + 1 :])

    return outcomes


def sync_analytics_snapshot_to_drive(date_str: str, yt_payload: dict, ig_payload: dict, perf_md_path: Path | None = None) -> dict:
    """Mirror telemetry & performance reports cleanly to Google Drive 06_Analytics/."""
    if not GOOGLE_DRIVE_MOUNT.exists():
        return {"skipped": "Google Drive mount missing"}
    from pipeline.drive_archiver import batch_copy_to_drive, build_migration_inventory, verify_drive_cloud_checksums

    tmp_dir = STATE_DIR / "daily_reviews" / date_str
    tmp_dir.mkdir(parents=True, exist_ok=True)
    yt_f = tmp_dir / f"yt_metrics_{date_str}.json"
    ig_f = tmp_dir / f"ig_metrics_{date_str}.json"
    yt_f.write_text(json.dumps(yt_payload, indent=2), encoding="utf-8")
    ig_f.write_text(json.dumps(ig_payload, indent=2), encoding="utf-8")

    mappings = [
        {"src": yt_f, "drive_rel": f"06_Analytics/YouTube/{yt_f.name}", "episode": date_str, "reusable": False, "required_for_repro": False, "delete_local_after_verify": False},
        {"src": ig_f, "drive_rel": f"06_Analytics/Instagram/{ig_f.name}", "episode": date_str, "reusable": False, "required_for_repro": False, "delete_local_after_verify": False},
    ]
    if perf_md_path and perf_md_path.exists():
        mappings.append(
            {"src": perf_md_path, "drive_rel": f"06_Analytics/Performance_Reports/{date_str}_{perf_md_path.name}", "episode": date_str, "reusable": False, "required_for_repro": False, "delete_local_after_verify": False}
        )
    m = build_migration_inventory(mappings)
    m = batch_copy_to_drive(m, wait_upload=True, evict_after_upload=True)
    m = verify_drive_cloud_checksums(m)
    return {"drive_analytics_verified": m["verified_count"], "drive_root": str(DRIVE_SHORTS_ROOT / "06_Analytics")}


def update_inter_episode_handoff(
    episode_id: str,
    title: str,
    status: str,
    qa_metrics: dict | None = None,
    issues: list[str] | None = None,
    mandatory_lessons: list[str] | None = None,
) -> dict:
    """Persist immediate inter-episode quality lessons into latest_handoff.json so Ep N+1 improves without waiting for 23:00."""
    handoff_path = STATE_DIR / "daily_reviews" / "latest_handoff.json"
    handoff_path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(handoff_path.read_text(encoding="utf-8")) if handoff_path.exists() else {}

    history = [e for e in data.get("recent_episode_outcomes", []) if e.get("episode_id") != episode_id]
    history.append(
        {
            "episode_id": episode_id,
            "title": title,
            "status": status,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "metrics_summary": {
                k: (qa_metrics or {}).get(k)
                for k in ("duration_s", "cut_count", "first_cut_s", "max_shot_duration_s", "min_luma", "min_contrast_std", "max_clipped_white_pct", "lufs")
                if k in (qa_metrics or {})
            },
            "issues": issues or [],
        }
    )
    data["recent_episode_outcomes"] = history[-8:]

    if mandatory_lessons:
        existing = data.setdefault("inter_episode_guardrails", [])
        for lesson in mandatory_lessons:
            if lesson not in existing:
                existing.append(lesson)
        data["inter_episode_guardrails"] = existing[-15:]

    tmp_h = handoff_path.with_suffix(".json.tmp")
    tmp_h.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp_h.replace(handoff_path)
    return data
