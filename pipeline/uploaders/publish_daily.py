"""Dual-platform unified-master publish orchestrator with IST prime-time window & >=20h spacing gate."""

from __future__ import annotations

import json
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from pipeline.composio_client import has_active_connection
from pipeline.config import EPISODES_DIR, PUBLISH_QUEUE_FILE, PUBLISH_SCHEDULE_SPEC, STATE_DIR
from pipeline.security_utils import redact_secrets
from pipeline.topic_engine import load_history, save_history
from pipeline.upgrade_engine import queue_pending_youtube_upload
from pipeline.uploaders.instagram_upload import (
    IG_CONFIG_PATH,
    select_best_reel_cover_offset_ms,
    upload_instagram_reel,
)
from pipeline.uploaders.youtube_upload import TOKEN_PATH, upload_youtube_short

IST = ZoneInfo("Asia/Kolkata")


def _prune_pending_youtube_upload(video_path: Path) -> None:
    from pipeline.upgrade_engine import load_pending_youtube_uploads, save_pending_youtube_uploads

    items = load_pending_youtube_uploads()
    if not items:
        return
    target_res = str(video_path.resolve())
    target_name = video_path.name
    filtered = [
        x
        for x in items
        if str(Path(str(x.get("video_path", ""))).resolve()) != target_res
        and Path(str(x.get("video_path", ""))).name != target_name
    ]
    if len(filtered) != len(items):
        save_pending_youtube_uploads(filtered)


def _upsert_upload_history(video_path: Path, results: dict) -> None:
    hist = load_history()
    uploads = hist.setdefault("uploads", [])
    target_name = video_path.name
    for up in reversed(uploads):
        if up.get("dry_run"):
            continue
        if Path(str(up.get("video", ""))).name == target_name:
            up["title"] = results.get("title", up.get("title"))
            up["thumb_offset_ms"] = results.get("thumb_offset_ms", up.get("thumb_offset_ms"))
            plats = up.setdefault("platforms", {})
            for pname, pval in (results.get("platforms") or {}).items():
                if not (pval or {}).get("deduplicated"):
                    plats[pname] = pval
            save_history(hist)
            return
    uploads.append({"timestamp": datetime.now(timezone.utc).isoformat(), **results})
    save_history(hist)


def _quarantine_failed_publish(item: dict) -> None:
    failed_file = STATE_DIR / "failed_publish_queue.json"
    failed_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        items = json.loads(failed_file.read_text(encoding="utf-8")) if failed_file.exists() else []
        if not isinstance(items, list):
            items = []
    except Exception:
        items = []
    items.append(item)
    tmp = failed_file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
    tmp.replace(failed_file)


def _find_prior_upload(video_path: Path, platform: str) -> dict | None:
    """Prevent duplicate uploads if an episode's final MP4 was already published to `platform`."""
    hist = load_history()
    target_name = video_path.name
    for up in reversed(hist.get("uploads", [])):
        if up.get("dry_run"):
            continue
        if Path(str(up.get("video", ""))).name != target_name:
            continue
        plat = (up.get("platforms") or {}).get(platform) or {}
        if plat.get("video_id") or plat.get("media_id"):
            return plat
    return None


def load_publish_queue() -> list[dict]:
    if not PUBLISH_QUEUE_FILE.exists():
        return []
    try:
        return json.loads(PUBLISH_QUEUE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_publish_queue(items: list[dict]) -> None:
    PUBLISH_QUEUE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PUBLISH_QUEUE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, indent=2), encoding="utf-8")
    tmp.replace(PUBLISH_QUEUE_FILE)


def _latest_published_or_queued_utc(exclude_video_name: str = "", include_queued: bool = True) -> datetime | None:
    """Find most recent live upload or scheduled slot so consecutive Reels never cannibalize within 20h."""
    latest: datetime | None = None
    hist = load_history()
    for up in hist.get("uploads", []):
        if up.get("dry_run"):
            continue
        if exclude_video_name and Path(str(up.get("video", ""))).name == exclude_video_name:
            continue
        plats = up.get("platforms") or {}
        if not ((plats.get("youtube") or {}).get("video_id") or (plats.get("instagram") or {}).get("media_id")):
            continue
        ts_raw = up.get("timestamp")
        if not ts_raw:
            continue
        try:
            dt = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00")).astimezone(timezone.utc)
            if latest is None or dt > latest:
                latest = dt
        except Exception:
            continue

    if include_queued:
        for q in load_publish_queue():
            if exclude_video_name and Path(str(q.get("video_path", ""))).name == exclude_video_name:
                continue
            ts_q = q.get("scheduled_utc")
            if ts_q:
                try:
                    dt_q = datetime.fromisoformat(str(ts_q).replace("Z", "+00:00")).astimezone(timezone.utc)
                    if latest is None or dt_q > latest:
                        latest = dt_q
                except Exception:
                    continue
    return latest


def compute_next_publish_slot_utc(
    now_utc: datetime | None = None,
    exclude_video_name: str = "",
    include_queued: bool = True,
) -> tuple[bool, datetime, str]:
    """Determine if ``now_utc`` can publish immediately or must wait for 18:30–20:30 IST (08:00–10:00 ET) + >=20h spacing."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    win_start_h = int(PUBLISH_SCHEDULE_SPEC.get("window_start_hour_ist", 18))
    win_start_m = int(PUBLISH_SCHEDULE_SPEC.get("window_start_minute_ist", 30))
    win_end_h = int(PUBLISH_SCHEDULE_SPEC.get("window_end_hour_ist", 20))
    win_end_m = int(PUBLISH_SCHEDULE_SPEC.get("window_end_minute_ist", 30))
    pref_h = int(PUBLISH_SCHEDULE_SPEC.get("preferred_hour_ist", 18))
    pref_m = int(PUBLISH_SCHEDULE_SPEC.get("preferred_minute_ist", 45))
    min_gap_h = float(PUBLISH_SCHEDULE_SPEC.get("min_inter_post_hours", 20.0))

    candidate = now
    reason_parts: list[str] = []

    last_dt = _latest_published_or_queued_utc(exclude_video_name=exclude_video_name, include_queued=include_queued)
    if last_dt is not None:
        earliest_after_gap = last_dt + timedelta(hours=min_gap_h)
        if candidate < earliest_after_gap:
            candidate = earliest_after_gap
            reason_parts.append(f"spacing_guard(>={min_gap_h:.0f}h_after_{last_dt.strftime('%Y-%m-%dT%H:%MZ')})")

    cand_ist = candidate.astimezone(IST)
    cand_hm = (cand_ist.hour, cand_ist.minute)
    if cand_hm < (win_start_h, win_start_m):
        target_hm = (pref_h, pref_m) if (pref_h, pref_m) >= (win_start_h, win_start_m) else (win_start_h, win_start_m)
        snapped_ist = datetime.combine(cand_ist.date(), dt_time(target_hm[0], target_hm[1]), tzinfo=IST)
        if snapped_ist < cand_ist:
            snapped_ist = cand_ist
        candidate = snapped_ist.astimezone(timezone.utc)
        reason_parts.append(f"hold_for_prime_window({target_hm[0]:02d}:{target_hm[1]:02d}_IST)")
    elif cand_hm > (win_end_h, win_end_m):
        target_hm = (pref_h, pref_m) if (pref_h, pref_m) >= (win_start_h, win_start_m) else (win_start_h, win_start_m)
        next_day_ist = datetime.combine(cand_ist.date() + timedelta(days=1), dt_time(target_hm[0], target_hm[1]), tzinfo=IST)
        candidate = next_day_ist.astimezone(timezone.utc)
        reason_parts.append(f"post_window_hold_until_tomorrow({target_hm[0]:02d}:{target_hm[1]:02d}_IST)")

    can_publish_now = candidate <= (now + timedelta(seconds=30))
    return can_publish_now, candidate, (", ".join(reason_parts) or "in_1830_2030_IST_window_and_spaced")


def enqueue_scheduled_publish(payload: dict, scheduled_utc: datetime, reason: str) -> dict:
    """Idempotently store a QA-approved episode in `state/publish_queue.json` for zero-LLM prime-time release."""
    items = load_publish_queue()
    v_abs = str(Path(payload["video_path"]).resolve())
    items = [x for x in items if str(Path(x.get("video_path", "")).resolve()) != v_abs]
    entry = {
        **payload,
        "video_path": v_abs,
        "queued_utc": datetime.now(timezone.utc).isoformat(),
        "scheduled_utc": scheduled_utc.astimezone(timezone.utc).isoformat(),
        "scheduled_ist": scheduled_utc.astimezone(IST).isoformat(),
        "schedule_reason": reason,
    }
    items.append(entry)
    items.sort(key=lambda x: str(x.get("scheduled_utc", "")))
    save_publish_queue(items)
    return entry


def publish_to_platforms(
    video_path: Path,
    title: str,
    description: str = "",
    tags: list[str] | None = None,
    ig_caption: str | None = None,
    thumb_offset_ms: int | None = None,
    yt_privacy: str = "public",
    yt_account: str | None = None,
    ig_account: str | None = None,
    dry_run: bool = False,
    force_now: bool = False,
) -> dict:
    """Publish unified mastered video to YouTube Shorts & Instagram Reels (or schedule into 18:30–20:30 IST >=20h queue)."""
    ep_dir = video_path.resolve().parent
    script_p = ep_dir / "script.json"
    timings_p = ep_dir / "build" / "beat_timings.json"
    qa_p = ep_dir / "build" / "qa_report.json"
    sc_doc: dict = {}
    if script_p.exists():
        from pipeline.topic_engine import validate_dual_platform_script

        sc_doc = json.loads(script_p.read_text(encoding="utf-8"))
        tm_doc = json.loads(timings_p.read_text(encoding="utf-8")) if timings_p.exists() else None
        dp_res = validate_dual_platform_script(sc_doc, beat_timings=tm_doc)
        if not dp_res["passed"]:
            raise RuntimeError(f"Pre-publish Dual-Platform Packaging Gate blocked upload: {dp_res['errors']}")

    eff_thumb_ms = thumb_offset_ms
    if eff_thumb_ms is None and sc_doc.get("thumb_offset_ms") is not None:
        eff_thumb_ms = int(sc_doc["thumb_offset_ms"])
    if eff_thumb_ms is None and qa_p.exists():
        try:
            q_saved = json.loads(qa_p.read_text(encoding="utf-8")).get("thumb_offset_ms")
            if q_saved is not None:
                eff_thumb_ms = int(q_saved)
        except Exception:
            pass
    if eff_thumb_ms is None and video_path.exists():
        eff_thumb_ms = select_best_reel_cover_offset_ms(
            video_path,
            beat_timings_path=timings_p if timings_p.exists() else None,
            save_preview_jpg=(ep_dir / "build" / "reel_cover_preview.jpg") if (ep_dir / "build").exists() else None,
        )

    eff_yt_title = str(sc_doc.get("youtube_title") or title).strip()
    prior_yt = None if dry_run else _find_prior_upload(video_path, "youtube")
    prior_ig = None if dry_run else _find_prior_upload(video_path, "instagram")

    if not dry_run and not force_now and not (prior_yt or prior_ig):
        ready_now, slot_utc, slot_reason = compute_next_publish_slot_utc(exclude_video_name=video_path.name)
        if not ready_now:
            queued = enqueue_scheduled_publish(
                {
                    "episode_id": ep_dir.name,
                    "video_path": str(video_path.resolve()),
                    "title": eff_yt_title,
                    "description": description or ig_caption or eff_yt_title,
                    "tags": tags or [],
                    "ig_caption": ig_caption or eff_yt_title,
                    "thumb_offset_ms": eff_thumb_ms,
                    "yt_privacy": yt_privacy,
                    "yt_account": yt_account,
                    "ig_account": ig_account,
                },
                scheduled_utc=slot_utc,
                reason=slot_reason,
            )
            return {
                "status": "scheduled_for_window",
                "video": str(video_path),
                "title": eff_yt_title,
                "thumb_offset_ms": eff_thumb_ms,
                "scheduled_utc": queued["scheduled_utc"],
                "scheduled_ist": queued["scheduled_ist"],
                "reason": slot_reason,
                "platforms": {},
            }

    results: dict = {
        "video": str(video_path),
        "title": eff_yt_title,
        "thumb_offset_ms": eff_thumb_ms,
        "dry_run": dry_run,
        "platforms": {},
    }

    if prior_yt:
        results["platforms"]["youtube"] = {**prior_yt, "deduplicated": True}
    elif has_active_connection("youtube") or TOKEN_PATH.exists():
        try:
            yt_res = upload_youtube_short(
                video_path=video_path,
                title=eff_yt_title,
                description=description or ig_caption or eff_yt_title,
                tags=tags,
                privacy_status=yt_privacy,
                account_selector=yt_account,
                dry_run=dry_run,
            )
            results["platforms"]["youtube"] = yt_res
            if not dry_run and yt_res.get("video_id"):
                _upsert_upload_history(video_path, results)
                _prune_pending_youtube_upload(video_path)
        except Exception as exc:
            clean_err = redact_secrets(exc)
            msg = clean_err.lower()
            if not dry_run and ("quotaexceeded" in msg or "403" in msg or "quota" in msg):
                queued = queue_pending_youtube_upload(
                    {
                        "video_path": str(video_path),
                        "title": eff_yt_title,
                        "description": description or ig_caption or eff_yt_title,
                        "tags": tags or [],
                        "privacy_status": yt_privacy,
                        "account": yt_account,
                        "error": clean_err[:300],
                    }
                )
                results["platforms"]["youtube"] = {"status": "queued_quota", **queued}
            else:
                results["platforms"]["youtube"] = {"status": "error", "error": clean_err[:400]}
    else:
        results["platforms"]["youtube"] = {
            "status": "pending_user_auth",
            "hint": "Run `composio link youtube` or provide credentials/youtube_token.json",
        }

    if prior_ig:
        results["platforms"]["instagram"] = {**prior_ig, "deduplicated": True}
    elif has_active_connection("instagram") or IG_CONFIG_PATH.exists():
        try:
            results["platforms"]["instagram"] = upload_instagram_reel(
                video_path=video_path,
                caption=ig_caption or eff_yt_title,
                account_selector=ig_account,
                thumb_offset_ms=eff_thumb_ms,
                dry_run=dry_run,
            )
        except Exception as exc:
            results["platforms"]["instagram"] = {"status": "error", "error": redact_secrets(exc)[:400]}
    else:
        results["platforms"]["instagram"] = {
            "status": "pending_user_auth",
            "hint": "Run `composio link instagram` or provide credentials/instagram_config.json",
        }

    if not dry_run:
        plats = results.get("platforms") or {}
        all_dedup = bool(plats) and all(bool((v or {}).get("deduplicated")) for v in plats.values())
        if not all_dedup:
            _upsert_upload_history(video_path, results)
    return results


def drain_scheduled_publish_queue(force_all: bool = False) -> list[dict]:
    """Zero-LLM publisher: upload any queued episodes whose prime-time + >=20h slot has arrived, then archive."""
    from pipeline.drive_archiver import archive_episode_post_publish

    queue = load_publish_queue()
    if not queue:
        return []

    now_utc = datetime.now(timezone.utc)
    remaining: list[dict] = []
    outcomes: list[dict] = []

    for idx, item in enumerate(queue):
        vpath = Path(item["video_path"])
        try:
            if not vpath.exists():
                outcomes.append({"video_path": str(vpath), "status": "missing_master_mp4"})
                continue
            sched_dt = datetime.fromisoformat(str(item["scheduled_utc"]).replace("Z", "+00:00")).astimezone(timezone.utc)
            if not force_all and now_utc < sched_dt:
                remaining.append(item)
                outcomes.append(
                    {
                        "episode_id": item.get("episode_id"),
                        "status": "waiting_slot",
                        "scheduled_ist": item.get("scheduled_ist"),
                    }
                )
                continue

            # Also re-verify spacing against any upload that happened in the meantime (ignoring future queued items)
            if not force_all:
                ready_now, next_dt, next_reason = compute_next_publish_slot_utc(
                    now_utc=now_utc,
                    exclude_video_name=vpath.name,
                    include_queued=False,
                )
                if not ready_now:
                    item["scheduled_utc"] = next_dt.isoformat()
                    item["scheduled_ist"] = next_dt.astimezone(IST).isoformat()
                    item["schedule_reason"] = next_reason
                    remaining.append(item)
                    outcomes.append({"episode_id": item.get("episode_id"), "status": "rescheduled_spacing", "scheduled_ist": item["scheduled_ist"]})
                    continue

            pub = publish_to_platforms(
                video_path=vpath,
                title=item["title"],
                description=item.get("description", ""),
                tags=item.get("tags"),
                ig_caption=item.get("ig_caption"),
                thumb_offset_ms=item.get("thumb_offset_ms"),
                yt_privacy=item.get("yt_privacy", "public"),
                yt_account=item.get("yt_account"),
                ig_account=item.get("ig_account"),
                dry_run=False,
                force_now=True,
            )
            ep_dir = vpath.parent
            ep_id = item.get("episode_id") or ep_dir.name
            pubs = pub.get("platforms") or {}
            yt_ok = bool((pubs.get("youtube") or {}).get("video_id")) or (pubs.get("youtube") or {}).get("status") == "queued_quota"
            ig_ok = bool((pubs.get("instagram") or {}).get("media_id"))

            if yt_ok and ig_ok:
                qa_candidates = [
                    ep_dir / "build" / "qa_report.json",
                    STATE_DIR / "daily_reviews" / "metadata" / ep_id / "qa_report.json",
                ]
                for qp in qa_candidates:
                    if qp.exists():
                        qdoc = json.loads(qp.read_text(encoding="utf-8"))
                        qdoc["publish"] = pub
                        qp.write_text(json.dumps(qdoc, indent=2), encoding="utf-8")
                arch_res = None
                if ep_dir.exists():
                    try:
                        arch_res = archive_episode_post_publish(ep_dir, ep_id, prune_local_scratch=True)
                    except Exception as exc:
                        arch_res = {"archive_error": redact_secrets(exc)[:300]}
                outcomes.append({"episode_id": ep_id, "status": "published_and_archived", "publish": pub, "archive": arch_res})
            else:
                # Retry strictly inside the next valid 18:30–20:30 IST prime-time slot
                _, backoff_dt, _ = compute_next_publish_slot_utc(
                    now_utc=now_utc + timedelta(minutes=30),
                    exclude_video_name=vpath.name,
                    include_queued=False,
                )
                if backoff_dt.astimezone(IST).date() != now_utc.astimezone(IST).date():
                    _, backoff_dt, _ = compute_next_publish_slot_utc(
                        now_utc=now_utc + timedelta(minutes=30),
                        exclude_video_name=vpath.name,
                        include_queued=True,
                    )
                item["scheduled_utc"] = backoff_dt.isoformat()
                item["scheduled_ist"] = backoff_dt.astimezone(IST).isoformat()
                item["last_publish_result"] = pub
                remaining.append(item)
                outcomes.append({"episode_id": ep_id, "status": "partial_or_failed_requeued", "publish": pub})
        except Exception as exc:
            attempts = int(item.get("failed_attempts", 0)) + 1
            item["failed_attempts"] = attempts
            item["last_error"] = redact_secrets(exc)[:400]
            item["last_failed_utc"] = datetime.now(timezone.utc).isoformat()
            ep_id = item.get("episode_id") or vpath.parent.name
            if attempts >= 3:
                _quarantine_failed_publish(item)
                outcomes.append({"episode_id": ep_id, "status": "quarantined_failed", "attempts": attempts, "error": item["last_error"]})
            else:
                remaining.append(item)
                outcomes.append({"episode_id": ep_id, "status": "error_requeued", "attempts": attempts, "error": item["last_error"]})
        finally:
            save_publish_queue(remaining + queue[idx + 1 :])

    return outcomes
