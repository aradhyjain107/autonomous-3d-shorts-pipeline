"""Instagram Reels uploader supporting Composio CLI (primary) and Meta Graph API (fallback)."""

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from pipeline.composio_client import (
    active_accounts_for,
    execute_tool,
    extract_nested_field,
    has_active_connection,
    resolve_account_selector,
)
from pipeline.config import CREDS_DIR
from pipeline.security_utils import redact_secrets, validate_numeric_id

IG_CONFIG_PATH = CREDS_DIR / "instagram_config.json"
GRAPH_BASE = "https://graph.facebook.com/v22.0"


def load_ig_config() -> dict:
    if not IG_CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Missing Instagram Graph API config at {IG_CONFIG_PATH}. "
            "Link Instagram in Composio (`composio link instagram`) or create config JSON."
        )
    cfg = json.loads(IG_CONFIG_PATH.read_text(encoding="utf-8"))
    if not cfg.get("ig_user_id") or not cfg.get("access_token"):
        raise ValueError(f"{IG_CONFIG_PATH} must include non-empty ig_user_id and access_token")
    cfg["ig_user_id"] = validate_numeric_id(cfg["ig_user_id"], "ig_user_id")
    return cfg


def select_best_reel_cover_offset_ms(
    video_path: Path,
    beat_timings_path: Path | None = None,
    save_preview_jpg: Path | None = None,
) -> int:
    """Select the clearest hero macro frame (ms) across hook + beat midpoints for Instagram Reels Grid/Feed cover."""
    import shutil
    import subprocess
    import tempfile

    import numpy as np
    from PIL import Image

    timings_p = beat_timings_path or (video_path.resolve().parent / "build" / "beat_timings.json")
    dur_ms = 30000
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if pr.stdout.strip():
            dur_ms = max(1500, int(float(pr.stdout.strip()) * 1000.0))
    except Exception:
        pass

    cand_set: list[int] = [200, 650, 1200, 1850, 2450]
    if timings_p and timings_p.exists():
        try:
            tm = json.loads(timings_p.read_text(encoding="utf-8"))
            spans = tm.get("beat_spans") or []
            # Sample midpoint of every non-closing beat so clearest hero cutaway/macro wins
            for sp in spans[:-1] if len(spans) > 1 else spans:
                mid_ms = int(0.5 * (float(sp.get("start_s", 0.0)) + float(sp.get("end_s", 1.0))) * 1000.0)
                cand_set.append(mid_ms)
        except Exception:
            pass

    candidate_ms = sorted({max(150, min(dur_ms - 800, m)) for m in cand_set})
    best_ms = 650
    best_score = -1.0
    best_png: Path | None = None
    try:
        with tempfile.TemporaryDirectory() as td:
            for ms in candidate_ms:
                out_png = Path(td) / f"cov_{ms}.png"
                res = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-ss",
                        f"{ms / 1000.0:.3f}",
                        "-i",
                        str(video_path),
                        "-frames:v",
                        "1",
                        "-vf",
                        "scale=270:480",
                        str(out_png),
                    ],
                    capture_output=True,
                    timeout=10,
                )
                if res.returncode != 0 or not out_png.exists():
                    continue
                arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
                upper = arr[: int(480 * 0.68), :, :]
                bg_rgb = np.median(
                    np.concatenate([upper[:20, :, :].reshape(-1, 3), upper[:, :14, :].reshape(-1, 3), upper[:, -14:, :].reshape(-1, 3)], axis=0),
                    axis=0,
                )
                # Central hero safe-zone (y: 12%..68%, x: 10%..90%) visible in both 9:16 Reel & 4:5 Profile Grid
                roi = arr[int(480 * 0.12) : int(480 * 0.68), int(270 * 0.10) : int(270 * 0.90), :]
                luma = 0.2126 * roi[:, :, 0] + 0.7152 * roi[:, :, 1] + 0.0722 * roi[:, :, 2]
                mean_l = float(np.mean(luma))
                if mean_l < 0.16 or mean_l > 0.88:
                    continue
                contrast = float(np.std(luma))
                gx = float(np.mean(np.abs(np.diff(luma, axis=1))))
                gy = float(np.mean(np.abs(np.diff(luma, axis=0))))
                sat = float(np.mean(np.max(roi, axis=2) - np.min(roi, axis=2)))
                cdist = np.linalg.norm(roi - bg_rgb[None, None, :], axis=2)
                hero_occ = float(np.mean(cdist >= 0.095))
                occ_bonus = 0.35 if 0.35 <= hero_occ <= 0.88 else (-0.25 if hero_occ < 0.28 else 0.10)
                exp_bonus = 0.20 if 0.24 <= mean_l <= 0.66 else 0.0
                score = contrast * 1.8 + (gx + gy) * 5.0 + sat * 0.7 + occ_bonus + exp_bonus
                if score > best_score:
                    best_score = score
                    best_ms = ms
                    best_png = out_png
            if save_preview_jpg and best_png and best_png.exists():
                save_preview_jpg.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-ss",
                        f"{best_ms / 1000.0:.3f}",
                        "-i",
                        str(video_path),
                        "-frames:v",
                        "1",
                        "-q:v",
                        "3",
                        str(save_preview_jpg),
                    ],
                    capture_output=True,
                    timeout=10,
                )
                if not save_preview_jpg.exists():
                    shutil.copy2(best_png, save_preview_jpg)
    except Exception:
        return 650
    return int(best_ms)


def _normalize_ig_caption(caption: str) -> str:
    """Keep literal '#' hashtags and enforce a single <=55-char share/debate hook above the '...more' fold."""
    clean = caption.replace("%23", "#").strip()
    lines = clean.splitlines()
    if lines and len(lines[0]) > 55:
        first = lines[0]
        for sep in ("? ", "! ", "— ", ". "):
            idx = first.find(sep)
            if 15 <= idx <= 54:
                head = first[: idx + (1 if sep in ("? ", "! ") else 0)].strip()
                tail = first[idx + len(sep) :].strip()
                lines = [head, "", tail] + lines[1:]
                clean = "\n".join(lines)
                break
        else:
            # Word-boundary split at <=52 chars + ellipsis if no punctuation boundary inside 55 chars
            cut = first[:52].rsplit(" ", 1)[0].strip()
            rem = first[len(cut) :].strip()
            if cut and rem:
                lines = [f"{cut}…", "", rem] + lines[1:]
                clean = "\n".join(lines)
    elif len(lines) > 1 and lines[1].strip() != "":
        lines = [lines[0].strip(), ""] + lines[1:]
        clean = "\n".join(lines)
    return clean[:2200]


def _recover_reel_after_timeout(
    ig_user_id: str,
    account: str,
    caption: str,
    publish_started_utc: datetime | None = None,
    attempts: int = 4,
    interval_s: int = 12,
) -> tuple[str | None, str | None]:
    """Poll recent account media across multiple intervals when Composio hits its 45s HTTP gateway cutoff."""
    probe = _normalize_ig_caption(caption)[:36].strip()
    if not probe:
        return None, None
    cutoff = (publish_started_utc - timedelta(seconds=60)) if publish_started_utc is not None else None
    for _ in range(max(1, attempts)):
        time.sleep(interval_s)
        try:
            recent = execute_tool(
                "INSTAGRAM_GET_IG_USER_MEDIA",
                data={"ig_user_id": ig_user_id, "fields": "id,caption,permalink,timestamp", "limit": 5},
                account=account,
                timeout=45,
            )
            items = (recent.get("data") or {}).get("data") or []
            for item in items:
                item_cap = (item.get("caption") or "").strip()
                if not item.get("id") or not item_cap.startswith(probe[:24]):
                    continue
                if cutoff is not None:
                    ts_raw = item.get("timestamp")
                    if not ts_raw:
                        continue
                    try:
                        ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                        if ts.tzinfo is None:
                            ts = ts.replace(tzinfo=timezone.utc)
                        if ts < cutoff:
                            continue
                    except ValueError:
                        continue
                return str(item["id"]), item.get("permalink")
        except Exception:
            continue
    return None, None


def _upload_instagram_via_composio(
    video_path: Path,
    caption: str,
    share_to_feed: bool = True,
    account_selector: str | None = None,
    thumb_offset_ms: int | None = None,
    dry_run: bool = False,
) -> dict:
    """Upload and publish an Instagram Reel via Composio's two-step IG Graph workflow."""
    account = resolve_account_selector("instagram", account_selector)

    info = execute_tool(
        "INSTAGRAM_GET_USER_INFO",
        data={"ig_user_id": "me", "fields": "id,user_id,username,account_type"},
        account=account,
    )
    info_data = info.get("data", {})
    ig_user_id = str(info_data.get("id") or info_data.get("user_id") or "").strip()
    username = info_data.get("username")
    if not ig_user_id:
        raise RuntimeError(f"Could not resolve numeric ig_user_id from Composio (logId={info.get('logId')})")

    limit_res = execute_tool(
        "INSTAGRAM_GET_IG_USER_CONTENT_PUBLISHING_LIMIT",
        data={"ig_user_id": ig_user_id},
        account=account,
    )
    limit_list = (limit_res.get("data") or {}).get("data") or []
    if limit_list:
        usage = int(limit_list[0].get("quota_usage", 0))
        total = int((limit_list[0].get("config") or {}).get("quota_total", 100))
        if usage >= total:
            raise RuntimeError(f"Instagram 24h publishing quota reached ({usage}/{total}) for @{username}.")

    clean_caption = _normalize_ig_caption(caption)
    eff_thumb_ms = int(thumb_offset_ms) if thumb_offset_ms is not None else select_best_reel_cover_offset_ms(video_path)
    container_payload = {
        "ig_user_id": ig_user_id,
        "media_type": "REELS",
        "share_to_feed": share_to_feed,
        "thumb_offset": eff_thumb_ms,
        "caption": clean_caption,
        "video_file": str(video_path.resolve()),
    }
    create_res = execute_tool(
        "INSTAGRAM_POST_IG_USER_MEDIA",
        data=container_payload,
        account=account,
        dry_run=dry_run,
        timeout=600,
    )
    if dry_run:
        return {
            "platform": "instagram",
            "provider": "composio",
            "dry_run": True,
            "account": account,
            "username": username,
            "ig_user_id": ig_user_id,
            "thumb_offset_ms": eff_thumb_ms,
            "arguments": create_res.get("arguments"),
        }

    creation_id = extract_nested_field(create_res.get("data"), ("id", "creation_id"))
    if not creation_id:
        raise RuntimeError(
            f"Instagram container creation returned no ID (logId={create_res.get('logId')}): {redact_secrets(create_res)}"
        )

    pub_res: dict = {}
    media_id: str | None = None
    permalink: str | None = None
    publish_started_utc = datetime.now(timezone.utc)
    try:
        pub_res = execute_tool(
            "INSTAGRAM_POST_IG_USER_MEDIA_PUBLISH",
            data={
                "ig_user_id": ig_user_id,
                "creation_id": creation_id,
                "max_wait_seconds": 180,
                "poll_interval_seconds": 5,
            },
            account=account,
            timeout=240,
        )
        media_id = extract_nested_field(pub_res.get("data"), ("id", "ig_media_id"))
    except Exception as exc:
        msg = redact_secrets(exc).lower()
        if any(k in msg for k in ("did not finish within", "check its result", "timed out", "timeout", "gateway", "504", "502")):
            media_id, permalink = _recover_reel_after_timeout(
                ig_user_id,
                account,
                clean_caption,
                publish_started_utc=publish_started_utc,
            )
        if not media_id:
            raise RuntimeError(redact_secrets(exc)) from exc

    if not media_id:
        raise RuntimeError(f"Instagram publish returned no media ID (logId={pub_res.get('logId')}): {redact_secrets(pub_res)}")

    if not permalink:
        try:
            media_info = execute_tool(
                "INSTAGRAM_GET_IG_MEDIA",
                data={"ig_media_id": media_id, "fields": "id,permalink,media_type,media_product_type"},
                account=account,
            )
            permalink = extract_nested_field(media_info.get("data"), ("permalink",))
        except RuntimeError:
            permalink = None

    return {
        "platform": "instagram",
        "provider": "composio",
        "account": account,
        "username": username,
        "ig_user_id": ig_user_id,
        "media_id": media_id,
        "creation_id": creation_id,
        "thumb_offset_ms": eff_thumb_ms,
        "permalink": permalink,
        "log_id": pub_res.get("logId"),
    }


def upload_instagram_reel(
    video_path: Path,
    caption: str,
    share_to_feed: bool = True,
    account_selector: str | None = None,
    thumb_offset_ms: int | None = None,
    dry_run: bool = False,
) -> dict:
    """Upload and publish an Instagram Reel via active Composio connection or direct Graph API fallback."""
    if has_active_connection("instagram"):
        return _upload_instagram_via_composio(
            video_path=video_path,
            caption=caption,
            share_to_feed=share_to_feed,
            account_selector=account_selector,
            thumb_offset_ms=thumb_offset_ms,
            dry_run=dry_run,
        )

    cfg = load_ig_config()
    ig_user_id = validate_numeric_id(cfg["ig_user_id"], "ig_user_id")
    token = cfg["access_token"]
    eff_thumb_ms = int(thumb_offset_ms) if thumb_offset_ms is not None else select_best_reel_cover_offset_ms(video_path)
    if dry_run:
        return {
            "platform": "instagram",
            "provider": "meta_graph",
            "dry_run": True,
            "ig_user_id": ig_user_id,
            "thumb_offset_ms": eff_thumb_ms,
            "arguments": {
                "media_type": "REELS",
                "upload_type": "resumable",
                "caption": _normalize_ig_caption(caption),
                "share_to_feed": share_to_feed,
                "thumb_offset": eff_thumb_ms,
                "video_path": str(video_path),
            },
        }

    file_size = os.path.getsize(video_path)
    auth_headers = {"Authorization": f"Bearer {token}"}

    try:
        init_resp = requests.post(
            f"{GRAPH_BASE}/{ig_user_id}/media",
            headers=auth_headers,
            data={
                "media_type": "REELS",
                "upload_type": "resumable",
                "caption": _normalize_ig_caption(caption),
                "share_to_feed": str(share_to_feed).lower(),
                "thumb_offset": str(eff_thumb_ms),
            },
            timeout=30,
        )
        init_resp.raise_for_status()
        init_data = init_resp.json()
        creation_id = validate_numeric_id(init_data["id"], "creation_id")
        upload_uri = init_data["uri"]

        with open(video_path, "rb") as f:
            up_resp = requests.post(
                upload_uri,
                headers={
                    "Authorization": f"OAuth {token}",
                    "offset": "0",
                    "file_size": str(file_size),
                    "Content-Type": "application/octet-stream",
                },
                data=f,
                timeout=300,
            )
        up_resp.raise_for_status()

        for _ in range(36):
            st_resp = requests.get(
                f"{GRAPH_BASE}/{creation_id}",
                headers=auth_headers,
                params={"fields": "status_code,status"},
                timeout=30,
            )
            st_resp.raise_for_status()
            st_data = st_resp.json()
            code = st_data.get("status_code")
            if code == "FINISHED":
                break
            if code in ("ERROR", "EXPIRED"):
                raise RuntimeError(f"Instagram container failed: {redact_secrets(st_data)}")
            time.sleep(5)
        else:
            raise TimeoutError(f"Instagram container {creation_id} timed out processing")

        pub_resp = requests.post(
            f"{GRAPH_BASE}/{ig_user_id}/media_publish",
            headers=auth_headers,
            data={"creation_id": creation_id},
            timeout=30,
        )
        pub_resp.raise_for_status()
        media_id = pub_resp.json()["id"]
    except Exception as exc:
        raise RuntimeError(redact_secrets(exc)) from exc

    return {
        "platform": "instagram",
        "provider": "meta_graph",
        "media_id": media_id,
        "creation_id": creation_id,
        "thumb_offset_ms": eff_thumb_ms,
    }


def main():
    parser = argparse.ArgumentParser(description="Instagram Reels Uploader (Composio + Graph API fallback)")
    parser.add_argument("--list-accounts", action="store_true", help="List active Composio Instagram connections")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--caption", type=str)
    parser.add_argument("--account", type=str, default=None, help="Composio Instagram alias or word_id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.list_accounts:
        print(json.dumps(active_accounts_for("instagram"), indent=2))
        return
    if not args.video or not args.caption:
        parser.error("--video and --caption are required unless --list-accounts is passed")
    print(
        json.dumps(
            upload_instagram_reel(
                args.video,
                args.caption,
                account_selector=args.account,
                dry_run=args.dry_run,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
