"""YouTube Shorts uploader supporting Composio CLI (primary) and YouTube Data API v3 OAuth (fallback)."""

import argparse
import json
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from pipeline.composio_client import (
    active_accounts_for,
    execute_tool,
    extract_nested_field,
    has_active_connection,
    resolve_account_selector,
)
from pipeline.config import CREDS_DIR
from pipeline.security_utils import redact_secrets, write_secret_file

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
CLIENT_SECRET_PATH = CREDS_DIR / "youtube_client_secret.json"
TOKEN_PATH = CREDS_DIR / "youtube_token.json"


def get_youtube_credentials(interactive_auth: bool = False) -> Credentials:
    """Load cached OAuth token or run one-time browser OAuth consent flow."""
    CREDS_DIR.mkdir(parents=True, exist_ok=True)
    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    if creds and creds.valid:
        return creds
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        write_secret_file(TOKEN_PATH, creds.to_json())
        return creds
    if not interactive_auth:
        raise RuntimeError(
            f"YouTube OAuth token missing or expired at {TOKEN_PATH}. "
            f"Link YouTube in Composio (`composio link youtube`) or place {CLIENT_SECRET_PATH}."
        )
    if not CLIENT_SECRET_PATH.exists():
        raise FileNotFoundError(
            f"Missing Google OAuth Desktop client JSON at {CLIENT_SECRET_PATH}."
        )
    flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRET_PATH), SCOPES)
    creds = flow.run_local_server(port=0)
    write_secret_file(TOKEN_PATH, creds.to_json())
    return creds


def _upload_youtube_via_composio(
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    privacy_status: str,
    category_id: str,
    account_selector: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Upload a vertical Short via Composio YOUTUBE_MULTIPART_UPLOAD_VIDEO (with YOUTUBE_UPLOAD_VIDEO fallback)."""
    account = resolve_account_selector("youtube", account_selector)
    payload = {
        "title": title[:100],
        "description": description or title,
        "tags": tags,
        "categoryId": str(category_id),
        "privacyStatus": privacy_status,
    }
    try:
        res = execute_tool(
            "YOUTUBE_MULTIPART_UPLOAD_VIDEO",
            data=payload,
            account=account,
            file_path=video_path,
            dry_run=dry_run,
            timeout=600,
        )
    except RuntimeError as exc:
        if dry_run:
            raise
        msg = str(exc).lower()
        if not any(k in msg for k in ("not found", "unknown tool", "unsupported", "invalid tool", "no such tool", "does not exist")):
            raise
        res = execute_tool(
            "YOUTUBE_UPLOAD_VIDEO",
            data=payload,
            account=account,
            file_path=video_path,
            dry_run=False,
            timeout=600,
        )

    if dry_run:
        return {
            "platform": "youtube",
            "provider": "composio",
            "dry_run": True,
            "account": account,
            "privacy": privacy_status,
            "arguments": res.get("arguments"),
        }

    video_id = extract_nested_field(res.get("data"), ("id", "videoId", "video_id"))
    if not video_id:
        raise RuntimeError(f"YouTube upload succeeded without video ID (logId={res.get('logId')}): {res}")
    return {
        "platform": "youtube",
        "provider": "composio",
        "account": account,
        "video_id": video_id,
        "url": f"https://youtube.com/shorts/{video_id}",
        "privacy": privacy_status,
        "log_id": res.get("logId"),
    }


def upload_youtube_short(
    video_path: Path,
    title: str,
    description: str = "",
    tags: list[str] | None = None,
    privacy_status: str = "public",
    category_id: str = "28",  # Science & Technology
    account_selector: str | None = None,
    dry_run: bool = False,
) -> dict:
    """Upload a vertical Short via active Composio connection or direct YouTube OAuth fallback."""
    base_tags = list(tags) if tags is not None else ["shorts", "science", "engineering"]
    if not any(t.lower() == "shorts" for t in base_tags):
        base_tags.insert(0, "shorts")
    resolved_tags = base_tags[:15]
    eff_desc = (description or title).strip()
    if "#shorts" not in eff_desc.lower():
        eff_desc = f"{eff_desc}\n\n#Shorts"
    if has_active_connection("youtube"):
        try:
            return _upload_youtube_via_composio(
                video_path=video_path,
                title=title,
                description=eff_desc,
                tags=resolved_tags,
                privacy_status=privacy_status,
                category_id=category_id,
                account_selector=account_selector,
                dry_run=dry_run,
            )
        except Exception as exc:
            if dry_run or not TOKEN_PATH.exists():
                raise RuntimeError(redact_secrets(exc)) from exc
            # Fall back to dedicated personal Google OAuth quota when Composio shared quota is exhausted
            msg = str(exc).lower()
            if "quota" not in msg and "403" not in msg:
                raise RuntimeError(redact_secrets(exc)) from exc

    if dry_run:
        creds = get_youtube_credentials(interactive_auth=False)
        return {
            "platform": "youtube",
            "provider": "google_oauth",
            "dry_run": True,
            "authenticated": bool(creds and getattr(creds, "valid", True)),
            "privacy": privacy_status,
            "arguments": {
                "snippet": {
                    "title": title[:100],
                    "description": eff_desc,
                    "tags": resolved_tags,
                    "categoryId": category_id,
                },
                "status": {
                    "privacyStatus": privacy_status,
                    "selfDeclaredMadeForKids": False,
                },
                "video_path": str(video_path),
            },
        }

    creds = get_youtube_credentials(interactive_auth=False)
    youtube = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": title[:100],
            "description": eff_desc,
            "tags": resolved_tags,
            "categoryId": category_id,
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        _, response = request.next_chunk()
    return {
        "platform": "youtube",
        "provider": "google_oauth",
        "video_id": response["id"],
        "url": f"https://youtube.com/shorts/{response['id']}",
        "privacy": privacy_status,
    }


def main():
    parser = argparse.ArgumentParser(description="YouTube Shorts Uploader (Composio + OAuth fallback)")
    parser.add_argument("--auth", action="store_true", help="Run one-time direct OAuth browser sign-in")
    parser.add_argument("--list-accounts", action="store_true", help="List active Composio YouTube connections")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--title", type=str)
    parser.add_argument("--description", type=str, default="")
    parser.add_argument("--tags", type=str, nargs="*", default=None)
    parser.add_argument("--account", type=str, default=None, help="Composio YouTube alias or word_id")
    parser.add_argument("--privacy", type=str, default="public", choices=["public", "unlisted", "private"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.list_accounts:
        print(json.dumps(active_accounts_for("youtube"), indent=2))
        return
    if args.auth:
        get_youtube_credentials(interactive_auth=True)
        print(json.dumps({"status": "authenticated", "token_path": str(TOKEN_PATH)}))
        return
    if not args.video or not args.title:
        parser.error("--video and --title are required unless --auth or --list-accounts is passed")
    res = upload_youtube_short(
        args.video,
        args.title,
        args.description,
        tags=args.tags,
        privacy_status=args.privacy,
        account_selector=args.account,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
