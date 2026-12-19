"""Process-level concurrency lock protecting Blender renders, cleanup, and evening audits."""

from __future__ import annotations

import fcntl
import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from pipeline.config import LOCK_FILE


def read_lock_status(lock_path: Path = LOCK_FILE) -> dict:
    """Return lock inspection status without blocking or taking an exclusive lock."""
    if not lock_path.exists():
        return {"locked": False, "path": str(lock_path)}
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(str(lock_path), flags)
        try:
            # Shared non-blocking probe fails ONLY when an exclusive (LOCK_EX) holder is active,
            # and never blocks concurrent LOCK_SH readers.
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return {"locked": False, "stale_file": True, "path": str(lock_path)}
        except BlockingIOError:
            try:
                raw = lock_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                raw = ""
            try:
                info = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                info = {"raw": raw[:200]}
            extra = info if isinstance(info, dict) else {"raw": raw[:200]}
            return {**extra, "locked": True, "path": str(lock_path)}
        finally:
            os.close(fd)
    except OSError as exc:
        return {"locked": False, "error": str(exc), "path": str(lock_path)}


@contextmanager
def acquire_factory_lock(
    mode: str,
    episode_id: str = "",
    lock_path: Path = LOCK_FILE,
    timeout_s: float = 0.0,
):
    """Acquire exclusive advisory lock on ``state/factory.lock`` without clobbering active holders."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.is_symlink():
        raise PermissionError(f"Refusing symlink lock file: {lock_path}")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(lock_path), flags, 0o600)
    start_t = time.time()
    acquired = False
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError as exc:
                if (time.time() - start_t) >= timeout_s:
                    existing = lock_path.read_text(encoding="utf-8", errors="ignore").strip()
                    raise RuntimeError(f"Factory lock busy ({lock_path}): {existing}") from exc
                time.sleep(0.5)

        payload = {
            "pid": os.getpid(),
            "mode": mode,
            "episode_id": episode_id,
            "acquired_utc": datetime.now(timezone.utc).isoformat(),
        }
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
        os.fsync(fd)
        yield payload
    finally:
        try:
            if acquired:
                os.ftruncate(fd, 0)
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
