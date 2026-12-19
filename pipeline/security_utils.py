"""Centralized security primitives: secret redaction, 0o600 atomic writes, ID validation, & SSRF-safe HTTP."""

from __future__ import annotations

import ipaddress
import os
import re
import secrets
import socket
import threading
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urlparse

import requests

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"([?&](?:access_token|client_secret|refresh_token|api_key|key|token)=)[^&\s\"')]+", re.I), r"\1[REDACTED]"),
    (re.compile(r"((?:Bearer|OAuth)\s+)[A-Za-z0-9._~+/=-]{8,}", re.I), r"\1[REDACTED]"),
    (re.compile(r"([\"'](?:access_token|client_secret|refresh_token|token)[\"']\s*:\s*[\"'])[^\"']+([\"'])", re.I), r"\1[REDACTED]\2"),
    (re.compile(r"(X-Colab-Runtime-Proxy-Token[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9._~+/=-]+", re.I), r"\1[REDACTED]"),
)

_NUMERIC_ID_RE = re.compile(r"^\d{4,32}$")
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


def redact_secrets(value: object) -> str:
    """Scrub OAuth tokens, API keys, and proxy credentials from exception or log strings."""
    text = str(value or "")
    for pat, repl in _SECRET_PATTERNS:
        text = pat.sub(repl, text)
    return text


def validate_numeric_id(value: object, field_name: str = "id") -> str:
    """Ensure Graph API object IDs contain strictly digits to prevent URL path injection."""
    clean = str(value or "").strip()
    if not _NUMERIC_ID_RE.fullmatch(clean):
        raise ValueError(f"Invalid numeric {field_name}: {clean[:40]!r}")
    return clean


def validate_safe_identifier(value: object, field_name: str = "identifier") -> str:
    """Validate experiment_id / batch identifiers against path traversal."""
    clean = str(value or "").strip()
    if not _SAFE_SLUG_RE.fullmatch(clean) or ".." in clean:
        raise ValueError(f"Unsafe {field_name}: {clean[:60]!r}")
    return clean


def write_secret_file(path: Path, content: str) -> None:
    """Atomically write sensitive token/credential JSON with strict 0o600 permissions and O_NOFOLLOW."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise PermissionError(f"Refusing to write secret through symlink: {path}")
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(6)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(tmp_path), flags, 0o600)
    fd_owned = True
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd_owned = False
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    except Exception:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp_path.unlink(missing_ok=True)
        raise


def resolve_within_root(path: Path, root: Path, reject_symlinks: bool = True) -> Path:
    """Verify ``path`` resolves strictly inside ``root`` and optionally contains no symlink escape."""
    if reject_symlinks and path.is_symlink():
        raise ValueError(f"Refusing symlink path: {path}")
    resolved_root = root.resolve()
    resolved_target = path.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes workspace root ({resolved_root}): {path}") from exc
    return resolved_target


def assert_public_global_host(hostname: str) -> None:
    """Resolve hostname and ensure every returned IP is globally routable (blocks SSRF to localhost/RFC1918/metadata)."""
    if not hostname:
        raise ValueError("Missing URL hostname")
    low = hostname.strip().lower().rstrip(".")
    if low in ("localhost", "ip6-localhost") or low.endswith((".local", ".internal", ".localhost")):
        raise ValueError(f"Blocked non-public hostname: {hostname}")
    try:
        infos = socket.getaddrinfo(low, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"DNS resolution failed for {hostname}: {exc}") from exc
    if not infos:
        raise ValueError(f"No DNS records for {hostname}")
    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            not ip_obj.is_global
            or ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
        ):
            raise ValueError(f"Blocked non-global IP {ip_str} for host {hostname}")


def fetch_public_url_bounded(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 15.0,
    max_bytes: int = 12_000_000,
    min_bytes: int = 1,
    max_redirects: int = 4,
    blocked_domains: Iterable[str] = (),
    require_image_content_type: bool = False,
) -> tuple[int, str, bytes]:
    """Fetch a public HTTP(S) resource with per-hop redirect validation, SSRF IP blocking, and streaming byte cap."""
    blocked_tuple = tuple(d.strip().lower().rstrip(".") for d in blocked_domains if d and d.strip().rstrip("."))
    cur_url = url
    cur_headers = dict(headers) if headers else None
    for _hop in range(max_redirects + 1):
        parsed = urlparse(cur_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
        host = (parsed.hostname or "").strip().lower().rstrip(".")
        if any(host == d or host.endswith("." + d) for d in blocked_tuple):
            raise ValueError(f"Blocked domain in redirect chain: {host}")
        assert_public_global_host(host)

        with requests.get(
            cur_url,
            headers=cur_headers,
            timeout=timeout_s,
            stream=True,
            allow_redirects=False,
        ) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("Location")
                if not loc:
                    raise ValueError(f"Redirect HTTP {resp.status_code} missing Location header")
                next_url = urljoin(cur_url, loc)
                next_parsed = urlparse(next_url)
                cur_origin = (
                    parsed.scheme.lower(),
                    host,
                    parsed.port or (443 if parsed.scheme.lower() == "https" else 80),
                )
                next_host = (next_parsed.hostname or "").strip().lower().rstrip(".")
                next_origin = (
                    next_parsed.scheme.lower(),
                    next_host,
                    next_parsed.port or (443 if next_parsed.scheme.lower() == "https" else 80),
                )
                if next_origin != cur_origin and cur_headers:
                    cur_headers = {
                        k: v
                        for k, v in cur_headers.items()
                        if k.lower() not in ("authorization", "proxy-authorization", "cookie")
                    }
                cur_url = next_url
                continue

            ctype = (resp.headers.get("content-type") or "").lower()
            if resp.status_code != 200:
                return resp.status_code, ctype, b""
            if require_image_content_type and "image/" not in ctype:
                raise ValueError(f"non_image_content_type:{ctype}")

            clen = resp.headers.get("content-length")
            if clen and clen.isdigit() and int(clen) > max_bytes:
                raise ValueError(f"content_length_exceeds_cap:{clen}")

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"stream_exceeds_cap:{total}")
                chunks.append(chunk)
            body = b"".join(chunks)
            if len(body) < min_bytes:
                raise ValueError(f"body_too_small:{len(body)}")
            return 200, ctype, body

    raise ValueError(f"Exceeded max redirects ({max_redirects})")
