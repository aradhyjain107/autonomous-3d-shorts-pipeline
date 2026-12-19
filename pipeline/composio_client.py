"""Lightweight Composio CLI wrapper for zero-OAuth YouTube & Instagram publishing and analytics."""

import json
import os
import shutil
import subprocess
from pathlib import Path

from pipeline.config import COMPOSIO_TARGETS_FILE

_FALLBACK_BIN = Path.home() / ".local" / "bin" / "composio"


def find_composio_bin() -> Path | None:
    """Locate the installed Composio CLI executable without assuming PATH."""
    found = shutil.which("composio")
    if found:
        return Path(found)
    return _FALLBACK_BIN if _FALLBACK_BIN.exists() else None


def is_composio_available() -> bool:
    return find_composio_bin() is not None


def _parse_cli_json(stdout: str) -> dict:
    """Extract the structured JSON payload emitted by `composio` CLI."""
    decoder = json.JSONDecoder()
    last_obj: dict | None = None
    idx = 0
    while idx < len(stdout):
        brace = stdout.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(stdout, brace)
            if isinstance(obj, dict):
                last_obj = obj
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    if last_obj is None:
        raise RuntimeError(f"Unable to parse JSON from composio output:\n{stdout[:500]}")
    return last_obj


def list_connections() -> dict[str, list[dict]]:
    """Return non-secret toolkit connection metadata grouped by toolkit slug."""
    cli = find_composio_bin()
    if not cli:
        return {}
    try:
        res = subprocess.run([str(cli), "connections", "list"], capture_output=True, text=True, timeout=30)
        if res.returncode != 0:
            return {}
        raw = _parse_cli_json(res.stdout)
    except (subprocess.SubprocessError, OSError, RuntimeError):
        return {}
    out: dict[str, list[dict]] = {}
    for toolkit, entries in raw.items():
        if isinstance(entries, list):
            out[toolkit] = [
                {
                    "status": e.get("status"),
                    "alias": e.get("alias"),
                    "word_id": e.get("word_id"),
                }
                for e in entries
                if isinstance(e, dict)
            ]
    return out


def active_accounts_for(toolkit: str) -> list[dict]:
    """Return all ACTIVE connected account entries for `toolkit`."""
    return [c for c in list_connections().get(toolkit, []) if c.get("status") == "ACTIVE"]


def has_active_connection(toolkit: str) -> bool:
    return bool(active_accounts_for(toolkit))


def load_saved_targets() -> dict[str, str]:
    if not COMPOSIO_TARGETS_FILE.exists():
        return {}
    return json.loads(COMPOSIO_TARGETS_FILE.read_text(encoding="utf-8"))


def save_target_account(toolkit: str, selector: str) -> dict[str, str]:
    """Persist non-secret preferred Composio account selector (`alias` or `word_id`)."""
    targets = load_saved_targets()
    targets[toolkit] = selector
    COMPOSIO_TARGETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    COMPOSIO_TARGETS_FILE.write_text(json.dumps(targets, indent=2), encoding="utf-8")
    return targets


def resolve_account_selector(toolkit: str, explicit_selector: str | None = None) -> str:
    """Pick the configured account selector or require explicit choice when ambiguous."""
    if explicit_selector:
        return explicit_selector
    env_sel = os.environ.get(f"COMPOSIO_{toolkit.upper()}_ACCOUNT")
    if env_sel:
        return env_sel
    saved = load_saved_targets().get(toolkit)
    if saved:
        return saved

    active = active_accounts_for(toolkit)
    if not active:
        raise RuntimeError(
            f"No ACTIVE Composio connection for '{toolkit}'. Link one first via: composio link {toolkit}"
        )
    if len(active) == 1:
        return active[0].get("alias") or active[0]["word_id"]

    choices = ", ".join(
        f"{a['word_id']}" + (f" (alias={a['alias']})" if a.get("alias") else "") for a in active
    )
    raise RuntimeError(
        f"Multiple ACTIVE '{toolkit}' accounts exist in Composio ({choices}). "
        f"Pass explicit account selector or save one in {COMPOSIO_TARGETS_FILE}."
    )


def execute_tool(
    slug: str,
    data: dict,
    account: str | None = None,
    file_path: Path | None = None,
    dry_run: bool = False,
    timeout: int = 300,
) -> dict:
    """Execute a Composio CLI tool via stdin JSON (`-d -`) and return validated JSON response."""
    cli = find_composio_bin()
    if not cli:
        raise FileNotFoundError("Composio CLI not found; install from https://composio.dev/install")

    cmd = [str(cli), "execute", slug]
    if account:
        cmd.extend(["--account", account])
    if file_path is not None:
        cmd.extend(["--file", str(Path(file_path).resolve())])
    cmd.extend(["-d", "-"])
    if dry_run:
        cmd.append("--dry-run")

    res = subprocess.run(
        cmd,
        input=json.dumps(data),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    payload: dict | None = None
    try:
        payload = _parse_cli_json(res.stdout or res.stderr)
    except RuntimeError:
        payload = None

    if res.returncode != 0 or not (payload and payload.get("successful")):
        from pipeline.security_utils import redact_secrets

        log_id = payload.get("logId") if payload else None
        err = (payload.get("error") if payload else None) or res.stderr.strip() or res.stdout.strip()
        raise RuntimeError(f"Composio tool '{slug}' failed (logId={log_id}): {redact_secrets(err)}")

    if payload.get("storedInFile") and payload.get("outputFilePath"):
        out_p = Path(str(payload["outputFilePath"]))
        if out_p.exists() and not out_p.is_symlink() and out_p.is_file():
            st = out_p.stat()
            if st.st_uid == os.getuid() and st.st_size <= 25_000_000:
                stored = json.loads(out_p.read_text(encoding="utf-8"))
                if isinstance(stored, dict):
                    payload = stored

    return payload


def extract_nested_field(obj: object, keys: tuple[str, ...]) -> str | None:
    """Recursively locate the first non-empty string field matching any candidate key."""
    if isinstance(obj, dict):
        for k in keys:
            val = obj.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
        for v in obj.values():
            found = extract_nested_field(v, keys)
            if found:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = extract_nested_field(item, keys)
            if found:
                return found
    return None
