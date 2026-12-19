"""Official Google Colab MCP Server GPU render backend for Blender 5.3 EEVEE.

Uses Google's hosted Colab MCP endpoint (``https://colaboratory.googleapis.com/mcp``)
with standard OAuth 2.0 credentials (scope ``https://www.googleapis.com/auth/colaboratory``)
to provision a free/eligible Colab GPU runtime, transfer ``scene_compiled.blend`` over
the runtime's authenticated Jupyter proxy, render verified lossless 1080x1920 PNG frames
in resumable batches on Blender 5.3.0 Linux x64, stream them back locally, and tear down
the runtime immediately on completion.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from pipeline.config import CREDS_DIR, RENDER_SPEC, STATE_DIR

COLAB_MCP_URL = "https://colaboratory.googleapis.com/mcp"
COLAB_SCOPES = ["https://www.googleapis.com/auth/colaboratory"]
CLIENT_SECRET_PATH = CREDS_DIR / "colab_client_secret.json"
TOKEN_PATH = CREDS_DIR / "colab_token.json"
GPU_HEALTH_PATH = STATE_DIR / "colab_gpu_health.json"
SINGLE_GPU_COOLDOWN_SEC = 600   # 10 min skip for a single GPU family returning Precondition check failed
ALL_GPU_COOLDOWN_SEC = 300      # 5 min cooldown when ALL eligible GPUs fail regional capacity/precondition

BLENDER_VERSION = "5.3.0"
BLENDER_MAJOR_MINOR = "5.3"
BLENDER_LINUX_URL = (
    f"https://download.blender.org/release/Blender{BLENDER_MAJOR_MINOR}/"
    f"blender-{BLENDER_VERSION}-linux-x64.tar.xz"
)
REMOTE_BLENDER_DIR = f"/content/blender-{BLENDER_VERSION}-linux-x64"
REMOTE_BLENDER_BIN = f"{REMOTE_BLENDER_DIR}/blender"

def _build_remote_cycles_gpu_init_expr(
    preferred_backend: str = "OPTIX",
    use_gpu_denoiser: bool = True,
    strict_backend: bool = True,
    use_gpu_compositor: bool = False,
) -> str:
    backends = ("OPTIX", "CUDA") if str(preferred_backend).upper() == "OPTIX" else ("CUDA", "OPTIX")
    comp_dev = "GPU" if use_gpu_compositor else "CPU"
    strict_block = (
        "    if not _gpu_ok:\n"
        f'        raise RuntimeError(f"Failed to initialize Cycles GPU device (tried {backends!r})")\n'
        if strict_backend
        else ""
    )
    return (
        "import bpy\n"
        "s = bpy.context.scene\n"
        "if hasattr(s.render, 'compositor_device'):\n"
        "    try:\n"
        f"        s.render.compositor_device = {comp_dev!r}\n"
        "    except Exception:\n"
        "        pass\n"
        "if hasattr(s.render, 'use_persistent_data'):\n"
        "    s.render.use_persistent_data = True\n"
        "if s.render.engine == 'CYCLES':\n"
        "    if hasattr(s.cycles, 'use_auto_tile'):\n"
        "        s.cycles.use_auto_tile = True\n"
        "    if hasattr(s.cycles, 'tile_size'):\n"
        "        s.cycles.tile_size = 2048\n"
        "    if hasattr(s.cycles, 'denoiser'):\n"
        "        try:\n"
        "            s.cycles.denoiser = 'OPENIMAGEDENOISE'\n"
        "        except Exception:\n"
        "            pass\n"
        "    if hasattr(s.cycles, 'denoising_prefilter'):\n"
        "        try:\n"
        "            s.cycles.denoising_prefilter = 'ACCURATE'\n"
        "        except Exception:\n"
        "            pass\n"
        "    prefs = bpy.context.preferences.addons['cycles'].preferences\n"
        "    _gpu_ok = False\n"
        f"    for bt in {backends!r}:\n"
        "        try:\n"
        "            prefs.compute_device_type = bt\n"
        "            prefs.get_devices()\n"
        "            devs = [d for d in prefs.devices if d.type == bt]\n"
        "            if devs:\n"
        "                for d in prefs.devices:\n"
        "                    d.use = (d.type == bt)\n"
        "                s.cycles.device = 'GPU'\n"
        "                if hasattr(s.cycles, 'denoising_use_gpu'):\n"
        f"                    s.cycles.denoising_use_gpu = {bool(use_gpu_denoiser)!r}\n"
        "                _gpu_ok = True\n"
        "                break\n"
        "        except Exception:\n"
        "            pass\n"
        f"{strict_block}"
    )


REMOTE_CYCLES_GPU_INIT_EXPR = _build_remote_cycles_gpu_init_expr("OPTIX", True)

# Preferred GPU accelerator order: L4 first for max speed, then T4 immediately (high regional availability
# in asia-southeast1, ~11s boot) ahead of scarcer G4/A100 pools so cascade succeeds fast instead of churning.
PREFERRED_GPU_ORDER = ("L4", "T4", "G4", "A100", "V100", "P100")
DEFAULT_WORKERS_BY_GPU = {
    "T4": 2,
    "L4": 3,
    "G4": 3,
    "A100": 3,
}
DEFAULT_CYCLES_WORKERS_BY_GPU = {
    "T4": 1,   # 15 GB VRAM: 1 persistent OptiX + OIDN process avoids CUDA OOM on dense PBR/organ meshes
    "L4": 2,   # 24 GB Ada Lovelace: 2 persistent OptiX workers overlap BVH/PNG I/O with 100% RT-core saturation
    "G4": 2,
    "A100": 2, # 40/80 GB Ampere: 2 persistent CUDA workers
}
_HEALTH_LOCK = threading.Lock()
_CRED_LOCK = threading.Lock()


class ColabUnavailableError(RuntimeError):
    """Raised when Colab MCP is not authenticated, out of GPU quota, or cannot run GPU EEVEE."""


def _is_precondition_error(msg: str) -> bool:
    """Match both gRPC code names (FAILED_PRECONDITION) and Colab MCP text ('Precondition check failed.')."""
    low = (msg or "").lower()
    return any(
        tok in low
        for tok in (
            "failed_precondition",
            "precondition check failed",
            "precondition failed",
            "usage quota",
            "too many active runtimes",
            "no capacity",
        )
    )


def _is_deadline_error(msg: str) -> bool:
    low = (msg or "").lower()
    return "deadline_exceeded" in low or "deadline exceeded" in low or "timed out" in low


def _is_rate_limit_error(msg: str) -> bool:
    low = (msg or "").lower()
    return (
        "resource_exhausted" in low
        or "resource exhausted" in low
        or "rate limit" in low
        or "http 429" in low
    )


def _is_transient_error(msg: str) -> bool:
    low = (msg or "").lower()
    return any(
        tok in low
        for tok in (
            "unavailable",
            "http 502",
            "http 503",
            "http 504",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            "connection reset",
        )
    )


def _is_auth_error(msg: str) -> bool:
    low = (msg or "").lower()
    if "proxyerror" in low or "proxy" in low or "407" in low:
        return False
    return any(
        tok in low
        for tok in (
            "auth/permission error",
            "oauth token",
            "http 401",
            "http 403",
            "(401)",
            "(403)",
            "invalid_grant",
            "unauthorized",
            "unauthenticated",
            "permission_denied",
        )
    )


def _is_vram_or_optix_crash(msg: str) -> bool:
    low = (msg or "").lower()
    if re.search(r"blender(?: worker \d+)? failed", low):
        return True
    return any(
        tok in low
        for tok in (
            "out of memory",
            "cuda_error",
            "optix",
            "illegal address",
            "segmentation fault",
            "rc=-9",
            "rc=-11",
            "rc=-6",
            "rc=137",
            "rc=139",
            "sigsegv",
            "sigabrt",
            "exception_access_violation",
            "blender failed",
            "gpu context",
        )
    )


def _load_gpu_health_raw() -> dict[str, Any]:
    if not GPU_HEALTH_PATH.exists():
        return {}
    try:
        data = json.loads(GPU_HEALTH_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_gpu_health_raw(data: dict[str, Any]) -> None:
    try:
        GPU_HEALTH_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = GPU_HEALTH_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, GPU_HEALTH_PATH)
    except Exception:
        pass


def get_colab_gpu_health(now: float | None = None) -> dict[str, Any]:
    """Return active per-GPU and all-GPU cooldown state (expired entries pruned)."""
    t = time.time() if now is None else float(now)
    with _HEALTH_LOCK:
        raw = _load_gpu_health_raw()
    gpu_cd_raw = raw.get("gpu_cooldowns") if isinstance(raw.get("gpu_cooldowns"), dict) else {}
    active_gpu_cd = {
        str(k).upper(): float(v)
        for k, v in gpu_cd_raw.items()
        if isinstance(v, (int, float)) and float(v) > t
    }
    all_until = float(raw.get("all_gpus_cooldown_until") or 0.0)
    all_active = all_until > t
    return {
        "all_gpus_cooldown_active": all_active,
        "all_gpus_cooldown_remaining_s": round(max(0.0, all_until - t), 1),
        "all_gpus_reason": str(raw.get("all_gpus_reason") or "") if all_active else "",
        "gpu_cooldowns": active_gpu_cd,
        "last_working_gpu": raw.get("last_working_gpu"),
        "updated_utc": raw.get("updated_utc"),
    }


def _record_gpu_failure(accelerator: str, reason: str, cooldown_s: int = SINGLE_GPU_COOLDOWN_SEC) -> None:
    acc = str(accelerator or "").upper()
    if not acc:
        return
    now = time.time()
    with _HEALTH_LOCK:
        raw = _load_gpu_health_raw()
        cds = raw.get("gpu_cooldowns") if isinstance(raw.get("gpu_cooldowns"), dict) else {}
        cds[acc] = round(now + max(30, int(cooldown_s)), 1)
        raw["gpu_cooldowns"] = cds
        raw["last_error"] = f"{acc}: {reason}"[:300]
        raw["updated_utc"] = datetime.now(timezone.utc).isoformat()
        _save_gpu_health_raw(raw)


def _record_all_gpus_exhausted(reason: str, cooldown_s: int = ALL_GPU_COOLDOWN_SEC) -> None:
    now = time.time()
    with _HEALTH_LOCK:
        raw = _load_gpu_health_raw()
        raw["all_gpus_cooldown_until"] = round(now + max(60, int(cooldown_s)), 1)
        raw["all_gpus_reason"] = str(reason)[:400]
        raw["updated_utc"] = datetime.now(timezone.utc).isoformat()
        _save_gpu_health_raw(raw)


def _record_gpu_success(accelerator: str) -> None:
    acc = str(accelerator or "").upper()
    with _HEALTH_LOCK:
        raw = _load_gpu_health_raw()
        cds = raw.get("gpu_cooldowns") if isinstance(raw.get("gpu_cooldowns"), dict) else {}
        cds.pop(acc, None)
        raw["gpu_cooldowns"] = cds
        raw["all_gpus_cooldown_until"] = 0.0
        raw["all_gpus_reason"] = ""
        raw["last_working_gpu"] = acc
        raw["updated_utc"] = datetime.now(timezone.utc).isoformat()
        _save_gpu_health_raw(raw)


def _read_project_id(client_secret_path: Path = CLIENT_SECRET_PATH) -> str | None:
    if not client_secret_path.exists():
        return None
    try:
        data = json.loads(client_secret_path.read_text(encoding="utf-8"))
        block = data.get("installed") or data.get("web") or {}
        return block.get("project_id")
    except Exception:
        return None


def get_colab_credentials(
    interactive: bool = False,
    client_secret_path: Path = CLIENT_SECRET_PATH,
    token_path: Path = TOKEN_PATH,
) -> Credentials:
    """Load, auto-refresh, or interactively mint Colab OAuth 2.0 credentials."""
    with _CRED_LOCK:
        creds: Credentials | None = None
        if token_path.exists():
            try:
                creds = Credentials.from_authorized_user_file(str(token_path), COLAB_SCOPES)
            except Exception:
                creds = None

        if creds and creds.valid:
            return creds

        if creds and creds.expired and creds.refresh_token:
            from pipeline.security_utils import write_secret_file

            try:
                creds.refresh(Request())
                write_secret_file(token_path, creds.to_json())
                return creds
            except Exception as exc:
                if not interactive:
                    raise ColabUnavailableError(
                        f"Colab OAuth token refresh failed ({type(exc).__name__}: {exc}). "
                        "Run `.venv/bin/python -m pipeline.colab_render_backend --auth` to re-authenticate."
                    ) from exc

        if not interactive:
            raise ColabUnavailableError(
                f"Colab OAuth token missing or expired at {token_path}. "
                "Run `.venv/bin/python -m pipeline.colab_render_backend --auth` once to sign in."
            )

        if not client_secret_path.exists():
            raise ColabUnavailableError(f"Missing Colab OAuth client secret: {client_secret_path}")

        from pipeline.security_utils import write_secret_file

        flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), COLAB_SCOPES)
        creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")
        write_secret_file(token_path, creds.to_json())
        return creds


def _parse_mcp_response(resp: requests.Response) -> dict[str, Any]:
    ctype = (resp.headers.get("content-type") or "").lower()
    text = resp.text.strip()
    if not text:
        return {}
    if "text/event-stream" in ctype or text.startswith("data:") or text.startswith("event:"):
        last_payload: dict[str, Any] = {}
        for line in text.splitlines():
            if line.startswith("data:"):
                raw = line[5:].strip()
                if raw and raw != "[DONE]":
                    try:
                        last_payload = json.loads(raw)
                    except json.JSONDecodeError:
                        pass
        return last_payload
    return resp.json()


def _extract_tool_payload(rpc_json: dict[str, Any]) -> Any:
    if "error" in rpc_json:
        err = rpc_json["error"]
        raise RuntimeError(f"Colab MCP JSON-RPC error: {err}")
    res = rpc_json.get("result") or {}
    if res.get("isError"):
        content = res.get("content") or []
        msg = "\n".join(c.get("text", str(c)) for c in content if isinstance(c, dict))
        raise RuntimeError(f"Colab MCP tool error: {msg or res}")
    if "structuredContent" in res and res["structuredContent"] is not None:
        return res["structuredContent"]
    content = res.get("content") or []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            txt = item.get("text", "").strip()
            if not txt:
                continue
            try:
                return json.loads(txt)
            except json.JSONDecodeError:
                return {"text": txt}
    return res


class ColabMCPClient:
    """Thin, resilient Streamable-HTTP client for Google's hosted Colab MCP server."""

    def __init__(
        self,
        interactive_auth: bool = False,
        project_id: str | None = None,
    ) -> None:
        self.creds = get_colab_credentials(interactive=interactive_auth)
        self.project_id = project_id or _read_project_id()
        self.session = requests.Session()
        self._rpc_id = 0
        self._conn_cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _headers(self) -> dict[str, str]:
        with self._lock:
            if not self.creds.valid:
                if self.creds.refresh_token:
                    from pipeline.security_utils import write_secret_file

                    self.creds.refresh(Request())
                    write_secret_file(TOKEN_PATH, self.creds.to_json())
                else:
                    raise ColabUnavailableError("Colab OAuth token expired with no refresh token.")
            tok = self.creds.token
        hdrs = {
            "Authorization": f"Bearer {tok}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.project_id:
            hdrs["x-goog-user-project"] = self.project_id
        return hdrs

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        timeout_s: int = 120,
        max_http_retries: int = 3,
    ) -> Any:
        with self._lock:
            self._rpc_id += 1
            rpc_id = self._rpc_id
        payload = {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments or {},
            },
        }
        last_exc: Exception | None = None
        for attempt in range(max(1, int(max_http_retries))):
            try:
                resp = self.session.post(
                    COLAB_MCP_URL,
                    headers=self._headers(),
                    json=payload,
                    timeout=timeout_s,
                )
            except requests.RequestException as exc:
                last_exc = exc
                if attempt + 1 < max_http_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
            if resp.status_code in (401, 403):
                raise ColabUnavailableError(f"Colab MCP auth/permission error ({resp.status_code}): {resp.text[:500]}")
            if resp.status_code in (429, 502, 503, 504) and attempt + 1 < max_http_retries:
                last_exc = RuntimeError(f"Colab MCP HTTP {resp.status_code}: {resp.text[:600]}")
                time.sleep(2.5 * (attempt + 1))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"Colab MCP HTTP {resp.status_code}: {resp.text[:600]}")
            rpc = _parse_mcp_response(resp)
            return _extract_tool_payload(rpc)
        assert last_exc is not None
        raise last_exc

    def get_subscription(self) -> dict[str, Any]:
        return self.call_tool("get_subscription")

    def list_runtime_specs(self) -> dict[str, Any]:
        return self.call_tool("list_runtime_specs")

    def list_runtimes(self) -> dict[str, Any]:
        return self.call_tool("list_runtimes")

    def get_runtime(self, runtime_name: str) -> dict[str, Any]:
        rt = self.call_tool("get_runtime", {"name": runtime_name})
        if isinstance(rt, dict) and rt.get("connectionInfo"):
            with self._lock:
                self._conn_cache[runtime_name] = rt["connectionInfo"]
        return rt

    def create_runtime(self, runtime_spec: dict[str, Any], max_attempts: int = 4) -> dict[str, Any]:
        req_id = str(uuid.uuid4())
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            try:
                rt = self.call_tool(
                    "create_runtime",
                    {
                        "requestId": req_id,
                        "runtime": {"runtimeSpec": runtime_spec},
                    },
                    timeout_s=240,
                )
                if isinstance(rt, dict) and rt.get("name") and rt.get("connectionInfo"):
                    with self._lock:
                        self._conn_cache[rt["name"]] = rt["connectionInfo"]
                return rt
            except (RuntimeError, requests.RequestException) as exc:
                msg = str(exc)
                last_err = exc
                if (
                    isinstance(exc, requests.RequestException)
                    or _is_deadline_error(msg)
                    or _is_transient_error(msg)
                ) and attempt + 1 < max_attempts:
                    time.sleep(3)
                    continue
                if _is_rate_limit_error(msg) and attempt + 1 < max_attempts:
                    time.sleep(4 * (attempt + 1))
                    continue
                if _is_precondition_error(msg):
                    raise ColabUnavailableError(f"Colab GPU unavailable / quota exhausted: {msg}") from exc
                raise
        raise ColabUnavailableError(f"Timed out creating Colab runtime: {last_err}")

    def delete_runtime(self, runtime_name: str) -> None:
        try:
            self.call_tool("delete_runtime", {"name": runtime_name, "allowMissing": True}, timeout_s=60)
        finally:
            self._conn_cache.pop(runtime_name, None)

    def create_session(self, runtime_name: str) -> str:
        res = self.call_tool("create_session", {"parent": runtime_name}, timeout_s=90)
        if isinstance(res, dict) and res.get("name"):
            return str(res["name"])
        raise RuntimeError(f"Unexpected create_session response: {res}")

    def delete_session(self, session_name: str) -> None:
        try:
            self.call_tool("delete_session", {"name": session_name}, timeout_s=60)
        except Exception:
            pass

    def execute_code(
        self,
        session_name: str,
        code: str,
        max_reattaches: int = 12,
        per_call_timeout_s: int = 630,
    ) -> dict[str, Any]:
        exec_id = str(uuid.uuid4())
        res: Any = None
        for attempt in range(max_reattaches + 1):
            try:
                res = self.call_tool(
                    "execute_code",
                    {
                        "session": session_name,
                        "executionId": exec_id,
                        "code": code,
                    },
                    timeout_s=per_call_timeout_s,
                )
                break
            except (RuntimeError, requests.RequestException) as exc:
                msg = str(exc)
                if (
                    isinstance(exc, requests.RequestException)
                    or _is_deadline_error(msg)
                    or _is_transient_error(msg)
                ) and attempt < max_reattaches:
                    time.sleep(3)
                    continue
                if _is_rate_limit_error(msg) and attempt < max_reattaches:
                    time.sleep(4 * (attempt + 1))
                    continue
                raise
        else:
            raise RuntimeError("Colab execute_code exceeded max reattach attempts.")
        if isinstance(res, dict) and res.get("executionError"):
            raise RuntimeError(f"Colab remote executionError: {res['executionError']}")
        return res if isinstance(res, dict) else {"result": res}

    def _get_proxy_connection(self, runtime_name: str, force_refresh: bool = False) -> tuple[str, str]:
        with self._lock:
            info = self._conn_cache.get(runtime_name)
        needs_refresh = force_refresh or not info
        if info and info.get("expireTime"):
            try:
                exp = datetime.fromisoformat(info["expireTime"].replace("Z", "+00:00"))
                if (exp - datetime.now(timezone.utc)).total_seconds() < 120:
                    needs_refresh = True
            except Exception:
                needs_refresh = True
        if needs_refresh:
            rt = self.get_runtime(runtime_name)
            info = rt.get("connectionInfo") if isinstance(rt, dict) else None
        if not info or not info.get("url") or not info.get("token"):
            raise RuntimeError(f"Runtime {runtime_name} missing connectionInfo")
        return str(info["url"]).rstrip("/"), str(info["token"])

    def mkdir_remote(self, runtime_name: str, remote_rel_path: str) -> None:
        parts = [p for p in remote_rel_path.strip("/").split("/") if p]
        cur = ""
        for part in parts:
            cur = f"{cur}/{part}" if cur else part
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    url, token = self._get_proxy_connection(runtime_name, force_refresh=(attempt > 0))
                    resp = self.session.put(
                        f"{url}/api/contents/{cur}",
                        headers={"X-Colab-Runtime-Proxy-Token": token},
                        json={"type": "directory"},
                        timeout=60,
                    )
                    if resp.status_code in (401, 403, 502, 503, 504) and attempt < 2:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    if resp.status_code >= 400 and resp.status_code != 409:
                        raise RuntimeError(f"Failed mkdir {cur}: HTTP {resp.status_code} {resp.text[:300]}")
                    last_err = None
                    break
                except requests.RequestException as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
            if last_err is not None:
                raise last_err

    def _put_proxy_content_with_retry(self, runtime_name: str, rel_clean: str, body_json: dict[str, Any], timeout_s: int = 180) -> None:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                url, token = self._get_proxy_connection(runtime_name, force_refresh=(attempt > 0))
                resp = self.session.put(
                    f"{url}/api/contents/{rel_clean}",
                    headers={"X-Colab-Runtime-Proxy-Token": token},
                    json=body_json,
                    timeout=timeout_s,
                )
                if resp.status_code in (401, 403, 429, 502, 503, 504) and attempt < 3:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Proxy PUT failed ({rel_clean}): HTTP {resp.status_code} {resp.text[:300]}")
                return
            except (requests.RequestException, RuntimeError) as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        if last_err:
            raise last_err

    def upload_file(
        self,
        runtime_name: str,
        session_name: str,
        local_path: Path,
        remote_rel_path: str,
        chunk_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        """Upload binary file to Colab runtime with token auto-refresh & retry (direct PUT <=4MB, chunked >4MB)."""
        remote_clean = remote_rel_path.lstrip("/")
        parent = "/".join(remote_clean.split("/")[:-1])
        if parent:
            self.mkdir_remote(runtime_name, parent)

        size = local_path.stat().st_size
        if size <= chunk_bytes:
            b64 = base64.b64encode(local_path.read_bytes()).decode("ascii")
            self._put_proxy_content_with_retry(
                runtime_name,
                remote_clean,
                {"type": "file", "format": "base64", "content": b64},
                timeout_s=180,
            )
            return

        # Chunked upload to avoid oversized single JSON bodies on big packed .blend files (e.g. HDRI + PBR meshes)
        part_paths: list[str] = []
        with local_path.open("rb") as fh:
            idx = 0
            while True:
                buf = fh.read(chunk_bytes)
                if not buf:
                    break
                part_rel = f"{remote_clean}.part{idx:04d}"
                b64 = base64.b64encode(buf).decode("ascii")
                self._put_proxy_content_with_retry(
                    runtime_name,
                    part_rel,
                    {"type": "file", "format": "base64", "content": b64},
                    timeout_s=180,
                )
                part_paths.append(f"/{part_rel}")
                idx += 1

        # Reassemble cleanly on remote runtime
        target_abs = f"/{remote_clean}"
        reassemble_code = (
            "import os\n"
            f"parts = {json.dumps(part_paths)}\n"
            f"target = {json.dumps(target_abs)}\n"
            "with open(target, 'wb') as out:\n"
            "    for p in parts:\n"
            "        with open(p, 'rb') as f:\n"
            "            out.write(f.read())\n"
            "        os.remove(p)\n"
            "print('UPLOAD_ASSEMBLED_BYTES:', os.path.getsize(target))\n"
        )
        res = self.execute_code(session_name, reassemble_code, per_call_timeout_s=120)
        stdout = str(res.get("stdout", ""))
        if f"UPLOAD_ASSEMBLED_BYTES: {size}" not in stdout:
            raise RuntimeError(f"Uploaded file size mismatch on Colab: expected {size}, got stdout={stdout!r}")

    def download_file(
        self,
        runtime_name: str,
        remote_rel_path: str,
        local_path: Path,
        http_session: requests.Session | None = None,
        _refreshed_auth: bool = False,
    ) -> None:
        sess = http_session or self.session
        remote_clean = remote_rel_path.lstrip("/")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                url, token = self._get_proxy_connection(runtime_name, force_refresh=(_refreshed_auth or attempt > 0))
                with sess.get(
                    f"{url}/files/{remote_clean}",
                    headers={"X-Colab-Runtime-Proxy-Token": token},
                    stream=True,
                    timeout=(30, 300),
                ) as resp:
                    if resp.status_code in (401, 403, 502, 503, 504) and attempt < 2:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    if resp.status_code >= 400:
                        raise RuntimeError(f"Download failed ({remote_clean}): HTTP {resp.status_code} {resp.text[:300]}")
                    tmp = local_path.with_suffix(local_path.suffix + ".part")
                    with tmp.open("wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                fh.write(chunk)
                    tmp.replace(local_path)
                    return
            except (requests.RequestException, RuntimeError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        if last_err:
            raise last_err

    def get_remote_json(
        self,
        runtime_name: str,
        remote_rel_path: str,
        http_session: requests.Session | None = None,
    ) -> dict[str, Any] | None:
        """Read a small JSON status file directly via runtime proxy (bypasses busy Jupyter kernel & tolerates blips)."""
        sess = http_session or self.session
        remote_clean = remote_rel_path.lstrip("/")
        for attempt in range(2):
            try:
                url, token = self._get_proxy_connection(runtime_name, force_refresh=(attempt > 0))
                resp = sess.get(
                    f"{url}/files/{remote_clean}",
                    headers={"X-Colab-Runtime-Proxy-Token": token},
                    timeout=(10, 25),
                )
                if resp.status_code in (401, 403) and attempt == 0:
                    continue
                if resp.status_code == 404 or resp.status_code >= 400:
                    return None
                return resp.json()
            except Exception:
                if attempt == 0:
                    time.sleep(0.6)
                    continue
                return None
        return None

    def get_remote_text(
        self,
        runtime_name: str,
        remote_rel_path: str,
        http_session: requests.Session | None = None,
        max_chars: int = 4000,
    ) -> str:
        """Fetch tail of remote log text directly via runtime proxy for instant error diagnostics."""
        sess = http_session or self.session
        remote_clean = remote_rel_path.lstrip("/")
        try:
            url, token = self._get_proxy_connection(runtime_name)
            resp = sess.get(
                f"{url}/files/{remote_clean}",
                headers={"X-Colab-Runtime-Proxy-Token": token},
                timeout=(10, 25),
            )
            if resp.status_code == 200:
                return resp.text[-max_chars:]
        except Exception:
            pass
        return ""

    def delete_remote_file(
        self,
        runtime_name: str,
        remote_rel_path: str,
        http_session: requests.Session | None = None,
    ) -> None:
        """Delete a downloaded batch tar directly via Jupyter Contents API (zero MCP overhead)."""
        sess = http_session or self.session
        try:
            url, token = self._get_proxy_connection(runtime_name)
            remote_clean = remote_rel_path.lstrip("/")
            sess.delete(
                f"{url}/api/contents/{remote_clean}",
                headers={"X-Colab-Runtime-Proxy-Token": token},
                timeout=30,
            )
        except Exception:
            pass


def _rank_eligible_gpu_specs(
    specs_resp: dict[str, Any],
    preferred_gpu: str | None = None,
) -> list[dict[str, Any]]:
    """Return all eligible GPU runtimeSpecs sorted by priority (preferred GPU first, then PREFERRED_GPU_ORDER)."""
    entries = (
        specs_resp.get("runtimeSpecs")
        or specs_resp.get("specs")
        or specs_resp.get("items")
        or []
    )
    eligible_gpus: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        # Proto3 omits `eligible: false`, so only accept explicit `eligible is True`
        if item.get("eligible") is not True:
            continue
        spec = item.get("key") or item.get("runtimeSpec") or item
        if str(spec.get("variant", "")).upper() != "VARIANT_GPU":
            continue
        eligible_gpus.append(
            {
                "variant": spec["variant"],
                "accelerator": spec["accelerator"],
                "shape": spec.get("shape", "SHAPE_STANDARD"),
            }
        )
    if not eligible_gpus:
        return []

    pref = preferred_gpu.upper() if preferred_gpu and preferred_gpu.lower() != "auto" else None

    def _rank(sp: dict[str, Any]) -> tuple[int, int, int]:
        acc = str(sp.get("accelerator", "")).upper()
        exact_match = 0 if (pref and acc == pref) else 1
        acc_rank = PREFERRED_GPU_ORDER.index(acc) if acc in PREFERRED_GPU_ORDER else 99
        shape_rank = 0 if sp.get("shape") == "SHAPE_STANDARD" else 1
        return (exact_match, acc_rank, shape_rank)

    eligible_gpus.sort(key=_rank)
    return eligible_gpus


def _select_best_gpu_spec(
    specs_resp: dict[str, Any],
    preferred_gpu: str | None = None,
) -> dict[str, Any] | None:
    """Pick the best eligible GPU runtimeSpec from list_runtime_specs."""
    ranked = _rank_eligible_gpu_specs(specs_resp, preferred_gpu=preferred_gpu)
    return ranked[0] if ranked else None


def _pick_existing_gpu_runtime(runtimes_resp: dict[str, Any]) -> dict[str, Any] | None:
    runtimes = runtimes_resp.get("runtimes") or []
    for rt in runtimes:
        if not isinstance(rt, dict):
            continue
        spec = rt.get("runtimeSpec") or {}
        if str(spec.get("variant", "")).upper() == "VARIANT_GPU" and rt.get("name"):
            return rt
    return None


def _ensure_remote_blender_and_gpu(
    client: ColabMCPClient,
    runtime_name: str,
    session_name: str,
) -> dict[str, Any]:
    """Install exact Blender 5.3.0 Linux x64 on Colab, warm Cycles OptiX/CUDA + OIDN kernels, and cache probe per VM."""
    want_cycles = str(RENDER_SPEC.get("engine", "CYCLES")).upper() == "CYCLES"
    cache_rel = "content/blender_gpu_ready_v3.json"
    cached = client.get_remote_json(runtime_name, cache_rel)
    if (
        isinstance(cached, dict)
        and cached.get("gpu_backend")
        and str(BLENDER_VERSION) in str(cached.get("blender_version") or "")
        and (
            (want_cycles and cached.get("cycles_backend"))
            or (not want_cycles and not str(cached.get("gpu_backend", "")).startswith("cycles_"))
        )
    ):
        return cached

    setup_code = f'''
import concurrent.futures, json, os, shutil, subprocess, sys, time

def run(cmd, check=True, timeout=360):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed ({{p.returncode}}): {{cmd}}\\n{{p.stdout[-1500:]}}")
    return p.stdout

gpu_info = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], check=False, timeout=30).strip()
if not gpu_info:
    raise RuntimeError("No NVIDIA GPU detected on Colab runtime")

os.makedirs("/usr/share/glvnd/egl_vendor.d", exist_ok=True)
os.makedirs("/usr/share/vulkan/icd.d", exist_ok=True)
nv_egl = "/usr/lib64-nvidia/libEGL_nvidia.so.0"
nv_glx = "/usr/lib64-nvidia/libGLX_nvidia.so.0"
if os.path.exists(nv_egl):
    with open("/usr/share/glvnd/egl_vendor.d/10_nvidia.json", "w") as f:
        json.dump({{"file_format_version": "1.0.0", "ICD": {{"library_path": nv_egl}}}}, f)
if os.path.exists(nv_glx):
    with open("/usr/share/vulkan/icd.d/nvidia_icd.json", "w") as f:
        json.dump({{"file_format_version": "1.0.0", "ICD": {{"library_path": nv_glx, "api_version": "1.3.289"}}}}, f)

pkgs = [
    "libegl1", "libgl1", "libglx0", "libvulkan1",
    "libxi6", "libxxf86vm1", "libxfixes3", "libxrender1", "libxkbcommon0",
    "libsm6", "libice6", "libdbus-1-3", "xz-utils"
]
need_apt = not os.path.exists("/usr/lib/x86_64-linux-gnu/libXi.so.6") or not os.path.exists("/usr/lib/x86_64-linux-gnu/libxkbcommon.so.0")
blender_bin = {json.dumps(REMOTE_BLENDER_BIN)}
extract_sentinel = {json.dumps(REMOTE_BLENDER_DIR + "/.extract_ok")}
need_blender = not os.path.exists(blender_bin) or not os.path.exists(extract_sentinel)

def _install_apt():
    if need_apt:
        run(["apt-get", "update", "-qq"], timeout=180)
        run(["apt-get", "install", "-y", "-qq"] + pkgs, timeout=240)

def _install_blender():
    if need_blender:
        shutil.rmtree({json.dumps(REMOTE_BLENDER_DIR)}, ignore_errors=True)
        dl_cmd = (
            "curl -fsSL --retry 4 --retry-delay 2 --connect-timeout 20 --max-time 300 "
            + {repr(BLENDER_LINUX_URL)}
            + " | tar -xJ -C /content"
        )
        run(["bash", "-o", "pipefail", "-c", dl_cmd], timeout=340)
        if os.path.exists(blender_bin):
            with open(extract_sentinel, "w") as _sf:
                _sf.write({json.dumps(BLENDER_VERSION)})

if need_apt or need_blender:
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_apt = ex.submit(_install_apt)
        f_bl = ex.submit(_install_blender)
        f_apt.result()
        f_bl.result()

ver = run([blender_bin, "--version"], timeout=30).splitlines()[0].strip()
if {json.dumps(BLENDER_VERSION)} not in ver:
    raise RuntimeError(f"Expected Blender {BLENDER_VERSION}, got: {{ver}}")

base_env = os.environ.copy()
base_env.pop("DISPLAY", None)
base_env["LD_LIBRARY_PATH"] = "/usr/lib64-nvidia:" + base_env.get("LD_LIBRARY_PATH", "")
if os.path.exists("/usr/share/vulkan/icd.d/nvidia_icd.json"):
    base_env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
if os.path.exists("/usr/share/glvnd/egl_vendor.d/10_nvidia.json"):
    base_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"

icd_info = {{
    "egl_vendor": sorted(os.listdir("/usr/share/glvnd/egl_vendor.d")) if os.path.isdir("/usr/share/glvnd/egl_vendor.d") else [],
    "vulkan_icd": sorted(os.listdir("/usr/share/vulkan/icd.d")) if os.path.isdir("/usr/share/vulkan/icd.d") else [],
    "nvidia_optix_lib": os.path.exists("/usr/lib64-nvidia/libnvoptix.so.1"),
    "nvidia_cuda_lib": os.path.exists("/usr/lib64-nvidia/libcuda.so.1"),
}}

want_cycles = {bool(want_cycles)!r}
cycles_backend = None
cycles_denoiser_gpu = False
compositor_gpu = False
gpu_backend = None
gpu_renderer = ""
probe_log = ""

if want_cycles:
    # Probe & pre-warm Cycles GPU (OPTIX -> CUDA) + OpenImageDenoise once so parallel workers never race on kernel cache
    probe_cycles_py = "/tmp/probe_cycles.py"
    with open(probe_cycles_py, "w") as f:
        f.write("""
import bpy, sys, time
argv = sys.argv[sys.argv.index('--') + 1:]
bt = argv[0]
use_gpu_dn = (argv[1] == '1')
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(0, 0, 0))
cam_d = bpy.data.cameras.new('C')
cam = bpy.data.objects.new('C', cam_d)
cam.location = (0, -2.5, 0.5)
cam.rotation_euler = (1.35, 0, 0)
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam
s = bpy.context.scene
s.render.engine = 'CYCLES'
s.render.resolution_x = 64
s.render.resolution_y = 64
s.cycles.samples = 4
s.cycles.use_denoising = True
try:
    s.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception:
    pass
if hasattr(s.cycles, 'denoising_use_gpu'):
    s.cycles.denoising_use_gpu = use_gpu_dn
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = bt
prefs.get_devices()
devs = [d for d in prefs.devices if d.type == bt]
if not devs:
    raise RuntimeError(f'No Cycles {{bt}} devices found')
for d in prefs.devices:
    d.use = (d.type == bt)
s.cycles.device = 'GPU'
s.render.filepath = '/tmp/probe_cycles.png'
t0 = time.perf_counter()
bpy.ops.render.render(write_still=True)
print('CYCLES_DEVICE_NAMES:', [d.name for d in devs])
print('CYCLES_PROBE_OK', bt, use_gpu_dn, round(time.perf_counter() - t0, 3))
""")
    for bt, gpu_dn in [("OPTIX", True), ("OPTIX", False), ("CUDA", True), ("CUDA", False)]:
        p = subprocess.run(
            [blender_bin, "-b", "-Y", "--factory-startup", "--python-exit-code", "1", "--python", probe_cycles_py, "--", bt, "1" if gpu_dn else "0"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=base_env, timeout=240,
        )
        out = p.stdout
        if p.returncode == 0 and "CYCLES_PROBE_OK" in out:
            cycles_backend = bt
            cycles_denoiser_gpu = gpu_dn
            gpu_backend = f"cycles_{{bt.lower()}}"
            for ln in out.splitlines():
                if ln.startswith("CYCLES_DEVICE_NAMES:") or ln.startswith("CYCLES_PROBE_OK"):
                    gpu_renderer = (gpu_renderer + " | " + ln.strip()).strip(" |")
            probe_log = out[-800:]
            break
        probe_log += f"\\n--- cycles {{bt}} gpu_dn={{gpu_dn}} (rc={{p.returncode}}) ---\\n" + out[-500:]

if want_cycles and cycles_backend:
    probe_comp_py = "/tmp/probe_comp_gpu.py"
    with open(probe_comp_py, "w") as f:
        f.write("""
import bpy, gpu
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(0, 0, 0))
cam_d = bpy.data.cameras.new('C')
cam = bpy.data.objects.new('C', cam_d)
cam.location = (0, -2.5, 0.5)
cam.rotation_euler = (1.35, 0, 0)
s = bpy.context.scene
s.collection.objects.link(cam)
s.camera = cam
s.render.engine = 'CYCLES'
s.render.resolution_x = 64
s.render.resolution_y = 64
s.cycles.samples = 2
if hasattr(s.render, 'compositor_device'):
    s.render.compositor_device = 'GPU'
ng = bpy.data.node_groups.new('ProbeComp', 'CompositorNodeTree')
ng.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
s.compositing_node_group = ng
rl = ng.nodes.new('CompositorNodeRLayers')
gl = ng.nodes.new('CompositorNodeGlare')
out_n = ng.nodes.new('NodeGroupOutput')
ng.links.new(rl.outputs['Image'], gl.inputs['Image'])
ng.links.new(gl.outputs['Image'], out_n.inputs['Image'])
if hasattr(gpu, 'init'):
    gpu.init()
rend = str(gpu.platform.renderer_get())
print('COMP_GPU_RENDERER:', rend)
if 'nvidia' not in rend.lower() or any(sw in rend.lower() for sw in ('llvmpipe', 'lavapipe', 'softpipe', 'swrast')):
    raise RuntimeError(f'Non-NVIDIA headless GPU compositor renderer: {{rend}}')
s.render.filepath = '/tmp/probe_comp_gpu.png'
bpy.ops.render.render(write_still=True)
print('COMP_GPU_OK')
""")
    try:
        p_comp = subprocess.run(
            [blender_bin, "-b", "-Y", "--factory-startup", "--python-exit-code", "1", "--python", probe_comp_py],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=base_env, timeout=90,
        )
        if p_comp.returncode == 0 and "COMP_GPU_OK" in p_comp.stdout:
            compositor_gpu = True
    except Exception:
        pass

if not gpu_backend:
    # Probe headless EEVEE backend on GPU (Vulkan vs default EGL OpenGL)
    probe_py = "/tmp/probe_eevee.py"
    with open(probe_py, "w") as f:
        f.write("""
import bpy, gpu, time
s = bpy.context.scene
s.render.engine = 'BLENDER_EEVEE'
s.render.resolution_x = 128
s.render.resolution_y = 128
s.eevee.taa_render_samples = 4
s.eevee.use_raytracing = True
s.eevee.use_fast_gi = True
s.render.filepath = '/tmp/probe_frame.png'
t0 = time.perf_counter()
bpy.ops.render.render(write_still=True)
dt = round(time.perf_counter() - t0, 3)
try:
    if hasattr(gpu, 'init'):
        gpu.init()
    print('GPU_BACKEND:', gpu.platform.backend_type_get())
    print('GPU_RENDERER:', gpu.platform.renderer_get())
except Exception as e:
    print('GPU_INFO_ERR:', e)
print('PROBE_RENDER_OK', dt)
""")
    for label, extra_args in [
        ("vulkan", ["--gpu-backend", "vulkan"]),
        ("opengl_egl", ["--gpu-backend", "opengl"]),
        ("default", []),
    ]:
        p = subprocess.run(
            [blender_bin, "-b", "--factory-startup", "--debug-gpu"] + extra_args + ["--python", probe_py],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=base_env, timeout=120,
        )
        out = p.stdout
        renderer_line = ""
        for ln in out.splitlines():
            if ln.startswith("GPU_RENDERER:") or "Using Vulkan device" in ln or "Device:" in ln:
                renderer_line = (renderer_line + " | " + ln.strip()).strip(" |")
        is_sw = any(sw in (out + renderer_line).lower() for sw in ("llvmpipe", "lavapipe", "softpipe", "swrast"))
        if p.returncode == 0 and "PROBE_RENDER_OK" in out and not is_sw:
            gpu_backend = label
            gpu_renderer = renderer_line
            probe_log = out[-800:]
            break
        probe_log += f"\\n--- {{label}} (rc={{p.returncode}}, renderer={{renderer_line}}) ---\\n" + out[-500:]

_setup_payload = {{
    "gpu": gpu_info,
    "icd_info": icd_info,
    "blender_version": ver,
    "gpu_backend": gpu_backend,
    "cycles_backend": cycles_backend,
    "cycles_denoiser_gpu": cycles_denoiser_gpu,
    "compositor_gpu": compositor_gpu,
    "gpu_renderer": gpu_renderer,
    "probe_tail": probe_log[-1000:],
}}
if gpu_backend and (not want_cycles or cycles_backend):
    with open("/content/blender_gpu_ready_v3.json", "w") as _cf:
        json.dump(_setup_payload, _cf)
print("SETUP_RESULT_JSON:" + json.dumps(_setup_payload))
'''
    res = client.execute_code(session_name, setup_code, per_call_timeout_s=480)
    stdout = str(res.get("stdout", ""))
    for line in reversed(stdout.splitlines()):
        if line.startswith("SETUP_RESULT_JSON:"):
            info = json.loads(line.split("SETUP_RESULT_JSON:", 1)[1])
            if want_cycles and not info.get("cycles_backend"):
                raise ColabUnavailableError(
                    f"Colab NVIDIA GPU detected ({info.get('gpu')}), "
                    f"but Blender 5.3 Cycles OPTIX/CUDA probe failed: {info.get('probe_tail')}"
                )
            if not info.get("gpu_backend"):
                raise ColabUnavailableError(
                    f"Colab NVIDIA GPU detected ({info.get('gpu')}, icd={info.get('icd_info')}), "
                    f"but Blender 5.3 GPU context failed: {info.get('probe_tail')}"
                )
            return info
    raise RuntimeError(f"Unexpected Colab setup output: {stdout[-1000:]}")


REMOTE_DRIVER_SCRIPT = '''#!/usr/bin/env python3
"""Detached non-blocking Colab GPU Blender worker + atomic batch packer with live heartbeat."""

import concurrent.futures
import json
import os
import struct
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    blender_bin = cfg["blender_bin"]
    blend_abs = cfg["blend_abs"]
    job_root = Path(cfg["job_root"])
    raw_dir = job_root / "raw"
    ready_dir = job_root / "ready"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ready_dir.mkdir(parents=True, exist_ok=True)
    extra_flag = list(cfg.get("extra_flag") or [])
    worker_ranges = cfg["worker_ranges"]
    expected_set = set(int(x) for x in cfg["expected_frames"])
    pack_batch_size = int(cfg["pack_batch_size"])
    req_w = int(cfg["width"])
    req_h = int(cfg["height"])
    cycles_init_py = job_root / "cycles_gpu_init.py"
    cycles_init_py.write_text(cfg["cycles_init_code"], encoding="utf-8")

    # Purge any <4KB placeholder stubs before launching workers so use_overwrite=False never skips
    for old_p in raw_dir.glob("frame_*.png"):
        try:
            if old_p.stat().st_size < 4096:
                old_p.unlink(missing_ok=True)
        except OSError:
            pass

    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env["LD_LIBRARY_PATH"] = "/usr/lib64-nvidia:" + env.get("LD_LIBRARY_PATH", "")
    if os.path.exists("/usr/share/vulkan/icd.d/nvidia_icd.json"):
        env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    if os.path.exists("/usr/share/glvnd/egl_vendor.d/10_nvidia.json"):
        env["__EGL_VENDOR_LIBRARY_FILENAMES"] = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"

    def is_complete_png(fp: Path, allow_fresh: bool = False) -> bool:
        try:
            st = fp.stat()
            if st.st_size < 4096:
                return False
            if not allow_fresh and (time.time() - st.st_mtime) < 0.25:
                return False
            with fp.open("rb") as fh:
                hdr = fh.read(24)
                if len(hdr) < 24 or hdr[:8] != b"\\x89PNG\\r\\n\\x1a\\n":
                    return False
                pw, ph = struct.unpack(">II", hdr[16:24])
                if (pw, ph) != (req_w, req_h):
                    return False
                fh.seek(-12, os.SEEK_END)
                return fh.read(12)[4:8] == b"IEND"
        except OSError:
            return False

    workers_done = threading.Event()
    packed_frames: set[int] = set()
    batches_emitted: list[str] = []
    pack_seq = 0
    fatal_errors: list[str] = []
    idx_lock = threading.Lock()
    t0 = time.perf_counter()

    def write_index(state: str = "running", err_msg: str | None = None) -> None:
        with idx_lock:
            raw_count = 0
            for p in raw_dir.glob("frame_*.png"):
                try:
                    if p.is_file() and p.stat().st_size >= 4096:
                        raw_count += 1
                except OSError:
                    pass
            doc = {
                "state": state,
                "done": (state == "done"),
                "heartbeat_ts": round(time.time(), 2),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "batches": list(batches_emitted),
                "packed_frames": len(packed_frames),
                "raw_ready_unpacked": raw_count,
                "expected_frames": len(expected_set),
                "error": err_msg,
            }
            idx_tmp = ready_dir / "index.json.tmp"
            idx_fin = ready_dir / "index.json"
            idx_tmp.write_text(json.dumps(doc), encoding="utf-8")
            os.replace(idx_tmp, idx_fin)

    def emit_batch(ready_pairs: list[tuple[int, Path]], state_after: str = "running") -> None:
        nonlocal pack_seq
        bname = f"batch_{pack_seq:04d}.tar"
        pack_seq += 1
        tar_tmp = ready_dir / (bname + ".tmp")
        tar_fin = ready_dir / bname
        with tarfile.open(tar_tmp, "w") as tf:
            for _fno, fp in ready_pairs:
                tf.add(fp, arcname=fp.name)
        os.replace(tar_tmp, tar_fin)
        for fno, fp in ready_pairs:
            packed_frames.add(fno)
            try:
                fp.unlink()
            except OSError:
                pass
        batches_emitted.append(bname)
        write_index(state_after)

    def packer_loop() -> None:
        try:
            write_index("running")
            while True:
                ready_pairs: list[tuple[int, Path]] = []
                for fp in sorted(raw_dir.glob("frame_*.png")):
                    try:
                        fno = int(fp.stem.split("_")[1])
                    except Exception:
                        continue
                    if fno in expected_set and fno not in packed_frames and is_complete_png(fp, allow_fresh=False):
                        ready_pairs.append((fno, fp))
                if len(ready_pairs) >= pack_batch_size:
                    emit_batch(ready_pairs[:pack_batch_size], "running")
                    continue
                if workers_done.is_set():
                    final_pairs: list[tuple[int, Path]] = []
                    for fp in sorted(raw_dir.glob("frame_*.png")):
                        try:
                            fno = int(fp.stem.split("_")[1])
                        except Exception:
                            continue
                        if fno in expected_set and fno not in packed_frames and is_complete_png(fp, allow_fresh=True):
                            final_pairs.append((fno, fp))
                    if final_pairs:
                        emit_batch(final_pairs, "running")
                    return
                write_index("running")
                time.sleep(2.0)
        except Exception as exc:
            fatal_errors.append(f"packer: {exc}\\n{traceback.format_exc()[-800:]}")

    active_procs: list[subprocess.Popen] = []
    procs_lock = threading.Lock()
    abort_event = threading.Event()
    abort_file = job_root / "abort.flag"
    abort_file.unlink(missing_ok=True)

    def _terminate_all_workers() -> None:
        abort_event.set()
        try:
            abort_file.write_text("1", encoding="utf-8")
        except OSError:
            pass
        with procs_lock:
            procs_copy = list(active_procs)
        for proc in procs_copy:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass

    def _run_popen_with_abort(cmd: list[str], lf, timeout_s: int) -> int:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
        with procs_lock:
            active_procs.append(proc)
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                rc = proc.poll()
                if rc is not None:
                    return rc
                if abort_event.is_set():
                    try:
                        proc.terminate()
                        proc.wait(timeout=5)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                    return -1
                if time.monotonic() > deadline:
                    try:
                        proc.terminate()
                        proc.wait(timeout=5)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                    raise subprocess.TimeoutExpired(cmd, timeout_s)
                time.sleep(0.5)
        finally:
            with procs_lock:
                if proc in active_procs:
                    active_procs.remove(proc)

    def run_worker(w_idx: int, ranges: list[list[int]]) -> None:
        if not ranges or abort_event.is_set():
            return
        w_log = job_root / f"worker_{w_idx}.log"
        w_runner = job_root / f"worker_{w_idx}_runner.py"
        total_w_frames = sum((b - a + 1) for a, b in ranges)
        # Generous per-worker ceiling (min 20 min, +45s/frame) so heavy Cycles refraction/SSS never times out prematurely
        timeout_s = max(1200, total_w_frames * 45)
        runner_code = (
            cfg["cycles_init_code"]
            + "\\nimport os, bpy\\n"
            + "s = bpy.context.scene\\n"
            + "if hasattr(s.render, 'use_persistent_data'):\\n"
            + "    s.render.use_persistent_data = True\\n"
            + "s.render.use_overwrite = True\\n"
            + "s.render.use_placeholder = False\\n"
            + f"s.render.filepath = {str(raw_dir / 'frame_')!r}\\n"
            + f"_abort_p = {str(abort_file)!r}\\n"
            + f"for _a, _b in {ranges!r}:\\n"
            + "    if os.path.exists(_abort_p):\\n"
            + "        break\\n"
            + "    s.frame_start = int(_a)\\n"
            + "    s.frame_end = int(_b)\\n"
            + "    bpy.ops.render.render(animation=True)\\n"
        )
        w_runner.write_text(runner_code, encoding="utf-8")
        cmd = [
            blender_bin, "-b", "-Y", "--python-exit-code", "1", blend_abs, *extra_flag,
            "--python", str(w_runner),
        ]
        try:
            with w_log.open("w", encoding="utf-8") as lf:
                rc = _run_popen_with_abort(cmd, lf, timeout_s)
            if rc != 0 and not abort_event.is_set():
                tail = w_log.read_text(encoding="utf-8", errors="ignore")[-1500:]
                raise RuntimeError(f"Blender worker {w_idx} failed on spans {ranges[:6]} (rc={rc}):\\n{tail}")
        except Exception:
            _terminate_all_workers()
            raise

    pt = threading.Thread(target=packer_loop, daemon=True)
    pt.start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(worker_ranges))) as ex:
            futs = [ex.submit(run_worker, i + 1, rs) for i, rs in enumerate(worker_ranges)]
            for fut in futs:
                fut.result()
    except Exception as exc:
        _terminate_all_workers()
        fatal_errors.append(f"{exc}")
    finally:
        workers_done.set()
        pt.join(timeout=180)

    if fatal_errors:
        write_index("error", err_msg=" | ".join(fatal_errors)[:2500])
        sys.exit(2)

    missing_remote = sorted(expected_set - packed_frames)
    if missing_remote:
        write_index("error", err_msg=f"Missing/corrupt rendered frames on Colab: {missing_remote[:15]}")
        sys.exit(3)

    write_index("done")
    print("PIPELINE_RENDER_OK", len(packed_frames), len(batches_emitted))


if __name__ == "__main__":
    main()
'''


def _build_worker_frame_ranges(frames: list[int], num_workers: int) -> list[list[tuple[int, int]]]:
    """Partition sorted ``frames`` into ``num_workers`` balanced contiguous range lists (1 Blender launch/worker)."""
    sorted_frames = sorted(set(int(f) for f in frames))
    if not sorted_frames:
        return []
    w_eff = max(1, min(int(num_workers), len(sorted_frames)))
    total = len(sorted_frames)
    base, rem = divmod(total, w_eff)
    worker_ranges: list[list[tuple[int, int]]] = []
    cursor = 0
    for wi in range(w_eff):
        ln = base + (1 if wi < rem else 0)
        chunk = sorted_frames[cursor : cursor + ln]
        cursor += ln
        if not chunk:
            continue
        spans: list[tuple[int, int]] = []
        for fno in chunk:
            if not spans or fno != spans[-1][1] + 1:
                spans.append((fno, fno))
            else:
                spans[-1] = (spans[-1][0], fno)
        worker_ranges.append(spans)
    return worker_ranges


def _provision_gpu_runtime_with_cascade(
    client: ColabMCPClient,
    specs: dict[str, Any],
    preferred_gpu: str | None = None,
    reuse_existing: bool = True,
    *,
    num_frames: int | None = None,
    blend_size_mb: float | None = None,
    samples: int | None = None,
    est_local_s: float | None = None,
    enforce_faster_than_local: bool = False,
    ignore_cooldown: bool = False,
    record_health: bool = True,
) -> tuple[dict[str, Any], bool]:
    """Reuse an existing GPU runtime (if allowed) or cascade eligible GPU families (L4 -> T4 -> G4 -> A100).

    Speed-first safeguards:
    - Deduplicates by accelerator family (tries preferred shape once per GPU family instead of wasting ~40s
      retrying HIGHMEM after STANDARD of the same GPU already failed Precondition).
    - Skips GPUs currently in per-GPU cooldown first (unless ``ignore_cooldown=True``).
    - When ``enforce_faster_than_local=True`` and ``est_local_s`` is provided, skips any fallback GPU
      whose estimated remaining wall-clock time would NOT beat local Mac M2.
    """
    if reuse_existing:
        existing = _pick_existing_gpu_runtime(client.list_runtimes())
        if existing is not None:
            return existing, False

    ranked_specs = _rank_eligible_gpu_specs(specs, preferred_gpu=preferred_gpu)
    if not ranked_specs:
        raise ColabUnavailableError(f"No eligible Colab GPU runtimeSpec found in {specs}")

    # One best shape per accelerator family (e.g. L4/STANDARD, T4/STANDARD, G4/STANDARD, A100/STANDARD)
    # so we don't burn 2x40s on redundant HIGHMEM shapes of an already-rejected GPU family.
    family_specs: list[dict[str, Any]] = []
    seen_acc: set[str] = set()
    for sp in ranked_specs:
        acc = str(sp.get("accelerator", "")).upper()
        if acc in seen_acc:
            continue
        seen_acc.add(acc)
        family_specs.append(sp)

    health = {} if ignore_cooldown else get_colab_gpu_health()
    active_cd = health.get("gpu_cooldowns") or {}
    if not ignore_cooldown and active_cd:
        healthy_first = [sp for sp in family_specs if str(sp.get("accelerator", "")).upper() not in active_cd]
        cooled = [sp for sp in family_specs if str(sp.get("accelerator", "")).upper() in active_cd]
        # Only try cooled GPUs if every single non-cooled GPU failed AND no all-GPU cooldown is active
        candidate_specs = healthy_first if healthy_first else cooled
    else:
        candidate_specs = family_specs

    # Pre-compute speed lookup for fallback cutoff
    gpu_spf_map: dict[str, float] = {}
    cold_boot_s = 45.0
    upload_s = max(3.0, float(blend_size_mb or 15.0) / 6.0)
    sample_scale = float(samples or RENDER_SPEC["samples_render"]) / float(RENDER_SPEC["samples_render"])
    if enforce_faster_than_local and est_local_s is not None and num_frames is not None:
        from pipeline.render_engine import COLAB_COLD_BOOT_SEC, COLAB_SEC_PER_FRAME_BY_GPU
        gpu_spf_map = COLAB_SEC_PER_FRAME_BY_GPU
        cold_boot_s = COLAB_COLD_BOOT_SEC

    errors: list[str] = []
    precondition_failures = 0
    attempted_families = 0
    for cand_idx, sp in enumerate(candidate_specs):
        acc = str(sp.get("accelerator", "")).upper()
        shape = str(sp.get("shape", ""))
        if enforce_faster_than_local and est_local_s is not None and num_frames is not None:
            cand_spf = gpu_spf_map.get(acc, gpu_spf_map.get("T4", 2.5)) * sample_scale
            cand_est_s = round(cold_boot_s + upload_s + max(0, int(num_frames)) * cand_spf, 2)
            if cand_est_s >= float(est_local_s):
                msg = f"skipped_slower_than_local({cand_est_s}s>={round(float(est_local_s), 2)}s)"
                errors.append(f"{acc}/{shape}: {msg}")
                print(f"[colab_gpu] Skipping {acc}/{shape}: {msg}", file=sys.stderr, flush=True)
                continue

        attempted_families += 1
        print(f"[colab_gpu] Provisioning {acc}/{shape}...", file=sys.stderr, flush=True)
        try:
            rt = client.create_runtime(sp)
            if record_health:
                _record_gpu_success(acc)
            print(f"[colab_gpu] Provisioned {acc}/{shape} -> {rt.get('name')}", file=sys.stderr, flush=True)
            return rt, True
        except ColabUnavailableError as exc:
            err_s = str(exc)
            if _is_auth_error(err_s):
                raise
            errors.append(f"{acc}/{shape}: {err_s}")
            print(f"[colab_gpu] {acc}/{shape} unavailable -> cascading ({err_s[:140]})", file=sys.stderr, flush=True)
            if _is_precondition_error(err_s):
                precondition_failures += 1
                if record_health:
                    _record_gpu_failure(acc, err_s)
            if record_health and cand_idx + 1 < len(candidate_specs):
                time.sleep(2.0)
            continue

    combined = "All eligible Colab GPU specs unavailable: " + " | ".join(errors)
    if record_health and attempted_families > 0 and precondition_failures == attempted_families:
        _record_all_gpus_exhausted(combined)
    raise ColabUnavailableError(combined)


def _render_shard_on_single_colab_runtime(
    client: ColabMCPClient,
    sub: dict[str, Any],
    specs: dict[str, Any],
    blend_path: Path,
    frames_dir: Path,
    shard_frames: list[int],
    workers: int | None = None,
    pack_batch_size: int = 60,
    preferred_gpu: str | None = None,
    reuse_existing_runtime: bool = True,
    cleanup_runtime: bool = True,
    *,
    samples: int | None = None,
    est_local_s: float | None = None,
    enforce_faster_than_local: bool = False,
    ignore_cooldown: bool = False,
    record_health: bool = True,
    force_cycles_backend: str | None = None,
    force_cycles_denoiser_gpu: bool | None = None,
    force_compositor_cpu: bool = False,
) -> dict[str, Any]:
    """Render ``shard_frames`` on 1 Colab GPU runtime with persistent workers + zero-idle async streaming."""
    from pipeline.render_engine import _is_valid_1080x1920_png

    blend_size_mb = round(blend_path.stat().st_size / (1024 * 1024), 3) if blend_path.exists() else 15.0
    runtime, created_by_us = _provision_gpu_runtime_with_cascade(
        client=client,
        specs=specs,
        preferred_gpu=preferred_gpu,
        reuse_existing=reuse_existing_runtime,
        num_frames=len(shard_frames),
        blend_size_mb=blend_size_mb,
        samples=samples,
        est_local_s=est_local_s,
        enforce_faster_than_local=enforce_faster_than_local,
        ignore_cooldown=ignore_cooldown,
        record_health=record_health,
    )
    runtime_name = str(runtime["name"])
    accelerator = str((runtime.get("runtimeSpec") or {}).get("accelerator", "GPU")).upper()
    session_name: str | None = None

    t_all = time.perf_counter()
    try:
        session_name = client.create_session(runtime_name)
        env_info = _ensure_remote_blender_and_gpu(client, runtime_name, session_name)
        gpu_backend = env_info["gpu_backend"]
        cycles_backend = force_cycles_backend or env_info.get("cycles_backend") or "OPTIX"
        cycles_dn_gpu = (
            bool(force_cycles_denoiser_gpu)
            if force_cycles_denoiser_gpu is not None
            else bool(env_info.get("cycles_denoiser_gpu", True))
        )
        extra_flag = (
            ["--gpu-backend", "vulkan"] if gpu_backend == "vulkan"
            else (["--gpu-backend", "opengl"] if gpu_backend == "opengl_egl" else [])
        )

        is_cycles = str(RENDER_SPEC.get("engine", "CYCLES")).upper() == "CYCLES"
        # Auto-pick VRAM-safe persistent worker count for the actual provisioned GPU & engine
        if workers is None or int(workers) <= 0:
            w_table = DEFAULT_CYCLES_WORKERS_BY_GPU if is_cycles else DEFAULT_WORKERS_BY_GPU
            eff_workers = w_table.get(accelerator, 1 if is_cycles else 2)
        else:
            eff_workers = max(1, int(workers))
        eff_workers = min(eff_workers, max(1, len(shard_frames)))

        job_id = uuid.uuid4().hex[:10]
        remote_job_rel = f"content/render_jobs/{job_id}"
        remote_blend_rel = f"{remote_job_rel}/scene_compiled.blend"

        # Content-addressed .blend cache on warm Colab VM: skips re-uploading identical .blend between lookdev & full render!
        import hashlib as _hashlib
        blend_sha16 = _hashlib.sha256(blend_path.read_bytes()).hexdigest()[:16]
        blend_size_bytes = blend_path.stat().st_size
        cache_blend_rel = f"content/blend_cache/{blend_sha16}_{blend_size_bytes}.blend"
        cache_meta_rel = f"content/blend_cache/{blend_sha16}_{blend_size_bytes}.json"
        t_up = time.perf_counter()
        if client.get_remote_json(runtime_name, cache_meta_rel) is None:
            client.upload_file(runtime_name, session_name, blend_path, cache_blend_rel)
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as mf:
                json.dump({"sha16": blend_sha16, "bytes": blend_size_bytes}, mf)
                mf_p = Path(mf.name)
            try:
                client.upload_file(runtime_name, session_name, mf_p, cache_meta_rel)
            finally:
                mf_p.unlink(missing_ok=True)
        client.mkdir_remote(runtime_name, remote_job_rel)
        link_code = (
            "import os, shutil\n"
            f"src = {json.dumps('/' + cache_blend_rel)}\n"
            f"dst = {json.dumps('/' + remote_blend_rel)}\n"
            "if os.path.exists(dst): os.remove(dst)\n"
            "try:\n"
            "    os.link(src, dst)\n"
            "except OSError:\n"
            "    shutil.copy2(src, dst)\n"
            "print('LINKED_OK', os.path.getsize(dst))\n"
        )
        client.execute_code(session_name, link_code, per_call_timeout_s=45, max_reattaches=2)
        upload_s = round(time.perf_counter() - t_up, 2)

        worker_ranges = _build_worker_frame_ranges(shard_frames, eff_workers)
        w = int(RENDER_SPEC["width"])
        h = int(RENDER_SPEC["height"])
        eff_pack = max(1, min(int(pack_batch_size), len(shard_frames)))
        ready_rel_dir = f"{remote_job_rel}/ready"
        index_rel_path = f"{ready_rel_dir}/index.json"
        driver_rel_path = f"{remote_job_rel}/driver.py"
        cfg_rel_path = f"{remote_job_rel}/job_config.json"
        driver_log_rel = f"{remote_job_rel}/driver.log"

        use_gpu_comp = (not force_compositor_cpu) and bool(env_info.get("compositor_gpu", False))
        job_cfg = {
            "blender_bin": REMOTE_BLENDER_BIN,
            "blend_abs": "/" + remote_blend_rel,
            "job_root": "/" + remote_job_rel,
            "extra_flag": extra_flag,
            "worker_ranges": [[list(sp) for sp in wr] for wr in worker_ranges],
            "expected_frames": sorted(int(f) for f in shard_frames),
            "pack_batch_size": int(eff_pack),
            "width": w,
            "height": h,
            "cycles_init_code": _build_remote_cycles_gpu_init_expr(
                cycles_backend,
                cycles_dn_gpu,
                use_gpu_compositor=use_gpu_comp,
            ),
        }
        with tempfile.TemporaryDirectory() as cfg_td:
            td_p = Path(cfg_td)
            drv_local = td_p / "driver.py"
            cfg_local = td_p / "job_config.json"
            drv_local.write_text(REMOTE_DRIVER_SCRIPT, encoding="utf-8")
            cfg_local.write_text(json.dumps(job_cfg, indent=2), encoding="utf-8")
            client.upload_file(runtime_name, session_name, drv_local, driver_rel_path)
            client.upload_file(runtime_name, session_name, cfg_local, cfg_rel_path)

        downloaded_batches: set[str] = set()
        downloaded_frames_count = 0
        dl_http = requests.Session()

        def _fetch_and_extract_batch(batch_name: str, retries: int = 4) -> None:
            nonlocal downloaded_frames_count
            if not re.fullmatch(r"batch_\d{4}\.tar", str(batch_name or "")):
                raise ValueError(f"Rejected unsafe Colab batch filename: {batch_name!r}")
            tar_rel = f"{ready_rel_dir}/{batch_name}"
            max_png_bytes = 25 * 1024 * 1024
            last_exc: Exception | None = None
            for attempt in range(retries):
                try:
                    with tempfile.TemporaryDirectory() as td:
                        td_root = Path(td).resolve()
                        local_tar = (td_root / batch_name).resolve()
                        if local_tar.parent != td_root:
                            raise ValueError(f"Batch tar path escaped temp dir: {batch_name!r}")
                        client.download_file(runtime_name, tar_rel, local_tar, http_session=dl_http)
                        local_count = 0
                        frames_root = frames_dir.resolve()
                        with tarfile.open(local_tar, "r") as tf:
                            for member in tf.getmembers():
                                if not member.isfile() or member.issym() or member.islnk():
                                    continue
                                fname = Path(member.name).name
                                if member.name != fname or not re.fullmatch(r"frame_\d{4}\.png", fname):
                                    raise ValueError(f"Unsafe tar member name from Colab: {member.name!r}")
                                if member.size <= 0 or member.size > max_png_bytes:
                                    raise ValueError(f"Out-of-bounds tar member size ({member.size}) for {fname}")
                                dest = frames_dir / fname
                                if dest.is_symlink() or dest.resolve().parent != frames_root:
                                    raise ValueError(f"Refusing symlink/escape frame target: {dest}")
                                extracted = tf.extractfile(member)
                                if extracted is None:
                                    continue
                                data = extracted.read(max_png_bytes + 1)
                                if len(data) > max_png_bytes:
                                    raise ValueError(f"Tar stream exceeded byte ceiling for {fname}")
                                tmp_png = dest.with_suffix(f".png.{os.getpid()}.part")
                                if tmp_png.is_symlink():
                                    tmp_png.unlink()
                                tmp_png.write_bytes(data)
                                if not _is_valid_1080x1920_png(tmp_png):
                                    tmp_png.unlink(missing_ok=True)
                                    raise RuntimeError(f"Downloaded corrupt frame from Colab: {fname}")
                                tmp_png.replace(dest)
                                local_count += 1
                        downloaded_frames_count += local_count
                    client.delete_remote_file(runtime_name, tar_rel, http_session=dl_http)
                    return
                except Exception as exc:
                    last_exc = exc
                    if attempt + 1 < retries:
                        time.sleep(2.0 * (attempt + 1))
            if last_exc is not None:
                raise last_exc

        # Launch detached background driver on Colab (<0.5s execute_code — immune to MCP HTTP gateway timeouts!)
        launch_code = (
            "import subprocess, sys\n"
            f"lf = open({json.dumps('/' + driver_log_rel)}, 'w')\n"
            f"p = subprocess.Popen([sys.executable, '-u', {json.dumps('/' + driver_rel_path)}, {json.dumps('/' + cfg_rel_path)}], "
            "stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
            f"open({json.dumps('/' + remote_job_rel + '/driver.pid')}, 'w').write(str(p.pid))\n"
            "print('DRIVER_STARTED_PID:', p.pid)\n"
        )
        t_render = time.perf_counter()
        launch_res = client.execute_code(session_name, launch_code, per_call_timeout_s=90, max_reattaches=4)
        if "DRIVER_STARTED_PID:" not in str(launch_res.get("stdout", "")):
            raise RuntimeError(f"Failed to launch detached Colab render driver: {launch_res}")

        last_heartbeat_seen = time.time()
        last_remote_hb = 0.0
        last_keepalive_sent = time.time()
        last_progress_log = 0.0
        render_finished_cleanly = False

        try:
            while True:
                idx_doc = client.get_remote_json(runtime_name, index_rel_path, http_session=dl_http)
                now_ts = time.time()
                if isinstance(idx_doc, dict):
                    hb = float(idx_doc.get("heartbeat_ts") or 0.0)
                    if hb > last_remote_hb:
                        last_remote_hb = hb
                        last_heartbeat_seen = now_ts
                    for bname in idx_doc.get("batches") or []:
                        if bname not in downloaded_batches:
                            _fetch_and_extract_batch(bname, retries=4)
                            downloaded_batches.add(bname)
                    packed_n = int(idx_doc.get("packed_frames") or 0)
                    raw_n = int(idx_doc.get("raw_ready_unpacked") or 0)
                    if (now_ts - last_progress_log) >= 20.0:
                        last_progress_log = now_ts
                        print(
                            f"[colab_gpu:{accelerator}] progress: streamed={downloaded_frames_count}/{len(shard_frames)} "
                            f"(packed={packed_n}, in_raw={raw_n}, elapsed={round(time.perf_counter() - t_render, 1)}s)",
                            file=sys.stderr,
                            flush=True,
                        )
                    state = str(idx_doc.get("state") or ("done" if idx_doc.get("done") else "running"))
                    if state == "error":
                        drv_tail = client.get_remote_text(runtime_name, driver_log_rel, http_session=dl_http)
                        raise RuntimeError(f"Colab remote render error: {idx_doc.get('error')}\n{drv_tail}")
                    if state == "done":
                        for bname in idx_doc.get("batches") or []:
                            if bname not in downloaded_batches:
                                _fetch_and_extract_batch(bname, retries=4)
                                downloaded_batches.add(bname)
                        render_finished_cleanly = True
                        break

                # Periodic 1-line notebook keepalive so Colab's idle reaper never reclaims the VM mid-render
                if (now_ts - last_keepalive_sent) >= 120.0:
                    last_keepalive_sent = now_ts
                    try:
                        client.execute_code(session_name, "print('keepalive')", max_reattaches=1, per_call_timeout_s=35)
                    except Exception:
                        try:
                            session_name = client.create_session(runtime_name)
                        except Exception:
                            pass

                # Watchdog if index.json stops updating for >240s (e.g. spot VM preempted or driver killed)
                if (now_ts - last_heartbeat_seen) > 240.0:
                    drv_tail = client.get_remote_text(runtime_name, driver_log_rel, http_session=dl_http)
                    raise ColabUnavailableError(
                        f"Colab {accelerator} render heartbeat stalled >240s "
                        f"(downloaded {downloaded_frames_count}/{len(shard_frames)} frames). Tail:\n{drv_tail[-800:]}"
                    )

                time.sleep(2.5)
        finally:
            dl_http.close()
            if not render_finished_cleanly and session_name:
                try:
                    kill_code = (
                        "import os, signal\n"
                        f"pid_p = {json.dumps('/' + remote_job_rel + '/driver.pid')}\n"
                        "if os.path.exists(pid_p):\n"
                        "    try:\n"
                        "        pid = int(open(pid_p).read().strip())\n"
                        "        os.killpg(os.getpgid(pid), signal.SIGKILL)\n"
                        "    except Exception:\n"
                        "        pass\n"
                    )
                    client.execute_code(session_name, kill_code, max_reattaches=0, per_call_timeout_s=15)
                except Exception:
                    pass

        render_s = round(time.perf_counter() - t_render, 2)
        total_s = round(time.perf_counter() - t_all, 2)

        try:
            client.execute_code(
                session_name,
                f"import shutil\nshutil.rmtree({json.dumps('/' + remote_job_rel)}, ignore_errors=True)",
                per_call_timeout_s=45,
                max_reattaches=1,
            )
        except Exception:
            pass

        still_missing = [
            fno for fno in shard_frames
            if not _is_valid_1080x1920_png(frames_dir / f"frame_{fno:04d}.png")
        ]
        if still_missing:
            raise RuntimeError(f"Colab render finished with {len(still_missing)} missing frames: {still_missing[:10]}")

        return {
            "backend": "colab_mcp",
            "status": "RENDER_COMPLETE",
            "streaming_mode": "detached_driver_proxy_stream",
            "subscription": sub,
            "runtime_name": runtime_name,
            "accelerator": accelerator,
            "gpu_info": env_info.get("gpu"),
            "gpu_backend": gpu_backend,
            "cycles_backend": env_info.get("cycles_backend"),
            "cycles_denoiser_gpu": env_info.get("cycles_denoiser_gpu"),
            "compositor_gpu": bool(env_info.get("compositor_gpu", False)) and not force_compositor_cpu,
            "gpu_renderer": env_info.get("gpu_renderer"),
            "blender_version": env_info.get("blender_version"),
            "workers_used": eff_workers,
            "batches_streamed": len(downloaded_batches),
            "rendered_now": len(shard_frames),
            "upload_seconds": upload_s,
            "render_seconds": render_s,
            "total_wall_seconds": total_s,
            "sec_per_rendered_frame": round(render_s / len(shard_frames), 3) if shard_frames else 0.0,
        }
    finally:
        if session_name:
            client.delete_session(session_name)
        if cleanup_runtime:
            client.delete_runtime(runtime_name)


def render_episode_on_colab(
    blend_path: Path,
    frames_dir: Path,
    total_frames: int,
    missing_frames: list[int] | None = None,
    workers: int | None = None,
    batch_size: int = 60,
    preferred_gpu: str | None = None,
    num_runtimes: int = 1,
    cleanup_runtime: bool = True,
    interactive_auth: bool = False,
    *,
    samples: int | None = None,
    est_local_s: float | None = None,
    enforce_faster_than_local: bool = False,
    ignore_cooldown: bool = False,
) -> dict[str, Any]:
    """Render missing episode frames on 1 or more Google Colab GPU runtimes via official Colab MCP.

    Features:
    - Persistent Blender workers (1 launch per worker for entire shard; zero Vulkan shader reloads).
    - Zero-idle async pipelined streaming (downloads + verifies completed batches while GPU renders).
    - Automatic speed-aware GPU cascade (``L4 -> T4 -> G4 -> A100``) on precondition/capacity errors.
    - Optional multi-GPU sharding across ``num_runtimes`` parallel Colab runtimes (e.g. ``2``).
    """
    from pipeline.render_engine import _is_valid_1080x1920_png

    frames_dir.mkdir(parents=True, exist_ok=True)
    if missing_frames is None:
        missing_frames = [
            fno for fno in range(1, total_frames + 1)
            if not _is_valid_1080x1920_png(frames_dir / f"frame_{fno:04d}.png")
        ]
    else:
        missing_frames = sorted(set(int(f) for f in missing_frames))

    if not missing_frames:
        return {
            "backend": "colab_mcp",
            "status": "ALREADY_COMPLETE",
            "total_frames": total_frames,
            "rendered_now": 0,
            "render_seconds": 0.0,
        }

    client = ColabMCPClient(interactive_auth=interactive_auth)
    try:
        sub = client.get_subscription()
    except Exception:
        sub = {}
    specs = client.list_runtime_specs()

    eff_runtimes = max(1, min(int(num_runtimes), 3))
    if len(missing_frames) < 120:
        eff_runtimes = 1

    if eff_runtimes == 1:
        max_colab_attempts = 3
        last_colab_exc: Exception | None = None
        initial_count = len(missing_frames)
        t_outer = time.perf_counter()
        res: dict[str, Any] = {}
        troubleshoot_actions: list[str] = []
        attempt_workers = workers
        attempt_cycles_backend: str | None = None
        attempt_dn_gpu: bool | None = None
        attempt_force_comp_cpu = False
        auth_refreshed = False

        try:
            for attempt_idx in range(1, max_colab_attempts + 1):
                rem_now = [
                    fno for fno in missing_frames
                    if not _is_valid_1080x1920_png(frames_dir / f"frame_{fno:04d}.png")
                ]
                if not rem_now:
                    last_colab_exc = None
                    break
                try:
                    specs = client.list_runtime_specs() if attempt_idx > 1 else specs
                    res = _render_shard_on_single_colab_runtime(
                        client=client,
                        sub=sub,
                        specs=specs,
                        blend_path=blend_path,
                        frames_dir=frames_dir,
                        shard_frames=rem_now,
                        workers=attempt_workers,
                        pack_batch_size=batch_size,
                        preferred_gpu=preferred_gpu,
                        reuse_existing_runtime=True,
                        cleanup_runtime=False,
                        samples=samples,
                        est_local_s=est_local_s,
                        enforce_faster_than_local=enforce_faster_than_local,
                        ignore_cooldown=ignore_cooldown or (attempt_idx > 1),
                        force_cycles_backend=attempt_cycles_backend,
                        force_cycles_denoiser_gpu=attempt_dn_gpu,
                        force_compositor_cpu=attempt_force_comp_cpu,
                    )
                    last_colab_exc = None
                    break
                except Exception as exc:
                    last_colab_exc = exc
                    msg = str(exc)

                    # 1. Auth / OAuth error: attempt one explicit token refresh, else abort immediately for local fallback
                    if _is_auth_error(msg):
                        if not auth_refreshed and getattr(client.creds, "refresh_token", None) and attempt_idx < max_colab_attempts:
                            try:
                                from pipeline.security_utils import write_secret_file

                                with client._lock:
                                    client.creds.refresh(Request())
                                    write_secret_file(TOKEN_PATH, client.creds.to_json())
                                auth_refreshed = True
                                troubleshoot_actions.append(f"attempt_{attempt_idx}:refreshed_oauth_token")
                                print(
                                    f"[colab_gpu] Attempt {attempt_idx}/{max_colab_attempts} auth error -> refreshed OAuth token and retrying...",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                time.sleep(2.0)
                                continue
                            except Exception as ref_exc:
                                troubleshoot_actions.append(f"attempt_{attempt_idx}:oauth_refresh_failed({type(ref_exc).__name__})")
                        else:
                            troubleshoot_actions.append(f"attempt_{attempt_idx}:auth_unrecoverable")
                        raise

                    if "skipped_slower_than_local" in msg.lower():
                        troubleshoot_actions.append(f"attempt_{attempt_idx}:skipped_slower_than_local")
                        raise

                    # 2. Only tear down active GPU runtimes when the runtime itself stalled/dropped (keep live VM for Blender stepdown!)
                    low_msg = msg.lower()
                    should_delete_rt = (
                        not _is_vram_or_optix_crash(msg)
                        or "heartbeat stalled" in low_msg
                        or "missing connectioninfo" in low_msg
                        or _is_transient_error(msg)
                    )
                    deleted_rts = 0
                    if should_delete_rt:
                        try:
                            for rt_old in (client.list_runtimes().get("runtimes") or []):
                                if isinstance(rt_old, dict) and rt_old.get("name"):
                                    client.delete_runtime(str(rt_old["name"]))
                                    deleted_rts += 1
                        except Exception:
                            pass

                    # 3. Account-wide GPU quota/precondition exhaustion across all families:
                    #    Retry ONCE if freeing stale runtimes may have unblocked a slot; otherwise exit fast for local fallback!
                    if "all eligible colab gpu specs unavailable" in low_msg and _is_precondition_error(msg):
                        if deleted_rts > 0 and attempt_idx < max_colab_attempts:
                            troubleshoot_actions.append(f"attempt_{attempt_idx}:cleared_{deleted_rts}_stale_runtimes_retry")
                            print(
                                f"[colab_gpu] Attempt {attempt_idx}/{max_colab_attempts} precondition failure -> cleared {deleted_rts} stale runtime(s) and retrying...",
                                file=sys.stderr,
                                flush=True,
                            )
                            time.sleep(5.0)
                            continue
                        troubleshoot_actions.append(f"attempt_{attempt_idx}:all_gpus_exhausted_no_stale_runtimes")
                        print(
                            f"[colab_gpu] Attempt {attempt_idx}/{max_colab_attempts}: all eligible Colab GPUs returned Precondition/quota exhausted "
                            "with 0 stale runtimes -> handing off immediately to local fallback.",
                            file=sys.stderr,
                            flush=True,
                        )
                        raise

                    # 4. VRAM OOM / OptiX / Blender crash: step down to 1-worker OptiX + CPU compositor on attempt 1,
                    #    preserving 30-50% RT-core speedup before falling back to CUDA + CPU OIDN on attempt 2+.
                    if _is_vram_or_optix_crash(msg) and attempt_idx < max_colab_attempts:
                        attempt_workers = 1
                        attempt_force_comp_cpu = True
                        if attempt_idx >= 2:
                            attempt_cycles_backend = "CUDA"
                            attempt_dn_gpu = False
                            action = f"attempt_{attempt_idx}:stepdown_1_worker_cuda_cpu_oidn"
                        else:
                            attempt_cycles_backend = "OPTIX"
                            action = f"attempt_{attempt_idx}:stepdown_1_worker_optix_cpu_comp"
                        troubleshoot_actions.append(action)
                        print(
                            f"[colab_gpu] Attempt {attempt_idx}/{max_colab_attempts} GPU/OOM crash ({type(exc).__name__}: {msg[:800]}); "
                            f"troubleshooting with {action} (cleared {deleted_rts} runtime(s))...",
                            file=sys.stderr,
                            flush=True,
                        )
                        time.sleep(3.0 * attempt_idx)
                        continue

                    # 5. Preemption / transient network / session drop: clean runtime & resume remaining frames
                    troubleshoot_actions.append(f"attempt_{attempt_idx}:cleaned_{deleted_rts}_runtimes_resume")
                    print(
                        f"[colab_gpu] Attempt {attempt_idx}/{max_colab_attempts} interrupted ({type(exc).__name__}: {msg[:180]}); "
                        f"cleared {deleted_rts} runtime(s) and resuming remaining frames on Colab...",
                        file=sys.stderr,
                        flush=True,
                    )
                    if attempt_idx < max_colab_attempts:
                        time.sleep(3.0 * attempt_idx)
                        continue
                    raise
        finally:
            if cleanup_runtime:
                try:
                    for rt_old in (client.list_runtimes().get("runtimes") or []):
                        if isinstance(rt_old, dict) and rt_old.get("name"):
                            client.delete_runtime(str(rt_old["name"]))
                except Exception:
                    pass
        if last_colab_exc is not None:
            raise last_colab_exc
        res["rendered_now"] = initial_count
        res["total_wall_seconds"] = round(time.perf_counter() - t_outer, 2)
        res["total_frames"] = total_frames
        res["runtimes_used"] = 1
        res["troubleshooting_actions"] = troubleshoot_actions
        return res

    # Multi-GPU parallel Colab runtime sharding (splits frames evenly across N concurrent GPUs)
    t_multi = time.perf_counter()
    base, rem = divmod(len(missing_frames), eff_runtimes)
    shards: list[list[int]] = []
    cur = 0
    for idx in range(eff_runtimes):
        ln = base + (1 if idx < rem else 0)
        shards.append(missing_frames[cur : cur + ln])
        cur += ln

    shard_results: list[dict[str, Any]] = []
    shard_errors: list[str] = []

    def _run_shard(idx: int, s_frames: list[int]) -> dict[str, Any]:
        # Each concurrent shard uses its own ColabMCPClient instance for clean connection isolation.
        # Only shard 0 records global GPU health; secondary shards failing Precondition usually just mean
        # the account's concurrent-runtime cap was hit while shard 0 is already rendering on a GPU!
        c_local = ColabMCPClient(interactive_auth=False)
        return _render_shard_on_single_colab_runtime(
            client=c_local,
            sub=sub,
            specs=specs,
            blend_path=blend_path,
            frames_dir=frames_dir,
            shard_frames=s_frames,
            workers=workers,
            pack_batch_size=batch_size,
            preferred_gpu=preferred_gpu,
            reuse_existing_runtime=(idx == 0),
            cleanup_runtime=cleanup_runtime,
            samples=samples,
            est_local_s=est_local_s,
            enforce_faster_than_local=enforce_faster_than_local,
            ignore_cooldown=ignore_cooldown,
            record_health=(idx == 0),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_runtimes) as ex:
        futs = {ex.submit(_run_shard, idx, sf): idx for idx, sf in enumerate(shards)}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            try:
                shard_results.append(fut.result())
            except Exception as exc:
                shard_errors.append(f"runtime_shard_{idx + 1}: {type(exc).__name__}: {exc}")

    # If a secondary GPU runtime couldn't be provisioned (e.g., active runtime cap),
    # automatically finish any remaining frames on 1 single Colab runtime before giving up.
    remaining = [
        fno for fno in missing_frames
        if not _is_valid_1080x1920_png(frames_dir / f"frame_{fno:04d}.png")
    ]
    if remaining and shard_results:
        shard_results.append(
            _render_shard_on_single_colab_runtime(
                client=client,
                sub=sub,
                specs=specs,
                blend_path=blend_path,
                frames_dir=frames_dir,
                shard_frames=remaining,
                workers=workers,
                pack_batch_size=batch_size,
                preferred_gpu=preferred_gpu,
                reuse_existing_runtime=True,
                cleanup_runtime=cleanup_runtime,
                samples=samples,
                est_local_s=est_local_s,
                enforce_faster_than_local=enforce_faster_than_local,
                ignore_cooldown=True,
                record_health=True,
            )
        )
        remaining = [
            fno for fno in missing_frames
            if not _is_valid_1080x1920_png(frames_dir / f"frame_{fno:04d}.png")
        ]

    if remaining:
        raise ColabUnavailableError(
            f"Multi-GPU Colab render left {len(remaining)} frames unfinished; errors={shard_errors}"
        )

    wall_s = round(time.perf_counter() - t_multi, 2)
    return {
        "backend": "colab_mcp_multi",
        "status": "RENDER_COMPLETE",
        "streaming_mode": "persistent_workers_async_pipeline",
        "subscription": sub,
        "runtimes_requested": eff_runtimes,
        "runtimes_succeeded": len(shard_results),
        "accelerators": [r.get("accelerator") for r in shard_results],
        "shard_errors": shard_errors,
        "total_frames": total_frames,
        "rendered_now": len(missing_frames),
        "render_seconds": wall_s,
        "total_wall_seconds": wall_s,
        "sec_per_rendered_frame": round(wall_s / len(missing_frames), 3) if missing_frames else 0.0,
        "shards": shard_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Google Colab MCP GPU render backend CLI")
    ap.add_argument("--auth", action="store_true", help="Run one-time OAuth 2.0 browser sign-in and save token")
    ap.add_argument("--status", action="store_true", help="Check Colab subscription, eligible GPU specs, and active runtimes")
    ap.add_argument("--cleanup-all", action="store_true", help="Delete all active Colab GPU runtimes to save compute units")
    ap.add_argument("--smoke-blend", type=Path, default=None, help="Run a live GPU Cycles/EEVEE smoke test on a compiled .blend")
    ap.add_argument("--smoke-out", type=Path, default=None, help="Output directory for smoke test frames")
    ap.add_argument("--smoke-frames", type=int, default=3, help="Number of frames for smoke test (default 3)")
    ap.add_argument("--workers", type=int, default=0, help="Parallel Blender workers on Colab GPU (0 = auto: 3 on L4/A100, 2 on T4)")
    ap.add_argument("--gpu", type=str, default="L4", help="Preferred Colab GPU accelerator (L4, T4, G4, A100, auto; default L4)")
    ap.add_argument("--runtimes", type=int, default=1, help="Parallel Colab GPU runtimes (1-2, default 1)")
    ap.add_argument("--keep-runtime", action="store_true", help="Do not delete newly created Colab runtime after command")
    args = ap.parse_args()

    if args.auth:
        creds = get_colab_credentials(interactive=True)
        print(json.dumps({"auth_ok": True, "token_path": str(TOKEN_PATH), "has_refresh_token": bool(creds.refresh_token)}, indent=2))
        if not args.status and not args.smoke_blend:
            return

    if args.cleanup_all:
        client = ColabMCPClient(interactive_auth=False)
        deleted = []
        for rt in (client.list_runtimes().get("runtimes") or []):
            if isinstance(rt, dict) and rt.get("name"):
                client.delete_runtime(str(rt["name"]))
                deleted.append(rt["name"])
        print(json.dumps({"deleted_runtimes": deleted}, indent=2))
        return

    if args.status:
        client = ColabMCPClient(interactive_auth=False)
        specs = client.list_runtime_specs()
        out = {
            "subscription": client.get_subscription(),
            "runtime_specs": specs,
            "active_runtimes": client.list_runtimes(),
            "best_gpu_spec": _select_best_gpu_spec(specs, preferred_gpu=args.gpu),
            "gpu_health": get_colab_gpu_health(),
        }
        print(json.dumps(out, indent=2))
        return

    if args.smoke_blend:
        out_dir = args.smoke_out or Path(tempfile.mkdtemp(prefix="colab_smoke_"))
        frames = list(range(1, max(1, args.smoke_frames) + 1))
        res = render_episode_on_colab(
            blend_path=args.smoke_blend,
            frames_dir=out_dir,
            total_frames=max(frames),
            missing_frames=frames,
            workers=args.workers if args.workers > 0 else None,
            batch_size=min(60, len(frames)),
            preferred_gpu=args.gpu,
            num_runtimes=args.runtimes,
            cleanup_runtime=not args.keep_runtime,
            interactive_auth=False,
        )
        res["smoke_out_dir"] = str(out_dir)
        print(json.dumps(res, indent=2))
        return

    ap.print_help()


if __name__ == "__main__":
    main()
