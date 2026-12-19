#!/usr/bin/env python3
"""Live frame monitor for Google Colab GPU rendering (supports single/multi-GPU & async streaming)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.colab_render_backend import ColabMCPClient, get_colab_gpu_health


def _detect_active_episode_dir() -> Path | None:
    eps_root = ROOT / "episodes"
    if not eps_root.exists():
        return None
    candidates = []
    for ep in eps_root.iterdir():
        if not ep.is_dir():
            continue
        frames_d = ep / "frames"
        timings_p = ep / "build" / "beat_timings.json"
        if frames_d.exists() and timings_p.exists():
            mtime = max((p.stat().st_mtime for p in frames_d.glob("frame_*.png")), default=frames_d.stat().st_mtime)
            candidates.append((mtime, ep))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def main() -> None:
    ap = argparse.ArgumentParser(description="Live monitor for Google Colab GPU rendering")
    ap.add_argument("--episode-dir", type=Path, default=None, help="Episode directory (auto-detects latest active episode if omitted)")
    args = ap.parse_args()

    ep_dir = args.episode_dir or _detect_active_episode_dir()
    local_count = 0
    total_target = 0
    ep_label = ep_dir.name if ep_dir else "unknown"
    if ep_dir:
        frames_d = ep_dir / "frames"
        if frames_d.exists():
            local_count = len(list(frames_d.glob("frame_*.png")))
        timings_p = ep_dir / "build" / "beat_timings.json"
        if timings_p.exists():
            try:
                total_target = int(json.loads(timings_p.read_text(encoding="utf-8")).get("total_frames", 0))
            except Exception:
                total_target = 0

    try:
        c = ColabMCPClient(interactive_auth=False)
        rts = [
            rt for rt in (c.list_runtimes().get("runtimes") or [])
            if isinstance(rt, dict) and str((rt.get("runtimeSpec") or {}).get("variant", "")).upper() == "VARIANT_GPU"
        ]
    except Exception as exc:
        print(f"Colab monitor unavailable ({type(exc).__name__}: {exc})")
        return
    if not rts:
        pct = f" ({local_count * 100 // total_target}%)" if total_target else ""
        print(f"No active Colab GPU runtimes found. Local frames for {ep_label}: {local_count}/{total_target or '?'}{pct}")
        if ep_dir:
            routing_p = ep_dir / "build" / "render_logs" / "render_routing.json"
            if routing_p.exists():
                try:
                    rd = json.loads(routing_p.read_text(encoding="utf-8"))
                    status = rd.get("status", "UNKNOWN")
                    dec = (rd.get("routing_decision") or {}).get("reason", "")
                    fb = rd.get("colab_fallback_reason")
                    print(f"• Routing status: {status} | decision: {dec}")
                    if fb:
                        print(f"• Colab fallback reason: {fb}")
                except Exception:
                    pass
        health = get_colab_gpu_health()
        if health.get("all_gpus_cooldown_active"):
            rem = health.get("all_gpus_cooldown_remaining_s", 0)
            print(f"• Colab GPU cooldown active ({rem}s remaining): {health.get('all_gpus_reason', '')[:180]}")
        elif health.get("gpu_cooldowns"):
            print(f"• Single-GPU cooldowns active: {sorted(health['gpu_cooldowns'].keys())}")
        return

    print("=" * 62)
    print(f"COLAB GPU LIVE MONITOR — {ep_label} ({len(rts)} active GPU runtime{'s' if len(rts) != 1 else ''})")
    print("=" * 62)
    for idx, rt in enumerate(rts, start=1):
        acc = (rt.get("runtimeSpec") or {}).get("accelerator", "GPU")
        sess = None
        try:
            sess = c.create_session(rt["name"])
            code = """
import glob, json, os
jobs = sorted(glob.glob("/content/render_jobs/*"))
out = []
for j in jobs:
    frames = glob.glob(f"{j}/**/frame_*.png", recursive=True)
    nums = []
    for f in frames:
        try:
            nums.append(int(os.path.basename(f).replace("frame_", "").replace(".png", "")))
        except Exception:
            pass
    nums.sort()
    idx_p = os.path.join(j, "ready", "index.json")
    idx_data = None
    if os.path.exists(idx_p):
        try:
            idx_data = json.load(open(idx_p))
        except Exception:
            pass
    out.append({"job": os.path.basename(j), "raw_count": len(nums), "latest": nums[-4:], "index": idx_data})
print("MON_JSON:" + json.dumps(out))
"""
            r = c.execute_code(sess, code, max_reattaches=0, per_call_timeout_s=25)
            jobs_info = []
            for ln in (r.get("stdout") or "").splitlines():
                if ln.startswith("MON_JSON:"):
                    jobs_info = json.loads(ln.split("MON_JSON:", 1)[1])
            print(f"[GPU #{idx}: NVIDIA {acc}] ({rt['name']})")
            if not jobs_info:
                print("  • Provisioning / loading Blender 5.3.0...")
            for ji in jobs_info:
                latest = ji["latest"]
                active_f = latest[-1] if latest else "loading..."
                idx_d = ji.get("index")
                if idx_d:
                    print(
                        f"  • Job {ji['job']}: latest raw frame #{active_f} {latest} | "
                        f"streamed {idx_d.get('packed_frames', 0)}/{idx_d.get('expected_frames', '?')} frames "
                        f"({len(idx_d.get('batches', []))} batches)"
                    )
                else:
                    print(f"  • Job {ji['job']}: latest frame #{active_f} {latest} | in current batch: {ji['raw_count']}")
        except Exception as exc:
            print(f"[GPU #{idx}: NVIDIA {acc}] ({rt.get('name', '?')}) — monitor check failed: {type(exc).__name__}: {exc}")
        finally:
            if sess:
                try:
                    c.delete_session(sess)
                except Exception:
                    pass

    pct = f" ({local_count * 100 // total_target}%)" if total_target else ""
    print(f"• Downloaded & verified on Mac ({ep_label}): {local_count} / {total_target or '?'}{pct}")
    print("=" * 62)


if __name__ == "__main__":
    main()
