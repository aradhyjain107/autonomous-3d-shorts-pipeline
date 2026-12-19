"""Stage 1-6 native Google Drive streaming archiver with dual FileProvider + Drive API verification."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from pipeline.composio_client import execute_tool, has_active_connection, resolve_account_selector
from pipeline.config import (
    DRIVE_SHORTS_ROOT,
    EPISODES_DIR,
    GOOGLE_DRIVE_MOUNT,
    ROOT_DIR,
    STATE_DIR,
)

EPISODE_DRIVE_NAME_ALIASES = {
    "ep001_trieste_conical_window": "EP001_v1_baseline",
    "ep001_v2_trieste": "EP001_v2",
}

EXCLUDED_NAMES = {".DS_Store", "__pycache__", ".git", "credentials"}

# Absolute protections: these local trees/files must never be deleted during archival cleanup.
PROTECTED_LOCAL_PREFIXES = (
    ".venv",
    "credentials",
    "pipeline",
    "state",
    "assets/voice",
    "research/frames/fullres",
)
PROTECTED_LOCAL_FILES = {
    "run_daily.py",
    "AUTONOMOUS_WORKFLOW.md",
    "CREDENTIALS_SETUP.md",
    "research/channel_shorts_500.txt",
    "research/frames/judge_benchmark_sheet.jpg",
    "research/frames/benchmark_manifest.json",
}


def compute_hashes(file_path: Path) -> tuple[str, str]:
    """Return ``(sha256_hex, md5_hex)`` for a local file using streaming 1 MiB reads."""
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    with file_path.open("rb") as fh:
        while True:
            buf = fh.read(1048576)
            if not buf:
                break
            sha.update(buf)
            md5.update(buf)
    return sha.hexdigest(), md5.hexdigest()


def is_protected_local_path(rel_path: str) -> bool:
    """Return True if a workspace-relative path must remain on local SSD."""
    norm = rel_path.strip("/")
    if not norm or norm.startswith("..") or norm.startswith("/"):
        return True
    if norm in PROTECTED_LOCAL_FILES:
        return True
    for pref in PROTECTED_LOCAL_PREFIXES:
        if norm == pref or norm.startswith(pref + "/"):
            return True
    if "ep001_trieste_conical_window" in norm:
        return True
    if norm.endswith("_master.mp4"):
        return True
    return False


def ensure_shorts_factory_dirs(drive_root: Path = DRIVE_SHORTS_ROOT) -> list[str]:
    """Create the canonical Google Drive ShortsFactory folder skeleton."""
    if not GOOGLE_DRIVE_MOUNT.exists():
        raise FileNotFoundError(f"Google Drive mount unavailable: {GOOGLE_DRIVE_MOUNT}")
    subdirs = [
        "00_Project_Documentation/Architecture",
        "00_Project_Documentation/Channel_Analysis",
        "00_Project_Documentation/Production_Guidelines",
        "00_Project_Documentation/System_Documentation",
        "01_Episodes",
        "02_Shared_Assets/Characters",
        "02_Shared_Assets/Environments",
        "02_Shared_Assets/Models",
        "02_Shared_Assets/Materials",
        "02_Shared_Assets/Shaders",
        "02_Shared_Assets/Textures",
        "02_Shared_Assets/Animation_Library",
        "02_Shared_Assets/Audio_Library/voice",
        "03_Research_Library/Historical_References",
        "03_Research_Library/Scientific_References",
        "03_Research_Library/Visual_References",
        "03_Research_Library/Topic_Research",
        "03_Research_Library/Channel_References",
        "04_Production_Code/Blender_Scripts",
        "04_Production_Code/Automation/uploaders",
        "04_Production_Code/TTS",
        "04_Production_Code/Video_Processing",
        "04_Production_Code/Configuration",
        "05_Experiments/Experiment_Reports",
        "06_Analytics/YouTube",
        "06_Analytics/Instagram",
        "06_Analytics/Performance_Reports",
        "07_Backups/Project_Snapshots",
        "07_Backups/Migration_Manifests",
    ]
    created: list[str] = []
    for sub in subdirs:
        p = drive_root / sub
        p.mkdir(parents=True, exist_ok=True)
        created.append(str(p))
    return created


def build_migration_inventory(
    file_mappings: list[dict],
    manifest_path: Path | None = None,
) -> dict:
    """Stage 1: Build complete checksummed inventory manifest from explicit source -> Drive mappings."""
    entries: list[dict] = []
    for item in file_mappings:
        src = Path(item["src"])
        if src.is_symlink() or not src.exists() or not src.is_file():
            continue
        if src.name in EXCLUDED_NAMES or "__pycache__" in src.parts:
            continue
        try:
            rel_local = str(src.resolve().relative_to(ROOT_DIR.resolve()))
        except ValueError as exc:
            raise ValueError(f"Refusing Drive archive source outside workspace root: {src}") from exc
        sha256_hex, md5_hex = compute_hashes(src)
        entries.append(
            {
                "original_path": str(src),
                "workspace_rel": rel_local,
                "drive_rel_path": item["drive_rel"],
                "drive_abs_path": str(DRIVE_SHORTS_ROOT / item["drive_rel"]),
                "file_type": src.suffix.lower() or "unknown",
                "bytes": src.stat().st_size,
                "episode": item.get("episode", ""),
                "reusable": bool(item.get("reusable", False)),
                "required_for_repro": bool(item.get("required_for_repro", False)),
                "delete_local_after_verify": bool(item.get("delete_local_after_verify", False))
                and not is_protected_local_path(rel_local),
                "local_sha256": sha256_hex,
                "local_md5": md5_hex,
                "status": "INVENTORIED",
                "drive_file_id": None,
                "remote_md5": None,
                "remote_size": None,
                "evicted_dataless": False,
            }
        )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root_dir": str(ROOT_DIR),
        "drive_root": str(DRIVE_SHORTS_ROOT),
        "total_files": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "entries": entries,
    }
    if manifest_path:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _swift_query_ubiquitous(paths: list[str]) -> dict[str, dict]:
    """Query macOS Foundation FileProvider upload status & errors in one batched Swift call."""
    if not paths:
        return {}
    swift_code = r'''
import Foundation
let data = FileHandle.standardInput.readDataToEndOfFile()
guard let paths = try? JSONSerialization.jsonObject(with: data) as? [String] else { exit(2) }
var result: [String: [String: Any]] = [:]
for p in paths {
    let url = URL(fileURLWithPath: p)
    do {
        let rv = try url.resourceValues(forKeys: [
            .isUbiquitousItemKey,
            .ubiquitousItemIsUploadedKey,
            .ubiquitousItemIsUploadingKey,
            .ubiquitousItemUploadingErrorKey,
            .ubiquitousItemDownloadingStatusKey,
            .fileSizeKey
        ])
        result[p] = [
            "exists": FileManager.default.fileExists(atPath: p),
            "isUbiquitous": rv.isUbiquitousItem ?? false,
            "isUploaded": rv.ubiquitousItemIsUploaded ?? false,
            "isUploading": rv.ubiquitousItemIsUploading ?? false,
            "uploadError": rv.ubiquitousItemUploadingError?.localizedDescription ?? "",
            "dlStatus": rv.ubiquitousItemDownloadingStatus?.rawValue ?? "",
            "size": rv.fileSize ?? -1
        ]
    } catch {
        result[p] = ["exists": FileManager.default.fileExists(atPath: p), "error": error.localizedDescription]
    }
}
let out = try! JSONSerialization.data(withJSONObject: result, options: [])
FileHandle.standardOutput.write(out)
'''
    res = subprocess.run(
        ["swift", "-e", swift_code],
        input=json.dumps(paths),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return json.loads(res.stdout)


def _swift_evict_paths(paths: list[str]) -> dict[str, str]:
    """Release local cached copies inside Google Drive FileProvider via evictUbiquitousItem."""
    if not paths:
        return {}
    swift_code = r'''
import Foundation
let data = FileHandle.standardInput.readDataToEndOfFile()
guard let paths = try? JSONSerialization.jsonObject(with: data) as? [String] else { exit(2) }
var outMap: [String: String] = [:]
let fm = FileManager.default
for p in paths {
    let url = URL(fileURLWithPath: p)
    do {
        try fm.evictUbiquitousItem(at: url)
        outMap[p] = "evicted"
    } catch {
        outMap[p] = "err:\(error.localizedDescription)"
    }
}
let out = try! JSONSerialization.data(withJSONObject: outMap, options: [])
FileHandle.standardOutput.write(out)
'''
    res = subprocess.run(
        ["swift", "-e", swift_code],
        input=json.dumps(paths),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return json.loads(res.stdout)


def _swift_materialize_paths(paths: list[str], timeout_s: int = 120) -> dict[str, bool]:
    """Stage 6 retrieval helper: trigger macOS FileProvider download & wait until blocks > 0."""
    for p in paths:
        subprocess.run(
            [
                "swift",
                "-e",
                "import Foundation; try FileManager.default.startDownloadingUbiquitousItem(at: URL(fileURLWithPath: CommandLine.arguments[1]))",
                p,
            ],
            check=True,
            timeout=30,
        )
    deadline = time.time() + timeout_s
    done: dict[str, bool] = {p: False for p in paths}
    while time.time() < deadline:
        all_ready = True
        for p in paths:
            st = os.lstat(p) if os.path.exists(p) else None
            if st and st.st_blocks > 0:
                done[p] = True
            else:
                done[p] = False
                all_ready = False
        if all_ready:
            return done
        time.sleep(1.5)
    return done


def wait_for_fileprovider_uploads(drive_paths: list[str], timeout_s: int = 600) -> dict[str, dict]:
    """Poll Foundation ubiquitous upload flags in batches until DriveFS finishes uploading."""
    deadline = time.time() + timeout_s
    last_state: dict[str, dict] = {}
    while True:
        last_state = _swift_query_ubiquitous(drive_paths)
        pending = [
            p
            for p in drive_paths
            if not last_state.get(p, {}).get("isUploaded") or last_state.get(p, {}).get("uploadError")
        ]
        errors = {p: last_state[p].get("uploadError") for p in pending if last_state.get(p, {}).get("uploadError")}
        if errors:
            raise RuntimeError(f"Drive FileProvider upload errors: {errors}")
        if not pending:
            return last_state
        if time.time() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for {len(pending)} Drive uploads to finish (sample: {pending[:3]} -> {last_state.get(pending[0])})"
            )
        time.sleep(3.0)


def batch_copy_to_drive(
    manifest: dict,
    batch_max_bytes: int = 350 * 1024 * 1024,
    wait_upload: bool = True,
    evict_after_upload: bool = True,
    manifest_path: Path | None = None,
) -> dict:
    """Stage 2 (+ partial Stage 3 FileProvider sync): copy files in throttled chunks to avoid SSD cache bloat."""
    ensure_shorts_factory_dirs()
    entries = manifest["entries"]

    batches: list[list[dict]] = []
    cur_batch: list[dict] = []
    cur_bytes = 0
    for e in entries:
        if e.get("status") == "VERIFIED_REMOTE":
            continue
        cur_batch.append(e)
        cur_bytes += e["bytes"]
        if cur_bytes >= batch_max_bytes or len(cur_batch) >= 250:
            batches.append(cur_batch)
            cur_batch = []
            cur_bytes = 0
    if cur_batch:
        batches.append(cur_batch)

    for batch in batches:
        copied_paths: list[str] = []
        for e in batch:
            src = Path(e["original_path"])
            dst = Path(e["drive_abs_path"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            need_copy = True
            e["skipped_evicted_copy"] = False
            if dst.exists():
                st = os.lstat(dst)
                src_st = src.stat()
                if not e.get("force_overwrite", False):
                    # Only skip >5MB evicted stubs if size matches AND source file was not modified after stub creation
                    if (
                        st.st_size == e["bytes"]
                        and st.st_blocks == 0
                        and e["bytes"] > 5_000_000
                        and src_st.st_mtime <= st.st_mtime + 0.5
                    ):
                        need_copy = False
                        e["skipped_evicted_copy"] = True
                    elif st.st_size == e["bytes"] and st.st_blocks > 0:
                        _, existing_md5 = compute_hashes(dst)
                        if existing_md5 == e["local_md5"]:
                            need_copy = False
            if need_copy:
                shutil.copy2(src, dst)
            e["status"] = "COPIED_LOCAL"
            copied_paths.append(str(dst))

        if wait_upload and copied_paths:
            # Poll in sub-slices of 200 paths so Swift command lines stay compact
            for idx in range(0, len(copied_paths), 200):
                wait_for_fileprovider_uploads(copied_paths[idx : idx + 200], timeout_s=900)
            for e in batch:
                e["status"] = "FILEPROVIDER_UPLOADED"
            if evict_after_upload:
                for idx in range(0, len(copied_paths), 200):
                    ev_res = _swift_evict_paths(copied_paths[idx : idx + 200])
                    for p_str, msg in ev_res.items():
                        for e in batch:
                            if e["drive_abs_path"] == p_str and msg == "evicted":
                                st = os.lstat(p_str)
                                e["evicted_dataless"] = st.st_blocks == 0

        if manifest_path:
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def _drive_find_children(parent_id: str, account: str) -> list[dict]:
    """List all non-trashed children inside a Google Drive folder ID via paginated queries."""
    items: list[dict] = []
    page_token: str | None = None
    while True:
        payload = {
            "folder_id": parent_id,
            "q": "trashed = false",
            "pageSize": 1000,
            "fields": "nextPageToken,files(id,name,mimeType,size,md5Checksum)",
        }
        if page_token:
            payload["pageToken"] = page_token
        res = execute_tool("GOOGLEDRIVE_FIND_FILE", data=payload, account=account, timeout=120)
        data = res.get("data") or {}
        items.extend(data.get("files") or [])
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return items


def _resolve_drive_folder_id(rel_folder: str, cache: dict[str, str], account: str) -> str | None:
    """Resolve `ShortsFactory/a/b` relative folder ID downward from `'root'`."""
    if rel_folder in cache:
        return cache[rel_folder]
    parts = [p for p in Path("ShortsFactory", rel_folder).parts if p and p != "."]
    cur_id = "root"
    built = ""
    for part in parts:
        built = f"{built}/{part}" if built else part
        if built in cache:
            cur_id = cache[built]
            continue
        children = _drive_find_children(cur_id, account)
        folders = [c for c in children if c.get("name") == part and c.get("mimeType") == "application/vnd.google-apps.folder"]
        if not folders:
            return None
        cur_id = folders[0]["id"]
        cache[built] = cur_id
    cache[rel_folder] = cur_id
    return cur_id


def verify_drive_cloud_checksums(
    manifest: dict,
    account_selector: str | None = None,
    manifest_path: Path | None = None,
) -> dict:
    """Stage 3 Cloud Verification: verify exact remote file existence, size, md5Checksum, & no duplicates."""
    if not has_active_connection("googledrive"):
        raise RuntimeError("No ACTIVE Composio googledrive connection for Stage 3 remote checksum check.")
    account = resolve_account_selector("googledrive", account_selector)

    # Group entries by parent Drive folder so we do O(folders) API calls instead of O(files)
    by_folder: dict[str, list[dict]] = {}
    for e in manifest["entries"]:
        parent_rel = str(Path(e["drive_rel_path"]).parent)
        by_folder.setdefault("" if parent_rel == "." else parent_rel, []).append(e)

    folder_id_cache: dict[str, str] = {}
    failures: list[dict] = []
    verified_count = 0

    for parent_rel, folder_entries in sorted(by_folder.items()):
        folder_id = _resolve_drive_folder_id(parent_rel, folder_id_cache, account)
        if not folder_id:
            for e in folder_entries:
                e["status"] = "VERIFY_FAILED_NO_FOLDER"
                failures.append({"path": e["drive_rel_path"], "reason": "parent folder missing remotely"})
            continue

        remote_files = _drive_find_children(folder_id, account)
        by_name: dict[str, list[dict]] = {}
        for rf in remote_files:
            if rf.get("mimeType") != "application/vnd.google-apps.folder":
                by_name.setdefault(rf.get("name", ""), []).append(rf)

        for e in folder_entries:
            fname = Path(e["drive_abs_path"]).name
            matches = by_name.get(fname, [])
            if len(matches) != 1:
                e["status"] = "VERIFY_FAILED_COUNT"
                failures.append({"path": e["drive_rel_path"], "reason": f"remote match count={len(matches)}"})
                continue
            rf = matches[0]
            r_size = int(rf.get("size") or -1)
            r_md5 = (rf.get("md5Checksum") or "").lower()
            e["drive_file_id"] = rf.get("id")
            e["remote_size"] = r_size
            e["remote_md5"] = r_md5
            if r_size != e["bytes"] or r_md5 != e["local_md5"].lower():
                # Self-heal if an evicted >5MB stub had identical byte count & old mtime despite changed content
                src_heal = Path(e["original_path"])
                dst_heal = Path(e["drive_abs_path"])
                if e.get("skipped_evicted_copy") and src_heal.exists():
                    shutil.copy2(src_heal, dst_heal)
                    wait_for_fileprovider_uploads([str(dst_heal)], timeout_s=900)
                    _swift_evict_paths([str(dst_heal)])
                    refreshed = [
                        x for x in _drive_find_children(folder_id, account)
                        if x.get("name") == fname and x.get("mimeType") != "application/vnd.google-apps.folder"
                    ]
                    if len(refreshed) == 1:
                        rf2 = refreshed[0]
                        if int(rf2.get("size") or -1) == e["bytes"] and (rf2.get("md5Checksum") or "").lower() == e["local_md5"].lower():
                            e["drive_file_id"] = rf2.get("id")
                            e["remote_size"] = int(rf2.get("size") or -1)
                            e["remote_md5"] = (rf2.get("md5Checksum") or "").lower()
                            e["status"] = "VERIFIED_REMOTE"
                            verified_count += 1
                            continue
                e["status"] = "VERIFY_FAILED_CHECKSUM"
                failures.append(
                    {
                        "path": e["drive_rel_path"],
                        "reason": f"mismatch size({r_size}!={e['bytes']}) or md5({r_md5}!={e['local_md5']})",
                    }
                )
            else:
                e["status"] = "VERIFIED_REMOTE"
                verified_count += 1

    manifest["verified_count"] = verified_count
    manifest["verification_failures"] = failures
    if manifest_path:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError(f"Drive Stage 3 cloud verification failed on {len(failures)} files: {failures[:5]}")
    return manifest


def prune_verified_local(manifest: dict, manifest_path: Path | None = None) -> dict:
    """Stage 5: Delete ONLY redundant local files that passed VERIFIED_REMOTE & are not protected."""
    deleted: list[dict] = []
    for e in manifest["entries"]:
        if not e.get("delete_local_after_verify"):
            continue
        if e.get("status") != "VERIFIED_REMOTE":
            continue
        if is_protected_local_path(e["workspace_rel"]):
            continue
        src = Path(e["original_path"])
        if src.exists() and src.is_file():
            src.unlink()
            e["status"] = "LOCAL_DELETED_VERIFIED"
            deleted.append({"path": str(src), "bytes": e["bytes"]})

    # Clean empty historical directories safely (never remove protected root dirs)
    for e in manifest["entries"]:
        if e.get("status") == "LOCAL_DELETED_VERIFIED":
            parent = Path(e["original_path"]).parent
            while parent != ROOT_DIR and parent != EPISODES_DIR and parent.exists():
                for ds in parent.glob(".DS_Store"):
                    ds.unlink(missing_ok=True)
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent

    manifest["deleted_local_count"] = len(deleted)
    manifest["deleted_local_bytes"] = sum(d["bytes"] for d in deleted)
    if manifest_path:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def archive_episode_post_publish(
    episode_dir: Path,
    episode_id: str,
    prune_local_scratch: bool = True,
    drive_episode_name: str | None = None,
) -> dict:
    """Upload finished episode artifacts to Drive, verify cloud MD5, evict cache, keep ONLY *_master.mp4 locally."""
    drive_name = drive_episode_name or EPISODE_DRIVE_NAME_ALIASES.get(episode_id, episode_id)
    drive_ep = f"01_Episodes/{drive_name}"
    mappings: list[dict] = []
    master_mp4 = episode_dir / f"{episode_id}_master.mp4"

    sub_rules = [
        (master_mp4, f"{drive_ep}/Final_Master/{master_mp4.name}", False, True, False),
        (episode_dir / "fact_check.md", f"{drive_ep}/Research/fact_check.md", False, True, False),
        (episode_dir / "reference_brief.json", f"{drive_ep}/Research/reference_brief.json", False, True, False),
        (episode_dir / "script.json", f"{drive_ep}/Scripts/script.json", False, True, False),
        (episode_dir / "build" / "qa_report.json", f"{drive_ep}/QA_Reports/qa_report.json", False, True, True),
        (episode_dir / "build" / "scene_validation.json", f"{drive_ep}/QA_Reports/scene_validation.json", False, True, True),
        (episode_dir / "build" / "qa_sheet.jpg", f"{drive_ep}/QA_Reports/qa_sheet.jpg", False, False, True),
        (episode_dir / "build" / "asset_sheet.jpg", f"{drive_ep}/Storyboards/asset_sheet.jpg", False, False, True),
        (episode_dir / "build" / "beat_sync_sheet.jpg", f"{drive_ep}/QA_Reports/beat_sync_sheet.jpg", False, False, True),
        (episode_dir / "build" / "beat_sync_audit.json", f"{drive_ep}/QA_Reports/beat_sync_audit.json", False, False, True),
        (episode_dir / "build" / "lookdev_beat_sheet.jpg", f"{drive_ep}/Storyboards/lookdev_beat_sheet.jpg", False, False, True),
        (episode_dir / "build" / "lookdev_beat_audit.json", f"{drive_ep}/Storyboards/lookdev_beat_audit.json", False, False, True),
        (episode_dir / "build" / "beat_spans.json", f"{drive_ep}/Scripts/beat_spans.json", False, False, True),
        (episode_dir / "build" / "beat_timings.json", f"{drive_ep}/Scripts/beat_timings.json", False, True, True),
        (episode_dir / "build" / "captions.ass", f"{drive_ep}/Captions/captions.ass", False, True, True),
        (episode_dir / "build" / "narration.wav", f"{drive_ep}/Audio/narration.wav", False, False, True),
        (episode_dir / "build" / "sfx.wav", f"{drive_ep}/Audio/sfx.wav", False, False, True),
        (episode_dir / "build" / "bed.wav", f"{drive_ep}/Audio/bed.wav", False, False, True),
        (episode_dir / "build" / "audio_preview_mix.wav", f"{drive_ep}/Audio/audio_preview_mix.wav", False, False, True),
    ]
    for src, rel, reuse, repro, rm_local in sub_rules:
        if src.exists():
            mappings.append(
                {
                    "src": src,
                    "drive_rel": rel,
                    "episode": episode_id,
                    "reusable": reuse,
                    "required_for_repro": repro,
                    "delete_local_after_verify": rm_local,
                }
            )
    for sc in list(episode_dir.glob("scene_*.py")) + list(episode_dir.glob("assets_*.py")):
        mappings.append(
            {
                "src": sc,
                "drive_rel": f"{drive_ep}/Blender_Projects/{sc.name}",
                "episode": episode_id,
                "reusable": True,
                "required_for_repro": True,
                "delete_local_after_verify": False,
            }
        )
    if (episode_dir / "stations").is_dir():
        for st in sorted((episode_dir / "stations").glob("*.py")):
            mappings.append(
                {
                    "src": st,
                    "drive_rel": f"{drive_ep}/Blender_Projects/stations/{st.name}",
                    "episode": episode_id,
                    "reusable": True,
                    "required_for_repro": True,
                    "delete_local_after_verify": False,
                }
            )
    for bl in (
        list(episode_dir.glob("*.blend"))
        + list(episode_dir.glob("*.blend1"))
        + [p for p in (episode_dir / "build" / "scene_compiled.blend", episode_dir / "build" / "scene_compiled.meta.json") if p.exists()]
    ):
        mappings.append(
            {
                "src": bl,
                "drive_rel": f"{drive_ep}/Blender_Projects/{bl.name}",
                "episode": episode_id,
                "reusable": True,
                "required_for_repro": True,
                "delete_local_after_verify": True,
            }
        )
    for ld in (episode_dir / "build" / "lookdev").glob("*"):
        if ld.is_file():
            mappings.append(
                {
                    "src": ld,
                    "drive_rel": f"{drive_ep}/Storyboards/lookdev/{ld.name}",
                    "episode": episode_id,
                    "reusable": False,
                    "required_for_repro": False,
                    "delete_local_after_verify": True,
                }
            )
    for rf in (episode_dir / "build" / "references").glob("*"):
        if rf.is_file():
            mappings.append(
                {
                    "src": rf,
                    "drive_rel": f"{drive_ep}/Research/references/{rf.name}",
                    "episode": episode_id,
                    "reusable": False,
                    "required_for_repro": False,
                    "delete_local_after_verify": True,
                }
            )
    bench_root = episode_dir / "build" / "benchmarks"
    if bench_root.exists():
        for bf in bench_root.rglob("*"):
            if bf.is_file():
                rel_bench = bf.relative_to(bench_root).as_posix()
                mappings.append(
                    {
                        "src": bf,
                        "drive_rel": f"{drive_ep}/Research/benchmarks/{rel_bench}",
                        "episode": episode_id,
                        "reusable": False,
                        "required_for_repro": False,
                        "delete_local_after_verify": True,
                    }
                )
    for wh in (episode_dir / "build" / "whisper").glob("*"):
        if wh.is_file():
            mappings.append(
                {
                    "src": wh,
                    "drive_rel": f"{drive_ep}/Captions/whisper/{wh.name}",
                    "episode": episode_id,
                    "reusable": False,
                    "required_for_repro": False,
                    "delete_local_after_verify": True,
                }
            )
    for cp in (episode_dir / "build" / "captions_png").glob("*"):
        if cp.is_file():
            mappings.append(
                {
                    "src": cp,
                    "drive_rel": f"{drive_ep}/Captions/captions_png/{cp.name}",
                    "episode": episode_id,
                    "reusable": False,
                    "required_for_repro": False,
                    "delete_local_after_verify": True,
                }
            )

    manifest_path = STATE_DIR / "daily_reviews" / "manifests" / f"{episode_id}_archive_manifest.json"
    manifest = build_migration_inventory(mappings, manifest_path=manifest_path)
    manifest = batch_copy_to_drive(manifest, wait_upload=True, evict_after_upload=True, manifest_path=manifest_path)
    manifest = verify_drive_cloud_checksums(manifest, manifest_path=manifest_path)

    # Save <20 KB metadata bundle locally for tonight's Argon Council before wiping local build/
    meta_dir = STATE_DIR / "daily_reviews" / "metadata" / episode_id
    meta_dir.mkdir(parents=True, exist_ok=True)
    for name in ("script.json", "fact_check.md", "reference_brief.json"):
        src_f = episode_dir / name
        if src_f.exists():
            shutil.copy2(src_f, meta_dir / name)
    bench_manifest_f = episode_dir / "build" / "benchmarks" / "episode_benchmark_manifest.json"
    if bench_manifest_f.exists():
        shutil.copy2(bench_manifest_f, meta_dir / "episode_benchmark_manifest.json")
    for name in ("qa_report.json", "beat_timings.json", "scene_validation.json", "asset_sheet.jpg"):
        src_f = episode_dir / "build" / name
        if src_f.exists():
            shutil.copy2(src_f, meta_dir / name)

    if prune_local_scratch and episode_dir.resolve().name != "ep001_trieste_conical_window":
        for scratch_sub in ("frames", "preview_frames", "build", "__pycache__"):
            sp = episode_dir / scratch_sub
            if sp.exists() and not sp.is_symlink():
                shutil.rmtree(sp, ignore_errors=True)
        for e in manifest["entries"]:
            if e.get("delete_local_after_verify") and e.get("status") == "VERIFIED_REMOTE":
                p = Path(e["original_path"])
                if p.exists() and not is_protected_local_path(e["workspace_rel"]):
                    p.unlink(missing_ok=True)

    return {
        "episode_id": episode_id,
        "verified_remote": manifest["verified_count"],
        "manifest_path": str(manifest_path),
        "retained_local_master": str(master_mp4),
    }


def sync_snapshot_folder_to_drive(local_dir: Path, drive_rel_prefix: str, category: str) -> dict:
    """Copy clean snapshot of small code/docs/analytics files into ShortsFactory and evict Drive cache."""
    if not local_dir.exists():
        return {"skipped": str(local_dir)}
    mappings = []
    for f in sorted(local_dir.rglob("*")):
        if not f.is_file() or f.name in EXCLUDED_NAMES or "__pycache__" in f.parts or ".venv" in f.parts:
            continue
        rel = f.relative_to(local_dir)
        mappings.append(
            {
                "src": f,
                "drive_rel": f"{drive_rel_prefix}/{rel}",
                "episode": category,
                "reusable": True,
                "required_for_repro": True,
                "delete_local_after_verify": False,
            }
        )
    if not mappings:
        return {"empty": str(local_dir)}
    manifest = build_migration_inventory(mappings)
    manifest = batch_copy_to_drive(manifest, wait_upload=True, evict_after_upload=True)
    manifest = verify_drive_cloud_checksums(manifest)
    return {"synced": manifest["verified_count"], "drive_rel": drive_rel_prefix}


def test_drive_retrieval(drive_abs_path: Path, expected_sha256: str, expected_bytes: int) -> dict:
    """Stage 6 verification: materialize an evicted Drive file, check SHA-256 + binary validity, then re-evict."""
    st_before = os.lstat(drive_abs_path)
    mat = _swift_materialize_paths([str(drive_abs_path)], timeout_s=180)
    if not mat.get(str(drive_abs_path)):
        raise RuntimeError(f"Failed to materialize Drive file on demand: {drive_abs_path}")

    actual_sha, actual_md5 = compute_hashes(drive_abs_path)
    actual_bytes = drive_abs_path.stat().st_size
    if actual_sha != expected_sha256 or actual_bytes != expected_bytes:
        raise RuntimeError(
            f"Retrieval checksum mismatch for {drive_abs_path}: "
            f"sha({actual_sha}!={expected_sha256}) bytes({actual_bytes}!={expected_bytes})"
        )

    probe_info = {}
    if drive_abs_path.suffix == ".blend":
        blender_bin = shutil.which("blender") or "/opt/homebrew/bin/blender"
        res = subprocess.run(
            [
                blender_bin,
                "-b",
                "-Y",
                str(drive_abs_path),
                "--python-expr",
                "import bpy; print('OPENED_OK', len(bpy.data.objects), len(bpy.data.materials))",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        probe_info["blender_check"] = [ln for ln in res.stdout.splitlines() if "OPENED_OK" in ln]
    elif drive_abs_path.suffix == ".mp4":
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration,size", "-of", "json", str(drive_abs_path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        probe_info["ffprobe"] = json.loads(res.stdout)

    ev_res = _swift_evict_paths([str(drive_abs_path)])
    st_after = os.lstat(drive_abs_path)
    return {
        "file": str(drive_abs_path),
        "before_blocks": st_before.st_blocks,
        "verified_sha256": actual_sha,
        "verified_md5": actual_md5,
        "bytes": actual_bytes,
        "re_evict": ev_res.get(str(drive_abs_path)),
        "after_blocks": st_after.st_blocks,
        **probe_info,
    }
