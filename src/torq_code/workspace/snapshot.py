"""Workspace Snapshot Manager for isolated run environments.

Manages ephemeral run snapshots so the agent can execute code mutations,
run tests, and verify results without altering the real workspace
until the user explicitly approves the changes.

Supports:
- Creating isolated snapshot copies of workspaces
- Diff calculation against the original workspace
- Live overlay queries for pending changes
- Safe application of approved changes
- Complete discard of unapproved snapshots
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Optional

from torq_code.workspace import (
    BINARY_EXTENSIONS,
    EXCLUDED_DIRS,
    is_binary_file,
    is_excluded_dir,
    is_secret_path,
    resolve_safe_path,
)

logger = logging.getLogger(__name__)


def _file_hash(path: Path) -> str:
    """Calculate SHA-256 hash of a file for content comparison."""
    try:
        content = path.read_bytes()
        return hashlib.sha256(content).hexdigest()
    except Exception:
        return ""


class SnapshotChange(dict):
    """Structured representation of a pending change in a snapshot."""
    path: str
    change_type: str  # "new", "modified", "deleted"
    diff: str
    content: Optional[str]


class WorkspaceSnapshotManager:
    """Manager for isolated execution snapshots under .torq/snapshots/."""

    @staticmethod
    def get_snapshot_dir(run_id: str, workspace_root: str) -> Path:
        """Get canonical path to snapshot directory for a run."""
        ws = Path(workspace_root).resolve()
        return ws / ".torq" / "snapshots" / run_id

    @classmethod
    def snapshot_exists(cls, run_id: str, workspace_root: str) -> bool:
        """Check if a snapshot exists on disk for the given run_id."""
        sdir = cls.get_snapshot_dir(run_id, workspace_root)
        return sdir.exists() and sdir.is_dir()

    @classmethod
    def create_snapshot(cls, run_id: str, workspace_root: str) -> Path:
        """Create an isolated snapshot directory initialized from the workspace.
        
        Excludes secret files, .torq metadata, git directories, and caches.
        """
        ws_root = Path(workspace_root).resolve()
        snapshot_dir = cls.get_snapshot_dir(run_id, workspace_root)

        # If already exists (e.g. resuming), return existing
        if snapshot_dir.exists():
            logger.info("Reusing existing snapshot for run %s: %s", run_id, snapshot_dir)
            return snapshot_dir

        snapshot_dir.mkdir(parents=True, exist_ok=True)

        for root, dirs, files in os.walk(ws_root):
            # Exclude .torq directory and other excluded directories from copying
            dirs[:] = [d for d in dirs if not is_excluded_dir(d) and d != ".torq"]

            rel_root = Path(root).relative_to(ws_root)
            dest_dir = snapshot_dir / rel_root
            dest_dir.mkdir(parents=True, exist_ok=True)

            for f in files:
                src_file = Path(root) / f
                if is_secret_path(src_file) or is_binary_file(src_file):
                    continue
                try:
                    shutil.copy2(src_file, dest_dir / f)
                except Exception as e:
                    logger.debug("Could not copy %s to snapshot: %s", src_file, e)

        # Save initial manifest
        cls._save_manifest(run_id, workspace_root)
        logger.info("Created isolated workspace snapshot for run %s at %s", run_id, snapshot_dir)
        return snapshot_dir

    @classmethod
    def _save_manifest(cls, run_id: str, workspace_root: str) -> None:
        """Store file hashes for integrity checking."""
        sdir = cls.get_snapshot_dir(run_id, workspace_root)
        meta_dir = sdir / ".torq_meta"
        meta_dir.mkdir(parents=True, exist_ok=True)

        manifest: dict[str, str] = {}
        for root, dirs, files in os.walk(sdir):
            dirs[:] = [d for d in dirs if d != ".torq_meta" and not is_excluded_dir(d)]
            for f in files:
                p = Path(root) / f
                rel = str(p.relative_to(sdir)).replace("\\", "/")
                manifest[rel] = _file_hash(p)

        (meta_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def get_pending_changes(cls, run_id: str, workspace_root: str) -> list[dict[str, Any]]:
        """Calculate list of pending additions, modifications, and deletions in the snapshot."""
        ws_root = Path(workspace_root).resolve()
        sdir = cls.get_snapshot_dir(run_id, workspace_root)

        if not sdir.exists() or not sdir.is_dir():
            return []

        changes: list[dict[str, Any]] = []

        # 1. Scan snapshot for new and modified files
        for root, dirs, files in os.walk(sdir):
            dirs[:] = [d for d in dirs if d != ".torq_meta" and not is_excluded_dir(d)]
            rel_dir = Path(root).relative_to(sdir)

            for f in files:
                snap_file = Path(root) / f
                orig_file = ws_root / rel_dir / f
                rel_path = str(rel_dir / f).replace("\\", "/")
                if rel_path.startswith("./"):
                    rel_path = rel_path[2:]

                if not orig_file.exists():
                    # Brand new file
                    content = snap_file.read_text(encoding="utf-8", errors="replace")
                    diff = f"--- /dev/null\n+++ b/{rel_path}\n@@ -0,0 +1,{len(content.splitlines())} @@\n" + "\n".join(f"+{line}" for line in content.splitlines())
                    changes.append({
                        "path": rel_path,
                        "change_type": "new",
                        "diff": diff,
                        "content": content,
                    })
                else:
                    # Existing file — check if modified
                    snap_content = snap_file.read_text(encoding="utf-8", errors="replace")
                    orig_content = orig_file.read_text(encoding="utf-8", errors="replace")
                    if snap_content != orig_content:
                        diff_lines = list(difflib.unified_diff(
                            orig_content.splitlines(keepends=True),
                            snap_content.splitlines(keepends=True),
                            fromfile=f"a/{rel_path}",
                            tofile=f"b/{rel_path}",
                        ))
                        changes.append({
                            "path": rel_path,
                            "change_type": "modified",
                            "diff": "".join(diff_lines),
                            "content": snap_content,
                        })

        return changes

    @classmethod
    def get_snapshot_file_content(cls, run_id: str, workspace_root: str, relative_path: str) -> Optional[str]:
        """Read a file directly from the active snapshot overlay if it exists."""
        sdir = cls.get_snapshot_dir(run_id, workspace_root)
        if not sdir.exists():
            return None
        target = resolve_safe_path(str(sdir), relative_path)
        if target.exists() and target.is_file():
            return target.read_text(encoding="utf-8", errors="replace")
        return None

    @classmethod
    def apply_snapshot(cls, run_id: str, workspace_root: str) -> list[str]:
        """Apply approved snapshot changes to the real workspace and clean up snapshot."""
        ws_root = Path(workspace_root).resolve()
        sdir = cls.get_snapshot_dir(run_id, workspace_root)

        if not sdir.exists() or not sdir.is_dir():
            return []

        changes = cls.get_pending_changes(run_id, workspace_root)
        applied_files: list[str] = []

        for ch in changes:
            rel_path = ch["path"]
            src_file = sdir / rel_path
            dst_file = ws_root / rel_path

            if src_file.exists() and src_file.is_file():
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                applied_files.append(rel_path)

        # Archive/remove snapshot directory after successful application
        try:
            shutil.rmtree(sdir, ignore_errors=True)
        except Exception as e:
            logger.warning("Failed to clean up snapshot %s after applying: %s", sdir, e)

        logger.info("Successfully applied %d changes from snapshot %s to %s", len(applied_files), run_id, ws_root)
        return applied_files

    @classmethod
    def discard_snapshot(cls, run_id: str, workspace_root: str) -> None:
        """Discard all unapproved changes in the snapshot without touching the real workspace."""
        sdir = cls.get_snapshot_dir(run_id, workspace_root)
        if sdir.exists() and sdir.is_dir():
            try:
                shutil.rmtree(sdir, ignore_errors=True)
                logger.info("Discarded unapproved snapshot %s for run %s", sdir, run_id)
            except Exception as e:
                logger.warning("Error discarding snapshot %s: %s", sdir, e)
