"""Workspace security — path confinement, secret filtering, and access control.

All file access goes through these checks before reaching the filesystem.
"""

from __future__ import annotations

import os
import logging
from pathlib import Path, PurePosixPath, PureWindowsPath

from torq_code.errors import (
    PathTraversalError,
    SecretAccessError,
    FileTooLargeError,
    WorkspaceError,
)

logger = logging.getLogger(__name__)

# Files and patterns that must NEVER be read or sent to models
SECRET_PATTERNS: set[str] = {
    ".env",
    ".env.local",
    ".env.development",
    ".env.production",
    ".env.staging",
    ".env.test",
}

SECRET_EXTENSIONS: set[str] = {
    ".pem", ".key", ".p12", ".pfx", ".jks",
    ".keystore", ".crt", ".cer",
}

SECRET_DIRECTORIES: set[str] = {
    ".ssh", ".gnupg", ".aws", ".azure", ".gcloud",
    ".config", ".kube",
}

# Directories excluded from default exploration
EXCLUDED_DIRS: set[str] = {
    ".git", ".venv", "venv", "ENV", "env",
    "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox",
    "dist", "build", ".eggs", "htmlcov",
    ".next", ".nuxt", ".output", ".torq",
}

# Binary/unsupported file extensions
BINARY_EXTENSIONS: set[str] = {
    ".exe", ".dll", ".so", ".dylib", ".bin",
    ".obj", ".o", ".a", ".lib",
    ".pyc", ".pyo", ".class",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".svg",
    ".mp3", ".mp4", ".avi", ".mov", ".mkv",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx",
    ".db", ".sqlite", ".sqlite3",
    ".whl", ".egg",
}


def resolve_safe_path(workspace_root: str, relative_path: str) -> Path:
    """Resolve a relative path safely within the workspace.

    Args:
        workspace_root: Canonical absolute path to workspace root.
        relative_path: Path relative to workspace root.

    Returns:
        Resolved absolute path guaranteed to be within workspace.

    Raises:
        PathTraversalError: If the path would escape the workspace.
    """
    root = Path(workspace_root).resolve()
    target = (root / relative_path).resolve()

    # Check the resolved path is under the workspace root
    try:
        target.relative_to(root)
    except ValueError:
        raise PathTraversalError(
            f"Path '{relative_path}' resolves outside workspace boundary. "
            f"Traversal blocked."
        )

    return target


def is_secret_path(path: Path) -> bool:
    """Check if a path refers to a secret/sensitive file."""
    name_lower = path.name.lower()

    # Check exact filename matches
    if name_lower in SECRET_PATTERNS:
        return True

    # Check extensions
    for ext in SECRET_EXTENSIONS:
        if name_lower.endswith(ext):
            return True

    # Check if any parent directory is a secret directory
    for parent in path.parts:
        if parent.lower() in SECRET_DIRECTORIES:
            return True

    # Check for common credential file patterns
    credential_keywords = {"credentials", "secret", "token", "password", "auth"}
    for keyword in credential_keywords:
        if keyword in name_lower and not name_lower.endswith((".py", ".ts", ".js", ".md")):
            return True

    return False


def is_excluded_dir(dir_name: str) -> bool:
    """Check if a directory should be excluded from exploration."""
    return dir_name.lower() in {d.lower() for d in EXCLUDED_DIRS}


def is_binary_file(path: Path) -> bool:
    """Check if a file appears to be binary based on extension."""
    return path.suffix.lower() in BINARY_EXTENSIONS


def check_file_size(path: Path, max_bytes: int) -> None:
    """Check if a file exceeds the size limit.

    Raises:
        FileTooLargeError: If the file is too large.
    """
    try:
        size = path.stat().st_size
        if size > max_bytes:
            raise FileTooLargeError(
                f"File '{path.name}' is {size:,} bytes, exceeding the "
                f"{max_bytes:,} byte limit."
            )
    except OSError as e:
        raise WorkspaceError(f"Cannot stat file '{path.name}': {e}")


def validate_workspace_access(
    workspace_root: str,
    relative_path: str,
    *,
    max_file_bytes: int = 102400,
    allow_secrets: bool = False,
    allow_binary: bool = False,
) -> Path:
    """Full validation chain for workspace file access.

    Returns the resolved safe path if all checks pass.

    Raises:
        PathTraversalError: Path escapes workspace.
        SecretAccessError: Path is a secret file.
        FileTooLargeError: File exceeds size limit.
        WorkspaceError: Other workspace issues.
    """
    resolved = resolve_safe_path(workspace_root, relative_path)

    if not allow_secrets and is_secret_path(resolved):
        raise SecretAccessError(
            f"Access to '{resolved.name}' blocked: "
            f"file appears to contain secrets or credentials."
        )

    if resolved.is_file():
        if not allow_binary and is_binary_file(resolved):
            raise WorkspaceError(
                f"File '{resolved.name}' appears to be a binary file. "
                f"Binary files are not supported for reading."
            )
        check_file_size(resolved, max_file_bytes)

    return resolved


def get_workspace_tree(
    workspace_root: str,
    *,
    max_depth: int = 3,
    max_entries: int = 200,
) -> list[str]:
    """Get a filtered directory tree of the workspace.

    Excludes secret directories, binary caches, and other
    uninteresting directories. Returns relative paths.
    """
    root = Path(workspace_root).resolve()
    entries: list[str] = []

    def _walk(current: Path, depth: int) -> None:
        if depth > max_depth or len(entries) >= max_entries:
            return

        try:
            items = sorted(current.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except PermissionError:
            return

        for item in items:
            if len(entries) >= max_entries:
                entries.append("... [truncated]")
                return

            name = item.name

            if item.is_dir():
                if is_excluded_dir(name):
                    continue
                rel = str(item.relative_to(root)).replace("\\", "/")
                entries.append(f"{rel}/")
                _walk(item, depth + 1)
            else:
                if is_secret_path(item):
                    continue
                rel = str(item.relative_to(root)).replace("\\", "/")
                entries.append(rel)

    _walk(root, 0)
    return entries
