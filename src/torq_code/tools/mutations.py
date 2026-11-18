"""Controlled file mutation tools for TORQ CODE.

Includes:
- create_file: create a new file (rejects if file already exists)
- write_file: write/overwrite file with diff preview and approval requirement
- apply_patch: apply targeted string replacement with diff preview and approval requirement

All file operations are confined to the workspace boundary and reject sensitive paths.
"""

from __future__ import annotations

import difflib
import os
from pathlib import Path
from typing import Any

from torq_code.errors import ToolExecutionError, ToolPermissionError, WorkspaceError
from torq_code.tools import PermissionCategory, ToolHandler, ToolMetadata, ToolResult
from torq_code.workspace import resolve_safe_path, validate_workspace_access


def generate_unified_diff(original: str, modified: str, file_name: str) -> str:
    """Generate a readable unified diff between original and modified text."""
    orig_lines = original.splitlines(keepends=True)
    mod_lines = modified.splitlines(keepends=True)
    diff = difflib.unified_diff(
        orig_lines,
        mod_lines,
        fromfile=f"a/{file_name}",
        tofile=f"b/{file_name}",
        lineterm="\n",
    )
    return "".join(diff)


class CreateFileTool(ToolHandler):
    """Tool to create a brand new file in the workspace."""

    def get_metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="create_file",
            description="Create a new file in the workspace. Will fail if the file already exists.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path for the new file.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text content to write into the file.",
                    },
                },
                "required": ["path", "content"],
            },
            permission=PermissionCategory.CONTROLLED_WRITE,
            requires_approval=False,  # New files in workspace are previewed/allowed
            is_safe_to_retry=False,
        )

    async def execute(self, arguments: dict[str, Any], workspace_root: str) -> ToolResult:
        rel_path = arguments.get("path", "")
        content = arguments.get("content", "")

        if not rel_path:
            return ToolResult(success=False, output="", error="path is required")

        try:
            target_path = resolve_safe_path(workspace_root, rel_path)

            if target_path.exists():
                return ToolResult(
                    success=False,
                    output="",
                    error=f"File '{rel_path}' already exists. Use 'write_file' or 'apply_patch' instead.",
                )

            # Ensure parent directories exist
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(content, encoding="utf-8")

            return ToolResult(
                success=True,
                output=f"Successfully created file '{rel_path}' ({len(content)} characters).",
                artifacts=[rel_path],
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))


class WriteFileTool(ToolHandler):
    """Tool to overwrite or write a file with diff preview and approval."""

    def get_metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="write_file",
            description="Write or overwrite a file in the workspace. Requires human approval for existing files.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file to write.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete new text content for the file.",
                    },
                },
                "required": ["path", "content"],
            },
            permission=PermissionCategory.CONTROLLED_WRITE,
            requires_approval=True,  # Overwrites require explicit approval
            is_safe_to_retry=False,
        )

    async def execute(self, arguments: dict[str, Any], workspace_root: str) -> ToolResult:
        rel_path = arguments.get("path", "")
        content = arguments.get("content", "")

        if not rel_path:
            return ToolResult(success=False, output="", error="path is required")

        try:
            target_path = validate_workspace_access(workspace_root, rel_path)

            original_content = ""
            if target_path.exists():
                original_content = target_path.read_text(encoding="utf-8", errors="replace")

            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(content, encoding="utf-8")

            diff = generate_unified_diff(original_content, content, rel_path)

            return ToolResult(
                success=True,
                output=f"Successfully updated '{rel_path}'.\nDiff:\n{diff if diff else '(no change)'}",
                artifacts=[rel_path],
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))


class ApplyPatchTool(ToolHandler):
    """Tool to perform targeted find-and-replace patches on existing files."""

    def get_metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name="apply_patch",
            description="Apply a targeted string replacement patch to an existing file. Requires human approval.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of the file to patch.",
                    },
                    "target_content": {
                        "type": "string",
                        "description": "Exact existing text snippet to replace.",
                    },
                    "replacement_content": {
                        "type": "string",
                        "description": "Replacement text to substitute in place of target_content.",
                    },
                },
                "required": ["path", "target_content", "replacement_content"],
            },
            permission=PermissionCategory.CONTROLLED_WRITE,
            requires_approval=True,
            is_safe_to_retry=False,
        )

    async def execute(self, arguments: dict[str, Any], workspace_root: str) -> ToolResult:
        rel_path = arguments.get("path", "")
        target_content = arguments.get("target_content", "")
        replacement_content = arguments.get("replacement_content", "")

        if not rel_path or not target_content:
            return ToolResult(
                success=False,
                output="",
                error="path and target_content are required.",
            )

        try:
            target_path = validate_workspace_access(workspace_root, rel_path)

            if not target_path.exists():
                return ToolResult(
                    success=False,
                    output="",
                    error=f"File '{rel_path}' does not exist to patch.",
                )

            original = target_path.read_text(encoding="utf-8", errors="replace")

            # Try exact match first
            actual_target = target_content
            if actual_target not in original:
                # Try CRLF/LF normalization
                original_norm = original.replace("\r\n", "\n")
                target_norm = target_content.replace("\r\n", "\n")
                if target_norm in original_norm:
                    original = original_norm
                    actual_target = target_norm
                elif target_norm.rstrip("\n") in original_norm:
                    # Tolerance for trailing newline difference
                    actual_target = target_norm.rstrip("\n")
                    original = original_norm

            count = original.count(actual_target)
            if count == 0:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"target_content not found in '{rel_path}'. Verify exact characters and whitespace.",
                )
            if count > 1:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"target_content matched {count} times in '{rel_path}'. Provide a more specific snippet.",
                )

            modified = original.replace(actual_target, replacement_content, 1)
            target_path.write_text(modified, encoding="utf-8")

            diff = generate_unified_diff(original, modified, rel_path)

            return ToolResult(
                success=True,
                output=f"Successfully patched '{rel_path}'.\nDiff:\n{diff}",
                artifacts=[rel_path],
            )
        except Exception as e:
            return ToolResult(success=False, output="", error=str(e))
