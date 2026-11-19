"""Tool registry — registration, lookup, schema validation, and dispatch.

The registry is the single entry point for the Agent Controller to
discover and execute tools. All tools are registered at startup.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from pydantic import ValidationError

from torq_code.errors import (
    ToolNotFoundError,
    ToolPermissionError,
    ToolTimeoutError,
    ToolValidationError,
)
from torq_code.gateway import ToolDefinition
from torq_code.tools import PermissionCategory, ToolHandler, ToolMetadata, ToolResult

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Central registry for all TORQ CODE tools.

    Tools are registered at startup. The Agent Controller uses
    this registry to discover available tools, validate arguments,
    check permissions, and dispatch execution.
    """

    def __init__(self) -> None:
        self._tools: dict[str, ToolHandler] = {}
        self._metadata: dict[str, ToolMetadata] = {}

    def register(self, handler: ToolHandler) -> None:
        """Register a tool handler."""
        meta = handler.get_metadata()
        if meta.name in self._tools:
            logger.warning("Tool '%s' already registered — overwriting", meta.name)
        self._tools[meta.name] = handler
        self._metadata[meta.name] = meta
        logger.debug("Registered tool: %s (%s)", meta.name, meta.permission.value)

    def get_tool(self, name: str) -> ToolHandler:
        """Look up a tool by name."""
        if name not in self._tools:
            raise ToolNotFoundError(
                f"Tool '{name}' not found. Available tools: {', '.join(sorted(self._tools))}"
            )
        return self._tools[name]

    def get_metadata(self, name: str) -> ToolMetadata:
        """Get metadata for a tool."""
        if name not in self._metadata:
            raise ToolNotFoundError(f"Tool '{name}' not found")
        return self._metadata[name]

    def list_tools(self) -> list[ToolMetadata]:
        """List all registered tools and their metadata."""
        return list(self._metadata.values())

    def get_tool_definitions(self) -> list[ToolDefinition]:
        """Get tool definitions for model function-calling."""
        return [
            ToolDefinition(
                name=meta.name,
                description=meta.description,
                parameters=meta.parameters,
            )
            for meta in self._metadata.values()
        ]

    def requires_approval(self, name: str) -> bool:
        """Check if a tool requires human approval."""
        meta = self._metadata.get(name)
        return meta.requires_approval if meta else True

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        workspace_root: str,
        *,
        approved: bool = False,
    ) -> ToolResult:
        """Validate and execute a tool.

        Args:
            name: Tool name.
            arguments: Tool arguments (will be validated).
            workspace_root: Canonical workspace path.
            approved: Whether human approval has been given.

        Returns:
            Structured tool result.
        """
        # 1. Look up tool
        handler = self.get_tool(name)
        meta = self.get_metadata(name)

        # 2. Check approval
        if meta.requires_approval and not approved:
            raise ToolPermissionError(
                f"Tool '{name}' requires human approval before execution"
            )

        # 3. Execute with timeout tracking
        start = time.monotonic()
        try:
            result = await handler.execute(arguments, workspace_root)
        except Exception as e:
            elapsed = time.monotonic() - start
            if elapsed >= meta.timeout_seconds:
                raise ToolTimeoutError(
                    f"Tool '{name}' exceeded timeout of {meta.timeout_seconds}s"
                )
            raise

        elapsed_ms = (time.monotonic() - start) * 1000
        logger.info(
            "Tool %s completed in %.0fms: success=%s",
            name,
            elapsed_ms,
            result.success,
        )

        # 4. Truncate oversized output
        if len(result.output.encode("utf-8", errors="replace")) > meta.max_result_bytes:
            truncated_output = result.output[: meta.max_result_bytes // 2]
            result = ToolResult(
                success=result.success,
                output=truncated_output + "\n... [output truncated]",
                error=result.error,
                artifacts=result.artifacts,
                truncated=True,
            )

        return result


def create_default_registry() -> ToolRegistry:
    """Create and populate a ToolRegistry with default inspection and mutation tools."""
    from torq_code.tools.filesystem import (
        GetProjectStructureTool,
        ListFilesTool,
        ReadFileTool,
        SearchCodeTool,
        SearchFilesTool,
        SearchInFilesTool,
    )
    from torq_code.tools.mutations import (
        ApplyPatchTool,
        CreateDirectoryTool,
        CreateFileTool,
        DeleteDirectoryRecursiveTool,
        DeleteDirectoryTool,
        DeleteFileTool,
        EditFileTool,
        RenameFileTool,
        WriteFileTool,
    )
    from torq_code.tools.testing import (
        RunPytestTool,
        RunPythonCompileTool,
    )

    registry = ToolRegistry()
    registry.register(ListFilesTool())
    registry.register(GetProjectStructureTool())
    registry.register(ReadFileTool())
    registry.register(SearchInFilesTool())
    registry.register(SearchFilesTool())
    registry.register(SearchCodeTool())
    registry.register(CreateFileTool())
    registry.register(WriteFileTool())
    registry.register(EditFileTool())
    registry.register(ApplyPatchTool())
    registry.register(RenameFileTool())
    registry.register(CreateDirectoryTool())
    registry.register(DeleteFileTool())
    registry.register(DeleteDirectoryTool())
    registry.register(DeleteDirectoryRecursiveTool())
    registry.register(RunPytestTool())
    registry.register(RunPythonCompileTool())
    return registry
