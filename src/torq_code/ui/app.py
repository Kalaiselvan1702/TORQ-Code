"""FastAPI backend application for TORQ CODE Web Dashboard."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from torq_code.agent.controller import AgentController
from torq_code.agent.memory import ExecutionMode
from torq_code.config import ProviderName, Settings
from torq_code.gateway.model_gateway import ModelGateway
from torq_code.tools.registry import create_default_registry
from torq_code.workspace import get_workspace_tree, validate_workspace_access


class TaskRequest(BaseModel):
    task: str
    mode: ExecutionMode = ExecutionMode.AGENT
    offline: bool = False
    max_iterations: int = 10


def create_ui_app(workspace_root: str, settings: Optional[Settings] = None) -> FastAPI:
    """Factory creating the FastAPI Web Dashboard app."""
    app = FastAPI(title="TORQ CODE Dashboard", version="0.1.0")
    settings = settings or Settings()
    ws_root = str(Path(workspace_root).resolve())

    @app.get("/", response_class=HTMLResponse)
    async def get_index() -> str:
        """Serve the dashboard web UI."""
        html_file = Path(__file__).parent / "index.html"
        return html_file.read_text(encoding="utf-8") if html_file.exists() else "<h1>TORQ CODE</h1>"

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        """Return system and provider readiness."""
        live_settings = Settings()
        return {
            "workspace_root": ws_root,
            "providers": {
                "gemini": live_settings.is_provider_configured(ProviderName.GEMINI),
                "groq": live_settings.is_provider_configured(ProviderName.GROQ),
                "ollama": live_settings.is_provider_configured(ProviderName.OLLAMA),
            },
            "cloud_inference": live_settings.allow_cloud_inference,
            "cloud_code_context": live_settings.allow_cloud_code_context,
            "active_model": live_settings.ollama_model,
        }

    @app.get("/api/workspace")
    async def get_workspace_files() -> dict[str, Any]:
        """Return file list in workspace."""
        try:
            files = get_workspace_tree(ws_root, max_depth=4, max_entries=200)
            return {"files": files}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/file")
    async def get_file_content(path: str = Query(..., description="Relative file path")) -> dict[str, Any]:
        """Read a file's content safely."""
        try:
            resolved = validate_workspace_access(ws_root, path)
            if not resolved.is_file():
                raise HTTPException(status_code=404, detail="File not found")
            content = resolved.read_text(encoding="utf-8", errors="replace")
            return {"path": path, "content": content}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/task")
    async def execute_task(req: TaskRequest) -> dict[str, Any]:
        """Execute a task via the AgentController and return full report."""
        task_settings = Settings()
        if req.offline:
            task_settings.model_provider_order = [ProviderName.OLLAMA]

        gateway = ModelGateway(task_settings)
        registry = create_default_registry()

        controller = AgentController(
            settings=task_settings,
            gateway=gateway,
            registry=registry,
            # In Web UI mode, we auto-approve or can resolve approvals via API
            approval_callback=lambda op, details: True,
        )

        state = await controller.execute_task(
            task=req.task,
            workspace_root=ws_root,
            mode=req.mode,
            max_iterations=req.max_iterations,
        )

        # Save run state
        state.save_to_disk()

        return {
            "run_id": state.run_id,
            "mode": state.mode.value,
            "phase": state.phase.value,
            "active_provider": state.active_provider,
            "active_model": state.active_model,
            "final_report": state.final_report,
            "changed_files": [f.model_dump() for f in state.changed_files],
            "working_memory": state.working_memory.model_dump() if state.working_memory else None,
            "events": [ev.model_dump() for ev in state.events],
        }

    return app
