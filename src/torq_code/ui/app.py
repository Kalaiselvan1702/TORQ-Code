"""FastAPI backend application for TORQ CODE Web Dashboard."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from torq_code.agent.controller import AgentController
from torq_code.agent.memory import CommonKnowledgeBase, ExecutionMode, WorkingMemory
from torq_code.config import ProviderName, Settings
from torq_code.gateway.model_gateway import ModelGateway
from torq_code.tools.registry import create_default_registry
from torq_code.workspace import get_workspace_tree, validate_workspace_access

logger = logging.getLogger(__name__)


class AttachedFile(BaseModel):
    """File attachment passed from the chat interface."""

    name: str
    path: Optional[str] = None
    content: Optional[str] = None
    size: Optional[int] = None


class TaskRequest(BaseModel):
    """Task submission payload with session, mode, and attachments."""

    session_id: str = "col-1"
    task: str
    mode: ExecutionMode = ExecutionMode.AGENT
    offline: bool = False
    max_iterations: int = 10
    attached_files: list[AttachedFile] = Field(default_factory=list)


class KnowledgeEntryRequest(BaseModel):
    """Manual addition to common knowledge base."""

    fact: Optional[str] = None
    note: Optional[str] = None


class SessionCreateRequest(BaseModel):
    """Create a new chat column/thread."""

    session_id: str
    name: str
    mode: ExecutionMode = ExecutionMode.AGENT


def create_ui_app(workspace_root: str, settings: Optional[Settings] = None) -> FastAPI:
    """Factory creating the FastAPI Web Dashboard app."""
    app = FastAPI(title="TORQ CODE Dashboard", version="0.1.0")
    settings = settings or Settings()
    ws_root = str(Path(workspace_root).resolve())

    # Persistent Knowledge Base and Session Store
    torq_meta_dir = Path(ws_root) / ".torq"
    torq_meta_dir.mkdir(parents=True, exist_ok=True)
    kb_file = torq_meta_dir / "knowledge_base.json"

    # Initialize or load Common Knowledge Base
    if kb_file.exists():
        try:
            knowledge_base = CommonKnowledgeBase.model_validate_json(kb_file.read_text(encoding="utf-8"))
        except Exception:
            knowledge_base = CommonKnowledgeBase(project_name=Path(ws_root).name)
    else:
        knowledge_base = CommonKnowledgeBase(project_name=Path(ws_root).name)
        # Auto-seed basic workspace knowledge if README.md exists
        readme = Path(ws_root) / "README.md"
        if readme.exists():
            try:
                lines = readme.read_text(encoding="utf-8", errors="replace").splitlines()
                first_lines = [l.strip() for l in lines[:5] if l.strip() and not l.strip().startswith("#")]
                if first_lines:
                    knowledge_base.add_global_fact(f"Workspace context: {first_lines[0]}")
            except Exception:
                pass

    # Sessions Store: session_id -> {id, name, mode, working_memory, history}
    sessions_store: dict[str, dict[str, Any]] = {
        "col-1": {
            "id": "col-1",
            "name": "Main Column",
            "mode": ExecutionMode.AGENT.value,
            "working_memory": None,
            "history": [],
        }
    }

    def _save_knowledge_base() -> None:
        try:
            kb_file.write_text(knowledge_base.model_dump_json(indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning("Failed to persist knowledge base: %s", e)

    @app.get("/", response_class=HTMLResponse)
    async def get_index() -> str:
        """Serve the dashboard web UI."""
        html_file = Path(__file__).parent / "index.html"
        return html_file.read_text(encoding="utf-8") if html_file.exists() else "<h1>TORQ CODE</h1>"

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        """Return system, provider readiness, and knowledge base stats."""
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
            "knowledge_base": {
                "facts_count": len(knowledge_base.global_facts),
                "notes_count": len(knowledge_base.architecture_notes),
            },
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

    @app.get("/api/sessions")
    async def get_sessions() -> dict[str, Any]:
        """Return all active chat sessions and column configurations."""
        return {
            "sessions": [
                {
                    "id": sid,
                    "name": sdata["name"],
                    "mode": sdata["mode"],
                    "has_memory": sdata["working_memory"] is not None,
                }
                for sid, sdata in sessions_store.items()
            ]
        }

    @app.post("/api/sessions")
    async def create_session(req: SessionCreateRequest) -> dict[str, Any]:
        """Register a new chat column / session."""
        if req.session_id not in sessions_store:
            sessions_store[req.session_id] = {
                "id": req.session_id,
                "name": req.name,
                "mode": req.mode.value,
                "working_memory": None,
                "history": [],
            }
        return {"status": "created", "session": sessions_store[req.session_id]}

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        """Delete or reset a chat session."""
        if session_id in sessions_store and len(sessions_store) > 1:
            del sessions_store[session_id]
            return {"status": "deleted", "session_id": session_id}
        elif session_id in sessions_store:
            # Reset main session
            sessions_store[session_id]["working_memory"] = None
            sessions_store[session_id]["history"] = []
            return {"status": "reset", "session_id": session_id}
        raise HTTPException(status_code=404, detail="Session not found")

    @app.get("/api/knowledge")
    async def get_knowledge() -> dict[str, Any]:
        """Return the shared common knowledge base across all sessions."""
        return knowledge_base.model_dump()

    @app.post("/api/knowledge")
    async def add_knowledge(req: KnowledgeEntryRequest) -> dict[str, Any]:
        """Add a manual fact or architecture note to common knowledge base."""
        if req.fact:
            knowledge_base.add_global_fact(req.fact)
        if req.note:
            knowledge_base.add_architecture_note(req.note)
        _save_knowledge_base()
        return {"status": "updated", "knowledge_base": knowledge_base.model_dump()}

    @app.post("/api/task")
    async def execute_task(req: TaskRequest) -> dict[str, Any]:
        """Execute a task via AgentController, updating session memory & common knowledge base."""
        task_settings = Settings()
        if req.offline:
            task_settings.model_provider_order = [ProviderName.OLLAMA]

        # Ensure session exists in store
        if req.session_id not in sessions_store:
            sessions_store[req.session_id] = {
                "id": req.session_id,
                "name": f"Column {req.session_id}",
                "mode": req.mode.value,
                "working_memory": None,
                "history": [],
            }

        session = sessions_store[req.session_id]
        session["mode"] = req.mode.value

        # Format attachments if any
        full_task = req.task
        if req.attached_files:
            attachment_blocks = []
            for af in req.attached_files:
                file_text = af.content or ""
                # Truncate attached file text if excessively long
                if len(file_text) > 30000:
                    file_text = file_text[:30000] + "\n...[TRUNCATED]"
                attachment_blocks.append(
                    f"[ATTACHED FILE: {af.name} ({af.path or 'local upload'})]\n```\n{file_text}\n```"
                )
            full_task = "\n\n".join(attachment_blocks) + f"\n\nInstruction / Goal:\n{req.task}"

        # Retrieve existing session working memory if any
        initial_wm: Optional[WorkingMemory] = None
        if session["working_memory"]:
            try:
                initial_wm = WorkingMemory.model_validate(session["working_memory"])
            except Exception:
                initial_wm = None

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
            task=full_task,
            workspace_root=ws_root,
            mode=req.mode,
            max_iterations=req.max_iterations,
            initial_working_memory=initial_wm,
            knowledge_base=knowledge_base,
        )

        # Save run state to .torq/runs/
        state.save_to_disk()

        # Update session working memory
        if state.working_memory:
            session["working_memory"] = state.working_memory.model_dump()
            # Sync discoveries into the common knowledge base
            knowledge_base.sync_with_memory(state.working_memory)
            _save_knowledge_base()

        return {
            "run_id": state.run_id,
            "session_id": req.session_id,
            "mode": state.mode.value,
            "phase": state.phase.value,
            "active_provider": state.active_provider,
            "active_model": state.active_model,
            "final_report": state.final_report,
            "changed_files": [f.model_dump() for f in state.changed_files],
            "working_memory": state.working_memory.model_dump() if state.working_memory else None,
            "events": [ev.model_dump() for ev in state.events],
            "knowledge_base_summary": {
                "facts_count": len(knowledge_base.global_facts),
                "notes_count": len(knowledge_base.architecture_notes),
            },
        }

    return app
