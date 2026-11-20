"""FastAPI backend application for TORQ CODE Web Dashboard."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from torq_code.agent.checkpoint import RunCheckpointManager, is_resume_intent
from torq_code.agent.controller import AgentController
from torq_code.agent.events import RunEventBroadcaster
from torq_code.agent.memory import CommonKnowledgeBase, ExecutionMode, WorkingMemory
from torq_code.agent.state import EventType, RunPhase, RunState
from torq_code.config import ProviderName, Settings
from torq_code.execution.docker_manager import DockerHealthManager
from torq_code.execution.sandbox import DockerSandboxManager
from torq_code.gateway.model_gateway import ModelGateway
from torq_code.gateway.model_registry import ModelRegistry, ModelSpec
from torq_code.providers.ollama_runtime import OllamaRuntimeManager
from torq_code.tools.registry import create_default_registry
from torq_code.workspace import get_workspace_tree, resolve_safe_path, validate_workspace_access
from torq_code.workspace.snapshot import WorkspaceSnapshotManager
from torq_code.workspace.watcher import WorkspaceWatcher

logger = logging.getLogger(__name__)


class AttachedFile(BaseModel):
    """File attachment passed from the chat interface."""

    name: str
    path: Optional[str] = None
    content: Optional[str] = None
    size: Optional[int] = None


class TaskRequest(BaseModel):
    """Task submission payload with session, mode, and attachments."""

    run_id: Optional[str] = None
    session_id: str = "session-1"
    task: str
    mode: ExecutionMode = ExecutionMode.AGENT
    offline: bool = False
    preferred_provider: Optional[str] = None
    preferred_model: Optional[str] = None
    preferred_model_key: Optional[str] = None
    max_iterations: int = 15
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


class WorkspaceSwitchRequest(BaseModel):
    """Request to change active workspace directory."""

    path: str


class BranchSwitchRequest(BaseModel):
    """Request to change active Git branch."""

    branch: str


class ModelSelectRequest(BaseModel):
    """Request to change active primary model provider and specific model."""

    provider: str
    model_id: Optional[str] = None
    model_key: Optional[str] = None


class FileCreateRequest(BaseModel):
    """Request to create a new file."""

    path: str
    content: str = ""


class DirectoryCreateRequest(BaseModel):
    """Request to create a new directory."""

    path: str


class FileRenameRequest(BaseModel):
    """Request to rename a file or directory."""

    source: str
    target: str


class FileSaveRequest(BaseModel):
    """Request to save edited file content."""

    path: str
    content: str


class ProjectAddRequest(BaseModel):
    """Request to add a project path."""

    path: str


class ProjectCreateRequest(BaseModel):
    """Request to create a new project directory."""

    parent_dir: str
    project_name: str
    set_active: bool = True


class ProjectRemoveRequest(BaseModel):
    """Request to remove a project from recent list."""

    path: str


class OfflineToggleRequest(BaseModel):
    """Request to toggle offline only mode."""

    offline_only: bool


class PrivacyUpdateRequest(BaseModel):
    """Request to update privacy consent settings."""

    allow_cloud_inference: Optional[bool] = None
    allow_cloud_code_context: Optional[bool] = None


def _get_projects_file() -> Path:
    """Return persistent projects registry JSON path."""
    config_dir = Path.home() / ".torq"
    config_dir.mkdir(parents=True, exist_ok=True)
    return config_dir / "projects.json"


def _load_persisted_projects(initial_ws: str) -> list[str]:
    """Load persistent project list from disk, preserving existing folders."""
    initial_res = str(Path(initial_ws).resolve())
    try:
        f = _get_projects_file()
        if f.exists():
            data = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(data, list):
                valid = [p for p in data if isinstance(p, str) and Path(p).exists() and Path(p).is_dir()]
                if initial_res not in valid and Path(initial_res).exists() and Path(initial_res).is_dir():
                    valid.insert(0, initial_res)
                if valid:
                    return valid
    except Exception as e:
        logger.warning("Could not load persisted projects: %s", e)
    return [initial_res]


def _save_persisted_projects(projects: list[str]) -> None:
    """Save persistent project list to disk."""
    try:
        f = _get_projects_file()
        f.write_text(json.dumps(projects, indent=2), encoding="utf-8")
    except Exception as e:
        logger.warning("Could not persist projects: %s", e)


def _pick_directory_native(initial_dir: Optional[str] = None) -> Optional[str]:
    """Launch native OS directory picker dialog using Tkinter."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        folder = filedialog.askdirectory(
            initialdir=initial_dir or str(Path.cwd()),
            title="TORQ CODE — Select Project Folder"
        )
        root.destroy()
        return str(Path(folder).resolve()) if folder else None
    except Exception as e:
        logger.warning("Native directory picker failed: %s", e)
        return None


def _get_git_info(workspace_dir: str) -> dict[str, Any]:
    """Retrieve current branch and available local branches safely."""
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=workspace_dir,
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        ).strip()
        branches_raw = subprocess.check_output(
            ["git", "branch", "--list", "--format=%(refname:short)"],
            cwd=workspace_dir,
            text=True,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        ).split()
        return {
            "is_git": True,
            "branch": branch,
            "branches": branches_raw or [branch],
        }
    except Exception:
        return {
            "is_git": False,
            "branch": "local",
            "branches": ["local"],
        }


def create_ui_app(workspace_root: str, settings: Optional[Settings] = None) -> FastAPI:
    """Factory creating the FastAPI Web Dashboard app."""
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Asynchronously verify or launch Ollama background service without blocking startup
        try:
            asyncio.create_task(OllamaRuntimeManager.get_instance().ensure_running(timeout=4.0))
        except Exception as e:
            logger.warning("Ollama background launch task error: %s", e)

        # Asynchronously verify Docker health and auto-detect context non-blocking
        try:
            asyncio.create_task(DockerHealthManager.get_instance().check_health(force_refresh=True))
        except Exception as e:
            logger.warning("Docker health startup check error: %s", e)

        # Start real-time filesystem watcher for active workspace
        try:
            WorkspaceWatcher.get_instance().start(state_store["ws_root"])
        except Exception as e:
            logger.warning("Failed to start initial workspace watcher: %s", e)

        yield

        # Cleanup watcher on shutdown
        try:
            WorkspaceWatcher.get_instance().stop()
        except Exception:
            pass

        # Cleanup background Ollama process if started by TORQ
        try:
            OllamaRuntimeManager.get_instance().stop_background_process()
        except Exception:
            pass

    app = FastAPI(title="TORQ CODE Dashboard", version="0.1.0", lifespan=lifespan)
    settings = settings or Settings()
    
    initial_ws_resolved = str(Path(workspace_root).resolve())
    persisted_projects = _load_persisted_projects(initial_ws_resolved)

    # Mutable state for active workspace, provider preference, and execution tracking
    state_store = {
        "ws_root": initial_ws_resolved,
        "recent_workspaces": persisted_projects,
        "preferred_provider": None,
        "offline_only": False,
        "allow_cloud_inference": settings.allow_cloud_inference,
        "allow_cloud_code_context": settings.allow_cloud_code_context,
        "active_run_id": None,
    }

    # Active running tasks registry for instant cancellation
    active_runs: dict[str, dict[str, Any]] = {}

    # Real-time workspace filesystem subscriber queues
    workspace_subscribers: list[asyncio.Queue] = []

    def _on_fs_change(event_data: dict[str, Any]) -> None:
        for q in list(workspace_subscribers):
            try:
                q.put_nowait(event_data)
            except Exception:
                pass

    WorkspaceWatcher.get_instance().add_listener(_on_fs_change)

    # Initialize Knowledge Base
    def _get_knowledge_base() -> CommonKnowledgeBase:
        torq_meta_dir = Path(state_store["ws_root"]) / ".torq"
        torq_meta_dir.mkdir(parents=True, exist_ok=True)
        kb_file = torq_meta_dir / "knowledge_base.json"
        if kb_file.exists():
            try:
                return CommonKnowledgeBase.model_validate_json(kb_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        kb = CommonKnowledgeBase(project_name=Path(state_store["ws_root"]).name)
        readme = Path(state_store["ws_root"]) / "README.md"
        if readme.exists():
            try:
                lines = readme.read_text(encoding="utf-8", errors="replace").splitlines()
                first_lines = [l.strip() for l in lines[:5] if l.strip() and not l.strip().startswith("#")]
                if first_lines:
                    kb.add_global_fact(f"Workspace context: {first_lines[0]}")
            except Exception:
                pass
        return kb

    def _save_knowledge_base(kb: CommonKnowledgeBase) -> None:
        try:
            torq_meta_dir = Path(state_store["ws_root"]) / ".torq"
            torq_meta_dir.mkdir(parents=True, exist_ok=True)
            kb_file = torq_meta_dir / "knowledge_base.json"
            kb_file.write_text(kb.model_dump_json(indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning("Failed to persist knowledge base: %s", e)

    # Sessions Store: session_id -> {id, name, mode, working_memory, history}
    sessions_store: dict[str, dict[str, Any]] = {
        "session-1": {
            "id": "session-1",
            "name": "Session 1",
            "mode": ExecutionMode.AGENT.value,
            "working_memory": None,
            "history": [],
        }
    }

    @app.get("/", response_class=HTMLResponse)
    async def get_index() -> str:
        """Serve the dashboard web UI."""
        html_file = Path(__file__).parent / "index.html"
        return html_file.read_text(encoding="utf-8") if html_file.exists() else "<h1>TORQ CODE</h1>"

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        """Return system readiness, provider availability, git info, and sandbox health."""
        live_settings = Settings()
        kb = _get_knowledge_base()
        git_info = _get_git_info(state_store["ws_root"])
        docker_mgr = DockerHealthManager.get_instance()
        docker_status = await docker_mgr.check_health()

        # Check Ollama actual reachability & installed models using runtime manager
        ollama_mgr = OllamaRuntimeManager.get_instance()
        ollama_reachable = await ollama_mgr.is_server_reachable()
        ollama_installed_models: list[str] = []
        ollama_has_model = False

        if ollama_reachable:
            installed = await ollama_mgr.get_installed_models()
            ollama_installed_models = [str(m) for m in installed]
            ollama_has_model = ollama_mgr.is_model_installed_in_list(live_settings.ollama_model, installed)

        gemini_configured = live_settings.is_provider_configured(ProviderName.GEMINI)
        groq_configured = live_settings.is_provider_configured(ProviderName.GROQ)

        # Determine effective active provider
        if state_store.get("offline_only"):
            active_prov = "ollama"
        elif state_store.get("preferred_provider"):
            active_prov = state_store["preferred_provider"]
        elif gemini_configured:
            active_prov = "gemini"
        elif groq_configured:
            active_prov = "groq"
        else:
            active_prov = "ollama"

        return {
            "workspace_root": state_store["ws_root"],
            "workspace_name": Path(state_store["ws_root"]).name,
            "recent_workspaces": state_store["recent_workspaces"],
            "git": git_info,
            "offline_only": state_store.get("offline_only", False),
            "active_run_id": state_store.get("active_run_id"),
            "is_executing": state_store.get("active_run_id") is not None,
            "providers": {
                "gemini": gemini_configured,
                "groq": groq_configured,
                "ollama": ollama_reachable,
            },
            "provider_details": {
                "gemini": {
                    "configured": gemini_configured,
                    "status": "configured" if gemini_configured else "not_configured",
                    "model": live_settings.gemini_model,
                },
                "groq": {
                    "configured": groq_configured,
                    "status": "configured" if groq_configured else "not_configured",
                    "model": live_settings.groq_model,
                },
                "ollama": {
                    "configured": True,
                    "reachable": ollama_reachable,
                    "model_available": ollama_has_model,
                    "status": "operational" if ollama_has_model else ("reachable" if ollama_reachable else "offline"),
                    "model": live_settings.ollama_model,
                    "installed_models": ollama_installed_models,
                    "executable_found": ollama_mgr.find_ollama_executable() is not None,
                    "url": live_settings.ollama_base_url,
                },
            },
            "active_provider": active_prov,
            "cloud_inference": state_store.get("allow_cloud_inference", live_settings.allow_cloud_inference),
            "cloud_code_context": state_store.get("allow_cloud_code_context", live_settings.allow_cloud_code_context),
            "active_model": state_store.get("preferred_model") or (
                live_settings.ollama_model if active_prov == "ollama" else (
                    live_settings.gemini_model if active_prov == "gemini" else live_settings.groq_model
                )
            ),
            "preferred_provider": state_store.get("preferred_provider"),
            "preferred_model": state_store.get("preferred_model"),
            "preferred_model_key": state_store.get("preferred_model_key"),
            "docker_sandbox": docker_status,
            "knowledge_base": {
                "facts_count": len(kb.global_facts),
                "notes_count": len(kb.architecture_notes),
            },
        }

    @app.get("/api/docker/status")
    async def get_docker_status_endpoint() -> dict[str, Any]:
        """Return detailed Docker engine and sandbox image readiness status."""
        docker_mgr = DockerHealthManager.get_instance()
        return await docker_mgr.check_health(force_refresh=True)

    @app.post("/api/docker/start")
    async def start_docker_desktop_endpoint() -> dict[str, Any]:
        """Trigger background startup of Docker Desktop if installed but stopped."""
        docker_mgr = DockerHealthManager.get_instance()
        started = await docker_mgr.try_start_docker_desktop()
        status = await docker_mgr.check_health(force_refresh=True)
        return {"success": started, "status": status}

    @app.post("/api/docker/verify")
    async def verify_docker_sandbox_endpoint() -> dict[str, Any]:
        """Run harmless non-destructive verification probe inside sandbox."""
        docker_mgr = DockerHealthManager.get_instance()
        ok, msg = await docker_mgr.run_harmless_verification_job()
        return {"success": ok, "message": msg}

    @app.post("/api/workspace/pick-folder")
    async def pick_folder_endpoint() -> dict[str, Any]:
        """Invoke native OS directory picker dialog asynchronously."""
        try:
            folder = await asyncio.to_thread(_pick_directory_native, state_store.get("ws_root"))
            if folder:
                p = Path(folder).resolve()
                if p.exists() and p.is_dir():
                    return {"canceled": False, "path": str(p), "name": p.name}
            return {"canceled": True, "path": None}
        except Exception as e:
            return {"canceled": True, "error": str(e)}

    @app.get("/api/projects")
    async def get_projects() -> dict[str, Any]:
        """Return list of registered/recent projects with active status and git info."""
        active_ws = state_store["ws_root"]
        projects = []
        for p in state_store["recent_workspaces"]:
            p_path = Path(p)
            git_info = _get_git_info(p) if p_path.exists() and p_path.is_dir() else {"is_git": False, "branch": "local"}
            projects.append({
                "name": p_path.name,
                "path": str(p),
                "is_active": str(p) == active_ws,
                "git_branch": git_info.get("branch", "local"),
                "exists": p_path.exists() and p_path.is_dir(),
            })
        return {
            "projects": projects,
            "active_project": Path(active_ws).name,
            "active_workspace": active_ws,
        }

    @app.post("/api/projects/add")
    async def add_project(req: ProjectAddRequest) -> dict[str, Any]:
        """Add a project folder and switch to it."""
        target = Path(req.path).resolve()
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Directory '{req.path}' does not exist.")

        target_str = str(target)
        if target_str not in state_store["recent_workspaces"]:
            state_store["recent_workspaces"].insert(0, target_str)
        else:
            state_store["recent_workspaces"].remove(target_str)
            state_store["recent_workspaces"].insert(0, target_str)

        _save_persisted_projects(state_store["recent_workspaces"])
        state_store["ws_root"] = target_str
        return {
            "status": "added",
            "active_project": target.name,
            "active_workspace": target_str,
            "git": _get_git_info(target_str),
        }

    @app.post("/api/projects/create")
    async def create_project_endpoint(req: ProjectCreateRequest) -> dict[str, Any]:
        """Create a new project directory under parent_dir and register as active workspace."""
        parent = Path(req.parent_dir).resolve()
        if not parent.exists() or not parent.is_dir():
            raise HTTPException(status_code=400, detail=f"Parent directory '{req.parent_dir}' does not exist.")

        clean_name = req.project_name.strip()
        if not clean_name or any(c in clean_name for c in '<>:"/\\|?*') or '..' in clean_name:
            raise HTTPException(status_code=400, detail="Invalid project name. Avoid special characters and path traversal.")

        target = (parent / clean_name).resolve()
        try:
            target.mkdir(parents=True, exist_ok=True)
            readme = target / "README.md"
            if not readme.exists():
                readme.write_text(f"# {clean_name}\n\nProject initialized with TORQ CODE.\n", encoding="utf-8")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to create directory: {e}")

        target_str = str(target)
        if target_str not in state_store["recent_workspaces"]:
            state_store["recent_workspaces"].insert(0, target_str)
        else:
            state_store["recent_workspaces"].remove(target_str)
            state_store["recent_workspaces"].insert(0, target_str)

        _save_persisted_projects(state_store["recent_workspaces"])

        if req.set_active:
            state_store["ws_root"] = target_str
            WorkspaceWatcher.get_instance().switch_workspace(target_str)
            _on_fs_change({"event": "workspace_switched", "workspace_root": target_str})
            sessions_store.clear()
            sessions_store["session-1"] = {
                "id": "session-1",
                "name": "Session 1",
                "mode": ExecutionMode.AGENT.value,
                "working_memory": None,
                "history": [],
            }

        return {
            "status": "created",
            "project": {
                "name": target.name,
                "path": target_str,
                "git_branch": _get_git_info(target_str)["branch"],
                "is_active": req.set_active,
            },
            "active_workspace": state_store["ws_root"],
        }

    @app.delete("/api/projects")
    async def remove_project(req: ProjectRemoveRequest) -> dict[str, Any]:
        """Remove a project from recent list without deleting any files on disk."""
        target_str = str(Path(req.path).resolve())
        if target_str in state_store["recent_workspaces"]:
            if len(state_store["recent_workspaces"]) > 1:
                state_store["recent_workspaces"].remove(target_str)
                if state_store["ws_root"] == target_str:
                    state_store["ws_root"] = state_store["recent_workspaces"][0]
                _save_persisted_projects(state_store["recent_workspaces"])
                return {"status": "removed", "active_workspace": state_store["ws_root"]}
            else:
                return {"status": "ignored", "message": "Cannot remove the only registered project."}
        raise HTTPException(status_code=404, detail="Project not in recent list.")

    @app.post("/api/settings/offline")
    async def toggle_offline_endpoint(req: OfflineToggleRequest) -> dict[str, Any]:
        """Toggle offline only mode with deliberate confirmation and Ollama auto-startup."""
        is_active = state_store.get("active_run_id") is not None
        live_settings = Settings()
        ollama_mgr = OllamaRuntimeManager.get_instance()

        if req.offline_only:
            # If Ollama is not yet reachable, try auto-starting it in background and wait briefly
            if not await ollama_mgr.is_server_reachable():
                await ollama_mgr.ensure_running(timeout=3.0)

        ollama_reachable = await ollama_mgr.is_server_reachable()
        ollama_has_model = False
        if ollama_reachable:
            installed = await ollama_mgr.get_installed_models()
            ollama_has_model = ollama_mgr.is_model_installed_in_list(live_settings.ollama_model, installed)

        state_store["offline_only"] = req.offline_only
        if req.offline_only:
            state_store["preferred_provider"] = "ollama"
        else:
            state_store["preferred_provider"] = None

        msg = "Offline mode takes effect on subsequent runs." if is_active else (
            "Offline mode enabled." if req.offline_only else "Offline mode disabled."
        )
        resp_data: dict[str, Any] = {
            "status": "ok" if (not req.offline_only or ollama_reachable) else "warning",
            "offline_only": state_store["offline_only"],
            "ollama_available": ollama_reachable,
            "ollama_operational": ollama_reachable and ollama_has_model,
            "active_run_pending": is_active,
            "message": msg,
        }
        if req.offline_only and not ollama_reachable:
            resp_data["warning"] = "Cannot connect to Ollama at http://localhost:11434. Please ensure Ollama is installed."

        return resp_data

    @app.post("/api/settings/privacy")
    async def update_privacy_endpoint(req: PrivacyUpdateRequest) -> dict[str, Any]:
        """Update cloud inference and code-context consent settings."""
        if req.allow_cloud_inference is not None:
            state_store["allow_cloud_inference"] = req.allow_cloud_inference
        if req.allow_cloud_code_context is not None:
            state_store["allow_cloud_code_context"] = req.allow_cloud_code_context
        return {
            "status": "ok",
            "allow_cloud_inference": state_store["allow_cloud_inference"],
            "allow_cloud_code_context": state_store["allow_cloud_code_context"],
        }

    @app.get("/api/workspace")
    async def get_workspace_files() -> dict[str, Any]:
        """Return file list in workspace with pending snapshot overlays."""
        try:
            ws_root = state_store["ws_root"]
            files = get_workspace_tree(ws_root, max_depth=4, max_entries=200)

            # Check for active or paused snapshot changes
            active_run = state_store.get("active_run_id") or state_store.get("last_paused_run_id")
            pending_changes: list[dict[str, Any]] = []
            if active_run and WorkspaceSnapshotManager.snapshot_exists(active_run, ws_root):
                pending_changes = WorkspaceSnapshotManager.get_pending_changes(active_run, ws_root)

            return {
                "files": files,
                "workspace_root": ws_root,
                "active_run_id": active_run,
                "pending_changes": pending_changes,
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/workspace/stream")
    async def stream_workspace_events():
        """SSE endpoint streaming real-time workspace filesystem updates."""
        queue: asyncio.Queue = asyncio.Queue()
        workspace_subscribers.append(queue)

        async def event_generator():
            try:
                # Initial handshake event
                yield f"data: {json.dumps({'event': 'connected', 'workspace_root': state_store['ws_root']})}\n\n"
                while True:
                    ev = await queue.get()
                    yield f"data: {json.dumps(ev)}\n\n"
            except asyncio.CancelledError:
                pass
            finally:
                if queue in workspace_subscribers:
                    workspace_subscribers.remove(queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/workspace/switch")
    async def switch_workspace(req: WorkspaceSwitchRequest) -> dict[str, Any]:
        """Switch active workspace directory."""
        target = Path(req.path).resolve()
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Directory '{req.path}' does not exist.")
        
        state_store["ws_root"] = str(target)
        WorkspaceWatcher.get_instance().switch_workspace(str(target))
        _on_fs_change({"event": "workspace_switched", "workspace_root": str(target)})
        if str(target) not in state_store["recent_workspaces"]:
            state_store["recent_workspaces"].insert(0, str(target))
            state_store["recent_workspaces"] = state_store["recent_workspaces"][:10]
        else:
            state_store["recent_workspaces"].remove(str(target))
            state_store["recent_workspaces"].insert(0, str(target))
        _save_persisted_projects(state_store["recent_workspaces"])

        # Reset session store for new workspace
        sessions_store.clear()
        sessions_store["session-1"] = {
            "id": "session-1",
            "name": "Session 1",
            "mode": ExecutionMode.AGENT.value,
            "working_memory": None,
            "history": [],
        }

        return {
            "status": "switched",
            "workspace_root": state_store["ws_root"],
            "workspace_name": target.name,
            "git": _get_git_info(state_store["ws_root"]),
        }

    @app.post("/api/branch/switch")
    async def switch_branch(req: BranchSwitchRequest) -> dict[str, Any]:
        """Switch Git branch in active workspace."""
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            out = subprocess.check_output(
                ["git", "checkout", req.branch],
                cwd=state_store["ws_root"],
                text=True,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
            return {"status": "success", "branch": req.branch, "output": out.strip()}
        except subprocess.CalledProcessError as e:
            raise HTTPException(status_code=400, detail=f"Git checkout failed: {e.output.strip()}")

    @app.get("/api/models")
    async def get_models() -> dict[str, Any]:
        """Return all supported models, availability, and active cascade preference."""
        live_settings = settings
        ollama_mgr = OllamaRuntimeManager.get_instance()
        ollama_reachable = await ollama_mgr.is_server_reachable()
        installed = await ollama_mgr.get_installed_models() if ollama_reachable else []
        installed_names = [str(m) for m in installed]

        specs = ModelRegistry.get_all_models(live_settings)
        models = [
            spec.to_safe_dict(
                live_settings,
                ollama_reachable=ollama_reachable,
                installed_ollama_models=installed_names,
            )
            for spec in specs
        ]

        return {
            "models": models,
            "preferred_provider": state_store.get("preferred_provider"),
            "preferred_model": state_store.get("preferred_model"),
            "preferred_model_key": state_store.get("preferred_model_key"),
            "cloud_inference_allowed": live_settings.allow_cloud_inference,
            "installed_ollama_models": installed_names,
        }

    @app.post("/api/models/select")
    async def select_model(req: ModelSelectRequest) -> dict[str, Any]:
        """Select preferred primary provider and model for subsequent requests."""
        if req.provider not in ("gemini", "groq", "ollama"):
            raise HTTPException(status_code=400, detail=f"Invalid provider: {req.provider}")
        state_store["preferred_provider"] = req.provider
        if req.model_id:
            state_store["preferred_model"] = req.model_id
        if req.model_key:
            state_store["preferred_model_key"] = req.model_key
        return {
            "status": "selected",
            "preferred_provider": req.provider,
            "preferred_model": state_store.get("preferred_model"),
            "preferred_model_key": state_store.get("preferred_model_key"),
        }

    @app.get("/api/file")
    async def get_file_content(
        path: str = Query(..., description="Relative file path"),
        run_id: Optional[str] = Query(None, description="Optional run ID to inspect snapshot content"),
    ) -> dict[str, Any]:
        """Read a file's content safely, checking active snapshot overlay if pending."""
        try:
            ws_root = state_store["ws_root"]
            target_run = run_id or state_store.get("active_run_id") or state_store.get("last_paused_run_id")

            # Check snapshot overlay first
            if target_run and WorkspaceSnapshotManager.snapshot_exists(target_run, ws_root):
                snap_content = WorkspaceSnapshotManager.get_snapshot_file_content(target_run, ws_root, path)
                if snap_content is not None:
                    return {"path": path, "content": snap_content, "is_pending": True, "run_id": target_run}

            resolved = validate_workspace_access(ws_root, path)
            if not resolved.is_file():
                raise HTTPException(status_code=404, detail="File not found")
            content = resolved.read_text(encoding="utf-8", errors="replace")
            return {"path": path, "content": content, "is_pending": False}
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/file/create")
    async def create_file_endpoint(req: FileCreateRequest) -> dict[str, Any]:
        """Create a new file in workspace."""
        try:
            target = resolve_safe_path(state_store["ws_root"], req.path)
            if target.exists():
                raise HTTPException(status_code=400, detail=f"File '{req.path}' already exists.")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(req.content, encoding="utf-8")
            _on_fs_change({"event": "fs_changed", "path": req.path})
            return {"status": "created", "path": req.path}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/directory/create")
    async def create_directory_endpoint(req: DirectoryCreateRequest) -> dict[str, Any]:
        """Create a new directory in workspace."""
        try:
            target = resolve_safe_path(state_store["ws_root"], req.path)
            target.mkdir(parents=True, exist_ok=True)
            _on_fs_change({"event": "fs_changed", "path": req.path})
            return {"status": "created", "path": req.path}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/file/rename")
    async def rename_file_endpoint(req: FileRenameRequest) -> dict[str, Any]:
        """Rename or move a file or directory within workspace."""
        try:
            src = validate_workspace_access(state_store["ws_root"], req.source)
            dst = resolve_safe_path(state_store["ws_root"], req.target)
            if not src.exists():
                raise HTTPException(status_code=404, detail=f"Source '{req.source}' not found.")
            if dst.exists():
                raise HTTPException(status_code=400, detail=f"Target '{req.target}' already exists.")
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
            _on_fs_change({"event": "fs_changed", "source": req.source, "target": req.target})
            return {"status": "renamed", "source": req.source, "target": req.target}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.delete("/api/file")
    async def delete_file_endpoint(path: str = Query(..., description="Relative path to delete")) -> dict[str, Any]:
        """Delete a file or directory safely in workspace."""
        if not path or path in (".", "/", "\\"):
            raise HTTPException(status_code=400, detail="Cannot delete workspace root.")
        
        # Protect metadata and environment directories
        norm = path.strip().replace("\\", "/").strip("/")
        parts = norm.split("/")
        if any(p in {".torq", ".git", ".venv", ".env"} for p in parts):
            raise HTTPException(status_code=400, detail=f"Cannot delete protected path '{path}'.")

        try:
            import shutil
            import stat

            def _handle_remove_readonly(func, p, exc_info):
                try:
                    os.chmod(p, stat.S_IWRITE)
                    func(p)
                except Exception:
                    pass

            target = validate_workspace_access(state_store["ws_root"], path)
            if not target.exists():
                raise HTTPException(status_code=404, detail="Path not found.")
            if target.is_dir():
                shutil.rmtree(target, onerror=_handle_remove_readonly)
            else:
                try:
                    target.unlink()
                except PermissionError:
                    os.chmod(target, stat.S_IWRITE)
                    target.unlink()
            _on_fs_change({"event": "fs_changed", "path": path})
            return {"status": "deleted", "path": path}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/file/save")
    async def save_file_endpoint(req: FileSaveRequest) -> dict[str, Any]:
        """Save updated file content."""
        try:
            target = validate_workspace_access(state_store["ws_root"], req.path)
            target.write_text(req.content, encoding="utf-8")
            _on_fs_change({"event": "fs_changed", "path": req.path})
            return {"status": "saved", "path": req.path}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/api/search")
    async def search_endpoint(q: str = Query(..., description="Search query string")) -> dict[str, Any]:
        """Search file names and code content within workspace."""
        import fnmatch
        import os
        from torq_code.workspace import is_excluded_dir, is_secret_path
        ws_root = Path(state_store["ws_root"])
        file_matches = []
        code_matches = []
        q_lower = q.lower()

        for root_dir, dirs, files in os.walk(ws_root):
            dirs[:] = [d for d in dirs if not is_excluded_dir(d)]
            for filename in files:
                filepath = Path(root_dir) / filename
                if is_secret_path(filepath):
                    continue
                try:
                    rel = str(filepath.relative_to(ws_root)).replace("\\", "/")
                    if q_lower in filename.lower() or fnmatch.fnmatch(filename.lower(), f"*{q_lower}*"):
                        file_matches.append(rel)

                    content = filepath.read_text(encoding="utf-8", errors="replace")
                    for line_num, line in enumerate(content.splitlines(), 1):
                        if q_lower in line.lower():
                            code_matches.append({
                                "file": rel,
                                "line": line_num,
                                "text": line.strip()[:160]
                            })
                            if len(code_matches) >= 30:
                                break
                except Exception:
                    continue
                if len(file_matches) >= 20 and len(code_matches) >= 30:
                    break
            if len(file_matches) >= 20 and len(code_matches) >= 30:
                break

        return {
            "query": q,
            "files": file_matches[:20],
            "code_matches": code_matches[:30],
        }

    @app.get("/api/sessions")
    async def get_sessions() -> dict[str, Any]:
        """Return all active chat sessions."""
        return {
            "sessions": [
                {
                    "id": sid,
                    "name": sdata["name"],
                    "mode": sdata["mode"],
                    "has_memory": sdata["working_memory"] is not None,
                    "message_count": len(sdata["history"]),
                }
                for sid, sdata in sessions_store.items()
            ]
        }

    @app.get("/api/sessions/{session_id}")
    async def get_session_details(session_id: str) -> dict[str, Any]:
        """Return full session history and working memory."""
        if session_id not in sessions_store:
            raise HTTPException(status_code=404, detail="Session not found")
        return sessions_store[session_id]

    @app.post("/api/sessions")
    async def create_session(req: SessionCreateRequest) -> dict[str, Any]:
        """Register a new chat session."""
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
            sessions_store[session_id]["working_memory"] = None
            sessions_store[session_id]["history"] = []
            return {"status": "reset", "session_id": session_id}
        raise HTTPException(status_code=404, detail="Session not found")

    @app.get("/api/knowledge")
    async def get_knowledge() -> dict[str, Any]:
        """Return the shared common knowledge base across all sessions."""
        kb = _get_knowledge_base()
        return kb.model_dump()

    @app.post("/api/knowledge")
    async def add_knowledge(req: KnowledgeEntryRequest) -> dict[str, Any]:
        """Add a manual fact or architecture note to common knowledge base."""
        kb = _get_knowledge_base()
        if req.fact:
            kb.add_global_fact(req.fact)
        if req.note:
            kb.add_architecture_note(req.note)
        _save_knowledge_base(kb)
        return {"status": "updated", "knowledge_base": kb.model_dump()}

    @app.post("/api/task")
    async def execute_task(req: TaskRequest) -> dict[str, Any]:
        """Execute a task via AgentController, updating session memory & common knowledge base."""
        task_settings = Settings()

        # Ensure session exists in store immediately
        if req.session_id not in sessions_store:
            sessions_store[req.session_id] = {
                "id": req.session_id,
                "name": f"Session {len(sessions_store) + 1}",
                "mode": req.mode.value,
                "working_memory": None,
                "history": [],
                "task_history": [],
            }

        session = sessions_store[req.session_id]
        session["mode"] = req.mode.value
        kb = _get_knowledge_base()

        def _clean_model_id(val: Optional[str]) -> Optional[str]:
            if not val:
                return None
            val = val.strip()
            if "(" in val and ")" in val:
                inner = val.split("(", 1)[1].rsplit(")", 1)[0].strip()
                if inner:
                    return inner
            return val

        # Configure model and provider preferences via Centralized Model Registry
        candidate_model = req.preferred_model or state_store.get("preferred_model")
        candidate_key = getattr(req, "preferred_model_key", None) or state_store.get("preferred_model_key")
        candidate_prov = req.preferred_provider or state_store.get("preferred_provider")

        spec = ModelRegistry.resolve_model(candidate_key or candidate_model)
        if spec:
            resolved_provider = spec.provider
            resolved_model = spec.model_id
            if resolved_provider == "groq":
                task_settings.groq_model = resolved_model
            elif resolved_provider == "gemini":
                task_settings.gemini_model = resolved_model
            elif resolved_provider == "ollama":
                task_settings.ollama_model = resolved_model
        else:
            clean_model = _clean_model_id(candidate_model)
            if clean_model:
                model_lower = clean_model.lower()
                if "qwen3.8" in model_lower or "qwen/qwen3.8" in model_lower:
                    task_settings.groq_model = "qwen/qwen3.8-27b"
                    resolved_provider = "groq"
                    resolved_model = "qwen/qwen3.8-27b"
                elif "gpt-oss" in model_lower or "120b" in model_lower:
                    task_settings.groq_model = "openai/gpt-oss-120b"
                    resolved_provider = "groq"
                    resolved_model = "openai/gpt-oss-120b"
                elif "gemini" in model_lower:
                    task_settings.gemini_model = clean_model
                    resolved_provider = "gemini"
                    resolved_model = clean_model
                elif "ollama" in model_lower or ":" in clean_model:
                    task_settings.ollama_model = clean_model
                    resolved_provider = "ollama"
                    resolved_model = clean_model
                else:
                    resolved_provider = candidate_prov or "gemini"
                    resolved_model = clean_model
            elif candidate_prov:
                resolved_provider = candidate_prov
                if candidate_prov == "groq":
                    resolved_model = task_settings.groq_model
                elif candidate_prov == "gemini":
                    resolved_model = task_settings.gemini_model
                else:
                    resolved_model = task_settings.ollama_model
            else:
                resolved_provider = (
                    task_settings.model_provider_order[0].value
                    if isinstance(task_settings.model_provider_order, list) and task_settings.model_provider_order
                    else "gemini"
                )
                resolved_model = (
                    task_settings.groq_model
                    if resolved_provider == "groq"
                    else (task_settings.gemini_model if resolved_provider == "gemini" else task_settings.ollama_model)
                )

        if req.offline or state_store.get("offline_only"):
            task_settings.model_provider_order = [ProviderName.OLLAMA]
            resolved_provider = "ollama"
            resolved_model = task_settings.ollama_model
        elif resolved_provider:
            pref = ProviderName(resolved_provider)
            order = [pref] + [p for p in [ProviderName.GEMINI, ProviderName.GROQ, ProviderName.OLLAMA] if p != pref]
            task_settings.model_provider_order = order
        elif state_store.get("preferred_provider"):
            pref = ProviderName(state_store["preferred_provider"])
            order = [pref] + [p for p in [ProviderName.GEMINI, ProviderName.GROQ, ProviderName.OLLAMA] if p != pref]
            task_settings.model_provider_order = order

        # Sync privacy settings
        task_settings.allow_cloud_inference = state_store.get("allow_cloud_inference", True)
        task_settings.allow_cloud_code_context = state_store.get("allow_cloud_code_context", True)

        # Check for natural language resume intent
        resumed_cp = None
        run_id: Optional[str] = None
        if is_resume_intent(req.task):
            resumed_cp = RunCheckpointManager.get_latest_paused_checkpoint(state_store["ws_root"], req.session_id)
            if not resumed_cp:
                empty_resp = {
                    "run_id": f"run-{uuid.uuid4().hex[:8]}",
                    "session_id": req.session_id,
                    "mode": req.mode.value,
                    "phase": "completed",
                    "final_report": "There is no paused task in this session to resume. Please provide a new task to execute.",
                    "changed_files": [],
                    "working_memory": session.get("working_memory"),
                    "events": [],
                    "knowledge_base_summary": {
                        "facts_count": len(kb.global_facts),
                        "notes_count": len(kb.architecture_notes),
                    },
                }
                session["history"].append({"user": req.task, "agent": empty_resp})
                return empty_resp
            run_id = resumed_cp.run_id

        run_id = run_id or req.run_id or f"run-{uuid.uuid4().hex[:8]}"
        cancellation_token = asyncio.Event()
        cancellation_token.action_type = "pause"
        current_async_task = asyncio.current_task()

        active_runs[run_id] = {
            "run_id": run_id,
            "session_id": req.session_id,
            "cancellation_token": cancellation_token,
            "asyncio_task": current_async_task,
            "status": "running",
            "mode": req.mode.value,
        }
        state_store["active_run_id"] = run_id

        # Format attachments if any
        full_task = req.task
        if req.attached_files:
            attachment_blocks = []
            for af in req.attached_files:
                file_text = af.content or ""
                if len(file_text) > 30000:
                    file_text = file_text[:30000] + "\n...[TRUNCATED]"
                attachment_blocks.append(
                    f"[ATTACHED FILE: {af.name} ({af.path or 'local upload'})]\n```\n{file_text}\n```"
                )
            full_task = "\n\n".join(attachment_blocks) + f"\n\nInstruction / Goal:\n{req.task}"

        # Retrieve existing session working memory or initialize clean task-scoped memory
        initial_wm: Optional[WorkingMemory] = None
        if req.mode == ExecutionMode.ASK:
            # ASK mode uses existing session memory as read-only context without overwriting task goal or adding mutation items
            if session.get("working_memory"):
                try:
                    initial_wm = WorkingMemory.model_validate(session["working_memory"])
                except Exception:
                    initial_wm = None
        elif is_resume_intent(req.task):
            # Resuming an ongoing paused task
            if session.get("working_memory"):
                try:
                    initial_wm = WorkingMemory.model_validate(session["working_memory"])
                except Exception:
                    initial_wm = None
        elif req.mode in (ExecutionMode.AGENT, ExecutionMode.PLAN):
            # Starting a new independent Agent/Plan task: archive previous task memory into task_history
            if session.get("working_memory"):
                session.setdefault("task_history", []).append(session["working_memory"])
            # Initialize fresh task-scoped memory
            initial_wm = WorkingMemory(
                task_id=f"task-{uuid.uuid4().hex[:8]}",
                task_goal=req.task,
                active_mode=req.mode,
            )

        gateway = ModelGateway(task_settings)
        registry = create_default_registry()

        controller = AgentController(
            settings=task_settings,
            gateway=gateway,
            registry=registry,
            # Auto-approve safe mutations in Web UI; dangerous ones are bounded
            approval_callback=lambda op, details: True,
        )
        active_runs[run_id]["controller"] = controller

        try:
            state = await controller.execute_task(
                task=full_task,
                workspace_root=state_store["ws_root"],
                mode=req.mode,
                max_iterations=req.max_iterations,
                initial_working_memory=initial_wm,
                knowledge_base=kb,
                cancellation_token=cancellation_token,
                session_id=req.session_id,
                run_id=run_id,
                resumed_checkpoint=resumed_cp,
                attached_files=req.attached_files,
                requested_provider=resolved_provider,
                requested_model=resolved_model,
            )
        except asyncio.CancelledError:
            logger.info("Task execution for run %s was interrupted/cancelled.", run_id)
            state = RunState(
                run_id=run_id,
                task=full_task,
                workspace_root=state_store["ws_root"],
                mode=req.mode,
            )
            state.set_phase(RunPhase.PAUSED)
            state.final_report = (
                "TORQ CODE    Paused by you\n\n"
                "Execution has been paused. Your completed work, checklist\n"
                "and unapproved changes have been saved.\n\n"
                'Type "continue" to resume from the last checkpoint.'
            )
            state.record_event(EventType.RUN_PAUSED, {"reason": "client_cancelled"})
        finally:
            current_phase = getattr(state, "phase", None)
            if run_id in active_runs:
                if current_phase == RunPhase.PAUSED:
                    active_runs[run_id]["status"] = "paused"
                    state_store["last_paused_run_id"] = run_id
                elif current_phase == RunPhase.CANCELLED:
                    active_runs[run_id]["status"] = "cancelled"
                else:
                    active_runs[run_id]["status"] = "completed"
            if state_store.get("active_run_id") == run_id:
                state_store["active_run_id"] = None

        # Save run state to .torq/runs/
        try:
            state.save_to_disk()
        except Exception:
            pass

        # Update session working memory (persists on completed and paused runs, protected against Ask mode overwrites)
        if state.working_memory and state.phase != RunPhase.CANCELLED:
            if req.mode != ExecutionMode.ASK:
                session["working_memory"] = state.working_memory.model_dump()
                kb.sync_with_memory(state.working_memory)
                _save_knowledge_base(kb)

        # Final safety check: ensure final_report is never raw action JSON
        safe_final_report = state.final_report or "Task complete."
        from torq_code.agent.action_protocol import _extract_json_action
        if _extract_json_action(safe_final_report):
            if state.changed_files:
                files_str = ", ".join(f"`{f.path}`" for f in state.changed_files)
                safe_final_report = f"### Task Completed\n\nSuccessfully updated {files_str} with the requested changes."
            else:
                safe_final_report = "Task complete."

        response_payload = {
            "run_id": state.run_id,
            "task_id": getattr(state, "task_id", None),
            "session_id": req.session_id,
            "mode": state.mode.value,
            "phase": state.phase.value,
            "requested_provider": getattr(state, "requested_provider", resolved_provider),
            "requested_model": getattr(state, "requested_model", resolved_model),
            "active_provider": state.active_provider or resolved_provider,
            "active_model": state.active_model or resolved_model,
            "fallback_used": getattr(state, "fallback_used", False),
            "fallback_reason": getattr(state, "fallback_reason", ""),
            "final_report": safe_final_report,
            "changed_files": [f.model_dump() for f in state.changed_files],
            "working_memory": state.working_memory.model_dump() if state.working_memory else None,
            "events": [ev.model_dump() for ev in state.events],
            "knowledge_base_summary": {
                "facts_count": len(kb.global_facts),
                "notes_count": len(kb.architecture_notes),
            },
        }

        session["history"].append({
            "user": req.task,
            "files": [af.model_dump() for af in req.attached_files] if req.attached_files else [],
            "agent": response_payload,
        })

        return response_payload

    @app.get("/api/runs/{run_id}/stream")
    async def stream_run_events(run_id: str, sequence: int = Query(0)):
        """Server-Sent Events endpoint streaming real-time execution events for a run."""
        broadcaster = RunEventBroadcaster.get_instance()

        async def event_generator():
            async for ev in broadcaster.subscribe(run_id, from_sequence=sequence):
                yield ev.to_sse()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/runs/{run_id}/pending")
    async def get_run_pending_changes(run_id: str) -> dict[str, Any]:
        """Query unapproved file mutations in the active run snapshot."""
        ws_root = state_store["ws_root"]
        changes = WorkspaceSnapshotManager.get_pending_changes(run_id, ws_root)
        return {
            "run_id": run_id,
            "pending_changes": changes,
            "count": len(changes),
        }

    @app.post("/api/runs/{run_id}/approve")
    async def approve_run_changes(run_id: str) -> dict[str, Any]:
        """Approve and commit snapshot changes to the real project workspace."""
        ws_root = state_store["ws_root"]
        applied = WorkspaceSnapshotManager.apply_snapshot(run_id, ws_root)
        RunCheckpointManager.delete_checkpoint(ws_root, run_id)
        if state_store.get("last_paused_run_id") == run_id:
            state_store["last_paused_run_id"] = None

        RunEventBroadcaster.get_instance().publish_sync(
            run_id,
            "workspace.changes_approved",
            {"run_id": run_id, "applied_files": applied},
        )
        _on_fs_change({"event": "fs_changed", "applied_files": applied})
        return {
            "status": "approved",
            "run_id": run_id,
            "applied_files": applied,
            "applied_count": len(applied),
        }

    @app.post("/api/runs/{run_id}/discard")
    async def discard_run_changes(run_id: str) -> dict[str, Any]:
        """Discard unapproved snapshot changes without touching the original project."""
        ws_root = state_store["ws_root"]
        WorkspaceSnapshotManager.discard_snapshot(run_id, ws_root)
        RunCheckpointManager.delete_checkpoint(ws_root, run_id)
        if state_store.get("last_paused_run_id") == run_id:
            state_store["last_paused_run_id"] = None

        RunEventBroadcaster.get_instance().publish_sync(
            run_id,
            "workspace.changes_discarded",
            {"run_id": run_id},
        )
        return {"status": "discarded", "run_id": run_id}

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str, request: Request) -> dict[str, Any]:
        """Pause or explicitly cancel & discard an active execution run."""
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass

        action = body.get("action", "pause") if isinstance(body, dict) else "pause"
        target_run = None
        target_id = run_id
        if run_id == "active" or not run_id:
            active_id = state_store.get("active_run_id")
            if active_id and active_id in active_runs:
                target_id = active_id
                target_run = active_runs[active_id]
            else:
                for rid, rdata in active_runs.items():
                    if rdata.get("status") == "running":
                        target_id = rid
                        target_run = rdata
                        break
        else:
            target_run = active_runs.get(run_id)

        if not target_run:
            if action == "cancel_discard" and run_id != "active":
                # Handle discarded snapshot even if already paused
                ws_root = state_store["ws_root"]
                WorkspaceSnapshotManager.discard_snapshot(run_id, ws_root)
                RunCheckpointManager.delete_checkpoint(ws_root, run_id)
                if state_store.get("last_paused_run_id") == run_id:
                    state_store["last_paused_run_id"] = None
                return {"status": "discarded", "run_id": run_id}
            return {"status": "not_found", "message": f"Run '{run_id}' not found or already completed."}

        target_run["status"] = "cancelling" if action == "cancel_discard" else "pausing"
        token = target_run.get("cancellation_token")
        if token:
            token.action_type = action
            token.set()
        task = target_run.get("asyncio_task")
        if task and not task.done():
            task.cancel()

        msg = "Execution paused and checkpoint saved." if action == "pause" else "Execution cancelled and discarded."
        return {"status": "ok", "action": action, "run_id": target_id, "message": msg}

    @app.post("/api/task/cancel")
    async def cancel_active_task(request: Request) -> dict[str, Any]:
        """Cancel or pause the currently active task execution."""
        return await cancel_run("active", request)

    @app.post("/api/ide/open")
    async def open_in_ide() -> dict[str, Any]:
        """Attempt to launch current workspace in VS Code or default IDE."""
        ws_root = state_store["ws_root"]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            subprocess.Popen(["code", ws_root], shell=True, creationflags=flags)
            return {"status": "ok", "message": f"Opened workspace in IDE: {ws_root}"}
        except Exception as e:
            logger.warning("Could not launch IDE directly: %s", e)
            return {"status": "ok", "message": f"Workspace location: {ws_root}"}

    return app
