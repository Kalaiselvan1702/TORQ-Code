"""FastAPI backend application for TORQ CODE Web Dashboard."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from torq_code.agent.controller import AgentController
from torq_code.agent.memory import CommonKnowledgeBase, ExecutionMode, WorkingMemory
from torq_code.config import ProviderName, Settings
from torq_code.execution.sandbox import DockerSandboxManager
from torq_code.gateway.model_gateway import ModelGateway
from torq_code.tools.registry import create_default_registry
from torq_code.workspace import get_workspace_tree, resolve_safe_path, validate_workspace_access

logger = logging.getLogger(__name__)


class AttachedFile(BaseModel):
    """File attachment passed from the chat interface."""

    name: str
    path: Optional[str] = None
    content: Optional[str] = None
    size: Optional[int] = None


class TaskRequest(BaseModel):
    """Task submission payload with session, mode, and attachments."""

    session_id: str = "session-1"
    task: str
    mode: ExecutionMode = ExecutionMode.AGENT
    offline: bool = False
    preferred_provider: Optional[str] = None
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
    """Request to change active primary model provider."""

    provider: str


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


class ProjectRemoveRequest(BaseModel):
    """Request to remove a project from recent list."""

    path: str


def _get_git_info(workspace_dir: str) -> dict[str, Any]:
    """Retrieve current branch and available local branches safely."""
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=workspace_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        branches_raw = subprocess.check_output(
            ["git", "branch", "--list", "--format=%(refname:short)"],
            cwd=workspace_dir,
            text=True,
            stderr=subprocess.DEVNULL,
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
    app = FastAPI(title="TORQ CODE Dashboard", version="0.1.0")
    settings = settings or Settings()
    
    # Mutable state for active workspace and selected provider preference
    state_store = {
        "ws_root": str(Path(workspace_root).resolve()),
        "recent_workspaces": [str(Path(workspace_root).resolve())],
        "preferred_provider": None,
    }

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
        sandbox_mgr = DockerSandboxManager()
        is_docker = await sandbox_mgr.is_docker_available()

        # Determine effective active provider
        active_prov = state_store["preferred_provider"]
        if not active_prov or not live_settings.is_provider_configured(ProviderName(active_prov)):
            for p in [ProviderName.GEMINI, ProviderName.GROQ, ProviderName.OLLAMA]:
                if live_settings.is_provider_configured(p):
                    active_prov = p.value
                    break

        return {
            "workspace_root": state_store["ws_root"],
            "workspace_name": Path(state_store["ws_root"]).name,
            "recent_workspaces": state_store["recent_workspaces"],
            "git": git_info,
            "providers": {
                "gemini": live_settings.is_provider_configured(ProviderName.GEMINI),
                "groq": live_settings.is_provider_configured(ProviderName.GROQ),
                "ollama": live_settings.is_provider_configured(ProviderName.OLLAMA),
            },
            "active_provider": active_prov or "ollama",
            "cloud_inference": live_settings.allow_cloud_inference,
            "cloud_code_context": live_settings.allow_cloud_code_context,
            "active_model": live_settings.ollama_model if active_prov == "ollama" else (
                live_settings.gemini_model if active_prov == "gemini" else live_settings.groq_model
            ),
            "docker_sandbox": {
                "available": is_docker,
                "image": sandbox_mgr.sandbox_image,
                "network": "none",
            },
            "knowledge_base": {
                "facts_count": len(kb.global_facts),
                "notes_count": len(kb.architecture_notes),
            },
        }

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

        state_store["ws_root"] = target_str
        return {
            "status": "added",
            "active_project": target.name,
            "active_workspace": target_str,
            "git": _get_git_info(target_str),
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
                return {"status": "removed", "active_workspace": state_store["ws_root"]}
            else:
                return {"status": "ignored", "message": "Cannot remove the only registered project."}
        raise HTTPException(status_code=404, detail="Project not in recent list.")

    @app.get("/api/workspace")
    async def get_workspace_files() -> dict[str, Any]:
        """Return file list in workspace."""
        try:
            files = get_workspace_tree(state_store["ws_root"], max_depth=4, max_entries=200)
            return {"files": files, "workspace_root": state_store["ws_root"]}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/workspace/switch")
    async def switch_workspace(req: WorkspaceSwitchRequest) -> dict[str, Any]:
        """Switch active workspace directory."""
        target = Path(req.path).resolve()
        if not target.exists() or not target.is_dir():
            raise HTTPException(status_code=400, detail=f"Directory '{req.path}' does not exist.")
        
        state_store["ws_root"] = str(target)
        if str(target) not in state_store["recent_workspaces"]:
            state_store["recent_workspaces"].insert(0, str(target))
            state_store["recent_workspaces"] = state_store["recent_workspaces"][:5]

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
        try:
            out = subprocess.check_output(
                ["git", "checkout", req.branch],
                cwd=state_store["ws_root"],
                text=True,
                stderr=subprocess.STDOUT,
            )
            return {"status": "success", "branch": req.branch, "output": out.strip()}
        except subprocess.CalledProcessError as e:
            raise HTTPException(status_code=400, detail=f"Git checkout failed: {e.output.strip()}")

    @app.get("/api/models")
    async def get_models() -> dict[str, Any]:
        """Return all supported models, availability, and active cascade preference."""
        live_settings = Settings()
        models = [
            {
                "id": "gemini",
                "name": "Gemini 3.8 Flash",
                "model": live_settings.gemini_model,
                "configured": live_settings.is_provider_configured(ProviderName.GEMINI),
                "cloud": True,
                "description": "Primary fast cloud reasoning (requires GEMINI_API_KEY)",
            },
            {
                "id": "groq",
                "name": "Groq Free (openai/gpt-oss-120b)",
                "model": live_settings.groq_model,
                "configured": live_settings.is_provider_configured(ProviderName.GROQ),
                "cloud": True,
                "description": "High-throughput cloud inference (requires GROQ_API_KEY)",
            },
            {
                "id": "ollama",
                "name": "Ollama Local (qwen2.5-coder:7b)",
                "model": live_settings.ollama_model,
                "configured": live_settings.is_provider_configured(ProviderName.OLLAMA),
                "cloud": False,
                "description": "Zero-egress local inference (running at http://localhost:11434)",
            },
        ]
        return {
            "models": models,
            "preferred_provider": state_store["preferred_provider"],
            "cloud_inference_allowed": live_settings.allow_cloud_inference,
        }

    @app.post("/api/models/select")
    async def select_model(req: ModelSelectRequest) -> dict[str, Any]:
        """Select preferred primary provider for subsequent requests."""
        if req.provider not in ("gemini", "groq", "ollama"):
            raise HTTPException(status_code=400, detail=f"Invalid provider: {req.provider}")
        state_store["preferred_provider"] = req.provider
        return {"status": "selected", "preferred_provider": req.provider}

    @app.get("/api/file")
    async def get_file_content(path: str = Query(..., description="Relative file path")) -> dict[str, Any]:
        """Read a file's content safely."""
        try:
            resolved = validate_workspace_access(state_store["ws_root"], path)
            if not resolved.is_file():
                raise HTTPException(status_code=404, detail="File not found")
            content = resolved.read_text(encoding="utf-8", errors="replace")
            return {"path": path, "content": content}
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
            return {"status": "created", "path": req.path}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/directory/create")
    async def create_directory_endpoint(req: DirectoryCreateRequest) -> dict[str, Any]:
        """Create a new directory in workspace."""
        try:
            target = resolve_safe_path(state_store["ws_root"], req.path)
            target.mkdir(parents=True, exist_ok=True)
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
            return {"status": "renamed", "source": req.source, "target": req.target}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.delete("/api/file")
    async def delete_file_endpoint(path: str = Query(..., description="Relative path to delete")) -> dict[str, Any]:
        """Delete a file or directory safely in workspace."""
        if not path or path in (".", "/", "\\"):
            raise HTTPException(status_code=400, detail="Cannot delete workspace root.")
        try:
            import shutil
            target = validate_workspace_access(state_store["ws_root"], path)
            if not target.exists():
                raise HTTPException(status_code=404, detail="Path not found.")
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
            return {"status": "deleted", "path": path}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/file/save")
    async def save_file_endpoint(req: FileSaveRequest) -> dict[str, Any]:
        """Save updated file content."""
        try:
            target = validate_workspace_access(state_store["ws_root"], req.path)
            target.write_text(req.content, encoding="utf-8")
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
        
        # Configure provider preference
        if req.offline:
            task_settings.model_provider_order = [ProviderName.OLLAMA]
        elif req.preferred_provider:
            pref = ProviderName(req.preferred_provider)
            order = [pref] + [p for p in [ProviderName.GEMINI, ProviderName.GROQ, ProviderName.OLLAMA] if p != pref]
            task_settings.model_provider_order = order
        elif state_store["preferred_provider"]:
            pref = ProviderName(state_store["preferred_provider"])
            order = [pref] + [p for p in [ProviderName.GEMINI, ProviderName.GROQ, ProviderName.OLLAMA] if p != pref]
            task_settings.model_provider_order = order

        # Ensure session exists in store
        if req.session_id not in sessions_store:
            sessions_store[req.session_id] = {
                "id": req.session_id,
                "name": f"Session {len(sessions_store) + 1}",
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

        kb = _get_knowledge_base()
        gateway = ModelGateway(task_settings)
        registry = create_default_registry()

        controller = AgentController(
            settings=task_settings,
            gateway=gateway,
            registry=registry,
            # Auto-approve safe mutations in Web UI; dangerous ones are bounded
            approval_callback=lambda op, details: True,
        )

        state = await controller.execute_task(
            task=full_task,
            workspace_root=state_store["ws_root"],
            mode=req.mode,
            max_iterations=req.max_iterations,
            initial_working_memory=initial_wm,
            knowledge_base=kb,
        )

        # Save run state to .torq/runs/
        state.save_to_disk()

        # Update session working memory and history
        if state.working_memory:
            session["working_memory"] = state.working_memory.model_dump()
            kb.sync_with_memory(state.working_memory)
            _save_knowledge_base(kb)

        response_payload = {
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
                "facts_count": len(kb.global_facts),
                "notes_count": len(kb.architecture_notes),
            },
        }

        session["history"].append({"user": req.task, "agent": response_payload})

        return response_payload

    @app.post("/api/ide/open")
    async def open_in_ide() -> dict[str, Any]:
        """Attempt to launch current workspace in VS Code or default IDE."""
        ws_root = state_store["ws_root"]
        try:
            subprocess.Popen(["code", ws_root], shell=True)
            return {"status": "ok", "message": f"Opened workspace in IDE: {ws_root}"}
        except Exception as e:
            logger.warning("Could not launch IDE directly: %s", e)
            return {"status": "ok", "message": f"Workspace location: {ws_root}"}

    return app
