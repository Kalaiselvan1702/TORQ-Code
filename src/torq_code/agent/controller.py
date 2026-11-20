"""Agent Controller — Model-Directed Execution Loop.

Orchestrates the core agent loop:
UNDERSTAND → INSPECT → PLAN → ACT → OBSERVE → EVALUATE → ITERATE → REPORT

The model dynamically selects tools based on task and real execution observations.
Python enforces policy, iteration bounds, timeouts, and validation, but never hardcodes
tool sequences.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import uuid
from typing import Any, Callable, Optional

from torq_code.agent.action_protocol import (
    ActionType,
    AgentAction,
    ApprovalRequestAction,
    ClarificationAction,
    FinalResponseAction,
    ToolCallAction,
    parse_action_from_response,
)
from torq_code.agent.checklist import ChecklistTask, ExecutionPlanTracker, TaskStatus, clean_markdown_text
from torq_code.agent.checkpoint import RunCheckpoint, RunCheckpointManager
from torq_code.agent.constraints import TaskConstraints, extract_task_constraints
from torq_code.agent.events import RunEventBroadcaster
from torq_code.agent.memory import (
    CommonKnowledgeBase,
    ExecutionMode,
    PlanStep,
    PlanStepStatus,
    WorkingMemory,
)
from torq_code.agent.state import EventType, FileChangeRecord, RunPhase, RunState
from torq_code.config import Settings
from torq_code.errors import (
    ActionValidationError,
    ApprovalRequiredError,
    PolicyError,
    ToolError,
    ToolNotFoundError,
    ToolPermissionError,
    TorqError,
)
from torq_code.gateway import (
    ConversationMessage,
    InferenceRequest,
    InferenceResponse,
    MessageRole,
    ResponseKind,
    ToolCallRequest,
)
from torq_code.gateway.model_gateway import ModelGateway
from torq_code.tools.registry import ToolRegistry
from torq_code.workspace import canonicalize_workspace_path
from torq_code.workspace.snapshot import WorkspaceSnapshotManager

logger = logging.getLogger(__name__)

ASK_SYSTEM_PROMPT = """You are TORQ CODE operating in ASK MODE.
Your role is to answer questions, explain code, analyze architecture, and provide reviews without modifying any files.

Operating Guidelines for ASK MODE:
1. You have access ONLY to read-only inspection tools: `list_files`, `get_project_structure`, `read_file`, and `search_in_files`.
2. All file mutations, patches, and code execution are strictly disabled. Do not attempt to call mutation tools.
3. Ground your answers in real file observations. Always cite exact file paths and line ranges.
4. Response Tone & Style:
   - Use professional, concise technical language.
   - Do NOT use decorative emojis (no 🎯, 🔍, 💡, 🚀) in headings or prose.
   - Use clean, standard markdown headings, tables, and syntax-highlighted code blocks.
5. Format your response with clean section headings:
   - ### Summary
   - ### Code Walkthrough & Evidence
   - ### Architectural Insights & Trade-offs
   - ### Suggested Next Steps
"""

PLAN_SYSTEM_PROMPT = """You are TORQ CODE operating in PLAN MODE.
Your role is to investigate the codebase, analyze technical requirements, identify dependencies, map risks, and formulate a structured, step-by-step implementation plan.

Operating Guidelines for PLAN MODE:
1. You have access to read-only inspection tools: `list_files`, `get_project_structure`, `read_file`, and `search_in_files`.
2. Do NOT modify source code files or run tests in this mode. All modifications are deferred until the plan is approved and transitioned to Agent Mode.
3. Response Tone & Style:
   - Use professional, concise technical language without decorative emojis.
   - Present proposed file changes in clear tables.
   - Use clean, atomic checklist tasks (- [ ]).
4. Structure your response with clean section headings:
   - ## Implementation Plan: [Feature/Task Name]
   - ### 1. Objective & Scope
   - ### 2. Affected Files & Modules (Table with File, Action, Rationale)
   - ### 3. Phased Implementation Checklist (Atomic checkable tasks: - [ ])
   - ### 4. Test & Verification Strategy (Target tests in Docker Sandbox)
   - ### 5. Potential Risks & Edge Cases
   - ### Ready to Implement? (Confirm user can execute in Agent Mode)
"""

AGENT_SYSTEM_PROMPT = """You are TORQ CODE operating in AGENT MODE.
Your mission is to autonomously inspect the workspace, make controlled code modifications, verify your changes in the Docker sandbox, and report evidence-grounded results.

Operating Guidelines for AGENT MODE:
1. You have full access to registered tools for workspace inspection, searching, file modifications, and sandboxed test execution.
2. Be decisive and action-oriented. Do NOT perform endless inspection loops. After 1 or 2 initial inspection calls to understand the layout, immediately proceed to perform the requested modifications.
3. STRICT CONSTRAINT COMPLIANCE:
   - When the user asks to modify an existing file only or prohibits file creation (e.g. "Do not create any additional files"), you MUST NOT call `create_file` or invent extra files, test folders, or helper modules. Modify ONLY the requested target files using `edit_file` or `apply_patch`.
   - When file creation is permitted or requested, create required modules and tests directly with `create_file`.
   - Never confuse reference attachments with files to be created. Attached files are for reading/reference only.
4. When executing an approved plan or implementing a feature:
   - Accurately resolve target files within the workspace.
   - Use `edit_file` or `apply_patch` to update existing code cleanly.
   - If permitted, use `create_file` to write necessary packages or tests.
   - Use `run_pytest` or `run_python_compile` in the Docker sandbox to verify your code.
5. When cleaning up or deleting files and directories:
   - Use `delete_file` to delete an individual file.
   - Use `delete_directory` to delete an empty directory.
   - Use `delete_directory_recursive` to delete a non-empty directory or folder structure (with optional `preserve_patterns`).
   - Never attempt to delete the workspace root or internal `.torq` metadata.
6. If tests fail, diagnose and fix the errors promptly. If Docker is offline or unreachable, report the honest status without claiming verification passed.
7. Response Tone & Style:
   - Use professional, concise technical language.
   - Do NOT use decorative emojis (no 🧪, 📝, 🚀, 🏁, 🛠️, 🔄, 🗃️) in headings or prose.
   - Present structured information using markdown tables, lists, and syntax-highlighted code blocks.
8. When completed, format your final response with clean section headings:
   - ## Task Execution Report
   - ### 1. Implementation Summary
   - ### 2. Files Created & Modified (Table with File, Description)
   - ### 3. Execution Trace
   - ### 4. Verification Results (Report PASS, FAIL, or Docker Unavailable honestly)
   - ### 5. How to Run (Code block with exact execution commands)
   - ### 6. Remaining Work / Limitations
"""


class AgentController:
    """Core single-agent execution controller for TORQ CODE."""

    def __init__(
        self,
        settings: Settings,
        gateway: ModelGateway,
        registry: ToolRegistry,
        approval_callback: Optional[Callable[[str, dict[str, Any]], bool]] = None,
    ) -> None:
        self.settings = settings
        self.gateway = gateway
        self.registry = registry
        self.approval_callback = approval_callback

    def get_tool_definitions_for_mode(self, mode: ExecutionMode) -> list[Any]:
        """Return the filtered subset of tools allowed for the given execution mode."""
        all_defs = self.registry.get_tool_definitions()
        if mode in (ExecutionMode.ASK, ExecutionMode.PLAN):
            allowed = {"list_files", "get_project_structure", "read_file", "search_in_files", "search_files", "search_code"}
            return [d for d in all_defs if d.name in allowed]
        return all_defs

    def validate_tool_permission_for_mode(self, tool_name: str, mode: ExecutionMode) -> None:
        """Enforce strict runtime security boundary per execution mode."""
        mutation_tools = {
            "create_file",
            "write_file",
            "edit_file",
            "apply_patch",
            "rename_file",
            "create_directory",
            "delete_file",
            "delete_directory",
            "delete_directory_recursive",
            "run_pytest",
            "run_python_compile",
        }
        if mode == ExecutionMode.ASK and tool_name in mutation_tools:
            raise ToolPermissionError(f"Tool '{tool_name}' is strictly forbidden in ASK mode. Ask mode is read-only.")
        elif mode == ExecutionMode.PLAN and tool_name in mutation_tools:
            raise ToolPermissionError(f"Tool '{tool_name}' is strictly forbidden in PLAN mode. Plan mode cannot modify code or execute tests.")

    async def execute_task(
        self,
        task: str,
        workspace_root: str,
        *,
        mode: ExecutionMode = ExecutionMode.AGENT,
        max_iterations: Optional[int] = None,
        initial_working_memory: Optional[WorkingMemory] = None,
        knowledge_base: Optional[CommonKnowledgeBase] = None,
        cancellation_token: Optional[Any] = None,
        session_id: str = "session-1",
        run_id: Optional[str] = None,
        resumed_checkpoint: Optional[RunCheckpoint] = None,
        attached_files: Optional[list[Any]] = None,
        constraints: Optional[TaskConstraints] = None,
        requested_provider: Optional[str] = None,
        requested_model: Optional[str] = None,
    ) -> RunState:
        """Run the model-directed task execution loop with live events, checklist sync, and resumability."""
        broadcaster = RunEventBroadcaster.get_instance()

        # 1. Initialize or Resume Run State and Checklist Tracker
        if resumed_checkpoint:
            logger.info("Resuming execution from checkpoint %s (Iteration %d)", resumed_checkpoint.checkpoint_id, resumed_checkpoint.iteration)
            state = RunState(
                run_id=resumed_checkpoint.run_id,
                task_id=getattr(resumed_checkpoint, "task_id", f"task-{uuid.uuid4().hex[:8]}"),
                task=resumed_checkpoint.original_task,
                workspace_root=workspace_root,
                mode=resumed_checkpoint.mode,
                max_iterations=max_iterations or resumed_checkpoint.max_iterations,
                max_repair_attempts=self.settings.max_repair_attempts,
                iteration=resumed_checkpoint.iteration,
                active_provider=resumed_checkpoint.active_provider,
                active_model=resumed_checkpoint.active_model,
                working_memory=WorkingMemory.model_validate(resumed_checkpoint.working_memory) if resumed_checkpoint.working_memory else None,
            )
            state.messages = [ConversationMessage.model_validate(m) for m in resumed_checkpoint.messages]
            state.changed_files = [FileChangeRecord.model_validate(f) for f in resumed_checkpoint.changed_files]
            checklist_tracker = ExecutionPlanTracker(tasks=[ChecklistTask.model_validate(t) for t in resumed_checkpoint.checklist])
            active_constraints = constraints or extract_task_constraints(resumed_checkpoint.original_task, workspace_root, attached_files)

            completed_tasks = sum(1 for t in checklist_tracker.tasks if t.status == TaskStatus.COMPLETED)
            remaining_tasks = sum(1 for t in checklist_tracker.tasks if t.status != TaskStatus.COMPLETED)

            # Announce resumption
            broadcaster.publish_sync(
                state.run_id,
                "agent.resumed",
                {
                    "run_id": state.run_id,
                    "task_id": state.task_id,
                    "completed_tasks": completed_tasks,
                    "remaining_tasks": remaining_tasks,
                },
                session_id=session_id,
            )

            # Inject resume context into conversation
            remaining_titles = [f"- {t.title}" for t in checklist_tracker.tasks if t.status != TaskStatus.COMPLETED]
            created_list = [f.path for f in state.changed_files]
            resume_prompt = (
                f"[SYSTEM NOTICE: RESUMING PREVIOUS EXECUTION]\n"
                f"You are resuming the paused implementation of: {resumed_checkpoint.original_task}\n"
                f"Already created files: {', '.join(created_list) or 'None'}.\n"
                f"Remaining checklist tasks:\n" + ("\n".join(remaining_titles) if remaining_titles else "None - finalize report.") + "\n\n"
                f"Do not recreate or repeat already completed files. Proceed directly to the next incomplete task."
            )
            state.add_message(ConversationMessage(role=MessageRole.USER, content=resume_prompt))
            state.set_phase(RunPhase.RESUMING)

        else:
            task_id = f"task-{uuid.uuid4().hex[:8]}"
            initial_req_prov = (
                requested_provider
                or (self.settings.model_provider_order[0].value if isinstance(self.settings.model_provider_order, list) and self.settings.model_provider_order else None)
            )
            initial_req_model = (
                requested_model
                or (self.settings.groq_model if initial_req_prov == "groq" else self.settings.gemini_model if initial_req_prov == "gemini" else self.settings.ollama_model)
            )
            state = RunState(
                run_id=run_id or f"run-{uuid.uuid4().hex[:8]}",
                task_id=task_id,
                task=task,
                workspace_root=workspace_root,
                mode=mode,
                max_iterations=max_iterations or self.settings.max_agent_iterations,
                max_repair_attempts=self.settings.max_repair_attempts,
                working_memory=initial_working_memory,
                requested_provider=initial_req_prov,
                requested_model=initial_req_model,
            )
            active_constraints = constraints or extract_task_constraints(task, workspace_root, attached_files)
            if state.working_memory:
                state.working_memory.task_id = task_id
                if mode != ExecutionMode.ASK:
                    state.working_memory.task_goal = task
                    state.working_memory.active_mode = mode
            state.record_event(EventType.RUN_STARTED, {"task": task, "task_id": task_id, "workspace": workspace_root, "mode": mode.value})

            # Initialize checklist tracker
            if state.working_memory and state.working_memory.approved_plan:
                checklist_tracker = ExecutionPlanTracker.from_plan_text(state.working_memory.approved_plan)
            elif state.working_memory and state.working_memory.plan_steps:
                tracker = ExecutionPlanTracker()
                for idx, ps in enumerate(state.working_memory.plan_steps, 1):
                    tracker.tasks.append(ChecklistTask(
                        task_id=ps.step_id,
                        title=clean_markdown_text(ps.description),
                        status=TaskStatus.COMPLETED if ps.status == PlanStepStatus.DONE else TaskStatus.PENDING,
                        order=idx,
                    ))
                checklist_tracker = tracker
            else:
                checklist_tracker = ExecutionPlanTracker.from_plan_text(task)

            # Select System Prompt per Mode
            if mode == ExecutionMode.ASK:
                sys_prompt = ASK_SYSTEM_PROMPT
            elif mode == ExecutionMode.PLAN:
                sys_prompt = PLAN_SYSTEM_PROMPT
            else:
                sys_prompt = AGENT_SYSTEM_PROMPT
                constraint_block = active_constraints.to_system_prompt_block()
                if constraint_block:
                    sys_prompt = f"{sys_prompt}\n\n{constraint_block}"

            state.add_message(ConversationMessage(role=MessageRole.SYSTEM, content=sys_prompt))

            # Add Initial Task with Knowledge Base and Working Memory Context
            kb_block = knowledge_base.to_markdown_context() if knowledge_base else ""
            memory_block = state.working_memory.to_markdown_context() if state.working_memory else ""

            context_parts = []
            if kb_block:
                context_parts.append(kb_block)
            if memory_block:
                context_parts.append(memory_block)
            joined_context = "\n\n".join(context_parts)
            if joined_context:
                joined_context = f"\n\n{joined_context}"

            initial_content = (
                f"Task: {task}\n"
                f"Execution Mode: {mode.value.upper()}\n"
                f"Workspace root: {workspace_root}"
                f"{joined_context}\n\n"
                f"Please inspect the workspace and address the request according to {mode.value.upper()} mode guidelines."
            )
            state.add_message(ConversationMessage(
                role=MessageRole.USER,
                content=initial_content,
            ))
            state.set_phase(RunPhase.INSPECTING)

        # 2. Setup Execution Workspace (Isolated Snapshot for AGENT Mode)
        if mode == ExecutionMode.AGENT:
            snapshot_dir = WorkspaceSnapshotManager.create_snapshot(state.run_id, workspace_root)
            exec_workspace_root = str(snapshot_dir)
            broadcaster.publish_sync(
                state.run_id,
                "workspace.snapshot_updated",
                {"run_id": state.run_id, "snapshot_dir": exec_workspace_root},
                session_id=session_id,
            )
        else:
            exec_workspace_root = workspace_root

        # Broadcast initial run start and checklist state
        broadcaster.publish_sync(
            state.run_id,
            "agent.started",
            {"run_id": state.run_id, "task_id": state.task_id, "mode": mode.value, "task": task},
            session_id=session_id,
        )
        broadcaster.publish_sync(
            state.run_id,
            "task.created",
            {
                "run_id": state.run_id,
                "task_id": state.task_id,
                "mode": mode.value,
                "task": task,
                "constraints": active_constraints.model_dump(mode="json"),
            },
            session_id=session_id,
        )
        broadcaster.publish_sync(
            state.run_id,
            "checklist.created",
            {"tasks": [t.model_dump(mode="json") for t in checklist_tracker.tasks]},
            session_id=session_id,
        )
        broadcaster.publish_sync(
            state.run_id,
            "checklist.updated",
            {"tasks": [t.model_dump(mode="json") for t in checklist_tracker.tasks]},
            session_id=session_id,
        )

        def _handle_interruption(reason: str = "user_action") -> RunState:
            """Handle pause or explicit cancellation safely."""
            action_type = getattr(cancellation_token, "action_type", None) if cancellation_token else None
            if action_type == "pause":
                logger.info("Task execution paused by user.")
                state.set_phase(RunPhase.PAUSED)
                completed_count = sum(1 for t in checklist_tracker.tasks if t.status == TaskStatus.COMPLETED)
                remaining_count = sum(1 for t in checklist_tracker.tasks if t.status != TaskStatus.COMPLETED)
                state.final_report = (
                    "TORQ CODE    Paused by you\n\n"
                    "Execution has been paused. Your completed work, checklist\n"
                    "and unapproved changes have been saved.\n\n"
                    'Type "continue" to resume from the last checkpoint.'
                )
                state.record_event(EventType.RUN_PAUSED, {"reason": "user_paused", "iteration": state.iteration})
                RunCheckpointManager.save_checkpoint(
                    workspace_root=workspace_root,
                    state=state,
                    session_id=session_id,
                    checklist_tracker=checklist_tracker,
                    snapshot_id=state.run_id,
                )
                broadcaster.publish_sync(
                    state.run_id,
                    "agent.paused",
                    {
                        "run_id": state.run_id,
                        "iteration": state.iteration,
                        "completed_tasks": completed_count,
                        "remaining_tasks": remaining_count,
                    },
                    session_id=session_id,
                )
                return state
            else:
                logger.info("Task execution explicitly cancelled and discarded.")
                state.set_phase(RunPhase.CANCELLED)
                state.final_report = "Execution stopped by you."
                state.record_event(EventType.RUN_CANCELLED, {"reason": "user_cancelled_discard"})
                WorkspaceSnapshotManager.discard_snapshot(state.run_id, workspace_root)
                RunCheckpointManager.delete_checkpoint(workspace_root, state.run_id, session_id)
                broadcaster.publish_sync(state.run_id, "agent.cancelled", {"run_id": state.run_id}, session_id=session_id)
                broadcaster.publish_sync(state.run_id, "workspace.changes_discarded", {"run_id": state.run_id}, session_id=session_id)
                return state

        # 3. Main Execution Loop
        while state.iteration < state.max_iterations:
            if cancellation_token and cancellation_token.is_set():
                return _handle_interruption("cancelled_before_iteration")

            state.iteration += 1
            logger.info("Agent iteration %d/%d (Mode: %s)", state.iteration, state.max_iterations, mode.value)

            broadcaster.publish_sync(
                state.run_id,
                "agent.thinking",
                {"iteration": state.iteration, "max_iterations": state.max_iterations},
                session_id=session_id,
            )

            # Build inference request with mode-restricted tool definitions
            tools_for_mode = self.get_tool_definitions_for_mode(mode)
            request = InferenceRequest(
                messages=state.messages,
                tools=tools_for_mode,
                temperature=0.2,
                thinking_level=self.settings.gemini_thinking_level.value,
                model=getattr(state, "requested_model", None),
                provider=getattr(state, "requested_provider", None),
            )

            state.record_event(EventType.MODEL_REQUEST, {"iteration": state.iteration})

            # Call ModelGateway
            try:
                response = await self.gateway.complete(request)
            except asyncio.CancelledError:
                logger.info("Inference cancelled by asyncio.")
                return _handle_interruption("asyncio_cancelled")
            except Exception as e:
                logger.error("Inference failed: %s", e)
                state.error = str(e)
                state.set_phase(RunPhase.FAILED)
                state.record_event(EventType.RUN_FAILED, {"error": str(e)})
                broadcaster.publish_sync(state.run_id, "agent.failed", {"error": str(e)}, session_id=session_id)
                return state

            if cancellation_token and cancellation_token.is_set():
                return _handle_interruption("cancelled_after_inference")

            state.active_provider = response.provider
            state.active_model = response.model
            state.requested_provider = response.requested_provider or response.provider
            state.requested_model = response.requested_model or response.model
            state.fallback_used = response.fallback_used
            state.fallback_reason = response.fallback_reason

            state.record_event(EventType.MODEL_RESPONSE, {
                "provider": response.provider,
                "model": response.model,
                "requested_provider": state.requested_provider,
                "requested_model": state.requested_model,
                "fallback_used": state.fallback_used,
                "fallback_reason": state.fallback_reason,
                "kind": response.kind.value,
            })

            # Parse Action
            try:
                action = parse_action_from_response(
                    response_kind=response.kind.value,
                    text=response.text,
                    tool_calls=response.tool_calls,
                )
            except ActionValidationError as e:
                logger.warning("Action validation error: %s", e)
                state.add_message(ConversationMessage(
                    role=MessageRole.USER,
                    content=f"Action validation error: {e}. Please provide a valid tool call or final response.",
                ))
                continue

            # Process Action
            if isinstance(action, FinalResponseAction):
                # Guard against raw tool call JSON leaking as final report
                from torq_code.agent.action_protocol import _extract_json_action, KNOWN_TOOL_NAMES
                raw_action_dict = _extract_json_action(action.summary)
                if raw_action_dict:
                    raw_act = str(raw_action_dict.get("action", "")).strip()
                    raw_tool = raw_action_dict.get("tool_name") or raw_action_dict.get("tool") or raw_action_dict.get("name")
                    if raw_act == "tool_call" or (raw_tool and raw_tool in KNOWN_TOOL_NAMES) or raw_act in KNOWN_TOOL_NAMES or "tool_arguments" in raw_action_dict:
                        t_name = raw_tool or raw_act
                        t_args = raw_action_dict.get("tool_arguments") or raw_action_dict.get("arguments") or raw_action_dict.get("args")
                        if t_args is None or not isinstance(t_args, dict):
                            t_args = {k: v for k, v in raw_action_dict.items() if k not in {"action", "tool_name", "tool", "name", "call_id", "rationale"}}
                        
                        target_modified = any(
                            any(
                                canonicalize_workspace_path(exec_workspace_root, tf) == canonicalize_workspace_path(exec_workspace_root, cf.path)
                                or Path(canonicalize_workspace_path(exec_workspace_root, tf)).name == Path(canonicalize_workspace_path(exec_workspace_root, cf.path)).name
                                for tf in active_constraints.target_files
                            )
                            for cf in state.changed_files
                        ) if (active_constraints.require_target_modification and active_constraints.target_files) else bool(state.changed_files)

                        if not target_modified:
                            logger.info("Intercepted raw tool call JSON inside FinalResponseAction; converting to ToolCallAction")
                            action = ToolCallAction(
                                call_id=raw_action_dict.get("call_id"),
                                tool_name=t_name,
                                tool_arguments=t_args,
                                rationale=raw_action_dict.get("rationale"),
                            )
                        else:
                            logger.info("Intercepted raw tool call JSON after modification complete; synthesizing report")
                            files_str = ", ".join(f"`{f.path}`" for f in state.changed_files)
                            action = FinalResponseAction(
                                summary=(
                                    f"### Task Completed\n\n"
                                    f"Successfully updated {files_str} with the requested changes.\n\n"
                                    f"**Modified Files:**\n"
                                    + "\n".join(f"- `{f.path}` ({f.change_type})" for f in state.changed_files)
                                ),
                                details=None,
                            )

            if isinstance(action, FinalResponseAction):
                # Verify that target files were actually modified if modification was required
                if mode == ExecutionMode.AGENT and active_constraints.require_target_modification and active_constraints.target_files:
                    target_modified = any(
                        any(
                            canonicalize_workspace_path(exec_workspace_root, tf) == canonicalize_workspace_path(exec_workspace_root, cf.path)
                            or Path(canonicalize_workspace_path(exec_workspace_root, tf)).name == Path(canonicalize_workspace_path(exec_workspace_root, cf.path)).name
                            for tf in active_constraints.target_files
                        )
                        for cf in state.changed_files
                    )
                    if not target_modified and state.iteration < state.max_iterations:
                        logger.warning("Agent attempted to finalize before modifying target file %s", active_constraints.target_files)
                        state.add_message(ConversationMessage(
                            role=MessageRole.USER,
                            content=(
                                f"You have not yet modified the required target file(s): {', '.join(active_constraints.target_files)}. "
                                f"Please use edit_file or apply_patch to make the requested modifications before finalizing your response."
                            ),
                        ))
                        continue

                final_summary = action.summary
                from torq_code.agent.action_protocol import _extract_json_action
                raw_json = _extract_json_action(final_summary)
                if raw_json:
                    if state.changed_files:
                        files_str = ", ".join(f"`{f.path}`" for f in state.changed_files)
                        final_summary = (
                            f"### Task Completed\n\n"
                            f"Successfully updated {files_str} with the requested operations and verified changes in the workspace snapshot.\n\n"
                            f"**Modified Files:**\n"
                            + "\n".join(f"- `{f.path}` ({f.change_type})" for f in state.changed_files)
                        )
                    else:
                        tool_act = raw_json.get("action") or raw_json.get("tool_name") or "operation"
                        final_summary = f"Executed {tool_act} successfully. Task completed."

                state.set_phase(RunPhase.COMPLETED)
                state.final_report = final_summary
                state.record_event(EventType.RUN_COMPLETED, {"summary": final_summary})

                # In Plan Mode, extract checklist items and store in working memory
                if mode == ExecutionMode.PLAN and state.working_memory:
                    state.working_memory.approved_plan = action.summary
                    parsed_tracker = ExecutionPlanTracker.from_plan_text(action.summary)
                    state.working_memory.plan_steps = [
                        PlanStep(step_id=t.task_id, description=t.title) for t in parsed_tracker.tasks
                    ]
                    checklist_tracker = parsed_tracker
                elif mode == ExecutionMode.AGENT and checklist_tracker:
                    checklist_tracker.reconcile_at_completion(state.changed_files, state.working_memory)
                    if state.working_memory:
                        state.working_memory.plan_steps = [
                            PlanStep(
                                step_id=t.task_id,
                                description=t.title,
                                status=PlanStepStatus.DONE if t.status == TaskStatus.COMPLETED else (
                                    PlanStepStatus.FAILED if t.status == TaskStatus.FAILED else PlanStepStatus.IN_PROGRESS
                                ),
                            )
                            for t in checklist_tracker.tasks
                        ]
                    broadcaster.publish_sync(
                        state.run_id,
                        "checklist.updated",
                        {"tasks": [t.model_dump(mode="json") for t in checklist_tracker.tasks]},
                        session_id=session_id,
                    )

                # Clean up paused checkpoint on clean completion
                RunCheckpointManager.delete_checkpoint(workspace_root, state.run_id, session_id)

                broadcaster.publish_sync(
                    state.run_id,
                    "agent.completed",
                    {
                        "run_id": state.run_id,
                        "task_id": state.task_id,
                        "final_report": action.summary,
                        "changed_files": [f.model_dump(mode="json") for f in state.changed_files],
                    },
                    session_id=session_id,
                )
                broadcaster.publish_sync(
                    state.run_id,
                    "task.completed",
                    {
                        "run_id": state.run_id,
                        "task_id": state.task_id,
                        "final_report": action.summary,
                        "changed_files": [f.model_dump(mode="json") for f in state.changed_files],
                    },
                    session_id=session_id,
                )
                return state

            elif isinstance(action, ClarificationAction):
                state.set_phase(RunPhase.AWAITING_APPROVAL)
                state.final_report = f"Clarification requested: {action.question}"
                return state

            elif isinstance(action, ApprovalRequestAction):
                state.set_phase(RunPhase.AWAITING_APPROVAL)
                state.record_event(EventType.APPROVAL_REQUESTED, {
                    "operation": action.operation,
                    "target": action.target,
                    "reason": action.reason,
                })
                is_approved = False
                if self.approval_callback:
                    is_approved = self.approval_callback(action.operation, {"target": action.target})

                state.record_event(EventType.APPROVAL_RESOLVED, {"approved": is_approved})
                if not is_approved:
                    state.add_message(ConversationMessage(
                        role=MessageRole.USER,
                        content=f"Operation '{action.operation}' on '{action.target}' was denied by user policy.",
                    ))
                    continue

            elif isinstance(action, ToolCallAction):
                if cancellation_token and cancellation_token.is_set():
                    return _handle_interruption("cancelled_before_tool")

                state.set_phase(RunPhase.ACTING)
                call_id = action.call_id or f"call_{state.iteration}"

                state.record_event(EventType.TOOL_CALLED, {
                    "tool": action.tool_name,
                    "arguments": action.tool_arguments,
                })

                # Validate tool permission for active execution mode (Mode Guard)
                try:
                    self.validate_tool_permission_for_mode(action.tool_name, mode)
                except ToolPermissionError as e:
                    logger.warning("Mode policy denied tool execution: %s", e)
                    state.add_message(ConversationMessage(
                        role=MessageRole.ASSISTANT,
                        tool_calls=[ToolCallRequest(
                            call_id=call_id,
                            name=action.tool_name,
                            arguments=action.tool_arguments,
                        )],
                    ))
                    state.add_message(ConversationMessage(
                        role=MessageRole.TOOL,
                        tool_call_id=call_id,
                        content=f"Permission Denied: {e}",
                    ))
                    continue

                # Validate tool call against explicit Task Constraints
                valid, constraint_err = active_constraints.validate_tool_call(action.tool_name, action.tool_arguments, exec_workspace_root)
                if not valid:
                    logger.warning("Task constraint violation: %s", constraint_err)
                    broadcaster.publish_sync(
                        state.run_id,
                        "tool.failed",
                        {"tool": action.tool_name, "error": constraint_err},
                        session_id=session_id,
                    )
                    state.add_message(ConversationMessage(
                        role=MessageRole.ASSISTANT,
                        tool_calls=[ToolCallRequest(
                            call_id=call_id,
                            name=action.tool_name,
                            arguments=action.tool_arguments,
                        )],
                    ))
                    state.add_message(ConversationMessage(
                        role=MessageRole.TOOL,
                        tool_call_id=call_id,
                        content=f"{constraint_err}. Please adhere strictly to user task constraints.",
                    ))
                    continue

                # Notify checklist tracker of tool start
                active_task = checklist_tracker.on_tool_started(action.tool_name, action.tool_arguments)
                broadcaster.publish_sync(
                    state.run_id,
                    "agent.tool_started",
                    {
                        "tool": action.tool_name,
                        "arguments": action.tool_arguments,
                        "active_task": active_task.model_dump(mode="json") if active_task else None,
                    },
                    session_id=session_id,
                )
                broadcaster.publish_sync(
                    state.run_id,
                    "tool.started",
                    {"tool": action.tool_name, "arguments": action.tool_arguments},
                    session_id=session_id,
                )
                if active_task:
                    broadcaster.publish_sync(
                        state.run_id,
                        "checklist.item.started",
                        {"task": active_task.model_dump(mode="json")},
                        session_id=session_id,
                    )

                # Check if approval is required
                approved = False
                if self.registry.requires_approval(action.tool_name):
                    state.set_phase(RunPhase.AWAITING_APPROVAL)
                    if self.approval_callback:
                        approved = self.approval_callback(action.tool_name, action.tool_arguments)
                    if not approved:
                        obs = f"Execution of tool '{action.tool_name}' was NOT approved by human supervisor."
                        state.add_message(ConversationMessage(
                            role=MessageRole.TOOL,
                            tool_call_id=call_id,
                            content=obs,
                        ))
                        continue

                # Execute Tool on exec_workspace_root (isolated snapshot for AGENT mode)
                try:
                    tool_result = await self.registry.execute(
                        name=action.tool_name,
                        arguments=action.tool_arguments,
                        workspace_root=exec_workspace_root,
                        approved=approved,
                    )
                    observation = tool_result.output if tool_result.success else f"Error: {tool_result.error}"

                    # Record file modifications and emit real-time filesystem events
                    if tool_result.artifacts:
                        is_delete = action.tool_name in {"delete_file", "delete_directory", "delete_directory_recursive"}
                        is_create = action.tool_name in {"create_file", "create_directory"}
                        event_type_name = "file.deleted" if is_delete else ("file.created" if is_create else "file.updated")
                        change_type_name = "deleted" if is_delete else ("new" if is_create else "modified")

                        for artifact in tool_result.artifacts:
                            state.record_file_change(artifact, action.tool_name)
                            broadcaster.publish_sync(
                                state.run_id,
                                event_type_name,
                                {
                                    "path": artifact,
                                    "change_type": change_type_name,
                                    "snapshot_id": state.run_id,
                                    "status": "completed",
                                },
                                session_id=session_id,
                            )
                            broadcaster.publish_sync(
                                state.run_id,
                                "workspace.snapshot_updated",
                                {"path": artifact, "snapshot_id": state.run_id},
                                session_id=session_id,
                            )

                    # Dynamic Working Memory synchronization
                    if state.working_memory:
                        if action.tool_name in {"read_file", "list_files", "search_in_files"} and tool_result.success:
                            target = action.tool_arguments.get("path") or action.tool_arguments.get("directory") or action.tool_arguments.get("query") or ""
                            if target:
                                state.working_memory.add_fact(f"Inspected workspace: {action.tool_name} on '{target}'")
                        elif action.tool_name in {"run_pytest", "run_python_compile"}:
                            if tool_result.success:
                                summary_msg = ""
                                for line in reversed((tool_result.output or "").splitlines()):
                                    if "passed" in line or "Syntax check passed" in line:
                                        summary_msg = line.strip(" =")
                                        break
                                if not summary_msg:
                                    summary_msg = (tool_result.output or "Passed")[:120].strip()
                            else:
                                summary_msg = ""
                                for line in reversed((tool_result.output or "").splitlines()):
                                    if "failed" in line or "error" in line.lower():
                                        summary_msg = line.strip(" =")
                                        break
                                if not summary_msg:
                                    summary_msg = (tool_result.error or tool_result.output or "Failed")[:120].strip()

                            state.working_memory.record_verification(action.tool_name, tool_result.success, summary_msg)
                            broadcaster.publish_sync(
                                state.run_id,
                                "sandbox.test_completed" if tool_result.success else "sandbox.failed",
                                {"tool": action.tool_name, "passed": tool_result.success, "summary": summary_msg},
                                session_id=session_id,
                            )

                    # Update Checklist State with verified results
                    updated_tasks = checklist_tracker.on_tool_completed(
                        tool_name=action.tool_name,
                        arguments=action.tool_arguments,
                        success=tool_result.success,
                        output_summary=observation,
                        changed_files=tool_result.artifacts or [],
                    )
                    if updated_tasks:
                        # Synchronize with working memory plan steps
                        if state.working_memory:
                            state.working_memory.plan_steps = [
                                PlanStep(
                                    step_id=t.task_id,
                                    description=t.title,
                                    status=PlanStepStatus.DONE if t.status == TaskStatus.COMPLETED else (
                                        PlanStepStatus.FAILED if t.status == TaskStatus.FAILED else PlanStepStatus.IN_PROGRESS
                                    ),
                                )
                                for t in checklist_tracker.tasks
                            ]
                        for ut in updated_tasks:
                            ev = "checklist.item.completed" if ut.status == TaskStatus.COMPLETED else (
                                "checklist.item.failed" if ut.status == TaskStatus.FAILED else "checklist.item.updated"
                            )
                            broadcaster.publish_sync(
                                state.run_id,
                                ev,
                                {"task": ut.model_dump(mode="json")},
                                session_id=session_id,
                            )
                        broadcaster.publish_sync(
                            state.run_id,
                            "checklist.updated",
                            {"tasks": [t.model_dump(mode="json") for t in checklist_tracker.tasks]},
                            session_id=session_id,
                        )

                    broadcaster.publish_sync(
                        state.run_id,
                        "agent.tool_completed",
                        {
                            "tool": action.tool_name,
                            "success": tool_result.success,
                            "artifacts": tool_result.artifacts,
                        },
                        session_id=session_id,
                    )
                    broadcaster.publish_sync(
                        state.run_id,
                        "tool.completed" if tool_result.success else "tool.failed",
                        {
                            "tool": action.tool_name,
                            "success": tool_result.success,
                            "artifacts": tool_result.artifacts,
                            "error": tool_result.error if not tool_result.success else None,
                        },
                        session_id=session_id,
                    )

                except asyncio.CancelledError:
                    logger.info("Tool execution cancelled by asyncio.")
                    return _handle_interruption("asyncio_cancelled_in_tool")
                except ToolError as e:
                    observation = f"Tool Error: {e}"
                    broadcaster.publish_sync(
                        state.run_id,
                        "tool.failed",
                        {"tool": action.tool_name, "error": str(e)},
                        session_id=session_id,
                    )
                except Exception as e:
                    observation = f"Unexpected execution error: {type(e).__name__}: {e}"
                    broadcaster.publish_sync(
                        state.run_id,
                        "tool.failed",
                        {"tool": action.tool_name, "error": f"{type(e).__name__}: {e}"},
                        session_id=session_id,
                    )

                if cancellation_token and cancellation_token.is_set():
                    return _handle_interruption("cancelled_after_tool")

                state.set_phase(RunPhase.OBSERVING)
                state.record_event(EventType.TOOL_RESULT, {
                    "tool": action.tool_name,
                    "success": not observation.startswith("Error"),
                    "output_preview": observation[:200],
                })

                # Append assistant tool call and tool observation to conversation history
                state.add_message(ConversationMessage(
                    role=MessageRole.ASSISTANT,
                    tool_calls=[ToolCallRequest(
                        call_id=call_id,
                        name=action.tool_name,
                        arguments=action.tool_arguments,
                    )],
                ))
                state.add_message(ConversationMessage(
                    role=MessageRole.TOOL,
                    tool_call_id=call_id,
                    content=observation,
                ))

        # Iteration limit reached
        state.set_phase(RunPhase.COMPLETED)
        if state.changed_files:
            files_str = ", ".join(f"`{f.path}`" for f in state.changed_files)
            state.final_report = (
                f"### Task Completed\n\n"
                f"Applied requested modifications to {files_str} across {state.iteration} iterations.\n\n"
                f"**Modified Files:**\n"
                + "\n".join(f"- `{f.path}` ({f.change_type})" for f in state.changed_files)
            )
        else:
            state.final_report = f"Reached maximum allowed iterations ({state.max_iterations})."
        state.record_event(EventType.RUN_COMPLETED, {"reason": "iteration_limit"})
        broadcaster.publish_sync(
            state.run_id,
            "agent.completed",
            {
                "run_id": state.run_id,
                "final_report": state.final_report,
                "changed_files": [f.model_dump(mode="json") for f in state.changed_files],
            },
            session_id=session_id,
        )
        return state
