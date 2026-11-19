"""Agent Controller — Model-Directed Execution Loop.

Orchestrates the core agent loop:
UNDERSTAND → INSPECT → PLAN → ACT → OBSERVE → EVALUATE → ITERATE → REPORT

The model dynamically selects tools based on task and real execution observations.
Python enforces policy, iteration bounds, timeouts, and validation, but never hardcodes
tool sequences.
"""

from __future__ import annotations

import logging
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
from torq_code.agent.memory import (
    CommonKnowledgeBase,
    ExecutionMode,
    PlanStepStatus,
    WorkingMemory,
)
from torq_code.agent.state import EventType, RunPhase, RunState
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

logger = logging.getLogger(__name__)

ASK_SYSTEM_PROMPT = """You are TORQ CODE operating in ASK MODE.
Your role is to answer questions, explain code, analyze architecture, and provide reviews without modifying any files.

Operating Guidelines for ASK MODE:
1. You have access ONLY to read-only inspection tools: `list_files`, `get_project_structure`, `read_file`, and `search_in_files`.
2. All file mutations, patches, and code execution are strictly disabled. Do not attempt to call mutation tools.
3. Ground your answers in real file observations. Always cite exact file paths and line ranges.
4. Format your final response strictly according to the RESPONSE FORMAT STANDARDS:
   - ### 🎯 Summary
   - ### 🔍 Code Walkthrough & Evidence
   - ### 💡 Architectural Insights & Trade-offs
   - ### ⏭️ Suggested Next Steps
"""

PLAN_SYSTEM_PROMPT = """You are TORQ CODE operating in PLAN MODE.
Your role is to investigate the codebase, analyze technical requirements, identify dependencies, map risks, and formulate a structured, step-by-step implementation plan.

Operating Guidelines for PLAN MODE:
1. You have access to read-only inspection tools: `list_files`, `get_project_structure`, `read_file`, and `search_in_files`.
2. Do NOT modify source code files or run tests in this mode. All modifications are deferred until the plan is approved and transitioned to Agent Mode.
3. Structure your response strictly according to the RESPONSE FORMAT STANDARDS:
   - ## 📋 Implementation Plan: [Feature/Task Name]
   - ### 1. 🎯 Objective & Scope
   - ### 2. 📁 Affected Files & Modules (Table with File, Action, Rationale)
   - ### 3. 📝 Phased Implementation Checklist (Atomic checkable tasks: [ ])
   - ### 4. 🧪 Test & Verification Strategy (Target tests in Docker Sandbox)
   - ### 5. ⚠️ Potential Risks & Edge Cases
   - ### 🚀 Ready to Implement? (Indicate user can execute in Agent Mode)
"""

AGENT_SYSTEM_PROMPT = """You are TORQ CODE operating in AGENT MODE.
Your mission is to autonomously inspect the workspace, make controlled code modifications, verify your changes in the Docker sandbox, and report evidence-grounded results.

Operating Guidelines for AGENT MODE:
1. You have full access to registered tools for workspace inspection, searching, file modifications, and sandboxed test execution.
2. Be decisive and action-oriented. Do NOT perform endless inspection loops. After 1 or 2 initial inspection calls to understand the layout, immediately proceed to create or modify code.
3. If target files or tests do not exist yet, do NOT search for them repeatedly with `search_in_files` or `list_files`. Immediately create them using `create_file`.
4. When executing an approved plan or implementing a feature:
   - Identify the files that need to be created or modified.
   - Use `create_file` to write the required packages, modules, entrypoints, and tests.
   - Use `run_pytest` or `run_python_compile` in the Docker sandbox to verify your code.
5. If tests fail, diagnose and fix the errors promptly.
6. When completed, format your final response strictly according to the RESPONSE FORMAT STANDARDS:
   - ## 🏁 Task Execution Report
   - ### 1. 🎯 Status & Summary
   - ### 2. 🛠️ Execution Trace
   - ### 3. 📝 Changes Applied (with unified diffs)
   - ### 4. 🧪 Docker Sandbox Verification Evidence
   - ### 5. 🔄 Memory & Failover Audit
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
    ) -> RunState:
        """Run the model-directed task execution loop in the requested mode."""
        # 1. Initialize Run State with Mode and Working Memory
        state = RunState(
            task=task,
            workspace_root=workspace_root,
            mode=mode,
            max_iterations=max_iterations or self.settings.max_agent_iterations,
            max_repair_attempts=self.settings.max_repair_attempts,
            working_memory=initial_working_memory,
        )
        if state.working_memory:
            state.working_memory.task_goal = task
            state.working_memory.active_mode = mode
        state.record_event(EventType.RUN_STARTED, {"task": task, "workspace": workspace_root, "mode": mode.value})

        # 2. Select System Prompt per Mode
        if mode == ExecutionMode.ASK:
            sys_prompt = ASK_SYSTEM_PROMPT
        elif mode == ExecutionMode.PLAN:
            sys_prompt = PLAN_SYSTEM_PROMPT
        else:
            sys_prompt = AGENT_SYSTEM_PROMPT

        state.add_message(ConversationMessage(role=MessageRole.SYSTEM, content=sys_prompt))

        # 3. Add Initial Task with Knowledge Base and Working Memory Context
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

        # 4. Main Execution Loop
        while state.iteration < state.max_iterations:
            if cancellation_token and cancellation_token.is_set():
                logger.info("Task execution cancelled before iteration %d", state.iteration)
                state.set_phase(RunPhase.CANCELLED)
                state.final_report = "Execution stopped by you."
                state.record_event(EventType.RUN_CANCELLED, {"reason": "user_cancelled", "iteration": state.iteration})
                return state

            state.iteration += 1
            logger.info("Agent iteration %d/%d (Mode: %s)", state.iteration, state.max_iterations, mode.value)

            # Build inference request with mode-restricted tool definitions
            tools_for_mode = self.get_tool_definitions_for_mode(mode)
            request = InferenceRequest(
                messages=state.messages,
                tools=tools_for_mode,
                temperature=0.2,
                thinking_level=self.settings.gemini_thinking_level.value,
            )

            state.record_event(EventType.MODEL_REQUEST, {"iteration": state.iteration})

            # Call ModelGateway
            try:
                response = await self.gateway.complete(request)
            except asyncio.CancelledError:
                logger.info("Inference cancelled by asyncio.")
                state.set_phase(RunPhase.CANCELLED)
                state.final_report = "Execution stopped by you."
                state.record_event(EventType.RUN_CANCELLED, {"reason": "asyncio_cancelled", "iteration": state.iteration})
                return state
            except Exception as e:
                logger.error("Inference failed: %s", e)
                state.error = str(e)
                state.set_phase(RunPhase.FAILED)
                state.record_event(EventType.RUN_FAILED, {"error": str(e)})
                return state

            if cancellation_token and cancellation_token.is_set():
                logger.info("Task execution cancelled after inference in iteration %d", state.iteration)
                state.set_phase(RunPhase.CANCELLED)
                state.final_report = "Execution stopped by you."
                state.record_event(EventType.RUN_CANCELLED, {"reason": "user_cancelled", "iteration": state.iteration})
                return state

            state.active_provider = response.provider
            state.active_model = response.model

            state.record_event(EventType.MODEL_RESPONSE, {
                "provider": response.provider,
                "model": response.model,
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
                # Feed validation error back as an observation
                state.add_message(ConversationMessage(
                    role=MessageRole.USER,
                    content=f"Action validation error: {e}. Please provide a valid tool call or final response.",
                ))
                continue

            # Process Action
            if isinstance(action, FinalResponseAction):
                state.set_phase(RunPhase.COMPLETED)
                state.final_report = action.summary
                state.record_event(EventType.RUN_COMPLETED, {"summary": action.summary})

                # Automatically preserve approved plan and extract checklist items in Plan Mode
                if mode == ExecutionMode.PLAN and state.working_memory:
                    state.working_memory.approved_plan = action.summary
                    import re
                    checklist_items = re.findall(r"(?:\[\s*\]|[-*]\s*\[\s*\])\s+(.+)", action.summary)
                    for item in checklist_items[:12]:
                        state.working_memory.add_plan_step(item)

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
                # Check with approval callback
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
                    logger.info("Task execution cancelled before executing tool '%s'", action.tool_name)
                    state.set_phase(RunPhase.CANCELLED)
                    state.final_report = "Execution stopped by you."
                    state.record_event(EventType.RUN_CANCELLED, {"reason": "user_cancelled", "tool": action.tool_name})
                    return state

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

                # Execute Tool
                try:
                    tool_result = await self.registry.execute(
                        name=action.tool_name,
                        arguments=action.tool_arguments,
                        workspace_root=workspace_root,
                        approved=approved,
                    )
                    observation = tool_result.output if tool_result.success else f"Error: {tool_result.error}"

                    # Record file modifications if any
                    if tool_result.artifacts:
                        for artifact in tool_result.artifacts:
                            state.record_file_change(artifact, action.tool_name)

                    # Dynamic Working Memory synchronization
                    if state.working_memory:
                        if action.tool_name in {"read_file", "list_files", "search_in_files"} and tool_result.success:
                            target = action.tool_arguments.get("path") or action.tool_arguments.get("directory") or action.tool_arguments.get("query") or ""
                            if target:
                                state.working_memory.add_fact(f"Inspected workspace: {action.tool_name} on '{target}'")
                        elif action.tool_name in {"run_pytest", "run_python_compile"}:
                            summary_msg = (tool_result.output or tool_result.error or "")[:120].strip()
                            state.working_memory.record_verification(action.tool_name, tool_result.success, summary_msg)

                except asyncio.CancelledError:
                    logger.info("Tool execution cancelled by asyncio.")
                    state.set_phase(RunPhase.CANCELLED)
                    state.final_report = "Execution stopped by you."
                    state.record_event(EventType.RUN_CANCELLED, {"reason": "asyncio_cancelled", "tool": action.tool_name})
                    return state
                except ToolError as e:
                    observation = f"Tool Error: {e}"
                except Exception as e:
                    observation = f"Unexpected execution error: {type(e).__name__}: {e}"

                if cancellation_token and cancellation_token.is_set():
                    logger.info("Task execution cancelled after tool '%s'", action.tool_name)
                    state.set_phase(RunPhase.CANCELLED)
                    state.final_report = "Execution stopped by you."
                    state.record_event(EventType.RUN_CANCELLED, {"reason": "user_cancelled_after_tool", "tool": action.tool_name})
                    return state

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
        state.final_report = f"Reached maximum allowed iterations ({state.max_iterations})."
        state.record_event(EventType.RUN_COMPLETED, {"reason": "iteration_limit"})
        return state
