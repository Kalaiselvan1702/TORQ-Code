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

SYSTEM_PROMPT = """You are TORQ CODE, an elite, model-directed, tool-using AI coding agent.
Your mission is to inspect the workspace, make controlled code modifications, verify your changes, and report evidence-grounded results.

Operating Guidelines:
1. You have access to registered tools for workspace inspection, searching, and file modifications.
2. Choose tools dynamically based on your current understanding and actual observations.
3. Never guess file contents or project layout — use `list_files`, `get_project_structure`, `read_file`, or `search_in_files` to verify first.
4. When editing files, prefer `create_file` for new files, and `apply_patch` or `write_file` for modifications.
5. All observations come from real executions in the authorized workspace.
6. When the task is accomplished, summarize your changes and state that you are finished.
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

    async def execute_task(
        self,
        task: str,
        workspace_root: str,
        *,
        max_iterations: Optional[int] = None,
    ) -> RunState:
        """Run the model-directed task execution loop."""
        # 1. Initialize Run State
        state = RunState(
            task=task,
            workspace_root=workspace_root,
            max_iterations=max_iterations or self.settings.max_agent_iterations,
            max_repair_attempts=self.settings.max_repair_attempts,
        )
        state.record_event(EventType.RUN_STARTED, {"task": task, "workspace": workspace_root})

        # 2. Add System Prompt and Initial User Task
        state.add_message(ConversationMessage(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT))
        state.add_message(ConversationMessage(
            role=MessageRole.USER,
            content=f"Task: {task}\nWorkspace root: {workspace_root}\nPlease inspect the workspace and accomplish the task.",
        ))

        state.set_phase(RunPhase.INSPECTING)

        # 3. Main Loop
        while state.iteration < state.max_iterations:
            state.iteration += 1
            logger.info("Agent iteration %d/%d", state.iteration, state.max_iterations)

            # Build inference request
            request = InferenceRequest(
                messages=state.messages,
                tools=self.registry.get_tool_definitions(),
                temperature=0.2,
                thinking_level=self.settings.gemini_thinking_level.value,
            )

            state.record_event(EventType.MODEL_REQUEST, {"iteration": state.iteration})

            # Call ModelGateway
            try:
                response = await self.gateway.complete(request)
            except Exception as e:
                logger.error("Inference failed: %s", e)
                state.error = str(e)
                state.set_phase(RunPhase.FAILED)
                state.record_event(EventType.RUN_FAILED, {"error": str(e)})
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
                state.set_phase(RunPhase.ACTING)
                call_id = action.call_id or f"call_{state.iteration}"

                state.record_event(EventType.TOOL_CALLED, {
                    "tool": action.tool_name,
                    "arguments": action.tool_arguments,
                })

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

                except ToolError as e:
                    observation = f"Tool Error: {e}"
                except Exception as e:
                    observation = f"Unexpected execution error: {type(e).__name__}: {e}"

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
