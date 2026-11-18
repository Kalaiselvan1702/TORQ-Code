"""Structured action protocol for TORQ CODE.

Normalizes model decisions into strongly typed, Pydantic-validated actions:
- ToolCallAction: Model wants to invoke a registered tool.
- FinalResponseAction: Model has completed the task and presents the final report.
- ClarificationAction: Model needs user clarification to proceed.
- ApprovalRequestAction: Model requires explicit human approval for a risky operation.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field

from torq_code.errors import ActionValidationError


class ActionType(str, Enum):
    """Supported structured action types."""

    TOOL_CALL = "tool_call"
    FINAL_RESPONSE = "final_response"
    CLARIFICATION_NEEDED = "clarification_needed"
    APPROVAL_REQUIRED = "approval_required"


class ToolCallAction(BaseModel):
    """Action representing a model request to run a tool."""

    action: Literal[ActionType.TOOL_CALL] = ActionType.TOOL_CALL
    call_id: Optional[str] = None
    tool_name: str
    tool_arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: Optional[str] = None


class FinalResponseAction(BaseModel):
    """Action representing task completion with findings and artifacts."""

    action: Literal[ActionType.FINAL_RESPONSE] = ActionType.FINAL_RESPONSE
    summary: str
    details: Optional[str] = None
    artifacts_created: list[str] = Field(default_factory=list)


class ClarificationAction(BaseModel):
    """Action requesting clarification from the user."""

    action: Literal[ActionType.CLARIFICATION_NEEDED] = ActionType.CLARIFICATION_NEEDED
    question: str
    context: Optional[str] = None


class ApprovalRequestAction(BaseModel):
    """Action requiring user confirmation before executing a side-effecting action."""

    action: Literal[ActionType.APPROVAL_REQUIRED] = ActionType.APPROVAL_REQUIRED
    operation: str
    target: str
    diff_or_preview: Optional[str] = None
    reason: str


AgentAction = Union[
    ToolCallAction,
    FinalResponseAction,
    ClarificationAction,
    ApprovalRequestAction,
]


def parse_action_from_response(
    response_kind: str,
    text: Optional[str] = None,
    tool_calls: Optional[list[Any]] = None,
) -> AgentAction:
    """Parse and validate normalized model output into a typed AgentAction."""
    # 1. Native or normalized tool calls
    if tool_calls and len(tool_calls) > 0:
        first_call = tool_calls[0]
        if isinstance(first_call, dict):
            name = first_call.get("name")
            args = first_call.get("arguments", {})
            call_id = first_call.get("call_id")
        else:
            name = getattr(first_call, "name", None)
            args = getattr(first_call, "arguments", None)
            if args is None:
                args = {}
            call_id = getattr(first_call, "call_id", None)

        if not name:
            raise ActionValidationError("Tool call action missing tool name.")

        return ToolCallAction(
            call_id=call_id,
            tool_name=name,
            tool_arguments=args,
        )

    # 2. Check for final text
    if text:
        # Check if text contains structured JSON action from local models
        import json
        trimmed = text.strip()
        if (trimmed.startswith("{") and trimmed.endswith("}")) or (trimmed.startswith("```json") and trimmed.endswith("```")):
            raw_json = trimmed
            if trimmed.startswith("```json"):
                raw_json = trimmed[7:-3].strip()
            elif trimmed.startswith("```"):
                raw_json = trimmed[3:-3].strip()

            try:
                data = json.loads(raw_json)
                action_kind = data.get("action")
                if action_kind == "tool_call":
                    return ToolCallAction(
                        tool_name=data.get("tool_name", ""),
                        tool_arguments=data.get("tool_arguments", {}),
                        rationale=data.get("rationale"),
                    )
                elif action_kind == "final_response":
                    return FinalResponseAction(
                        summary=data.get("summary") or data.get("text") or "Task completed.",
                        details=data.get("details"),
                        artifacts_created=data.get("artifacts_created", []),
                    )
                elif action_kind == "clarification_needed":
                    return ClarificationAction(
                        question=data.get("question") or data.get("text") or "",
                        context=data.get("context"),
                    )
                elif action_kind == "approval_required":
                    return ApprovalRequestAction(
                        operation=data.get("operation", "mutate"),
                        target=data.get("target", ""),
                        diff_or_preview=data.get("diff_or_preview"),
                        reason=data.get("reason", "Operation requires approval"),
                    )
            except Exception:
                pass  # Fall through to standard text response

        return FinalResponseAction(summary=text)

    # 3. Empty response
    raise ActionValidationError("Model returned empty response without tool calls or text.")
