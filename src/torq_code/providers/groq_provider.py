"""Groq provider adapter using the official groq SDK.

Translates between TORQ normalized contracts and Groq's
OpenAI-compatible API format.
"""

from __future__ import annotations

import time
import logging
from typing import Any

from torq_code.config import Settings
from torq_code.errors import (
    ProviderAuthError,
    ProviderQuotaError,
    ProviderResponseError,
    ProviderSafetyRefusalError,
    ProviderTransientError,
    ProviderUnavailableError,
)
from torq_code.gateway import (
    InferenceRequest,
    InferenceResponse,
    MessageRole,
    ProviderHealth,
    ResponseKind,
    TokenUsage,
    ToolCallRequest,
    ToolDefinition,
)
from torq_code.providers import BaseProvider

logger = logging.getLogger(__name__)


class GroqProvider(BaseProvider):
    """Groq API provider adapter.

    Uses the official groq Python SDK. Free-tier only.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any = None
        self._model_id = settings.groq_model

    @property
    def name(self) -> str:
        return "groq"

    @property
    def model_id(self) -> str:
        return self._model_id

    def is_configured(self) -> bool:
        return bool(self._settings.groq_api_key)

    def _get_client(self) -> Any:
        """Lazy-initialize the Groq client."""
        if self._client is None:
            if not self.is_configured():
                raise ProviderUnavailableError(
                    "Groq API key not configured", provider=self.name
                )
            try:
                from groq import AsyncGroq

                self._client = AsyncGroq(api_key=self._settings.groq_api_key)
            except ImportError:
                raise ProviderUnavailableError(
                    "groq SDK not installed. Run: pip install groq",
                    provider=self.name,
                )
            except Exception as e:
                raise ProviderUnavailableError(
                    f"Failed to initialize Groq client: {type(e).__name__}",
                    provider=self.name,
                )
        return self._client

    def translate_tools(self, tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        """Translate to OpenAI-compatible tool format used by Groq."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    def _build_messages(self, request: InferenceRequest) -> list[dict[str, Any]]:
        """Convert normalized messages to Groq/OpenAI message format."""
        messages: list[dict[str, Any]] = []

        for msg in request.messages:
            if msg.role == MessageRole.SYSTEM:
                messages.append({"role": "system", "content": msg.content or ""})
            elif msg.role == MessageRole.USER:
                messages.append({"role": "user", "content": msg.content or ""})
            elif msg.role == MessageRole.ASSISTANT:
                entry: dict[str, Any] = {"role": "assistant"}
                if msg.content:
                    entry["content"] = msg.content
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.call_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": self._serialize_args(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                messages.append(entry)
            elif msg.role == MessageRole.TOOL:
                messages.append({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "",
                    "content": msg.content or "",
                })

        return messages

    @staticmethod
    def _serialize_args(args: dict[str, Any]) -> str:
        import json
        return json.dumps(args)

    async def complete(self, request: InferenceRequest) -> InferenceResponse:
        """Send inference request to Groq."""
        client = self._get_client()
        start = time.monotonic()

        try:
            messages = self._build_messages(request)
            kwargs: dict[str, Any] = {
                "model": self._model_id,
                "messages": messages,
                "temperature": request.temperature,
            }
            if request.max_tokens:
                kwargs["max_tokens"] = request.max_tokens
            if request.tools:
                kwargs["tools"] = self.translate_tools(request.tools)
                kwargs["tool_choice"] = "auto"

            response = await client.chat.completions.create(**kwargs)
            latency_ms = (time.monotonic() - start) * 1000

            return self._normalize_response(response, latency_ms)

        except ProviderUnavailableError:
            raise
        except Exception as e:
            self._classify_and_raise(e)
            raise  # unreachable, but satisfies type checker

    def _normalize_response(self, response: Any, latency_ms: float) -> InferenceResponse:
        """Convert Groq response to normalized format."""
        choice = response.choices[0] if response.choices else None

        tool_calls: list[ToolCallRequest] = []
        text: str | None = None
        finish_reason: str | None = None

        if choice:
            finish_reason = choice.finish_reason
            msg = choice.message

            if msg.content:
                text = msg.content

            if msg.tool_calls:
                import json
                for tc in msg.tool_calls:
                    args = {}
                    if tc.function.arguments:
                        try:
                            args = json.loads(tc.function.arguments)
                        except json.JSONDecodeError:
                            args = {"_raw": tc.function.arguments}
                    tool_calls.append(ToolCallRequest(
                        call_id=tc.id or "",
                        name=tc.function.name,
                        arguments=args,
                    ))

            # Fallback extraction: if model emitted JSON tool call in content text
            if not tool_calls and text:
                from torq_code.agent.action_protocol import _extract_json_action, KNOWN_TOOL_NAMES
                extracted = _extract_json_action(text)
                if extracted:
                    action_kind = str(extracted.get("action", "")).strip()
                    tool_name = (
                        extracted.get("tool_name")
                        or extracted.get("tool")
                        or extracted.get("name")
                        or (action_kind if action_kind in KNOWN_TOOL_NAMES else None)
                    )
                    if action_kind == "tool_call" or (tool_name and tool_name in KNOWN_TOOL_NAMES) or "tool_arguments" in extracted:
                        if not tool_name:
                            tool_name = action_kind
                        tool_args = extracted.get("tool_arguments") or extracted.get("arguments") or extracted.get("args")
                        if tool_args is None or not isinstance(tool_args, dict):
                            tool_args = {
                                k: v for k, v in extracted.items()
                                if k not in {"action", "tool_name", "tool", "name", "call_id", "rationale", "text"}
                            }
                        if tool_name:
                            tool_calls.append(ToolCallRequest(
                                call_id=extracted.get("call_id") or "groq_parsed_tc_0",
                                name=tool_name,
                                arguments=tool_args,
                            ))

        kind = ResponseKind.TOOL_CALLS if tool_calls else ResponseKind.FINAL

        usage = None
        if response.usage:
            usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            )

        return InferenceResponse(
            provider=self.name,
            model=self._model_id,
            kind=kind,
            tool_calls=tool_calls,
            text=text,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
        )

    def _classify_and_raise(self, error: Exception) -> None:
        """Classify Groq errors into the TORQ error taxonomy."""
        error_str = str(error).lower()
        error_type = type(error).__name__

        if "401" in error_str or "invalid" in error_str and "key" in error_str:
            raise ProviderAuthError(f"Groq auth error: {error_type}", provider=self.name)

        if "429" in error_str or "rate" in error_str or "quota" in error_str:
            raise ProviderQuotaError(
                f"Groq rate/quota limit: {error_type}", provider=self.name
            )

        if any(kw in error_str for kw in ("500", "502", "503", "504", "internal")):
            raise ProviderTransientError(
                f"Groq server error: {error_type}", provider=self.name
            )

        if any(kw in error_str for kw in ("timeout", "connection", "network")):
            raise ProviderTransientError(
                f"Groq connection error: {error_type}", provider=self.name
            )

        if "safety" in error_str or "content" in error_str and "policy" in error_str:
            raise ProviderSafetyRefusalError(
                f"Groq safety refusal: {error_type}", provider=self.name
            )

        logger.warning("Unclassified Groq error: %s: %s", error_type, error_str[:200])
        raise ProviderTransientError(
            f"Groq unexpected error: {error_type}", provider=self.name
        )

    async def health_check(self) -> ProviderHealth:
        """Lightweight health check for Groq."""
        if not self.is_configured():
            return ProviderHealth.UNCONFIGURED
        try:
            client = self._get_client()
            response = await client.chat.completions.create(
                model=self._model_id,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
            )
            if response.choices:
                return ProviderHealth.HEALTHY
            return ProviderHealth.DEGRADED
        except Exception as e:
            logger.debug("Groq health check failed: %s", e)
            return ProviderHealth.UNAVAILABLE
