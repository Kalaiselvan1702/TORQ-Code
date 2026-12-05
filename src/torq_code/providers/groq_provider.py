"""Groq provider adapter using the official groq SDK.

Translates between TORQ normalized contracts and Groq's
OpenAI-compatible API format.
"""

from __future__ import annotations

import asyncio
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
    Supports both Groq GPT-OSS 120B and Groq Qwen 3.8 27B with
    independent credential resolution.
    """

    def __init__(self, settings: Settings, model_id: Optional[str] = None) -> None:
        self._settings = settings
        self._clients: dict[str, Any] = {}
        self._model_id = model_id or settings.groq_model

    @property
    def name(self) -> str:
        return "groq"

    @property
    def model_id(self) -> str:
        return self._model_id

    def set_model(self, model_id: str) -> None:
        """Dynamically switch active default model for this provider instance."""
        self._model_id = model_id

    def is_configured(self) -> bool:
        """Check whether the active model has a configured API key."""
        return bool(self._settings.resolve_groq_credential(self._model_id))

    def is_configured_for_model(self, model_id: str) -> bool:
        """Check whether a specific model has its mapped API key configured."""
        return bool(self._settings.resolve_groq_credential(model_id))

    def _get_client_for_model(self, model_id: Optional[str] = None) -> Any:
        """Lazy-initialize a Groq client for the specified model's credential."""
        target_model = model_id or self._model_id
        api_key = self._settings.resolve_groq_credential(target_model)

        if not api_key:
            cred_name = "GROQ_QWEN_API_KEY" if "qwen" in target_model.lower() else "GROQ_API_KEY"
            raise ProviderAuthError(
                f"Groq API key for '{target_model}' ({cred_name}) is not configured",
                provider=self.name,
            )

        if api_key not in self._clients:
            try:
                from groq import AsyncGroq

                self._clients[api_key] = AsyncGroq(api_key=api_key, timeout=45.0)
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

        return self._clients[api_key]

    def _get_client(self) -> Any:
        """Backward-compatible client accessor for default active model."""
        return self._get_client_for_model(self._model_id)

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

    def _build_messages(
        self, request: InferenceRequest, model_id: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """Convert normalized messages to Groq/OpenAI message format with multimodal support."""
        messages: list[dict[str, Any]] = []
        target_model = (model_id or self._model_id).lower()
        is_qwen = "qwen" in target_model

        for msg in request.messages:
            if msg.role == MessageRole.SYSTEM:
                messages.append({"role": "system", "content": msg.content or ""})
            elif msg.role == MessageRole.USER:
                content = msg.content or ""
                # Check for image data URLs if Qwen vision model is active
                if is_qwen and ("data:image/" in content or "http" in content and any(ext in content.lower() for ext in (".png", ".jpg", ".jpeg", ".webp"))):
                    parts: list[dict[str, Any]] = []
                    lines = content.split("\n")
                    text_lines = []
                    image_count = 0

                    for line in lines:
                        trimmed = line.strip()
                        if trimmed.startswith("data:image/") or (trimmed.startswith("http") and any(trimmed.lower().endswith(ext) for ext in (".png", ".jpg", ".jpeg", ".webp"))):
                            if image_count < 3:  # Hard limit of 3 images for Groq Qwen
                                parts.append({"type": "image_url", "image_url": {"url": trimmed}})
                                image_count += 1
                        else:
                            text_lines.append(line)

                    clean_text = "\n".join(text_lines).strip()
                    if clean_text:
                        parts.insert(0, {"type": "text", "text": clean_text})

                    if parts:
                        messages.append({"role": "user", "content": parts})
                    else:
                        messages.append({"role": "user", "content": content})
                else:
                    messages.append({"role": "user", "content": content})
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
        """Send inference request to Groq with model-specific parameter handling."""
        target_model = request.model or self._model_id
        client = self._get_client_for_model(target_model)
        start = time.monotonic()

        try:
            messages = self._build_messages(request, target_model)
            kwargs: dict[str, Any] = {
                "model": target_model,
                "messages": messages,
                "temperature": request.temperature,
            }
            if "qwen" in target_model.lower():
                max_cap = 16384
                kwargs["max_tokens"] = min(request.max_tokens or 2048, max_cap)
            else:
                kwargs["max_tokens"] = min(request.max_tokens or 4096, 4096)

            # Model-specific parameter handling
            if "qwen" in target_model.lower():
                # Groq Qwen dual-mode reasoning:
                # 'parsed' separates chain-of-thought into message.reasoning while keeping message.content clean
                # Note: 'raw' is not supported with tools or json_mode and causes a 400 error.
                kwargs["reasoning_format"] = "parsed"

            if request.tools:
                kwargs["tools"] = self.translate_tools(request.tools)
                kwargs["tool_choice"] = "auto"

            response = await asyncio.wait_for(client.chat.completions.create(**kwargs), timeout=45.0)
            latency_ms = (time.monotonic() - start) * 1000

            return self._normalize_response(response, latency_ms, target_model)

        except ProviderUnavailableError:
            raise
        except Exception as e:
            err_str = str(e).lower()
            if ("429" in err_str or "rate" in err_str or "quota" in err_str):
                fallback_model = None
                if target_model != "qwen/qwen3.8-27b" and self._settings.groq_qwen_api_key:
                    fallback_model = "qwen/qwen3.8-27b"
                elif target_model == "qwen/qwen3.8-27b" and self._settings.groq_api_key:
                    fallback_model = "openai/gpt-oss-120b"

                if fallback_model:
                    logger.warning("Groq rate limit on %s — attempting cross-model fallback to %s", target_model, fallback_model)
                    try:
                        client = self._get_client_for_model(fallback_model)
                        messages = self._build_messages(request, fallback_model)
                        fallback_kwargs = dict(kwargs)
                        fallback_kwargs["model"] = fallback_model
                        fallback_kwargs["messages"] = messages
                        if "qwen" in fallback_model.lower():
                            fallback_kwargs["reasoning_format"] = "parsed"
                            fallback_kwargs["max_tokens"] = min(request.max_tokens or 1200, 16384)
                        else:
                            fallback_kwargs.pop("reasoning_format", None)
                            fallback_kwargs["max_tokens"] = min(request.max_tokens or 4096, 4096)
                        response = await asyncio.wait_for(client.chat.completions.create(**fallback_kwargs), timeout=45.0)
                        latency_ms = (time.monotonic() - start) * 1000
                        norm_resp = self._normalize_response(response, latency_ms, fallback_model)
                        norm_resp.requested_model = target_model
                        norm_resp.fallback_used = True
                        norm_resp.fallback_reason = f"Cross-model Groq failover from {target_model} (rate limit)"
                        return norm_resp
                    except Exception as inner_e:
                        logger.warning("Cross-model fallback to %s failed: %s", fallback_model, inner_e)
            self._classify_and_raise(e)
            raise  # unreachable, but satisfies type checker

    def _normalize_response(
        self, response: Any, latency_ms: float, target_model: str
    ) -> InferenceResponse:
        """Convert Groq response to normalized format."""
        choice = response.choices[0] if response.choices else None

        tool_calls: list[ToolCallRequest] = []
        text: str | None = None
        finish_reason: str | None = None
        safe_diagnostics: dict[str, str] = {}

        if choice:
            finish_reason = choice.finish_reason
            msg = choice.message

            if msg.content:
                text = msg.content

            # Internal chain-of-thought reasoning from Groq reasoning models
            # Stored safely in diagnostics; never leaks raw internal thoughts into text
            if hasattr(msg, "reasoning") and msg.reasoning:
                safe_diagnostics["reasoning_length"] = str(len(msg.reasoning))
                safe_diagnostics["reasoning_present"] = "true"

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
                        tool_args = next(
                            (extracted[k] for k in ("tool_arguments", "arguments", "args") if k in extracted and isinstance(extracted[k], dict)),
                            None,
                        )
                        if tool_args is None:
                            tool_args = {
                                k: v for k, v in extracted.items()
                                if k not in {"action", "tool_name", "tool", "name", "call_id", "rationale", "text", "tool_arguments", "arguments", "args"}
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
            model=target_model,
            kind=kind,
            tool_calls=tool_calls,
            text=text,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
            safe_diagnostics=safe_diagnostics,
        )

    def _classify_and_raise(self, error: Exception) -> None:
        """Classify Groq errors into the TORQ error taxonomy."""
        error_str = str(error).lower()
        error_type = type(error).__name__

        if "401" in error_str or "invalid" in error_str and "key" in error_str:
            raise ProviderAuthError(f"Groq auth error: {error_type}", provider=self.name)

        if "429" in error_str or "rate" in error_str or "quota" in error_str:
            retry_after = 2.0
            import re
            m = re.search(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s", error_str)
            if m:
                try:
                    mins = float(m.group(1)) if m.group(1) else 0.0
                    secs = float(m.group(2)) if m.group(2) else 0.0
                    retry_after = mins * 60.0 + secs
                except Exception:
                    pass
            elif "tpd" in error_str or "day" in error_str:
                retry_after = 3600.0
            raise ProviderQuotaError(
                f"Groq rate/quota limit: {error_type}",
                provider=self.name,
                retry_after_seconds=retry_after,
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
        """Lightweight non-inference health check for Groq.

        Zero token generation: verifies credential presence and queries model metadata
        via client.models.retrieve() without consuming inference tokens or budget.
        """
        if not self.is_configured():
            return ProviderHealth.UNCONFIGURED
        try:
            client = self._get_client_for_model(self._model_id)
            model_info = await client.models.retrieve(self._model_id)
            if model_info and getattr(model_info, "id", None):
                return ProviderHealth.HEALTHY
            return ProviderHealth.DEGRADED
        except Exception as e:
            err_str = str(e).lower()
            if "401" in err_str or "auth" in err_str or "key" in err_str:
                return ProviderHealth.UNAVAILABLE
            if "404" in err_str or "not found" in err_str:
                return ProviderHealth.UNAVAILABLE
            logger.debug("Groq health check non-destructive probe: %s", e)
            return ProviderHealth.DEGRADED

    async def aclose(self) -> None:
        """Close all cached AsyncGroq HTTP clients cleanly on shutdown."""
        for client in list(self._clients.values()):
            try:
                if hasattr(client, "close"):
                    await client.close()
            except Exception:
                pass
        self._clients.clear()
