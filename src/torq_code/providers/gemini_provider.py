"""Gemini provider adapter using the official google-genai SDK.

Translates between TORQ normalized contracts and the Google Gen AI
SDK types. Uses native function-calling where supported.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
import uuid
from typing import Any

from torq_code.config import Settings, ThinkingLevel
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


class GeminiProvider(BaseProvider):
    """Google Gemini API provider adapter.

    Uses the official google-genai SDK with native function-calling
    and thinking level support.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: Any = None
        self._model_id = settings.gemini_model
        self._thinking_level = settings.gemini_thinking_level

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def model_id(self) -> str:
        return self._model_id

    def is_configured(self) -> bool:
        return bool(self._settings.gemini_api_key)

    def _get_client(self) -> Any:
        """Lazy-initialize the Gemini client."""
        if self._client is None:
            if not self.is_configured():
                raise ProviderUnavailableError(
                    "Gemini API key not configured", provider=self.name
                )
            try:
                from google import genai

                self._client = genai.Client(api_key=self._settings.gemini_api_key)
            except ImportError:
                raise ProviderUnavailableError(
                    "google-genai SDK not installed. Run: pip install google-genai",
                    provider=self.name,
                )
            except Exception as e:
                raise ProviderUnavailableError(
                    f"Failed to initialize Gemini client: {type(e).__name__}",
                    provider=self.name,
                )
        return self._client

    def translate_tools(self, tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        """Translate TORQ tool definitions to Gemini function declarations."""
        declarations = []
        for tool in tools:
            declarations.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            })
        return declarations

    def _build_contents(self, request: InferenceRequest) -> list[dict[str, Any]]:
        """Convert normalized messages to Gemini content format.

        Preserves thought_signature on function_call parts (required by Gemini 3+)
        and maps tool_call_id back to the original function name for function_response.
        Consecutive TOOL messages are grouped into a single user turn to match
        parallel function calls 1:1.
        """
        contents: list[dict[str, Any]] = []
        call_id_to_name: dict[str, str] = {}

        for msg in request.messages:
            if msg.role == MessageRole.SYSTEM:
                # System messages handled via system_instruction in generate_content
                continue
            elif msg.role == MessageRole.USER:
                contents.append({"role": "user", "parts": [{"text": msg.content or ""}]})
            elif msg.role == MessageRole.ASSISTANT:
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        if tc.call_id:
                            call_id_to_name[tc.call_id] = tc.name
                        fc_part: dict[str, Any] = {
                            "function_call": {
                                "name": tc.name,
                                "args": tc.arguments,
                            }
                        }
                        if tc.thought_signature:
                            try:
                                fc_part["thought_signature"] = base64.b64decode(tc.thought_signature)
                            except Exception:
                                fc_part["thought_signature"] = tc.thought_signature
                        else:
                            # Allow cross-provider failover into Gemini when earlier calls came from Groq/Ollama
                            fc_part["thought_signature"] = b"skip_thought_signature_validator"
                        parts.append(fc_part)
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif msg.role == MessageRole.TOOL:
                func_name = call_id_to_name.get(msg.tool_call_id or "", msg.tool_call_id or "unknown")
                resp_part = {
                    "function_response": {
                        "name": func_name,
                        "response": {"result": msg.content or ""},
                    }
                }
                if contents and contents[-1].get("role") == "user" and any(
                    "function_response" in p for p in contents[-1].get("parts", [])
                ):
                    contents[-1]["parts"].append(resp_part)
                else:
                    contents.append({
                        "role": "user",
                        "parts": [resp_part],
                    })

        return contents

    def _get_system_instruction(self, request: InferenceRequest) -> str | None:
        """Extract system instruction from messages."""
        system_parts = [
            msg.content for msg in request.messages
            if msg.role == MessageRole.SYSTEM and msg.content
        ]
        return "\n\n".join(system_parts) if system_parts else None

    def _build_config(self, request: InferenceRequest) -> dict[str, Any]:
        """Build Gemini generation config."""
        config: dict[str, Any] = {}

        if request.temperature is not None:
            config["temperature"] = request.temperature
        if request.max_tokens is not None:
            config["max_output_tokens"] = request.max_tokens

        # Apply thinking level
        budget_map = {
            "LOW": 1024,
            "MEDIUM": 2048,
            "HIGH": 4096,
        }
        thinking_level = request.thinking_level or self._thinking_level.value
        if isinstance(thinking_level, str) and thinking_level.upper() in budget_map:
            config["thinking_config"] = {"thinking_budget": budget_map[thinking_level.upper()]}
        elif isinstance(thinking_level, int):
            config["thinking_config"] = {"thinking_budget": thinking_level}

        return config

    async def complete(self, request: InferenceRequest) -> InferenceResponse:
        """Send inference request to Gemini and normalize the response."""
        client = self._get_client()
        start = time.monotonic()

        try:
            from google import genai
            from google.genai import types

            # Build the request components
            contents = self._build_contents(request)
            system_instruction = self._get_system_instruction(request)
            gen_config = self._build_config(request)
            target_model = (request.model or "").strip() or self._model_id

            # Prepare kwargs
            kwargs: dict[str, Any] = {
                "model": target_model,
                "contents": contents,
            }
            if system_instruction:
                kwargs["config"] = types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    **gen_config,
                )
            elif gen_config:
                kwargs["config"] = types.GenerateContentConfig(**gen_config)

            # Add tools if provided
            if request.tools:
                tool_declarations = self.translate_tools(request.tools)
                if "config" in kwargs:
                    # Tools go into the config
                    kwargs["config"].tools = [
                        types.Tool(function_declarations=[
                            types.FunctionDeclaration(**decl) for decl in tool_declarations
                        ])
                    ]
                else:
                    kwargs["config"] = types.GenerateContentConfig(
                        tools=[types.Tool(function_declarations=[
                            types.FunctionDeclaration(**decl) for decl in tool_declarations
                        ])],
                    )

            # Make the API call with timeout
            response = await asyncio.wait_for(
                client.aio.models.generate_content(**kwargs),
                timeout=self._settings.model_request_timeout_seconds,
            )

            latency_ms = (time.monotonic() - start) * 1000

            return self._normalize_response(response, latency_ms, model_id=target_model)

        except ProviderUnavailableError:
            raise
        except Exception as e:
            latency_ms = (time.monotonic() - start) * 1000
            return self._classify_and_raise(e, latency_ms)

    def _normalize_response(
        self,
        response: Any,
        latency_ms: float,
        model_id: str | None = None,
    ) -> InferenceResponse:
        """Convert Gemini response to normalized InferenceResponse."""
        tool_calls: list[ToolCallRequest] = []
        text_parts: list[str] = []

        # Extract from candidates
        if response.candidates:
            candidate = response.candidates[0]
            if candidate.content and candidate.content.parts:
                for part in candidate.content.parts:
                    if hasattr(part, "function_call") and part.function_call:
                        fc = part.function_call
                        ts = getattr(part, "thought_signature", None)
                        ts_b64: str | None = None
                        if isinstance(ts, (bytes, bytearray)):
                            ts_b64 = base64.b64encode(bytes(ts)).decode("ascii")
                        elif isinstance(ts, str) and ts:
                            ts_b64 = ts
                        fc_id = getattr(fc, "id", None) or f"fc_{uuid.uuid4().hex[:8]}"
                        tool_calls.append(ToolCallRequest(
                            call_id=fc_id,
                            name=fc.name,
                            arguments=dict(fc.args) if fc.args else {},
                            thought_signature=ts_b64,
                        ))
                    elif hasattr(part, "text") and part.text:
                        # Skip thinking text if present
                        if not (hasattr(part, "thought") and part.thought):
                            text_parts.append(part.text)

        # Determine response kind
        if tool_calls:
            kind = ResponseKind.TOOL_CALLS
        elif text_parts:
            kind = ResponseKind.FINAL
        else:
            kind = ResponseKind.FINAL

        # Extract usage
        usage = None
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            um = response.usage_metadata
            usage = TokenUsage(
                prompt_tokens=getattr(um, "prompt_token_count", None),
                completion_tokens=getattr(um, "candidates_token_count", None),
                total_tokens=getattr(um, "total_token_count", None),
            )

        # Extract finish reason
        finish_reason = None
        if response.candidates and hasattr(response.candidates[0], "finish_reason"):
            finish_reason = str(response.candidates[0].finish_reason)

        return InferenceResponse(
            provider=self.name,
            model=model_id or self._model_id,
            kind=kind,
            tool_calls=tool_calls,
            text="\n".join(text_parts) if text_parts else None,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
        )

    def _classify_and_raise(self, error: Exception, latency_ms: float) -> InferenceResponse:
        """Classify a Gemini SDK exception into the TORQ error taxonomy."""
        error_str = str(error).lower()
        error_type = type(error).__name__

        # Check for quota / rate limits first to avoid misclassifying advisory text
        if "429" in error_str or "quota" in error_str or "rate" in error_str or "resource_exhausted" in error_str or "exhausted" in error_str:
            # Try to extract retry-after
            retry_after: float | None = None
            if "retry" in error_str:
                import re
                match = re.search(r"retry.*?(\d+(?:\.\d+)?)", error_str)
                if match:
                    try:
                        retry_after = float(match.group(1))
                    except Exception:
                        pass
            raise ProviderQuotaError(
                f"Gemini quota/rate limit: {error_type}",
                provider=self.name,
                retry_after_seconds=retry_after,
            )

        # Check for authentication / permission errors
        if "invalid" in error_str and ("api_key" in error_str or "api key" in error_str):
            raise ProviderAuthError(
                f"Gemini authentication failed: {error_type}",
                provider=self.name,
            )

        if "401" in error_str or "403" in error_str or "permission" in error_str:
            raise ProviderAuthError(
                f"Gemini auth error: {error_type}",
                provider=self.name,
            )

        if "safety" in error_str or "blocked" in error_str or "harmful" in error_str:
            raise ProviderSafetyRefusalError(
                f"Gemini safety refusal: {error_type}",
                provider=self.name,
            )

        if any(kw in error_str for kw in ("500", "502", "503", "504", "internal", "unavailable")):
            raise ProviderTransientError(
                f"Gemini server error: {error_type}",
                provider=self.name,
            )

        if any(kw in error_str for kw in ("timeout", "timed out", "deadline")):
            raise ProviderTransientError(
                f"Gemini timeout: {error_type}",
                provider=self.name,
            )

        if any(kw in error_str for kw in ("connection", "network", "dns", "resolve")):
            raise ProviderTransientError(
                f"Gemini connection error: {error_type}",
                provider=self.name,
            )

        # Catch malformed response issues
        if any(kw in error_str for kw in ("parse", "decode", "json", "invalid response")):
            raise ProviderResponseError(
                f"Gemini response parsing error: {error_type}",
                provider=self.name,
            )

        # Unknown error — treat as transient for failover eligibility
        logger.warning(
            "Unclassified Gemini error: %s: %s", error_type, error_str[:200]
        )
        raise ProviderTransientError(
            f"Gemini unexpected error: {error_type}",
            provider=self.name,
        )

    async def health_check(self) -> ProviderHealth:
        """Lightweight health check for Gemini."""
        if not self.is_configured():
            return ProviderHealth.UNCONFIGURED
        try:
            client = self._get_client()
            from google.genai import types

            # Minimal request to verify connectivity
            response = await client.aio.models.generate_content(
                model=self._model_id,
                contents=[{"role": "user", "parts": [{"text": "ping"}]}],
                config=types.GenerateContentConfig(max_output_tokens=5),
            )
            if response.candidates:
                return ProviderHealth.HEALTHY
            return ProviderHealth.DEGRADED
        except Exception as e:
            logger.debug("Gemini health check failed: %s", e)
            return ProviderHealth.UNAVAILABLE

    async def aclose(self) -> None:
        """Close cached Gemini async/sync client resources cleanly on shutdown."""
        if self._client is not None:
            try:
                aio = getattr(self._client, "aio", None)
                if aio is not None and hasattr(aio, "aclose"):
                    await aio.aclose()
                elif hasattr(self._client, "close"):
                    self._client.close()
            except Exception:
                pass
            self._client = None
