"""ModelGateway — provider-independent inference routing.

Routes requests through the configured provider cascade
(Gemini → Groq → Ollama), handling failover, retry, and
circuit breaker logic. The Agent Controller only interacts
with the gateway; it never instantiates providers directly.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from torq_code.config import ProviderName, Settings
from torq_code.errors import (
    ProviderError,
    ProviderUnavailableError,
    CloudConsentError,
    TorqError,
)
from torq_code.gateway import InferenceRequest, InferenceResponse, ProviderHealth
from torq_code.gateway.circuit_breaker import CircuitBreaker, CircuitState
from torq_code.gateway.error_classifier import ErrorAction, classify_error
from torq_code.providers import BaseProvider
from torq_code.providers.gemini_provider import GeminiProvider
from torq_code.providers.groq_provider import GroqProvider
from torq_code.providers.ollama_provider import OllamaProvider

logger = logging.getLogger(__name__)


class ModelGateway:
    """Provider-independent inference gateway.

    Manages the provider cascade, circuit breakers, run-level
    stickiness, and failover logic per v4 §5.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

        # Initialize provider adapters
        self._providers: dict[ProviderName, BaseProvider] = {
            ProviderName.GEMINI: GeminiProvider(settings),
            ProviderName.GROQ: GroqProvider(settings),
            ProviderName.OLLAMA: OllamaProvider(settings),
        }

        # Circuit breakers per provider
        self._circuit_breakers: dict[ProviderName, CircuitBreaker] = {
            name: CircuitBreaker(provider_name=name.value)
            for name in ProviderName
        }

        # Run-level stickiness: once a provider is selected for a run,
        # stick with it unless it fails
        self._sticky_provider: ProviderName | None = None

        # Event log for provider switches
        self._switch_events: list[dict[str, str]] = []

    @property
    def active_provider(self) -> ProviderName | None:
        """Currently active (sticky) provider for this run."""
        return self._sticky_provider

    @property
    def switch_events(self) -> list[dict[str, str]]:
        """Log of provider switch events."""
        return list(self._switch_events)

    def _is_cloud_provider(self, name: ProviderName) -> bool:
        """Check if a provider requires cloud consent."""
        return name in (ProviderName.GEMINI, ProviderName.GROQ)

    def _check_cloud_consent(self, name: ProviderName) -> None:
        """Verify cloud inference is allowed before using a cloud provider."""
        if self._is_cloud_provider(name) and not self._settings.allow_cloud_inference:
            raise CloudConsentError(
                f"Cloud inference not enabled. Set ALLOW_CLOUD_INFERENCE=true "
                f"to use {name.value}. Data sent to cloud providers may be used "
                f"per their terms of service."
            )

    def _get_ordered_providers(self) -> list[ProviderName]:
        """Get providers in order, respecting stickiness and circuit breakers."""
        order = list(self._settings.model_provider_order)

        # If we have a sticky provider, try it first
        if self._sticky_provider and self._sticky_provider in order:
            order.remove(self._sticky_provider)
            order.insert(0, self._sticky_provider)

        return order

    async def complete(self, request: InferenceRequest) -> InferenceResponse:
        """Route an inference request through the provider cascade.

        Implements:
        - Run-level stickiness (§5.6)
        - Circuit breaker checks
        - Cloud consent checks
        - Bounded retry on retryable errors
        - Failover on eligible errors
        - Direct surfacing of non-failover errors
        """
        providers = self._get_ordered_providers()

        # If request explicitly specifies a preferred provider, prioritize it
        if request.provider:
            try:
                preferred_enum = ProviderName(request.provider)
                if preferred_enum in providers:
                    providers.remove(preferred_enum)
                    providers.insert(0, preferred_enum)
            except ValueError:
                pass

        primary_provider = providers[0]
        primary_provider_name = request.provider or primary_provider.value
        primary_model = request.model or self._providers[primary_provider].model_id

        last_error: Exception | None = None

        for provider_name in providers:
            provider = self._providers[provider_name]
            breaker = self._circuit_breakers[provider_name]

            # Check configuration for specific model or default provider model
            if provider_name == ProviderName.GROQ and request.model:
                if not provider.is_configured_for_model(request.model):
                    logger.debug("Skipping %s for model %s: not configured", provider_name.value, request.model)
                    last_error = ProviderUnavailableError(
                        f"Groq API key for model '{request.model}' not configured",
                        provider=provider_name.value,
                    )
                    # Prevent silent fallback to other providers when Qwen or a specific Groq model is explicitly requested
                    if request.provider == "groq" or (request.model and "qwen" in request.model.lower()):
                        raise ProviderAuthError(
                            f"GROQ_QWEN_API_KEY is not configured for model '{request.model}'. Please configure it in .env",
                            provider=provider_name.value,
                        )
                    continue
            elif not provider.is_configured():
                logger.debug("Skipping %s: not configured", provider_name.value)
                continue

            # Skip if circuit breaker is open
            if not breaker.is_available:
                logger.debug("Skipping %s: circuit breaker open", provider_name.value)
                continue

            # Check cloud consent
            try:
                self._check_cloud_consent(provider_name)
            except CloudConsentError:
                logger.debug("Skipping %s: cloud consent not given", provider_name.value)
                continue

            # Attempt the request with bounded retry
            try:
                response = await self._attempt_with_retry(
                    provider, breaker, request
                )

                # Success — establish stickiness and record requested vs actual model identity
                response.requested_provider = primary_provider_name
                response.requested_model = primary_model

                if provider_name.value != primary_provider_name or (request.model and response.model != request.model):
                    response.fallback_used = True
                    response.fallback_reason = (
                        f"Failover from {primary_provider_name} ({primary_model}): {last_error or 'unavailable'}"
                    )
                else:
                    response.fallback_used = False
                    response.fallback_reason = None

                if self._sticky_provider != provider_name:
                    from_name = self._sticky_provider.value if self._sticky_provider is not None else providers[0].value
                    if from_name != provider_name.value:
                        self._switch_events.append({
                            "from": from_name,
                            "to": provider_name.value,
                            "reason": f"failover from {from_name}",
                        })
                    self._sticky_provider = provider_name

                breaker.record_success()
                return response

            except ProviderError as e:
                last_error = e
                classified = classify_error(e)

                if classified.action == ErrorAction.SURFACE:
                    # Non-failover error — do not try other providers
                    raise

                # Record failure in circuit breaker
                breaker.record_failure()

                logger.info(
                    "Provider %s failed (%s): %s — trying next",
                    provider_name.value,
                    classified.action.value,
                    classified.reason,
                )
                continue

            except Exception as e:
                last_error = e
                breaker.record_failure()
                logger.warning(
                    "Unexpected error from %s: %s — trying next",
                    provider_name.value,
                    type(e).__name__,
                )
                continue

        # All providers exhausted
        if last_error:
            raise ProviderUnavailableError(
                f"All providers exhausted. Last error: {last_error}",
                provider="gateway",
            )
        raise ProviderUnavailableError(
            "No configured providers available. Run 'torq doctor' to check setup.",
            provider="gateway",
        )

    async def _attempt_with_retry(
        self,
        provider: BaseProvider,
        breaker: CircuitBreaker,
        request: InferenceRequest,
    ) -> InferenceResponse:
        """Attempt a request with bounded retry on retryable errors."""
        max_retries = 2
        last_error: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                return await provider.complete(request)
            except ProviderError as e:
                classified = classify_error(e)

                if classified.action == ErrorAction.RETRY and attempt < max_retries:
                    # Bounded retry with short backoff
                    wait = min(2 ** attempt, 5)  # 1s, 2s max
                    logger.debug(
                        "Retrying %s (attempt %d/%d) after %ds: %s",
                        provider.name,
                        attempt + 1,
                        max_retries,
                        wait,
                        classified.reason,
                    )
                    await asyncio.sleep(wait)
                    last_error = e
                    continue

                # Not retryable or retries exhausted — propagate for failover
                raise

        # Should not reach here, but satisfy type checker
        if last_error:
            raise last_error
        raise ProviderUnavailableError(
            f"Retry exhausted for {provider.name}", provider=provider.name
        )

    async def health_check_all(self) -> dict[str, dict[str, Any]]:
        """Check health of all providers. Used by `torq doctor`."""
        results: dict[str, dict[str, Any]] = {}

        for name, provider in self._providers.items():
            breaker = self._circuit_breakers[name]
            health = await provider.health_check()

            results[name.value] = {
                "configured": provider.is_configured(),
                "health": health.value,
                "model": provider.model_id,
                "circuit_breaker": breaker.get_status(),
                "is_cloud": self._is_cloud_provider(name),
                "cloud_consent": (
                    self._settings.allow_cloud_inference
                    if self._is_cloud_provider(name)
                    else "n/a"
                ),
            }

        return results

    def get_status(self) -> dict[str, Any]:
        """Safe status for display."""
        return {
            "active_provider": self._sticky_provider.value if self._sticky_provider else None,
            "provider_order": [p.value for p in self._settings.model_provider_order],
            "cloud_inference_enabled": self._settings.allow_cloud_inference,
            "cloud_code_context_enabled": self._settings.allow_cloud_code_context,
            "switch_events": self._switch_events,
            "circuit_breakers": {
                name.value: breaker.get_status()
                for name, breaker in self._circuit_breakers.items()
            },
        }

    def reset_sticky(self) -> None:
        """Reset provider stickiness (e.g. for a new run)."""
        self._sticky_provider = None

    def reset_all(self) -> None:
        """Reset all state including circuit breakers."""
        self._sticky_provider = None
        self._switch_events.clear()
        for breaker in self._circuit_breakers.values():
            breaker.reset()
