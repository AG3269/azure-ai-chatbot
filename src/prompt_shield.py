"""
prompt_shield.py — Azure AI Content Safety / Prompt Shield integration.

This module provides the content-safety gate that MUST run before every LLM
call. It checks both the user's message and any retrieved RAG documents for
prompt-injection attacks. If an attack is detected the caller must return a
safe refusal and must NOT call the LLM.

Design notes:
- Uses azure-ai-contentsafety SDK's ContentSafetyClient (sync) wrapped in
  asyncio.to_thread so the FastAPI event loop is never blocked.
- Fails CLOSED: if the Content Safety service is unreachable the function
  raises an exception, and the caller should block the request rather than
  silently degrading.
- Structured logging records every call with timestamp, result, and latency.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass

from azure.ai.contentsafety import ContentSafetyClient
from azure.core.credentials import TokenCredential
from azure.core.exceptions import HttpResponseError
from azure.core.rest import HttpRequest

logger = logging.getLogger(__name__)


# ── Result Model ──────────────────────────────────────────────────────────────

@dataclass
class ShieldResult:
    """Outcome of a Prompt Shield evaluation."""

    is_blocked: bool
    attack_detected_in_user_prompt: bool = False
    attack_detected_in_documents: bool = False
    reason: str | None = None


# ── Client Wrapper ────────────────────────────────────────────────────────────

class PromptShieldClient:
    """
    Thin async wrapper around the Azure AI Content Safety SDK.

    Wraps the synchronous SDK calls in asyncio.to_thread so they are safe
    to call from an async FastAPI endpoint without blocking the event loop.
    """

    # Prompt Shield REST API version (GA endpoint)
    _API_VERSION = "2024-09-01"
    _API_PATH = "contentsafety/text:shieldPrompt"

    def __init__(self, endpoint: str, credential: TokenCredential) -> None:
        """
        Initialise the Prompt Shield client.

        Args:
            endpoint: Content Safety service endpoint URL.
            credential: Azure credential (DefaultAzureCredential recommended).
        """
        self._client = ContentSafetyClient(endpoint=endpoint, credential=credential)
        self._endpoint = endpoint.rstrip("/")
        logger.info("PromptShieldClient initialised for endpoint: %s", endpoint)

    async def check_prompt_shield(
        self,
        user_message: str,
        documents: list[str] | None = None,
    ) -> ShieldResult:
        """
        Evaluate a user message (and optional retrieved documents) with Prompt Shield.

        The function sends the user prompt and any grounding documents to the
        Azure AI Content Safety Prompt Shield endpoint. If an injection attack
        is detected in either the user prompt or the documents, ``is_blocked``
        will be True.

        This function FAILS CLOSED: any SDK or network error raises an
        exception. The caller must treat that as a block.

        Args:
            user_message: The raw user input to evaluate.
            documents: Optional list of document strings retrieved from search.
                       These are checked for indirect prompt injection.

        Returns:
            ShieldResult indicating whether the request should be blocked.

        Raises:
            RuntimeError: If the Content Safety service returns an error.
        """
        start_time = time.monotonic()
        docs = documents or []

        # The API requires at least one non-empty field
        if not user_message.strip() and not docs:
            return ShieldResult(is_blocked=False, reason="Empty input — skipped shield check.")

        try:
            result = await asyncio.to_thread(
                self._call_shield_sync, user_message, docs
            )
        except Exception as exc:
            latency_ms = (time.monotonic() - start_time) * 1000
            logger.error(
                "PromptShield call FAILED after %.1fms: %s",
                latency_ms,
                exc,
                exc_info=True,
            )
            # Fail closed — propagate the error so the caller blocks the request
            raise RuntimeError(f"Content Safety service error: {exc}") from exc

        latency_ms = (time.monotonic() - start_time) * 1000
        logger.info(
            "PromptShield result: blocked=%s, user_attack=%s, doc_attack=%s, latency=%.1fms",
            result.is_blocked,
            result.attack_detected_in_user_prompt,
            result.attack_detected_in_documents,
            latency_ms,
        )
        return result

    def _call_shield_sync(
        self, user_message: str, documents: list[str]
    ) -> ShieldResult:
        """
        Synchronous REST call to the Prompt Shield endpoint — run inside asyncio.to_thread.

        Calls POST /contentsafety/text:shieldPrompt using the SDK's send_request
        helper so existing credential/transport handling is reused.

        Args:
            user_message: User input text.
            documents: Retrieved RAG document strings.

        Returns:
            ShieldResult parsed from the API response.

        Raises:
            RuntimeError: On API-level or network errors.
        """
        body = {"userPrompt": user_message}
        if documents:
            body["documents"] = documents

        request = HttpRequest(
            method="POST",
            url=f"{self._endpoint}/{self._API_PATH}",
            params={"api-version": self._API_VERSION},
            headers={"Content-Type": "application/json"},
            content=json.dumps(body).encode(),
        )

        try:
            response = self._client.send_request(request)
            response.raise_for_status()
            data = response.json()
        except HttpResponseError as exc:
            raise RuntimeError(str(exc)) from exc
        except Exception as exc:
            raise RuntimeError(str(exc)) from exc

        # Parse response JSON
        user_attack = False
        doc_attack = False
        reason_parts: list[str] = []

        user_analysis = data.get("userPromptAnalysis", {})
        if user_analysis.get("attackDetected", False):
            user_attack = True
            reason_parts.append("Prompt injection detected in user message.")

        for doc_analysis in data.get("documentsAnalysis", []):
            if doc_analysis.get("attackDetected", False):
                doc_attack = True
                break
        if doc_attack:
            reason_parts.append("Prompt injection detected in retrieved documents.")

        is_blocked = user_attack or doc_attack
        reason = " ".join(reason_parts) if reason_parts else None

        return ShieldResult(
            is_blocked=is_blocked,
            attack_detected_in_user_prompt=user_attack,
            attack_detected_in_documents=doc_attack,
            reason=reason,
        )
