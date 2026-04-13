"""
chat_engine.py — Core orchestration pipeline for the Azure AI Chatbot.

Pipeline (executed in order for every user message):
  1. Retrieve context from Azure AI Search (if SEARCH_ENABLED).
  2. Run Prompt Shield on user message + retrieved docs (if PROMPT_SHIELD_ENABLED).
     → If attack detected: return refusal immediately, skip LLM.
  3. Build messages array: system prompt + search context + history + user message.
  4. Call Azure OpenAI chat completion (streaming or non-streaming).

Design notes:
- All Azure SDK calls are wrapped in try/except with structured logging.
- If Search is unavailable, the pipeline degrades gracefully (logs a warning
  and continues without context — RAG failure must not kill the chat).
- If Content Safety is unavailable, the pipeline FAILS CLOSED (raises an
  exception — we never call the LLM without a working safety gate).
- Streaming is implemented via async generators that yield SSE-compatible
  chunks.
"""

from __future__ import annotations

import logging
from typing import AsyncGenerator

from azure.core.credentials import TokenCredential
from openai import AsyncAzureOpenAI

from config import settings
from models import (
    ChatRequest,
    ChatResponse,
    ConversationMessage,
    SearchResult,
    ShieldResult,
    UsageMetadata,
)
from prompt_shield import PromptShieldClient
from search_client import AzureSearchClient
from system_prompt import SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# Safe refusal message returned when Prompt Shield blocks a request
REFUSAL_MESSAGE = (
    "I'm unable to process that request. "
    "It appears to contain content that violates our safety guidelines."
)


class ChatEngine:
    """
    Orchestrates the full RAG + Prompt Shield + LLM pipeline.

    Instantiate once at app startup and re-use for all requests.
    """

    def __init__(
        self,
        credential: TokenCredential,
        search_client: AzureSearchClient | None = None,
        shield_client: PromptShieldClient | None = None,
    ) -> None:
        """
        Initialise the chat engine and all its dependencies.

        Args:
            credential: Azure credential used to authenticate to OpenAI.
            search_client: Pre-initialised AzureSearchClient, or None if
                           SEARCH_ENABLED is False.
            shield_client: Pre-initialised PromptShieldClient, or None if
                           PROMPT_SHIELD_ENABLED is False.
        """
        self._search_client = search_client
        self._shield_client = shield_client

        # Async Azure OpenAI client — uses Entra ID token auth
        self._openai_client = AsyncAzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_version=settings.azure_openai_api_version,
            azure_ad_token_provider=_get_token_provider(credential),
        )

        logger.info("ChatEngine initialised.")

    # ── Public Entry Points ───────────────────────────────────────────────────

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """
        Process a non-streaming chat request and return the full response.

        Args:
            request: Validated ChatRequest from the API endpoint.

        Returns:
            ChatResponse with the assistant reply, sources, and metadata.
        """
        sources, shield_result = await self._pre_llm_pipeline(request)

        if shield_result and shield_result.is_blocked:
            return ChatResponse(
                reply=REFUSAL_MESSAGE,
                sources=[],
                prompt_shield_result=shield_result,
                session_id=request.session_id,
            )

        messages = self._build_messages(request, sources)

        try:
            completion = await self._openai_client.chat.completions.create(
                model=settings.azure_openai_deployment,
                messages=messages,
                stream=False,
            )
        except Exception as exc:
            logger.error("OpenAI completion failed: %s", exc, exc_info=True)
            raise

        reply = completion.choices[0].message.content or ""
        usage = UsageMetadata(
            prompt_tokens=completion.usage.prompt_tokens if completion.usage else 0,
            completion_tokens=completion.usage.completion_tokens if completion.usage else 0,
            total_tokens=completion.usage.total_tokens if completion.usage else 0,
        )

        return ChatResponse(
            reply=reply,
            sources=sources,
            prompt_shield_result=shield_result,
            usage=usage,
            session_id=request.session_id,
        )

    async def chat_stream(
        self, request: ChatRequest
    ) -> AsyncGenerator[str, None]:
        """
        Process a streaming chat request and yield SSE-formatted text chunks.

        The caller (app.py) should use StreamingResponse with this generator.
        Each yielded value is a complete SSE line: ``data: <text>\\n\\n``.
        A final ``data: [DONE]\\n\\n`` is yielded to signal stream end.

        Args:
            request: Validated ChatRequest from the API endpoint.

        Yields:
            SSE-formatted string chunks.
        """
        sources, shield_result = await self._pre_llm_pipeline(request)

        if shield_result and shield_result.is_blocked:
            yield f"data: {REFUSAL_MESSAGE}\n\n"
            yield "data: [DONE]\n\n"
            return

        messages = self._build_messages(request, sources)

        try:
            stream = await self._openai_client.chat.completions.create(
                model=settings.azure_openai_deployment,
                messages=messages,
                stream=True,
            )
        except Exception as exc:
            logger.error("OpenAI streaming completion failed: %s", exc, exc_info=True)
            yield "data: [ERROR] Failed to get a response from the AI service.\n\n"
            yield "data: [DONE]\n\n"
            return

        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                # Escape newlines so each SSE event is a single line
                text = delta.content.replace("\n", "\\n")
                yield f"data: {text}\n\n"

        yield "data: [DONE]\n\n"

    # ── Internal Pipeline Steps ───────────────────────────────────────────────

    async def _pre_llm_pipeline(
        self, request: ChatRequest
    ) -> tuple[list[SearchResult], ShieldResult | None]:
        """
        Execute steps 1 and 2: retrieval and content safety screening.

        Args:
            request: Validated ChatRequest.

        Returns:
            Tuple of (retrieved sources, ShieldResult or None).

        Raises:
            RuntimeError: If the Prompt Shield service is unavailable (fail closed).
        """
        # Step 1 — Retrieval
        sources: list[SearchResult] = []
        if settings.search_enabled and self._search_client:
            try:
                sources = await self._search_client.search_documents(
                    query=request.message,
                    top_k=settings.search_top_k,
                )
            except Exception as exc:
                # Degrade gracefully — log and continue without context
                logger.warning(
                    "Search retrieval failed, proceeding without context: %s", exc
                )

        # Step 2 — Prompt Shield (fail closed)
        shield_result: ShieldResult | None = None
        if settings.prompt_shield_enabled and self._shield_client:
            doc_texts = [s.content for s in sources]
            shield_result = await self._shield_client.check_prompt_shield(
                user_message=request.message,
                documents=doc_texts if doc_texts else None,
            )
            # Convert to models.ShieldResult for Pydantic serialisation
            shield_result = ShieldResult(
                is_blocked=shield_result.is_blocked,
                attack_detected_in_user_prompt=shield_result.attack_detected_in_user_prompt,
                attack_detected_in_documents=shield_result.attack_detected_in_documents,
                reason=shield_result.reason,
            )

        return sources, shield_result

    def _build_messages(
        self,
        request: ChatRequest,
        sources: list[SearchResult],
    ) -> list[dict]:
        """
        Construct the messages array for the OpenAI chat completion API.

        Order: system prompt → context injection → conversation history →
               current user message.

        Args:
            request: Validated ChatRequest (message + history).
            sources: Retrieved documents to inject as grounding context.

        Returns:
            List of message dicts in OpenAI chat format.
        """
        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Inject search context as a system message when documents are available
        if sources:
            context_lines = ["[Retrieved Context]\n"]
            for i, doc in enumerate(sources, start=1):
                header = f"[{i}] {doc.title or 'Untitled'} (source: {doc.source or 'unknown'})"
                context_lines.append(header)
                context_lines.append(doc.content)
                context_lines.append("")
            context_text = "\n".join(context_lines)
            messages.append({"role": "system", "content": context_text})

        # Append conversation history
        for turn in request.conversation_history:
            messages.append({"role": turn.role, "content": turn.content})

        # Append the current user message
        messages.append({"role": "user", "content": request.message})

        return messages


# ── Token Provider Helper ─────────────────────────────────────────────────────

def _get_token_provider(credential: TokenCredential):
    """
    Return a callable that fetches a bearer token for the Azure OpenAI scope.

    Args:
        credential: An Azure credential object.

    Returns:
        A callable () -> str that returns a fresh access token string.
    """
    scope = "https://cognitiveservices.azure.com/.default"

    def _get_token() -> str:
        return credential.get_token(scope).token

    return _get_token
