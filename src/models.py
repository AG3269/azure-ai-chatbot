"""
models.py — Pydantic request/response schemas for the Azure AI Chatbot API.

All models use strict typing and clear field descriptions so they can be
used both for runtime validation and for automatic OpenAPI documentation.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ── Conversation History ──────────────────────────────────────────────────────

class ConversationMessage(BaseModel):
    """A single turn in the conversation history."""

    role: str = Field(..., description="'user', 'assistant', or 'system'.")
    content: str = Field(..., description="The message text.")


# ── Search ────────────────────────────────────────────────────────────────────

class SearchResult(BaseModel):
    """A single document returned from Azure AI Search."""

    content: str = Field(..., description="The retrieved document text chunk.")
    title: str = Field(default="", description="Document title.")
    source: str = Field(default="", description="Source file or URL.")
    score: float = Field(default=0.0, description="Relevance score (higher is better).")


# ── Prompt Shield ─────────────────────────────────────────────────────────────

class ShieldResult(BaseModel):
    """Result from the Azure AI Content Safety Prompt Shield check."""

    is_blocked: bool = Field(..., description="True if the request should be blocked.")
    attack_detected_in_user_prompt: bool = Field(
        default=False,
        description="True if a prompt injection attack was found in the user message.",
    )
    attack_detected_in_documents: bool = Field(
        default=False,
        description="True if a prompt injection attack was found in retrieved documents.",
    )
    reason: str | None = Field(
        default=None,
        description="Human-readable reason for blocking, if applicable.",
    )


# ── Chat Request ──────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Incoming request payload for the POST /chat endpoint."""

    message: str = Field(..., min_length=1, description="The user's current message.")
    conversation_history: list[ConversationMessage] = Field(
        default_factory=list,
        description="Prior turns in the conversation (oldest first).",
    )
    session_id: str = Field(
        default="",
        description="Optional session identifier for logging/tracing.",
    )
    stream: bool = Field(
        default=True,
        description="If True, the response is streamed as Server-Sent Events.",
    )


# ── Chat Response ─────────────────────────────────────────────────────────────

class UsageMetadata(BaseModel):
    """Token usage statistics from the OpenAI completion."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    """Non-streaming response payload for the POST /chat endpoint."""

    reply: str = Field(..., description="The assistant's full reply text.")
    sources: list[SearchResult] = Field(
        default_factory=list,
        description="Documents used to ground the response.",
    )
    prompt_shield_result: ShieldResult | None = Field(
        default=None,
        description="Prompt Shield evaluation result, if the feature is enabled.",
    )
    usage: UsageMetadata = Field(
        default_factory=UsageMetadata,
        description="Token usage from the OpenAI API.",
    )
    session_id: str = Field(default="", description="Echo of the request session_id.")


# ── Health Check ──────────────────────────────────────────────────────────────

class ServiceStatus(BaseModel):
    """Status of an individual downstream service."""

    healthy: bool
    detail: str = ""


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str = Field(..., description="'healthy' or 'degraded'.")
    services: dict[str, ServiceStatus] = Field(
        default_factory=dict,
        description="Per-service health status.",
    )
    version: str = Field(default="1.0.0", description="Application version.")
