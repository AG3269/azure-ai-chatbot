"""
tests/test_models.py — Unit tests for Pydantic models in models.py.

Tests cover field defaults, validation, and serialisation round-trips.
No Azure services are required.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
from pydantic import ValidationError

from models import (
    ChatRequest,
    ChatResponse,
    ConversationMessage,
    HealthResponse,
    SearchResult,
    ServiceStatus,
    ShieldResult,
    UsageMetadata,
)


# ── ConversationMessage ───────────────────────────────────────────────────────

class TestConversationMessage:
    def test_valid_message(self):
        msg = ConversationMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"

    def test_missing_role_raises(self):
        with pytest.raises(ValidationError):
            ConversationMessage(content="Hello")  # type: ignore

    def test_missing_content_raises(self):
        with pytest.raises(ValidationError):
            ConversationMessage(role="user")  # type: ignore


# ── SearchResult ──────────────────────────────────────────────────────────────

class TestSearchResult:
    def test_required_content(self):
        r = SearchResult(content="Some text")
        assert r.content == "Some text"
        assert r.title == ""
        assert r.source == ""
        assert r.score == 0.0

    def test_all_fields(self):
        r = SearchResult(content="text", title="Doc", source="doc.md", score=0.95)
        assert r.title == "Doc"
        assert r.source == "doc.md"
        assert r.score == pytest.approx(0.95)

    def test_missing_content_raises(self):
        with pytest.raises(ValidationError):
            SearchResult()  # type: ignore


# ── ShieldResult ──────────────────────────────────────────────────────────────

class TestShieldResult:
    def test_not_blocked(self):
        r = ShieldResult(is_blocked=False)
        assert r.is_blocked is False
        assert r.attack_detected_in_user_prompt is False
        assert r.attack_detected_in_documents is False
        assert r.reason is None

    def test_blocked_with_reason(self):
        r = ShieldResult(
            is_blocked=True,
            attack_detected_in_user_prompt=True,
            reason="Injection detected.",
        )
        assert r.is_blocked is True
        assert r.attack_detected_in_user_prompt is True
        assert r.reason == "Injection detected."

    def test_missing_is_blocked_raises(self):
        with pytest.raises(ValidationError):
            ShieldResult()  # type: ignore


# ── ChatRequest ───────────────────────────────────────────────────────────────

class TestChatRequest:
    def test_minimal_request(self):
        req = ChatRequest(message="Hi")
        assert req.message == "Hi"
        assert req.conversation_history == []
        assert req.session_id == ""
        assert req.stream is True

    def test_full_request(self):
        history = [ConversationMessage(role="user", content="Prev message")]
        req = ChatRequest(
            message="Follow-up",
            conversation_history=history,
            session_id="abc",
            stream=False,
        )
        assert len(req.conversation_history) == 1
        assert req.session_id == "abc"
        assert req.stream is False

    def test_empty_message_raises(self):
        with pytest.raises(ValidationError):
            ChatRequest(message="")

    def test_missing_message_raises(self):
        with pytest.raises(ValidationError):
            ChatRequest()  # type: ignore


# ── UsageMetadata ─────────────────────────────────────────────────────────────

class TestUsageMetadata:
    def test_defaults(self):
        u = UsageMetadata()
        assert u.prompt_tokens == 0
        assert u.completion_tokens == 0
        assert u.total_tokens == 0

    def test_with_values(self):
        u = UsageMetadata(prompt_tokens=100, completion_tokens=50, total_tokens=150)
        assert u.total_tokens == 150


# ── ChatResponse ──────────────────────────────────────────────────────────────

class TestChatResponse:
    def test_minimal_response(self):
        r = ChatResponse(reply="Hello!")
        assert r.reply == "Hello!"
        assert r.sources == []
        assert r.prompt_shield_result is None
        assert r.session_id == ""

    def test_with_sources_and_shield(self):
        shield = ShieldResult(is_blocked=False)
        source = SearchResult(content="ctx", title="T", source="s.md", score=0.9)
        r = ChatResponse(
            reply="Answer",
            sources=[source],
            prompt_shield_result=shield,
            session_id="s1",
        )
        assert len(r.sources) == 1
        assert r.prompt_shield_result.is_blocked is False

    def test_serialise_round_trip(self):
        r = ChatResponse(reply="Round trip")
        data = r.model_dump()
        restored = ChatResponse(**data)
        assert restored.reply == "Round trip"


# ── ServiceStatus and HealthResponse ─────────────────────────────────────────

class TestHealthResponse:
    def test_healthy(self):
        h = HealthResponse(
            status="healthy",
            services={"openai": ServiceStatus(healthy=True, detail="OK")},
        )
        assert h.status == "healthy"
        assert h.services["openai"].healthy is True

    def test_degraded(self):
        h = HealthResponse(
            status="degraded",
            services={
                "openai": ServiceStatus(healthy=True),
                "search": ServiceStatus(healthy=False, detail="Timeout"),
            },
        )
        assert h.status == "degraded"
        assert h.services["search"].detail == "Timeout"

    def test_version_default(self):
        h = HealthResponse(status="healthy")
        assert h.version == "1.0.0"
