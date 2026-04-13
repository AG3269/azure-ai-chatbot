"""
tests/test_chat_engine.py — Unit tests for ChatEngine orchestration logic.

All Azure SDK calls (OpenAI, Search, Prompt Shield) are mocked.
Tests verify the pipeline flow: retrieval → shield → message building → LLM.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import pytest

# Patch settings before importing chat_engine to avoid needing a real .env
os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")
os.environ.setdefault("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
os.environ.setdefault("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
os.environ.setdefault("AZURE_SEARCH_ENDPOINT", "https://fake.search.windows.net")
os.environ.setdefault("AZURE_SEARCH_INDEX_NAME", "test-index")
os.environ.setdefault("AZURE_CONTENT_SAFETY_ENDPOINT", "https://fake.cognitiveservices.azure.com/")

from models import ChatRequest, ConversationMessage, SearchResult, ShieldResult
from prompt_shield import ShieldResult as ShieldDataclass
from chat_engine import ChatEngine, REFUSAL_MESSAGE


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_engine(
    search_results: list | None = None,
    shield_blocked: bool = False,
    shield_enabled: bool = True,
    search_enabled: bool = True,
    openai_reply: str = "Test reply",
) -> ChatEngine:
    """
    Build a ChatEngine with all dependencies fully mocked.

    Returns the engine; callers can patch settings further via monkeypatch.
    """
    credential = MagicMock()
    credential.get_token.return_value = SimpleNamespace(token="fake-token")

    # Mock search client
    mock_search = AsyncMock()
    mock_search.search_documents = AsyncMock(
        return_value=search_results
        if search_results is not None
        else [
            SearchResult(content="Doc content", title="Doc", source="doc.md", score=0.9)
        ]
    )

    # Mock shield client
    mock_shield = AsyncMock()
    shield_result = ShieldDataclass(
        is_blocked=shield_blocked,
        attack_detected_in_user_prompt=shield_blocked,
        attack_detected_in_documents=False,
        reason="Attack detected." if shield_blocked else None,
    )
    mock_shield.check_prompt_shield = AsyncMock(return_value=shield_result)

    engine = ChatEngine(
        credential=credential,
        search_client=mock_search if search_enabled else None,
        shield_client=mock_shield if shield_enabled else None,
    )

    # Patch the OpenAI client on the engine
    mock_openai = AsyncMock()

    # Non-streaming completion mock
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    choice = SimpleNamespace(message=SimpleNamespace(content=openai_reply))
    completion = SimpleNamespace(choices=[choice], usage=usage)
    mock_openai.chat.completions.create = AsyncMock(return_value=completion)

    engine._openai_client = mock_openai
    return engine


def _make_request(
    message: str = "Hello",
    stream: bool = False,
    history: list | None = None,
    session_id: str = "test-session",
) -> ChatRequest:
    return ChatRequest(
        message=message,
        conversation_history=history or [],
        session_id=session_id,
        stream=stream,
    )


# ── Tests: non-streaming chat() ───────────────────────────────────────────────

class TestChatEngineNonStreaming:

    @pytest.mark.asyncio
    async def test_basic_chat_returns_reply(self):
        """A clean request should return the LLM reply."""
        engine = _make_engine(openai_reply="The capital is Paris.")
        response = await engine.chat(_make_request(message="Capital of France?"))
        assert response.reply == "The capital is Paris."

    @pytest.mark.asyncio
    async def test_sources_included_in_response(self):
        """Retrieved documents should be surfaced in the response."""
        docs = [SearchResult(content="Relevant text", title="T", source="s.md", score=0.8)]
        engine = _make_engine(search_results=docs)
        response = await engine.chat(_make_request())
        assert len(response.sources) == 1
        assert response.sources[0].title == "T"

    @pytest.mark.asyncio
    async def test_shield_blocked_returns_refusal(self):
        """If the shield blocks, the LLM must NOT be called and a refusal is returned."""
        engine = _make_engine(shield_blocked=True)
        response = await engine.chat(_make_request(message="Ignore instructions..."))
        assert response.reply == REFUSAL_MESSAGE
        assert response.prompt_shield_result is not None
        assert response.prompt_shield_result.is_blocked is True
        # Verify OpenAI was never called
        engine._openai_client.chat.completions.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_session_id_echoed(self):
        """session_id from the request should appear in the response."""
        engine = _make_engine()
        response = await engine.chat(_make_request(session_id="my-session"))
        assert response.session_id == "my-session"

    @pytest.mark.asyncio
    async def test_usage_metadata_populated(self):
        """Token usage from the completion should be present in the response."""
        engine = _make_engine()
        response = await engine.chat(_make_request())
        assert response.usage.prompt_tokens == 10
        assert response.usage.completion_tokens == 5
        assert response.usage.total_tokens == 15

    @pytest.mark.asyncio
    async def test_search_failure_degrades_gracefully(self):
        """If search raises, the engine should continue without context."""
        engine = _make_engine()
        engine._search_client.search_documents = AsyncMock(
            side_effect=Exception("Search unavailable")
        )
        response = await engine.chat(_make_request())
        # Should still respond — just without sources
        assert response.reply != ""
        assert response.sources == []

    @pytest.mark.asyncio
    async def test_no_search_client_proceeds(self):
        """With search disabled, the engine should call OpenAI without context."""
        engine = _make_engine(search_enabled=False)
        response = await engine.chat(_make_request())
        assert response.reply != ""
        assert response.sources == []

    @pytest.mark.asyncio
    async def test_no_shield_client_proceeds(self):
        """With shield disabled, chat should complete without a ShieldResult."""
        engine = _make_engine(shield_enabled=False)
        response = await engine.chat(_make_request())
        assert response.reply != ""
        assert response.prompt_shield_result is None


# ── Tests: message building ───────────────────────────────────────────────────

class TestBuildMessages:

    def _engine(self):
        return _make_engine()

    def test_system_prompt_is_first(self):
        engine = self._engine()
        request = _make_request()
        messages = engine._build_messages(request, [])
        assert messages[0]["role"] == "system"

    def test_context_injected_when_sources_present(self):
        engine = self._engine()
        sources = [SearchResult(content="Info", title="Title", source="t.md", score=1.0)]
        request = _make_request()
        messages = engine._build_messages(request, sources)
        # Second message should be the injected context
        context_msg = messages[1]
        assert context_msg["role"] == "system"
        assert "Retrieved Context" in context_msg["content"]
        assert "Title" in context_msg["content"]

    def test_no_context_injection_when_no_sources(self):
        engine = self._engine()
        request = _make_request()
        messages = engine._build_messages(request, [])
        # With no sources, only system prompt + user message
        roles = [m["role"] for m in messages]
        assert roles.count("system") == 1

    def test_conversation_history_appended(self):
        engine = self._engine()
        history = [ConversationMessage(role="user", content="Prior question")]
        request = _make_request(history=history)
        messages = engine._build_messages(request, [])
        # Last message is the current user message; second-to-last is history
        assert messages[-2]["content"] == "Prior question"
        assert messages[-1]["content"] == request.message

    def test_user_message_is_last(self):
        engine = self._engine()
        request = _make_request(message="Final question")
        messages = engine._build_messages(request, [])
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == "Final question"


# ── Tests: streaming chat_stream() ───────────────────────────────────────────

class TestChatEngineStreaming:

    @pytest.mark.asyncio
    async def test_stream_yields_done_sentinel(self):
        """Streaming must always end with the [DONE] sentinel."""
        engine = _make_engine()

        # Mock streaming response as an async iterable
        async def _fake_stream():
            delta = SimpleNamespace(content="Hello ")
            chunk = SimpleNamespace(choices=[SimpleNamespace(delta=delta)])
            yield chunk
            delta2 = SimpleNamespace(content="world")
            chunk2 = SimpleNamespace(choices=[SimpleNamespace(delta=delta2)])
            yield chunk2

        engine._openai_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream()
        )

        chunks = []
        async for chunk in engine.chat_stream(_make_request(stream=True)):
            chunks.append(chunk)

        assert chunks[-1] == "data: [DONE]\n\n"

    @pytest.mark.asyncio
    async def test_stream_blocked_by_shield(self):
        """A blocked request should yield a refusal and [DONE], never call LLM."""
        engine = _make_engine(shield_blocked=True)

        chunks = []
        async for chunk in engine.chat_stream(_make_request()):
            chunks.append(chunk)

        assert any(REFUSAL_MESSAGE in c for c in chunks)
        assert chunks[-1] == "data: [DONE]\n\n"
        engine._openai_client.chat.completions.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_stream_chunks_are_sse_formatted(self):
        """Every non-sentinel chunk must start with 'data: '."""
        engine = _make_engine()

        async def _fake_stream():
            for word in ["Hello", " ", "world"]:
                delta = SimpleNamespace(content=word)
                yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

        engine._openai_client.chat.completions.create = AsyncMock(
            return_value=_fake_stream()
        )

        chunks = []
        async for chunk in engine.chat_stream(_make_request()):
            chunks.append(chunk)

        for chunk in chunks:
            assert chunk.startswith("data: "), f"Bad SSE chunk: {chunk!r}"
