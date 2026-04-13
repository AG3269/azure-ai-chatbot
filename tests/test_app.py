"""
tests/test_app.py — Integration-style unit tests for the FastAPI endpoints.

Uses FastAPI's TestClient (sync) and AsyncClient from httpx for async tests.
All Azure SDK clients are replaced with mocks — no real Azure services needed.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

os.environ.setdefault("AZURE_OPENAI_ENDPOINT", "https://fake.openai.azure.com/")
os.environ.setdefault("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
os.environ.setdefault("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
os.environ.setdefault("AZURE_SEARCH_ENDPOINT", "https://fake.search.windows.net")
os.environ.setdefault("AZURE_SEARCH_INDEX_NAME", "test-index")
os.environ.setdefault("AZURE_CONTENT_SAFETY_ENDPOINT", "https://fake.cognitiveservices.azure.com/")

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from models import (
    ChatResponse,
    HealthResponse,
    SearchResult,
    ServiceStatus,
    ShieldResult,
    UsageMetadata,
)


# ── App setup with mocked engine ─────────────────────────────────────────────

def _make_app(
    chat_reply: str = "Test answer",
    shield_blocked: bool = False,
    search_healthy: bool = True,
    openai_healthy: bool = True,
    content_safety_healthy: bool = True,
):
    """
    Import app and patch the module-level globals so no real Azure calls happen.
    Returns a configured TestClient.
    """
    import app as app_module

    shield_result = ShieldResult(
        is_blocked=shield_blocked,
        attack_detected_in_user_prompt=shield_blocked,
        reason="Blocked." if shield_blocked else None,
    )

    mock_engine = AsyncMock()
    mock_engine.chat = AsyncMock(
        return_value=ChatResponse(
            reply=chat_reply,
            sources=[SearchResult(content="ctx", title="Doc", source="d.md", score=0.9)],
            prompt_shield_result=shield_result,
            usage=UsageMetadata(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            session_id="test",
        )
    )

    async def _stream_gen(request):
        yield "data: Hello\n\n"
        yield "data: [DONE]\n\n"

    mock_engine.chat_stream = _stream_gen

    # Override module globals
    app_module._chat_engine = mock_engine
    app_module._credential = MagicMock()
    app_module._search_client = MagicMock() if search_healthy else None
    app_module._shield_client = MagicMock() if content_safety_healthy else None

    return TestClient(app_module.app, raise_server_exceptions=False)


# ── /health tests ─────────────────────────────────────────────────────────────

class TestHealthEndpoint:

    def test_health_returns_200(self):
        import app as app_module
        app_module._chat_engine = MagicMock()
        app_module._credential = MagicMock()
        app_module._search_client = None
        app_module._shield_client = None

        with patch("app.settings") as mock_settings, \
             patch("openai.AsyncAzureOpenAI") as mock_oai_cls:

            mock_settings.search_enabled = False
            mock_settings.prompt_shield_enabled = False
            mock_settings.azure_openai_endpoint = "https://fake.openai.azure.com/"
            mock_settings.azure_openai_api_version = "2024-08-01-preview"

            mock_oai = AsyncMock()
            mock_oai.models.list = AsyncMock(return_value=[])
            mock_oai_cls.return_value = mock_oai

            client = TestClient(app_module.app, raise_server_exceptions=False)
            response = client.get("/health")

        assert response.status_code == 200

    def test_health_response_has_status_field(self):
        import app as app_module
        app_module._chat_engine = MagicMock()
        app_module._credential = MagicMock()
        app_module._search_client = None
        app_module._shield_client = None

        with patch("app.settings") as mock_settings, \
             patch("openai.AsyncAzureOpenAI") as mock_oai_cls:

            mock_settings.search_enabled = False
            mock_settings.prompt_shield_enabled = False
            mock_settings.azure_openai_endpoint = "https://fake.openai.azure.com/"
            mock_settings.azure_openai_api_version = "2024-08-01-preview"

            mock_oai = AsyncMock()
            mock_oai.models.list = AsyncMock(return_value=[])
            mock_oai_cls.return_value = mock_oai

            client = TestClient(app_module.app, raise_server_exceptions=False)
            response = client.get("/health")

        data = response.json()
        assert "status" in data
        assert "services" in data


# ── /chat tests ───────────────────────────────────────────────────────────────

class TestChatEndpoint:

    def test_chat_no_engine_returns_503(self):
        """If the engine is not initialised, /chat must return 503."""
        import app as app_module
        app_module._chat_engine = None

        client = TestClient(app_module.app, raise_server_exceptions=False)
        response = client.post("/chat", json={"message": "Hello", "stream": False})
        assert response.status_code == 503

    def test_chat_non_streaming_returns_200(self):
        """A non-streaming request with a working engine should return 200."""
        client = _make_app(chat_reply="Paris.")
        response = client.post("/chat", json={"message": "Capital of France?", "stream": False})
        assert response.status_code == 200

    def test_chat_non_streaming_reply_in_body(self):
        """The reply text should be in the JSON response body."""
        client = _make_app(chat_reply="Paris.")
        response = client.post("/chat", json={"message": "Capital of France?", "stream": False})
        data = response.json()
        assert data["reply"] == "Paris."

    def test_chat_missing_message_returns_422(self):
        """A request without the required 'message' field should return 422."""
        import app as app_module
        app_module._chat_engine = MagicMock()
        client = TestClient(app_module.app, raise_server_exceptions=False)
        response = client.post("/chat", json={"stream": False})
        assert response.status_code == 422

    def test_chat_empty_message_returns_422(self):
        """An empty 'message' string should fail Pydantic validation (422)."""
        import app as app_module
        app_module._chat_engine = MagicMock()
        client = TestClient(app_module.app, raise_server_exceptions=False)
        response = client.post("/chat", json={"message": "", "stream": False})
        assert response.status_code == 422

    def test_chat_streaming_returns_200(self):
        """A streaming request should return 200 with text/event-stream content type."""
        client = _make_app()
        response = client.post("/chat", json={"message": "Hi", "stream": True})
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

    def test_chat_with_conversation_history(self):
        """Sending conversation history should not break the endpoint."""
        client = _make_app(chat_reply="Follow-up answer.")
        payload = {
            "message": "Follow up",
            "stream": False,
            "conversation_history": [
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
            ],
            "session_id": "sess-001",
        }
        response = client.post("/chat", json=payload)
        assert response.status_code == 200
        assert response.json()["reply"] == "Follow-up answer."

    def test_openapi_docs_available(self):
        """The /docs endpoint should be reachable (FastAPI auto-generated)."""
        import app as app_module
        client = TestClient(app_module.app, raise_server_exceptions=False)
        response = client.get("/docs")
        assert response.status_code == 200
