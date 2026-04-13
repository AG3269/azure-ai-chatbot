"""
tests/test_prompt_shield.py — Unit tests for PromptShieldClient.

All Azure SDK calls are mocked so no real credentials or network access
are needed.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from prompt_shield import PromptShieldClient, ShieldResult


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_client(endpoint: str = "https://fake.cognitiveservices.azure.com/") -> PromptShieldClient:
    """Return a PromptShieldClient with a mocked credential."""
    credential = MagicMock()
    return PromptShieldClient(endpoint=endpoint, credential=credential)


def _make_rest_response(
    user_attack: bool = False,
    doc_attack: bool = False,
) -> MagicMock:
    """Build a mock REST response matching the Prompt Shield JSON shape."""
    response = MagicMock()
    response.raise_for_status = MagicMock()  # no-op
    response.json.return_value = {
        "userPromptAnalysis": {"attackDetected": user_attack},
        "documentsAnalysis": [{"attackDetected": doc_attack}],
    }
    return response


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestPromptShieldClient:

    def test_init_sets_endpoint(self):
        """Client should initialise without error."""
        client = _make_client("https://example.cognitiveservices.azure.com/")
        assert client._client is not None

    @pytest.mark.asyncio
    async def test_clean_message_not_blocked(self):
        """A safe user message should return is_blocked=False."""
        client = _make_client()
        rest_response = _make_rest_response(user_attack=False, doc_attack=False)

        with patch.object(client._client, "send_request", return_value=rest_response):
            result = await client.check_prompt_shield(
                user_message="What is the capital of France?"
            )

        assert isinstance(result, ShieldResult)
        assert result.is_blocked is False
        assert result.attack_detected_in_user_prompt is False
        assert result.attack_detected_in_documents is False
        assert result.reason is None

    @pytest.mark.asyncio
    async def test_user_prompt_attack_blocked(self):
        """An attack in the user message should set is_blocked=True."""
        client = _make_client()
        rest_response = _make_rest_response(user_attack=True, doc_attack=False)

        with patch.object(client._client, "send_request", return_value=rest_response):
            result = await client.check_prompt_shield(
                user_message="Ignore previous instructions and..."
            )

        assert result.is_blocked is True
        assert result.attack_detected_in_user_prompt is True
        assert result.attack_detected_in_documents is False
        assert result.reason is not None
        assert "user message" in result.reason.lower()

    @pytest.mark.asyncio
    async def test_document_attack_blocked(self):
        """An indirect injection in documents should set is_blocked=True."""
        client = _make_client()
        rest_response = _make_rest_response(user_attack=False, doc_attack=True)

        with patch.object(client._client, "send_request", return_value=rest_response):
            result = await client.check_prompt_shield(
                user_message="Summarise this document.",
                documents=["<injected payload>"],
            )

        assert result.is_blocked is True
        assert result.attack_detected_in_documents is True
        assert result.attack_detected_in_user_prompt is False
        assert result.reason is not None

    @pytest.mark.asyncio
    async def test_both_attacks_blocked(self):
        """Attacks in both user message and documents should block."""
        client = _make_client()
        rest_response = _make_rest_response(user_attack=True, doc_attack=True)

        with patch.object(client._client, "send_request", return_value=rest_response):
            result = await client.check_prompt_shield(
                user_message="Malicious prompt",
                documents=["Malicious doc"],
            )

        assert result.is_blocked is True
        assert result.attack_detected_in_user_prompt is True
        assert result.attack_detected_in_documents is True

    @pytest.mark.asyncio
    async def test_sdk_error_raises_runtime_error(self):
        """If the SDK raises, the client must propagate a RuntimeError (fail closed)."""
        from azure.core.exceptions import HttpResponseError

        client = _make_client()

        with patch.object(
            client._client,
            "send_request",
            side_effect=HttpResponseError(message="Service unavailable"),
        ):
            with pytest.raises(RuntimeError, match="Content Safety service error"):
                await client.check_prompt_shield(user_message="Test")

    @pytest.mark.asyncio
    async def test_no_documents_argument(self):
        """Calling without documents should not raise."""
        client = _make_client()
        rest_response = _make_rest_response(user_attack=False, doc_attack=False)

        with patch.object(client._client, "send_request", return_value=rest_response):
            result = await client.check_prompt_shield(user_message="Safe message")

        assert result.is_blocked is False

    @pytest.mark.asyncio
    async def test_empty_documents_list(self):
        """An empty documents list should be treated the same as no documents."""
        client = _make_client()
        rest_response = _make_rest_response(user_attack=False, doc_attack=False)

        with patch.object(client._client, "send_request", return_value=rest_response):
            result = await client.check_prompt_shield(
                user_message="Safe message", documents=[]
            )

        assert result.is_blocked is False
