"""
tests/test_search_client.py — Unit tests for AzureSearchClient.

All Azure SDK and OpenAI calls are mocked.  Tests cover index creation,
the hybrid search path, embedding generation, and the document-ID helper.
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

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch, call

import pytest
from azure.core.exceptions import ResourceNotFoundError

from search_client import AzureSearchClient, SearchResult, _build_index


# ── Index schema tests (pure Python, no Azure) ────────────────────────────────

class TestBuildIndex:
    def test_returns_search_index(self):
        from azure.search.documents.indexes.models import SearchIndex
        idx = _build_index("my-index", 1536)
        assert isinstance(idx, SearchIndex)
        assert idx.name == "my-index"

    def test_index_has_required_fields(self):
        idx = _build_index("my-index", 1536)
        field_names = {f.name for f in idx.fields}
        assert "id" in field_names
        assert "content" in field_names
        assert "title" in field_names
        assert "source" in field_names
        assert "content_vector" in field_names

    def test_vector_field_dimension(self):
        idx = _build_index("my-index", 768)
        vector_field = next(f for f in idx.fields if f.name == "content_vector")
        assert vector_field.vector_search_dimensions == 768

    def test_semantic_config_present(self):
        idx = _build_index("my-index", 1536)
        assert idx.semantic_search is not None
        configs = idx.semantic_search.configurations
        assert len(configs) >= 1

    def test_vector_search_profile_present(self):
        idx = _build_index("my-index", 1536)
        assert idx.vector_search is not None
        assert len(idx.vector_search.profiles) >= 1


# ── AzureSearchClient tests ───────────────────────────────────────────────────

def _make_search_client() -> AzureSearchClient:
    """Return an AzureSearchClient with mocked internal SDK clients."""
    credential = MagicMock()
    credential.get_token.return_value = SimpleNamespace(token="fake-token")

    with patch("search_client.SearchIndexClient"), \
         patch("search_client.AsyncSearchClient"), \
         patch("search_client.AzureOpenAI"):
        client = AzureSearchClient(
            endpoint="https://fake.search.windows.net",
            index_name="test-index",
            credential=credential,
        )
    return client


class TestEnsureIndexExists:

    @pytest.mark.asyncio
    async def test_does_not_create_when_index_exists(self):
        """If get_index succeeds, _create_index should NOT be called."""
        client = _make_search_client()
        client._index_client.get_index = MagicMock(return_value=MagicMock())

        with patch.object(client, "_create_index", new_callable=AsyncMock) as mock_create:
            await client.ensure_index_exists()
            mock_create.assert_not_called()

    @pytest.mark.asyncio
    async def test_creates_index_when_missing(self):
        """If get_index raises ResourceNotFoundError, _create_index should be called."""
        client = _make_search_client()
        client._index_client.get_index = MagicMock(
            side_effect=ResourceNotFoundError("Not found")
        )

        with patch.object(client, "_create_index", new_callable=AsyncMock) as mock_create:
            await client.ensure_index_exists()
            mock_create.assert_called_once()


class TestSearchDocuments:

    def _make_search_result_dict(self, content: str, title: str, source: str, score: float):
        """Build a dict mimicking what the async SDK search iterator yields."""
        d = {
            "id": "abc",
            "content": content,
            "title": title,
            "source": source,
            "@search.score": score,
        }
        return d

    @pytest.mark.asyncio
    async def test_returns_search_results(self):
        """search_documents should parse SDK results into SearchResult objects."""
        client = _make_search_client()

        raw_results = [
            self._make_search_result_dict("Text A", "Doc A", "a.md", 0.95),
            self._make_search_result_dict("Text B", "Doc B", "b.md", 0.80),
        ]

        # Mock embedding generation
        client._generate_embedding = AsyncMock(return_value=[0.1] * 1536)

        # Async context manager + async iterator for search results
        async def _async_iter(items):
            for item in items:
                yield item

        mock_results = _async_iter(raw_results)
        mock_client = AsyncMock()
        mock_client.search = AsyncMock(return_value=mock_results)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        client._search_client = mock_client

        results = await client.search_documents("What is AI?", top_k=2)

        assert len(results) == 2
        assert isinstance(results[0], SearchResult)
        assert results[0].content == "Text A"
        assert results[0].title == "Doc A"
        assert results[0].score == pytest.approx(0.95)

    @pytest.mark.asyncio
    async def test_search_propagates_exception(self):
        """SDK errors should propagate so the caller can handle them."""
        client = _make_search_client()
        client._generate_embedding = AsyncMock(return_value=[0.1] * 1536)

        mock_client = AsyncMock()
        mock_client.search = AsyncMock(side_effect=Exception("Connection timeout"))
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        client._search_client = mock_client

        with pytest.raises(Exception, match="Connection timeout"):
            await client.search_documents("query")

    @pytest.mark.asyncio
    async def test_embedding_called_with_query(self):
        """The query string should be passed to _generate_embedding."""
        client = _make_search_client()
        client._generate_embedding = AsyncMock(return_value=[0.0] * 1536)

        async def _async_iter(_):
            return
            yield  # make it an async generator

        mock_client = AsyncMock()
        mock_client.search = AsyncMock(return_value=_async_iter(None))
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        client._search_client = mock_client

        await client.search_documents("Find documents about RAG", top_k=3)

        client._generate_embedding.assert_called_once_with("Find documents about RAG")
