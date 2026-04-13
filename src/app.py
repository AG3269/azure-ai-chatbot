"""
app.py — FastAPI server for the Azure AI Chatbot.

Exposes:
  POST /chat  — Streaming (SSE) or non-streaming chat endpoint.
  GET  /health — Connectivity checks for all downstream services.

Authentication to Azure services uses DefaultAzureCredential everywhere —
no API keys are hard-coded or stored in this file.
"""

from __future__ import annotations

import logging
import sys
import asyncio

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from azure.identity import DefaultAzureCredential
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError

from config import settings
from chat_engine import ChatEngine
from models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ServiceStatus,
)
from prompt_shield import PromptShieldClient
from search_client import AzureSearchClient

# ── Logging Setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Application State ─────────────────────────────────────────────────────────
# These are populated during startup and shared across all requests.
_chat_engine: ChatEngine | None = None
_search_client: AzureSearchClient | None = None
_shield_client: PromptShieldClient | None = None
_credential: DefaultAzureCredential | None = None


# ── Lifespan (Startup / Shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Initialise all Azure SDK clients on startup and clean up on shutdown.

    Using the lifespan pattern (instead of @app.on_event) is the recommended
    approach in FastAPI 0.95+.
    """
    global _chat_engine, _search_client, _shield_client, _credential

    logger.info("Starting Azure AI Chatbot — initialising clients...")

    # Single credential instance reused across all services
    _credential = DefaultAzureCredential()

    # Initialise Prompt Shield client
    if settings.prompt_shield_enabled:
        try:
            _shield_client = PromptShieldClient(
                endpoint=settings.azure_content_safety_endpoint,
                credential=_credential,
            )
            logger.info("Prompt Shield client ready.")
        except Exception as exc:
            logger.error("Failed to initialise Prompt Shield client: %s", exc)
            raise  # Hard fail — we won't run without the safety gate

    # Initialise Search client and ensure the index exists
    if settings.search_enabled:
        try:
            # Use API key when configured, otherwise fall back to RBAC.
            if settings.azure_search_key:
                search_cred: DefaultAzureCredential | AzureKeyCredential = (
                    AzureKeyCredential(settings.azure_search_key)
                )
                openai_cred = _credential
            else:
                search_cred = _credential
                openai_cred = None

            _search_client = AzureSearchClient(
                endpoint=settings.azure_search_endpoint,
                index_name=settings.azure_search_index_name,
                credential=search_cred,
                openai_credential=openai_cred,
            )
            await _search_client.ensure_index_exists()
            logger.info("Search client ready.")
        except Exception as exc:
            # Search is not critical for startup — degrade gracefully
            logger.warning(
                "Search client initialisation failed, running without RAG: %s", exc
            )
            _search_client = None

    # Initialise the core chat engine
    _chat_engine = ChatEngine(
        credential=_credential,
        search_client=_search_client,
        shield_client=_shield_client,
    )
    logger.info("ChatEngine ready. Application startup complete.")

    yield  # Application runs here

    logger.info("Shutting down Azure AI Chatbot.")


# ── FastAPI Application ───────────────────────────────────────────────────────

app = FastAPI(
    title="Azure AI Chatbot",
    description=(
        "Production-ready chatbot with RAG (Azure AI Search), "
        "Prompt Shield (Azure AI Content Safety), and Azure OpenAI."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — restrict to configured origins in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Send a message and receive a response.",
    responses={
        200: {"description": "Successful chat response (JSON or SSE stream)."},
        503: {"description": "A required upstream service is unavailable."},
    },
)
async def chat(request: ChatRequest) -> StreamingResponse | ChatResponse:
    """
    Main chat endpoint.

    - If ``stream=True`` (default), returns a Server-Sent Events stream.
    - If ``stream=False``, returns a single JSON response.

    The pipeline runs:
    1. RAG retrieval from Azure AI Search (if enabled).
    2. Prompt Shield evaluation (if enabled) — blocks on attack detection.
    3. Azure OpenAI chat completion.
    """
    if _chat_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat engine is not initialised.",
        )

    logger.info(
        "Chat request: session_id=%s, stream=%s, message_len=%d",
        request.session_id,
        request.stream,
        len(request.message),
    )

    try:
        if request.stream:
            return StreamingResponse(
                _chat_engine.chat_stream(request),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",  # Disable proxy buffering for SSE
                },
            )
        else:
            response = await _chat_engine.chat(request)
            return response

    except RuntimeError as exc:
        # RuntimeError from Prompt Shield means Content Safety is down — fail closed
        logger.error("Chat pipeline error (fail closed): %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Content safety service is temporarily unavailable. Please try again later.",
        )
    except Exception as exc:
        logger.error("Unexpected error in /chat: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred. Please try again.",
        )


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Check connectivity to all downstream services.",
)
async def health() -> HealthResponse:
    """
    Health check endpoint.

    Probes each configured Azure service and reports its status.
    Returns HTTP 200 even if some services are degraded — the ``status``
    field in the body indicates overall health.
    """
    services: dict[str, ServiceStatus] = {}

    # ── Check Azure OpenAI ────────────────────────────────────────────────────
    try:
        from openai import AsyncAzureOpenAI

        def _get_token() -> str:
            return _credential.get_token("https://cognitiveservices.azure.com/.default").token

        oai_client = AsyncAzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_version=settings.azure_openai_api_version,
            azure_ad_token_provider=_get_token,
        )
        # List deployments as a lightweight connectivity check
        await oai_client.models.list()
        services["openai"] = ServiceStatus(healthy=True, detail="Connected.")
    except Exception as exc:
        services["openai"] = ServiceStatus(healthy=False, detail=str(exc))

    # ── Check Azure AI Search ─────────────────────────────────────────────────
    if settings.search_enabled and _search_client:
        try:
            import asyncio as _asyncio
            await _asyncio.to_thread(
                _search_client._index_client.get_index,
                settings.azure_search_index_name,
            )
            services["search"] = ServiceStatus(healthy=True, detail="Index reachable.")
        except Exception as exc:
            services["search"] = ServiceStatus(healthy=False, detail=str(exc))
    else:
        services["search"] = ServiceStatus(healthy=True, detail="Disabled.")

    # ── Check Content Safety ──────────────────────────────────────────────────
    if settings.prompt_shield_enabled and _shield_client:
        try:
            # A lightweight ping — analyze a benign string
            await _shield_client.check_prompt_shield("health check")
            services["content_safety"] = ServiceStatus(healthy=True, detail="Connected.")
        except Exception as exc:
            services["content_safety"] = ServiceStatus(healthy=False, detail=str(exc))
    else:
        services["content_safety"] = ServiceStatus(healthy=True, detail="Disabled.")

    all_healthy = all(s.healthy for s in services.values())
    return HealthResponse(
        status="healthy" if all_healthy else "degraded",
        services=services,
    )
