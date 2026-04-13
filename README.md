# Azure AI Foundry Chatbot with Prompt Shield and RAG

A production-ready Azure AI chatbot featuring:
- **Azure OpenAI** for chat completions
- **Azure AI Search** for Retrieval-Augmented Generation (RAG)
- **Azure AI Content Safety Prompt Shield** to block prompt injection attacks
- **Azure AI Foundry** hub and project for unified AI governance
- **Azure Key Vault** for secret management
- Infrastructure-as-Code via **Bicep**
- **FastAPI** backend with streaming (SSE) support

---

## Architecture

```mermaid
graph TD
    User([User]) -->|POST /chat| API[FastAPI app.py]

    API --> Shield{Prompt Shield\nContent Safety}
    API --> Search[Azure AI Search\nRAG Retrieval]

    Shield -- blocked --> Refusal([Safe Refusal])
    Shield -- allowed --> OpenAI[Azure OpenAI\nChat Completion]
    Search -->|context docs| Shield
    Search -->|inject context| OpenAI

    OpenAI -->|streaming SSE| User

    subgraph Azure Infrastructure
        KV[Key Vault]
        OpenAI
        Search
        Shield
        Hub[AI Foundry Hub]
        Proj[AI Foundry Project]
        Hub --> Proj
        Proj -.->|connected| OpenAI
        Proj -.->|connected| Search
    end
```

---

## Prerequisites

| Tool | Minimum version |
|------|----------------|
| Azure CLI | 2.60+ |
| Bicep CLI | 0.28+ (or use `az bicep install`) |
| Python | 3.11+ |
| pip | 23+ |

You need:
- An Azure subscription with **Contributor** role.
- The following resource providers registered: `Microsoft.CognitiveServices`, `Microsoft.Search`, `Microsoft.MachineLearningServices`, `Microsoft.KeyVault`.

---

## Deploy Infrastructure

```bash
# 1. Log in to Azure
az login

# 2. (Optional) Select the subscription
az account set --subscription "<subscription-id>"

# 3. Make the script executable and run it
chmod +x scripts/deploy-infra.sh
./scripts/deploy-infra.sh --base-name aichatbot --location eastus2
```

This runs `az deployment sub create` targeting `infra/main.bicep` and deploys:
- Resource group `rg-aichatbot`
- Azure OpenAI account + chat model deployment
- Azure AI Search service with semantic search
- Azure AI Content Safety account (Prompt Shield)
- Azure Key Vault storing all secrets
- Azure AI Foundry hub + project with connections to OpenAI and Search

---

## Configure the Application

After deployment, run the post-deploy script to write your `.env` file and create the search index automatically:

```bash
chmod +x scripts/post-deploy.sh
./scripts/post-deploy.sh --deployment-name <deployment-name-from-step-above>
```

This will:
1. Read all deployment outputs.
2. Write a `.env` file with every required environment variable.
3. Verify Key Vault secrets are present.
4. Create the Azure AI Search knowledge index.

---

## Run Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Start the FastAPI server (hot-reload for development)
uvicorn src.app:app --reload --host 0.0.0.0 --port 8000
```

The API is now available at `http://localhost:8000`.
Interactive docs: `http://localhost:8000/docs`

> **Authentication**: The app uses `DefaultAzureCredential`. Locally, this
> resolves to your `az login` session. In Azure (App Service, Container Apps,
> AKS), assign a managed identity and grant it the required roles.

---

## Upload Documents

Add documents to the knowledge base so the chatbot can retrieve grounded answers:

```bash
# Upload all .txt, .md, and .pdf files from a directory
python scripts/upload-documents.py ./my-docs

# Customise chunking
python scripts/upload-documents.py ./my-docs --chunk-size 800 --overlap 80
```

For PDF support, install `pypdf`:
```bash
pip install pypdf
```

---

## API Reference

### `POST /chat`

Send a user message and receive an AI response.

**Request body:**

```json
{
  "message": "What is Azure AI Foundry?",
  "conversation_history": [
    { "role": "user", "content": "Hello!" },
    { "role": "assistant", "content": "Hi! How can I help you today?" }
  ],
  "session_id": "session-abc123",
  "stream": true
}
```

**Response (stream=false):**

```json
{
  "reply": "Azure AI Foundry is ...",
  "sources": [
    {
      "content": "...",
      "title": "Azure AI Overview",
      "source": "azure-overview.md",
      "score": 0.94
    }
  ],
  "prompt_shield_result": {
    "is_blocked": false,
    "attack_detected_in_user_prompt": false,
    "attack_detected_in_documents": false,
    "reason": null
  },
  "usage": {
    "prompt_tokens": 512,
    "completion_tokens": 128,
    "total_tokens": 640
  },
  "session_id": "session-abc123"
}
```

**Response (stream=true):** Server-Sent Events where each event is:
```
data: <text chunk>\n\n
...
data: [DONE]\n\n
```

---

### `GET /health`

Returns the connectivity status of all downstream services.

```json
{
  "status": "healthy",
  "services": {
    "openai": { "healthy": true, "detail": "Connected." },
    "search": { "healthy": true, "detail": "Index reachable." },
    "content_safety": { "healthy": true, "detail": "Connected." }
  },
  "version": "1.0.0"
}
```

---

## Project Structure

```
azure-ai-chatbot/
├── infra/
│   ├── main.bicep              # Subscription-scoped orchestrator
│   ├── main.bicepparam         # Default parameter values
│   └── modules/
│       ├── keyvault.bicep      # Azure Key Vault
│       ├── openai.bicep        # Azure OpenAI account + deployment
│       ├── search.bicep        # Azure AI Search with semantic search
│       ├── content-safety.bicep # Azure AI Content Safety (Prompt Shield)
│       └── ai-foundry.bicep    # AI Foundry hub + project
├── src/
│   ├── app.py                  # FastAPI server
│   ├── chat_engine.py          # RAG + Shield + LLM orchestration
│   ├── prompt_shield.py        # Prompt Shield client wrapper
│   ├── search_client.py        # Azure AI Search client + index management
│   ├── system_prompt.py        # System prompt constant
│   ├── config.py               # Pydantic Settings
│   └── models.py               # Pydantic schemas
├── scripts/
│   ├── deploy-infra.sh         # One-command infra deployment
│   ├── post-deploy.sh          # Write .env + create index
│   └── upload-documents.py     # Batch document ingestion
├── requirements.txt
├── .env.example
└── README.md
```

---

## Security Notes

- All authentication uses `DefaultAzureCredential` — no hard-coded keys.
- Prompt Shield runs as a mandatory gate before every LLM call.
- If Content Safety is unreachable, the app **fails closed** (returns 503) rather than bypassing the safety gate.
- Use managed identities in production; grant only the minimum required RBAC roles.
- Restrict `CORS_ALLOWED_ORIGINS` to your frontend origin in production.
- Never commit `.env` to source control (it is in `.gitignore` by convention).
