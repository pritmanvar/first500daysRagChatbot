# First500days AI Agent

A RAG-powered AI agent that answers startup questions by intelligently deciding whether to retrieve content from the First500days blog knowledge base or answer directly from the LLM's own knowledge.

---

## Architecture

```mermaid
flowchart TD
    User(["👤 User"])
    UI["Chat UI\n(static/index.html)"]
    API["FastAPI Backend\nPOST /ask"]
    Agent["AI Agent\n(LangGraph · ReAct)"]
    LLM["LLM\ngpt-5-nano-2025-08-07"]
    Tool["search_startup_docs\n(RAG Tool)"]
    FAISS[("FAISS\nVector Store")]
    Embed["Embeddings\ntext-embedding-3-small"]
    Docs["📄 7 Blog PDFs\n(data/blogs/)"]
    Session["Session Memory\n(in-process dict)"]

    User -->|query| UI
    UI -->|POST /ask| API
    API --> Agent
    Agent <-->|chat history| Session
    Agent -->|"decides: LLM only"| LLM
    Agent -->|"decides: search docs"| Tool
    Tool --> FAISS
    FAISS -->|top-k chunks| Tool
    Tool --> LLM
    LLM -->|answer + sources| Agent
    Agent -->|response| API
    API -->|JSON| UI

    subgraph Ingestion ["🔧 One-time Ingestion (scripts/ingest.py)"]
        Docs --> Embed
        Embed --> FAISS
    end

    style Ingestion fill:#f0fdf4,stroke:#86efac
    style FAISS fill:#eff6ff,stroke:#93c5fd
    style LLM fill:#fef3c7,stroke:#fcd34d
    style Agent fill:#f5f3ff,stroke:#c4b5fd
```

**Request flow:**
1. User submits a query via the Chat UI or directly to `POST /ask`.
2. The AI Agent (LangGraph ReAct loop) decides — using OpenAI tool calling — whether to answer from LLM knowledge or invoke the `search_startup_docs` tool.
3. If the tool is called, FAISS performs a similarity search over embedded blog chunks and returns the top-k most relevant passages.
4. The LLM synthesises the final answer. The response includes the answer, source documents used (if any), and an indicator of which mode was used.
5. Session history (up to 10 message pairs) is maintained per `session_id` for multi-turn conversations.

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | OpenAI `gpt-5-nano-2025-08-07` (or Azure OpenAI) |
| Embeddings | OpenAI `text-embedding-3-small` (or Azure OpenAI) |
| Agent framework | LangGraph `create_react_agent` |
| Vector store | FAISS (CPU, local) |
| Backend API | FastAPI + Uvicorn |
| Chat UI | Vanilla HTML/CSS/JS (served by FastAPI) |
| PDF parsing | LangChain `PyPDFLoader` (pypdf) |
| Configuration | pydantic-settings |
| Containerisation | Docker + Docker Compose |

---

## Knowledge Base

Seven blog articles from First500days:

- How to Develop a Winning Business Plan for a Startup
- What is Bootstrapping in Business?
- Growth Hacking for Startups: Quick Wins to Gain Traction
- The Power of Networking: Building Connections That Matter
- 7 Red Flags to Avoid for Building a Successful Startup
- Six Parameters to Nail a Sales Call
- How Do Seasoned Founders Assess Startup Ideas?

---

## Local Setup

### Prerequisites

- Python 3.11+
- An OpenAI API key **or** Azure OpenAI credentials

### Steps

**1. Install dependencies**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Configure environment**

```bash
cp .env.example .env
# Edit .env — set OPENAI_API_KEY, OPENAI_MODEL, EMBEDDING_MODEL at minimum
```

**3. Build the FAISS index**

Run once before starting the server (re-run if documents change):

```bash
python scripts/ingest.py
```

Expected output:
```
Found 7 PDF(s) ...
Total chunks after splitting: 82
Creating embeddings...
FAISS index saved to: vectorstore/faiss_index/
Ingestion complete. 82 chunks indexed.
```

**4. Start the server**

```bash
uvicorn app.main:app --reload
```

Open `http://localhost:8000` in your browser to use the chat UI.

**5. Test the API directly**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the red flags to avoid in a startup?", "session_id": "test-1"}'
```

---

## Docker (local)

```bash
cp .env.example .env   # fill in credentials

docker-compose up --build
```

The image runs `scripts/ingest.py` at build time so the FAISS index is baked in — no separate ingestion step needed.

---

## Azure Deployment

### Prerequisites

- [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) installed and logged in
- Docker installed locally
- An Azure subscription

---

### Step 1 — Create a Resource Group

```bash
az group create \
  --name first500days-rg \
  --location eastus
```

---

### Step 2 — Create Azure Container Registry (ACR)

```bash
az acr create \
  --name first500daysacr \
  --resource-group first500days-rg \
  --sku Basic \
  --admin-enabled true

az acr login --name first500daysacr
```

---

### Step 3 — Build and push the Docker image

The FAISS index is built inside the image, so the embedding API key is needed at build time:

```bash
docker build \
  --build-arg OPENAI_API_KEY=$OPENAI_API_KEY \
  --build-arg EMBEDDING_MODEL=text-embedding-3-small \
  -t first500daysacr.azurecr.io/first500days-agent:latest .

docker push first500daysacr.azurecr.io/first500days-agent:latest
```

---

### Step 4 — Create an App Service Plan

```bash
az appservice plan create \
  --name first500days-plan \
  --resource-group first500days-rg \
  --is-linux \
  --sku B2
```

---

### Step 5 — Create the Web App

```bash
# Get ACR credentials
ACR_PASSWORD=$(az acr credential show \
  --name first500daysacr \
  --query "passwords[0].value" -o tsv)

az webapp create \
  --name first500days-agent \
  --resource-group first500days-rg \
  --plan first500days-plan \
  --deployment-container-image-name first500daysacr.azurecr.io/first500days-agent:latest \
  --docker-registry-server-url https://first500daysacr.azurecr.io \
  --docker-registry-server-user first500daysacr \
  --docker-registry-server-password $ACR_PASSWORD
```

---

### Step 6 — Set environment variables (secrets)

Never bake secrets into the image. Set them as App Service application settings:

```bash
az webapp config appsettings set \
  --name first500days-agent \
  --resource-group first500days-rg \
  --settings \
    OPENAI_API_KEY="<your-key>" \
    OPENAI_MODEL="gpt-5-nano-2025-08-07" \
    EMBEDDING_MODEL="text-embedding-3-small" \
    VECTORSTORE_PATH="/app/vectorstore/faiss_index" \
    LOG_LEVEL="INFO" \
    MAX_HISTORY_PAIRS="10" \
    RETRIEVAL_K="4"
```

For Azure OpenAI instead of standard OpenAI, add:

```bash
az webapp config appsettings set \
  --name first500days-agent \
  --resource-group first500days-rg \
  --settings \
    AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com/" \
    AZURE_OPENAI_API_KEY="<your-azure-key>" \
    AZURE_OPENAI_API_VERSION="2024-02-01" \
    AZURE_OPENAI_DEPLOYMENT_NAME="<your-chat-deployment>" \
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT="<your-embedding-deployment>"
```

---

### Step 7 — Enable logging (optional but recommended)

```bash
az webapp log config \
  --name first500days-agent \
  --resource-group first500days-rg \
  --application-logging filesystem \
  --level information

# Stream logs live
az webapp log tail \
  --name first500days-agent \
  --resource-group first500days-rg
```

---

### Step 8 — Verify deployment

```bash
# Check the app is running
az webapp show \
  --name first500days-agent \
  --resource-group first500days-rg \
  --query "state" -o tsv

# Hit the health endpoint
curl https://first500days-agent.azurewebsites.net/health
```

---

### Updating the deployment

When documents or code change:

```bash
# Rebuild and push
docker build --build-arg OPENAI_API_KEY=$OPENAI_API_KEY \
             --build-arg EMBEDDING_MODEL=text-embedding-3-small \
             -t first500daysacr.azurecr.io/first500days-agent:latest .
docker push first500daysacr.azurecr.io/first500days-agent:latest

# Restart the app to pull the new image
az webapp restart \
  --name first500days-agent \
  --resource-group first500days-rg
```

---

## Design Decisions

### 1. Agent routing via LLM tool calling
The agent uses OpenAI's native function/tool calling (ReAct loop) to decide when to retrieve from the knowledge base. This handles semantic nuances and ambiguous queries better than keyword heuristics. Every response tells the user which mode was used.

### 2. FAISS over Azure AI Search
At 7 small PDFs (~82 chunks), FAISS is the right choice: zero cost, zero latency, no cloud dependency for development. The retrieval layer is isolated to `app/vectorstore.py` — swapping to Azure AI Search only requires changing that file.

### 3. Index baked into the Docker image
The FAISS index is built during `docker build`, making the container fully self-contained. Trade-off: longer build time when documents change, but acceptable for this document set size.

### 4. Singleton caching for LLM, embeddings, and agent graph
The LLM client, embeddings client, and compiled LangGraph agent are each cached with `@lru_cache(maxsize=1)`. They are built once at first request and reused across all subsequent requests — eliminating per-request graph compilation cost.

### 5. Session memory as an in-process dict
Session history is stored in a `defaultdict` keyed by `session_id`, capped at `MAX_HISTORY_PAIRS` message pairs. Simple and zero-dependency — but process-local. Production deployments with multiple workers should replace this with Redis.

---

## Limitations & Future Improvements

| Limitation | Suggested Fix |
|---|---|
| Session memory is process-local | Replace `_sessions` dict with Redis |
| FAISS index requires image rebuild when docs change | Add `POST /ingest` endpoint or mount docs as a volume |
| No authentication | Add API key header or Azure AD / Entra ID token validation |
| No streaming responses | Use FastAPI `StreamingResponse` with LangChain streaming callbacks |
| No evaluation metrics | Integrate RAGAS or LangSmith tracing |
| Single-node FAISS | Replace with Azure AI Search for horizontal scale and persistence |
