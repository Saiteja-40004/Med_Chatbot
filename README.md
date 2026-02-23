# DataMind - Excel Intelligence Chatbot

FastAPI chatbot for querying Excel workbooks with:
- Vector retrieval (FAISS + sentence-transformers)
- Graph RAG enrichment
- .env-driven LLM provider (Azure OpenAI or Ollama fallback)
- PostgreSQL-backed chat history

## Quick Start

### 1. Create and activate virtual environment
```bash
cd Med_Chatbot
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Linux/macOS:
```bash
source .venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Install LLM provider dependencies
Azure OpenAI:
- Set Azure credentials in `.env` (see below)

Ollama fallback:
```bash
ollama pull llama3.2:1b
```

### 4. Configure environment (required)
Create `.env` in project root:
```env
# Required
DATABASE_URL=postgresql+asyncpg://postgres:your_password@localhost:5432/med_chatbot

# LLM provider (recommended: azure_openai)
LLM_PROVIDER=azure_openai
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_API_DEPLOYMENT_NAME=
AZURE_OPENAI_API_VERSION=2024-10-21

# Optional fallback provider config
OLLAMA_MODEL=llama3.2:1b
VECTOR_MIN_SCORE=0.55
GRAPH_MIN_SCORE=0.65
FILE_SOURCE_TABLE=workbook_files
EMBEDDING_MODEL_PATH=
EMBEDDING_LOCAL_ONLY=false
```

`DATABASE_URL` is required. App startup fails if it is missing.

### Offline embedding model (recommended for restricted networks)
Download once on a trusted network machine:

```bash
python -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('all-MiniLM-L6-v2'); m.save('models/all-MiniLM-L6-v2')"
```

Copy that folder to the runtime machine, then set in `.env`:

```env
EMBEDDING_MODEL_PATH=models/all-MiniLM-L6-v2
EMBEDDING_LOCAL_ONLY=true
```

With this setup, the app loads embeddings from local disk and avoids Hugging Face SSL/download calls.

### 5. Add Excel files to DB
You can use both data styles:
- File table mode: PostgreSQL table storing Excel binaries (`name` + `file_data` style columns)
- Relational table mode: normal SQL table rows
The app auto-detects mode from `table_name` and loads accordingly.
By default it reads from `FILE_SOURCE_TABLE` at startup (file-table preload).

### 6. Run the app
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

App:
- Frontend: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`

## Current API Endpoints

### Workbook
- `GET /api/workbooks?table_name=<table>` - list file names (file table) or return the table itself (relational mode)
- `GET /api/workbooks/{workbook}/sheets?table_name=<table>` - list sheet names
- `POST /api/workbooks/{workbook}/select?table_name=<table>` - load workbook and build vector/graph indexes
- `GET /api/workbooks/{workbook}/analyze?table_name=<table>` - sheet/column/relationship analysis

### Chat
- `POST /chat` - main AI path (deterministic + retrieval + LLM)
- `POST /chat/local` - local deterministic/retrieval response (no LLM generation path)
- Both endpoints accept optional JSON field `table_name` and auto-detect file-vs-relational loading.

### Cache and History
- `DELETE /api/cache` - clear response cache
- `DELETE /api/workbooks/{workbook}/history?table_name=<table>` - clear chat history for workbook (PostgreSQL)

### Status and Retrieval Stats
- `GET /api/status` - runtime status
- `GET /api/workbooks/{workbook}/vector/stats?table_name=<table>` - vector index stats
- `GET /api/workbooks/{workbook}/graph/stats?table_name=<table>` - graph index stats

### Static
- `GET /` - serve frontend
- `GET /{path:path}` - serve static assets / SPA fallback

## How it works

1. Source is auto-detected: file-table bytes or relational SQL table rows (`table_name`).
2. Startup preloads only file-table records from `FILE_SOURCE_TABLE`; relational tables are lazy-loaded on request.
3. `/chat` classifies query and checks cache.
4. If needed, it builds context from deterministic logic + vector + graph.
5. The configured LLM provider generates response.
6. Turn is stored in PostgreSQL table `chat_messages`.

## Project structure

```text
Med_Chatbot/
├── main.py
├── db.py
├── models.py
├── vector_store.py
├── graph_rag_utils.py
├── rag_utils.py
├── index.html
├── requirements.txt
├── .env
├── vector_store/
└── graph_index/
```

## Notes

- Chat history is persisted in PostgreSQL (`chat_messages`).
- Tables are created on startup via SQLAlchemy `create_all`.
- If you want managed schema evolution, add Alembic migrations.

## Troubleshooting

### `DATABASE_URL is not set`
Set `DATABASE_URL` in `.env` and restart app.

### Azure OpenAI config errors
- Ensure `.env` contains:
  - `LLM_PROVIDER=azure_openai`
  - `AZURE_OPENAI_ENDPOINT`
  - `AZURE_OPENAI_API_KEY`
  - `AZURE_OPENAI_API_DEPLOYMENT_NAME`

### Ollama connection/model errors (only if using Ollama)
- Start Ollama: `ollama serve`
- Check model: `ollama list`
- Pull model if missing: `ollama pull llama3.2:1b`

### No workbooks detected
- Ensure table `workbook_files` has rows with valid `.xlsx`/`.xls` names and binary `file_data`
- Confirm app can connect to PostgreSQL and startup preload has no parse errors

# bash
python -c "from sentence_transformers import SentenceTransformer; m=SentenceTransformer('all-MiniLM-L6-v2'); m.save('models/all-MiniLM-L6-v2')"

# update in .env
EMBEDDING_MODEL_PATH=models/all-MiniLM-L6-v2
EMBEDDING_LOCAL_ONLY=true
