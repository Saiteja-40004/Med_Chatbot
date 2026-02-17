# DataMind - Excel Intelligence Chatbot

FastAPI chatbot for querying Excel workbooks with:
- Vector retrieval (FAISS + sentence-transformers)
- Graph RAG enrichment
- Ollama-based answer generation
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

### 3. Install Ollama and pull a model
```bash
ollama pull llama3.2:1b
```

### 4. Configure environment (required)
Create `.env` in project root:
```env
# Required
DATABASE_URL=postgresql+asyncpg://postgres:your_password@localhost:5432/med_chatbot

# Optional
OLLAMA_MODEL=llama3.2:1b
VECTOR_MIN_SCORE=0.55
GRAPH_MIN_SCORE=0.65
```

`DATABASE_URL` is required. App startup fails if it is missing.

### 5. Add Excel files
Upload `.xlsx` or `.xls` workbooks to PostgreSQL using:
- Frontend upload button, or
- `POST /api/workbooks/upload` (multipart form with `file`)

### 6. Run the app
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

App:
- Frontend: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`

## Current API Endpoints

### Workbook
- `POST /api/workbooks/upload` - upload/update workbook in database and index it
- `GET /api/workbooks` - list available workbook files
- `GET /api/workbooks/{workbook}/sheets` - list sheet names
- `POST /api/workbooks/{workbook}/select` - load workbook and build vector/graph indexes
- `GET /api/workbooks/{workbook}/analyze` - sheet/column/relationship analysis

### Chat
- `POST /chat` - main AI path (deterministic + retrieval + LLM)
- `POST /chat/local` - local deterministic/retrieval response (no LLM generation path)

### Cache and History
- `DELETE /api/cache` - clear response cache
- `DELETE /api/workbooks/{workbook}/history` - clear chat history for workbook (PostgreSQL)

### Status and Retrieval Stats
- `GET /api/status` - runtime status
- `GET /api/workbooks/{workbook}/vector/stats` - vector index stats
- `GET /api/workbooks/{workbook}/graph/stats` - graph index stats

### Static
- `GET /` - serve frontend
- `GET /{path:path}` - serve static assets / SPA fallback

## How it works

1. Workbook binary is stored in PostgreSQL and loaded into memory on demand.
2. Vector index and graph are built when workbook is selected/loaded.
3. `/chat` classifies query and checks cache.
4. If needed, it builds context from deterministic logic + vector + graph.
5. Ollama generates response.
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

### Ollama connection/model errors
- Start Ollama: `ollama serve`
- Check model: `ollama list`
- Pull model if missing: `ollama pull llama3.2:1b`

### No workbooks detected
- Upload a workbook from UI or call `POST /api/workbooks/upload`
- Ensure file extension is `.xlsx` or `.xls`
