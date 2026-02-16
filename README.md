# DataMind - Excel Intelligence Chatbot

A FastAPI-based chatbot for querying Excel files with **Vector Store**, **Graph RAG**, and **Ollama LLM** integration.

## 🚀 Quick Start

### 1. Setup Environment
```bash
cd Med_Chatbot

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/Mac)
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Install & Setup Ollama
Download and install Ollama from [ollama.ai](https://ollama.ai), then pull the model:
```bash
ollama pull llama3.2:1b
```

### 4. Configure Environment (Optional)
Create a `.env` file in the project root to customize:
```env
# Ollama Model (default: llama3.2:1b)
OLLAMA_MODEL=llama3.1:8b
```

### 5. Add Your Data
Place Excel files (`.xlsx`, `.xls`) in the `../datasets/` folder:
```
Clinito_Chatbot/
├── datasets/           # ← Put your Excel files here
│   ├── manual.xlsx
│   └── heart_disease_dataset.xlsx
└── Med_Chatbot/
    └── main.py
```

### 6. Start the Application
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The app will be available at: **http://localhost:8000**

## 📚 Features

### Core Features
- 📁 **Auto-load files** from datasets folder (no upload needed)
- 💬 **Natural language chat** interface
- 🔍 **AI Mode** - Semantic search with LLM responses
- 📊 **Local Mode** - Direct data queries without AI
- ⚡ **Response caching** - Instant repeat queries
- 💾 **Conversation history** - Context-aware follow-up questions

### RAG Features (Used in Chat)
| Feature | Description |
|---------|-------------|
| **Vector Store** | FAISS-based semantic search with `all-MiniLM-L6-v2` embeddings |
| **Graph RAG** | Knowledge graph for entity relationships |
| **Hybrid Search** | Combines semantic + keyword matching |
| **Auto-Indexing** | Builds indices on startup |

### LLM Integration
| Provider | Model | Notes |
|----------|-------|-------|
| **Ollama** (local) | `llama 3.2` | Runs locally, no API key needed |

**Alternative models** (faster, if qwen2,5 is slow):
```bash
ollama pull llama3.2:3b   # Faster, smaller
ollama pull llama3.2:1b   # Fastest, lightweight
```

## 🔧 API Endpoints

### Workbook Operations
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/workbooks` | GET | List available files |
| `/api/workbooks/{name}/select` | POST | Load & index a workbook |
| `/api/workbooks/{name}/sheets` | GET | Get sheet names |

### Chat
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/chat` | POST | AI-powered chat with Vector + Graph RAG |
| `/chat/local` | POST | Local search (no AI) |

### Vector Store
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/vector/status` | GET | Vector store status |
| `/api/workbooks/{name}/vector/build` | POST | Build vector index |
| `/api/workbooks/{name}/vector/stats` | GET | Index statistics |
| `/api/workbooks/{name}/vector/search` | POST | Semantic search |

### Graph RAG
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/graph/status` | GET | Graph RAG status |
| `/api/workbooks/{name}/graph/build` | POST | Build knowledge graph |
| `/api/workbooks/{name}/graph/stats` | GET | Graph statistics |

### Cache & History
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/cache/stats` | GET | Cache statistics |
| `/api/cache` | DELETE | Clear response cache |
| `/api/workbooks/{name}/history` | GET | Get conversation history |
| `/api/workbooks/{name}/history` | DELETE | Clear history |

## 🧪 Example Usage

### Chat with Your Data
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "workbook": "heart_disease_dataset.xlsx",
    "message": "What is the average age of patients?"
  }'
```

**Response:**
```json
{
  "response": "The average age of patients is 54.4 years.",
  "source": "AI (llama3) + Vector+Graph RAG"
}
```

### Vector Search
```bash
curl -X POST "http://localhost:8000/api/workbooks/manual.xlsx/vector/search?query=rheumatoid+arthritis&top_k=5"
```

### Check Status
```bash
curl "http://localhost:8000/api/vector/status"
curl "http://localhost:8000/api/graph/status"
```

## 📦 Project Structure

```
Med_Chatbot/
├── main.py              # FastAPI application
├── vector_store.py      # FAISS vector database
├── graph_rag_utils.py   # Graph RAG implementation
├── rag_utils.py         # Basic RAG utilities
├── index.html           # Frontend UI
├── requirements.txt     # Dependencies
├── .env                 # Environment variables (optional)
├── vector_store/        # Saved vector indices (auto-created)
└── graph_index/         # Saved graph indices (auto-created)
```

## 🎯 How It Works

### Chat Pipeline (AI Mode)
```
User Query
    ↓
┌─────────────────────────────────────┐
│  1. Check Cache (instant if found)  │
├─────────────────────────────────────┤
│  2. Load Excel Data                 │
├─────────────────────────────────────┤
│  3. Vector Search (semantic match)  │
├─────────────────────────────────────┤
│  4. Graph RAG (entity relations)    │
├─────────────────────────────────────┤
│  5. Build Context                   │
├─────────────────────────────────────┤
│  6. LLM (Ollama - llama3.2:1b)      │
├─────────────────────────────────────┤
│  7. Cache Response                  │
└─────────────────────────────────────┘
    ↓
Response with Source Info
```

### Vector Store
- **Chunking**: Each row → searchable chunk
- **Embedding**: `all-MiniLM-L6-v2` (384 dimensions)
- **Index**: FAISS for fast similarity search
- **Hybrid**: Combines semantic + keyword matching

### Graph RAG
- **Entities**: Extracted from column values
- **Relationships**: Connected via shared rows
- **Query**: Find related entities to enrich context

## ⚙️ Configuration

### Change Ollama Model
Edit `.env`:
```env
OLLAMA_MODEL=llama3.2:1b
```

### Available Ollama Models
| Model | Size | Speed | Quality |
|-------|------|-------|---------|
| `llama3.1:8b` | 4.9 GB | ⚡ | Best |
| `llama3.2:3b` | 2.0 GB | ⚡⚡ | Good |
| `llama3.2:1b` | 1.3 GB | ⚡⚡⚡ | Basic |

## 🐛 Troubleshooting

### "No LLM available"
- Make sure Ollama is running: `ollama serve`
- Check if model is installed: `ollama list`
- Pull the model if missing: `ollama pull llama3.2:1b`

### Slow Responses
- Use a smaller model: `ollama pull llama3.2:1b`
- Update `.env`: `OLLAMA_MODEL=llama3.2:1b`
- Responses are cached - repeat queries are instant

### Ollama Connection Error
- Start Ollama server: `ollama serve`
- Check if port 11434 is available
- Restart Ollama if needed

### No Files Showing
- Ensure Excel files are in `../datasets/` folder
- Check file extensions are `.xlsx` or `.xls`
- Files starting with `~$` (temp files) are ignored

### Vector/Graph Not Working
- Check startup logs for indexing errors
- Visit `/api/vector/status` and `/api/graph/status`
- Rebuild index: POST `/api/workbooks/{name}/vector/build`

### Port Already in Use
```bash
# Windows - Find and kill process on port 8000
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Linux/Mac
lsof -i :8000
kill -9 <PID>
```

## 📊 Requirements

- Python 3.8+
- 4GB+ RAM (for embeddings)
- Ollama installed locally
- ~5GB disk space (for Ollama model)

## 📝 License

MIT License

---

**Frontend**: http://localhost:8000  
**API Docs**: http://localhost:8000/docs

