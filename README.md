# DataMind - Excel Intelligence Chatbot

A FastAPI-based chatbot for querying Excel files with **Vector Store**, **Graph RAG**, and **Hugging Face LLM** integration.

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

### 3. Configure Environment
Create a `.env` file in the project root:
```env
HF_TOKEN=your_huggingface_token_here
HF_MODEL=Qwen/Qwen2.5-72B-Instruct
LLM_PROVIDER=huggingface
```

### 4. Add Your Data
Place Excel files (`.xlsx`, `.xls`) in the `../datasets/` folder:
```
Clinito_Chatbot/
├── datasets/           # ← Put your Excel files here
│   ├── manual.xlsx
│   └── heart_disease_dataset.xlsx
└── Med_Chatbot/
    └── main.py
```

### 5. Run the Application
```bash
python -m uvicorn main:app --reload --port 8000
```

The app will be available at: `http://localhost:8000`

## 📚 Features

### Core Features
- 📁 **Auto-load files** from datasets folder (no upload needed)
- 💬 **Natural language chat** interface
- 🔍 **AI Mode** - Semantic search with LLM responses
- 📊 **Local Mode** - Direct data queries without AI

### RAG Features
- **Vector Store** - FAISS-based semantic search
- **Graph RAG** - Knowledge graph for entity relationships
- **Hybrid Search** - Combines semantic + keyword matching
- **Auto-Indexing** - Builds indices on file selection

### LLM Integration
- **Hugging Face Inference API** - Cloud-based LLM
- **Qwen 2.5 72B** - Default model (high quality)
- **Mistral 7B** - Alternative (faster responses)

## 🔧 API Endpoints

### Workbook Operations
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/workbooks` | GET | List available files |
| `/api/workbooks/{name}/select` | POST | Load & index a workbook |
| `/api/workbooks/{name}/sheets` | GET | Get sheet names |
| `/api/workbooks/{name}/sheets/{sheet}` | GET | Get sheet data |

### Chat
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/chat` | POST | AI-powered chat with RAG |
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

## 🧪 Example Usage

### Chat with Your Data
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "workbook": "manual.xlsx",
    "message": "What are the details of study id 606?"
  }'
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
├── .env                 # Environment variables
├── vector_store/        # Saved vector indices
└── graph_index/         # Saved graph indices
```

## 🎯 How It Works

### Vector Store Pipeline
1. **Select File** → Excel loaded into memory
2. **Chunking** → Each row becomes a searchable chunk
3. **Embedding** → Chunks converted to vectors (all-MiniLM-L6-v2)
4. **Indexing** → Vectors stored in FAISS index
5. **Query** → User question embedded & matched
6. **LLM** → Relevant data sent to Hugging Face for response

### Graph RAG Pipeline
1. **Build Graph** → Entities extracted from data
2. **Relationships** → Connections between entities
3. **Query** → Find related entities
4. **Context** → Graph context enhances LLM responses

## 🔍 Search Modes

### AI Mode (Default)
Uses semantic search + LLM for intelligent responses.
```
Query: "trials for rheumatoid arthritis"
→ Finds related studies even without exact keyword match
```

### Local Mode
Direct data lookup without AI (faster, works offline).
```
Query: "sponsor of study id 606"
→ Returns exact data from Excel
```

## ⚙️ Configuration

### Change LLM Model
Edit `.env`:
```env
# Fast model (7B parameters)
HF_MODEL=mistralai/Mistral-7B-Instruct-v0.3

# Quality model (72B parameters) - slower
HF_MODEL=Qwen/Qwen2.5-72B-Instruct
```

### Vector Store Settings
Edit `vector_store.py`:
```python
VectorStore(
    store_dir="vector_store",           # Storage location
    embedding_model="all-MiniLM-L6-v2", # Embedding model
    chunk_size=500                       # Max chars per chunk
)
```

## 🐛 Troubleshooting

### 504 Gateway Timeout
- Switch to a smaller model: `HF_MODEL=mistralai/Mistral-7B-Instruct-v0.3`
- Reduce `max_tokens` in main.py

### Model Not Found
- Check model name spelling in `.env`
- Verify HF_TOKEN is valid

### No Files Showing
- Ensure Excel files are in `../datasets/` folder
- Check file extensions are `.xlsx` or `.xls`

### Vector Search Not Working
- Select a file first to trigger indexing
- Check `/api/vector/status` for errors

## 📊 Requirements

- Python 3.8+
- 4GB+ RAM (for embeddings)
- Hugging Face account (free tier works)

## 📝 License

MIT License

---

**Frontend**: http://localhost:8000  
**API Docs**: http://localhost:8000/docs
