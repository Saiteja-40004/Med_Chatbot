# Excel Chatbot with RAG Pipeline

A FastAPI-based chatbot service for Excel files with advanced Retrieval-Augmented Generation (RAG) capabilities.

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
HF_TOKEN="Your HF_Token here"
HF_MODEL=Qwen/Qwen2.5-72B-Instruct
LLM_PROVIDER=huggingface
```

### 4. Run the Application
```bash
python -m uvicorn main:app --reload --port 8000
```

The API will be available at: `http://localhost:8000`

## 📚 Features

### Core Features
- Upload and query Excel files (.xls, .xlsx)
- Natural language chat interface
- RESTful API for workbook management
- General knowledge + Excel data queries

### RAG Features (New!)
- **Semantic Search**: Find data by meaning, not just keywords
- **Hybrid Retrieval**: Combines semantic + keyword search
- **Auto-Indexing**: Automatic vector index creation
- **FAISS Vector Store**: Fast similarity search
- **Local Embeddings**: Privacy-friendly, no API costs
- **Chunking Strategy**: Intelligent Excel data splitting

## 📖 Documentation

- **[RAG Pipeline Documentation](RAG_DOCUMENTATION.md)** - Complete RAG implementation guide
- **API Docs** - Available at `http://localhost:8000/docs`

## 🔧 API Endpoints

### Excel Operations
- `POST /upload` - Upload Excel file
- `GET /api/workbooks` - List all workbooks
- `GET /api/workbooks/{workbook}/sheets` - Get sheets in a workbook
- `GET /api/workbooks/{workbook}/sheets/{sheet}` - Get sheet data

### Chat & RAG
- `POST /chat` - Chat with RAG-enhanced responses
- `POST /chat/local` - Fallback local search

### RAG Management
- `POST /api/workbooks/{workbook}/index` - Create/rebuild index
- `GET /api/workbooks/{workbook}/index/stats` - Get index statistics
- `DELETE /api/workbooks/{workbook}/index` - Delete index
- `POST /api/workbooks/{workbook}/retrieve` - Test retrieval
- `GET /api/rag/status` - RAG system status

## 🧪 Example Usage

### 1. Upload a Workbook
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@sales_data.xlsx"
```

### 2. Chat with Your Data
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "workbook": "sales_data.xlsx",
    "message": "What are the top products by revenue?"
  }'
```

### 3. Check RAG Status
```bash
curl "http://localhost:8000/api/rag/status"
```

## 🛠️ Configuration

### RAG Configuration
Edit `main.py` to customize RAG behavior:

```python
rag_manager = RAGIndexManager(
    index_dir="rag_index",              # Index storage directory
    embedding_model="all-MiniLM-L6-v2", # Local embedding model
    use_openai_embeddings=False,        # Use OpenAI embeddings?
    chunk_size=500,                     # Tokens per chunk
    chunk_overlap=50                    # Overlap between chunks
)
```

### Embedding Models

**Local (Default):**
- Fast and free
- Good for most use cases
- Model: `all-MiniLM-L6-v2`

**OpenAI (Optional):**
- Higher quality embeddings
- Requires API key
- Set `use_openai_embeddings=True`

## 📦 Project Structure

```
Med_Chatbot/
├── main.py              # FastAPI application
├── rag_utils.py         # RAG pipeline implementation
├── requirements.txt     # Python dependencies
├── .env                 # Environment variables (create this)
├── index.html           # Frontend interface
├── README.md            # This file
├── RAG_DOCUMENTATION.md # Detailed RAG documentation
├── uploads/             # Uploaded Excel files
└── rag_index/           # FAISS indices (auto-created)
```

## 🎯 How RAG Works

1. **Upload**: Excel file is uploaded
2. **Chunking**: Data is split into semantic chunks
3. **Embedding**: Chunks are converted to vectors
4. **Indexing**: Vectors stored in FAISS index
5. **Query**: User asks a question
6. **Retrieval**: Relevant chunks retrieved via similarity search
7. **Generation**: LLM generates answer using retrieved context

## 🔍 Search Modes

### Semantic Search
Finds data based on meaning and context.
```
Query: "highest performing products"
→ Retrieves sales data even if "performing" isn't in the data
```

### Hybrid Search (Recommended)
Combines semantic understanding + exact keyword matching.
```
Query: "Widget A sales in North region"
→ Uses semantics + exact matches for "Widget A" and "North"
```

## 🐛 Troubleshooting

### Index Not Found
The index is created automatically on first query. To manually create:
```bash
curl -X POST "http://localhost:8000/api/workbooks/your_file.xlsx/index"
```

### Slow Performance
- Use local embeddings (default)
- Reduce chunk_size in configuration
- Ensure adequate RAM for large files

### Poor Results
- Try adjusting the hybrid search alpha parameter (0.5-0.9)
- Increase top_k to retrieve more chunks
- Rephrase your query to be more specific
- Consider using OpenAI embeddings for better quality

## 📊 Requirements

- Python 3.8+
- 2GB+ RAM (for local embeddings)
- OpenAI API key (optional, for better embeddings)

## 🚀 Advanced Features

See [RAG_DOCUMENTATION.md](RAG_DOCUMENTATION.md) for:
- Custom chunking strategies
- Metadata filtering
- Performance optimization
- Re-ranking techniques
- Batch processing

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Support for more file formats (CSV, PDF)
- Incremental indexing
- Query expansion
- User feedback integration

## 📝 License

MIT License - feel free to use in your projects!

---

**Questions?** Check the [documentation](RAG_DOCUMENTATION.md) or open an issue!
