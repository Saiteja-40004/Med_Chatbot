# Excel Chatbot - Architecture & Working Procedure

## 🔄 Complete System Flowchart

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           STARTUP PHASE                                      │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  1. Load Environment (.env)                                                  │
│     ├── HF_TOKEN (Hugging Face API key)                                     │
│     └── HF_MODEL (Qwen/Qwen2.5-72B-Instruct)                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  2. Initialize Components                                                    │
│     ├── FastAPI Server (port 8000)                                          │
│     ├── HuggingFace InferenceClient                                         │
│     ├── Vector Store (FAISS + SentenceTransformers)                         │
│     └── Graph RAG Manager (NetworkX)                                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  3. Auto-Index Datasets                                                      │
│     ├── Scan ../datasets/ folder for Excel files                            │
│     ├── For each file: create FAISS vector index                            │
│     └── Store indices in vector_store/{filename}/                           │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                        ┌──────────────────────┐
                        │   SERVER READY ✓     │
                        │   http://localhost:8000
                        └──────────────────────┘
```

---

## 📥 User Query Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         USER SENDS QUESTION                                  │
│                    "What is the age for study ID 1538?"                     │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STEP 1: LOAD EXCEL DATA                                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  • Read workbook from datasets/ folder                              │    │
│  │  • Parse all sheets into Pandas DataFrames                          │    │
│  │  • Get column names, data types, row counts                         │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STEP 2: BUILD DATA CONTEXT                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  A. Dataset Overview                                                │    │
│  │     • Total rows, columns                                           │    │
│  │     • Column names list                                             │    │
│  │                                                                     │    │
│  │  B. Column Analysis                                                 │    │
│  │     • Numeric: min, max, mean, unique count                         │    │
│  │     • Text: unique values, examples                                 │    │
│  │                                                                     │    │
│  │  C. Extract Search Terms from Query                                 │    │
│  │     • Numbers: [1538]                                               │    │
│  │     • Keywords: [age, study]                                        │    │
│  │                                                                     │    │
│  │  D. Find Matching Rows                                              │    │
│  │     • Search for "1538" in all columns                              │    │
│  │     • Return relevant data rows                                     │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STEP 3: VECTOR SEARCH (Semantic)                                            │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  • Convert query to embedding (384-dim vector)                      │    │
│  │  • Search FAISS index for similar chunks                            │    │
│  │  • Return top 3 most relevant text chunks                           │    │
│  │                                                                     │    │
│  │  Model: all-MiniLM-L6-v2 (SentenceTransformers)                     │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STEP 4: BUILD LLM PROMPT                                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  System Prompt:                                                     │    │
│  │  ┌───────────────────────────────────────────────────────────────┐  │    │
│  │  │ "You are a concise data analyst. Answer questions about      │  │    │
│  │  │  the dataset below. Give SHORT, DIRECT answers..."           │  │    │
│  │  │                                                               │  │    │
│  │  │  DATASET:                                                     │  │    │
│  │  │  [Column Analysis + Matching Rows + Vector Results]           │  │    │
│  │  └───────────────────────────────────────────────────────────────┘  │    │
│  │                                                                     │    │
│  │  + Conversation History (last 6 messages for context)               │    │
│  │  + User's current question                                          │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STEP 5: CALL HUGGING FACE LLM                                               │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                                                                     │    │
│  │  hf_client.chat_completion(                                         │    │
│  │      messages = [system + history + user_query],                    │    │
│  │      model = "Qwen/Qwen2.5-72B-Instruct",                           │    │
│  │      max_tokens = 400,                                              │    │
│  │      temperature = 0.1                                              │    │
│  │  )                                                                  │    │
│  │                                                                     │    │
│  │  ──────────────────► Hugging Face API ──────────────────►           │    │
│  │                                                                     │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  STEP 6: RETURN RESPONSE                                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  • Clean response text (remove special chars)                       │    │
│  │  • Save to conversation history                                     │    │
│  │  • Return JSON: {"response": "...", "source": "..."}                │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
                    ┌────────────────────────────────┐
                    │  "Age for study ID 1538 is 45" │
                    └────────────────────────────────┘
```

---

## 🏗️ Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│                              FRONTEND                                     │
│                           (index.html)                                    │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────────────────┐  │
│  │ File Selector  │  │  Chat Input    │  │    Response Display        │  │
│  └───────┬────────┘  └───────┬────────┘  └────────────────────────────┘  │
└──────────┼───────────────────┼───────────────────────────────────────────┘
           │                   │
           ▼                   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                           FASTAPI SERVER                                  │
│                            (main.py)                                      │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │                         API ENDPOINTS                                │ │
│  │  GET  /api/workbooks          → List available Excel files          │ │
│  │  POST /api/workbooks/{name}/select → Load & index file              │ │
│  │  POST /chat                   → AI-powered Q&A                      │ │
│  │  POST /chat/local             → Local search (no AI)                │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌─────────────┐  │
│  │   Pandas     │  │ Vector Store │  │  Graph RAG   │  │  HF Client  │  │
│  │ (Excel Read) │  │   (FAISS)    │  │  (NetworkX)  │  │   (LLM)     │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬──────┘  │
└─────────┼─────────────────┼─────────────────┼─────────────────┼─────────┘
          │                 │                 │                 │
          ▼                 ▼                 ▼                 ▼
┌──────────────┐  ┌──────────────────┐  ┌─────────────┐  ┌─────────────────┐
│  ../datasets │  │  vector_store/   │  │ graph_index │  │  Hugging Face   │
│  *.xlsx      │  │  {file}/         │  │ *.graphml   │  │  Inference API  │
│  *.xls       │  │  index.faiss     │  │             │  │                 │
└──────────────┘  └──────────────────┘  └─────────────┘  └─────────────────┘
    LOCAL              LOCAL               LOCAL              CLOUD
```

---

## 📊 Data Processing Pipeline

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Excel File    │────►│  Pandas Parse   │────►│   DataFrame     │
│   (.xlsx)       │     │  (openpyxl)     │     │   (in memory)   │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                         │
                        ┌────────────────────────────────┼────────────────────────────────┐
                        │                                │                                │
                        ▼                                ▼                                ▼
               ┌─────────────────┐             ┌─────────────────┐             ┌─────────────────┐
               │  Text Chunking  │             │  Column Stats   │             │  Row Search     │
               │  (per row)      │             │  (describe)     │             │  (by ID/keyword)│
               └────────┬────────┘             └────────┬────────┘             └────────┬────────┘
                        │                               │                               │
                        ▼                               │                               │
               ┌─────────────────┐                      │                               │
               │  Embeddings     │                      │                               │
               │  (MiniLM)       │                      │                               │
               └────────┬────────┘                      │                               │
                        │                               │                               │
                        ▼                               │                               │
               ┌─────────────────┐                      │                               │
               │  FAISS Index    │                      │                               │
               │  (vector_store/)│                      │                               │
               └────────┬────────┘                      │                               │
                        │                               │                               │
                        └───────────────────────────────┴───────────────────────────────┘
                                                        │
                                                        ▼
                                            ┌─────────────────────┐
                                            │   Combined Context  │
                                            │   for LLM Prompt    │
                                            └─────────────────────┘
```

---

## 🔑 Key Components Explained

| Component | File | Purpose |
|-----------|------|---------|
| **FastAPI** | main.py | Web server, API endpoints |
| **Pandas** | main.py | Read/parse Excel files |
| **FAISS** | vector_store.py | Fast similarity search |
| **SentenceTransformers** | vector_store.py | Text → Vector embeddings |
| **HuggingFace** | main.py | LLM for natural language answers |
| **Conversation History** | main.py | Remember previous questions |

---

## 💬 Conversation Memory Flow

```
Question 1: "What columns are available?"
    │
    ▼
┌─────────────────────────────────────┐
│  history = [                        │
│    {role: "user", content: Q1},     │
│    {role: "assistant", content: A1} │
│  ]                                  │
└─────────────────────────────────────┘
    │
Question 2: "Show me the first 5 values"  (follow-up, no column specified)
    │
    ▼
┌─────────────────────────────────────┐
│  LLM receives:                      │
│    - System prompt + data           │
│    - Previous Q1 & A1 (context)     │
│    - Current Q2                     │
│                                     │
│  LLM understands: "first 5 values   │
│  of the columns mentioned before"   │
└─────────────────────────────────────┘
```

This allows natural conversations like:
- "What is the age for ID 1538?" → "45 years"
- "What about their gender?" → Bot knows you mean ID 1538

---

## 📁 Project Structure

```
Med_Chatbot/
├── main.py              # FastAPI server, all endpoints
├── vector_store.py      # FAISS vector database
├── graph_rag_utils.py   # Graph RAG with NetworkX
├── index.html           # Frontend UI
├── .env                 # API keys (HF_TOKEN, HF_MODEL)
├── requirements.txt     # Python dependencies
├── README.md            # Project overview
├── SECURITY.md          # Security documentation
├── ARCHITECTURE.md      # This file
├── vector_store/        # FAISS indices (auto-generated)
│   └── {filename}/
│       ├── index.faiss
│       └── metadata.json
└── graph_index/         # Graph indices
    └── *.graphml

../datasets/             # Excel files (parent folder)
├── file1.xlsx
├── file2.xlsx
└── ...
```

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up .env file
HF_TOKEN=your_huggingface_token
HF_MODEL=Qwen/Qwen2.5-72B-Instruct

# 3. Add Excel files to ../datasets/ folder

# 4. Start server
python main.py

# 5. Open browser
http://localhost:8000
```

---

## 🔄 Adding New Data

Simply drop new Excel files into `../datasets/` folder and restart the server. The auto-indexing will:
1. Detect new files
2. Create vector embeddings
3. Store FAISS index
4. Make data searchable immediately
