# RAG Documentation

## Overview
This document describes the RAG (Retrieval-Augmented Generation) pipeline implementation.

## Components

### 1. Graph RAG (`graph_rag_utils.py`)
- Uses NetworkX for knowledge graph construction
- Extracts entities and relationships from Excel data
- Provides graph-based retrieval

### 2. RAG Utils (`rag_utils.py`)
- Simple chunk-based retrieval
- Keyword matching for fast search

## Usage

### Building an Index
```python
from graph_rag_utils import GraphRAGManager

manager = GraphRAGManager()
graph = manager.build_graph("workbook.xlsx", sheets_data)
```

### Retrieving Data
```python
results = manager.retrieve("workbook.xlsx", "your query", top_k=5)
```

## Configuration

- `chunk_size`: Size of text chunks (default: 500)
- `index_dir`: Directory for storing indices

## API Endpoints

- `POST /chat` - AI-powered chat with RAG
- `POST /chat/local` - Local search without AI
- `POST /api/workbooks/{workbook}/index` - Create index
- `GET /api/workbooks/{workbook}/index/stats` - Get index stats
