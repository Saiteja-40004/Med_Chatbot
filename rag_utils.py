"""
RAG (Retrieval-Augmented Generation) Utilities for Excel Chatbot
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np


class RAGIndexManager:
    """Manages RAG index operations."""
    
    def __init__(self, index_dir: str = "rag_index", chunk_size: int = 500):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.indices: Dict[str, Any] = {}
    
    def create_index(self, workbook_name: str, sheets_data: Dict[str, Any]) -> bool:
        """Create RAG index from Excel data."""
        try:
            chunks = []
            for sheet_name, df in sheets_data.items():
                for idx, row in df.iterrows():
                    chunk = f"Sheet: {sheet_name}, Row {idx}: "
                    chunk += ", ".join([f"{col}={val}" for col, val in row.items()])
                    chunks.append(chunk)
            
            self.indices[workbook_name] = chunks
            return True
        except Exception as e:
            print(f"Error creating index: {e}")
            return False
    
    def retrieve(self, workbook_name: str, query: str, top_k: int = 5) -> List[str]:
        """Retrieve relevant chunks."""
        if workbook_name not in self.indices:
            return []
        
        chunks = self.indices[workbook_name]
        query_lower = query.lower()
        
        # Simple keyword matching
        results = []
        for chunk in chunks:
            if query_lower in chunk.lower():
                results.append(chunk)
                if len(results) >= top_k:
                    break
        
        return results
    
    def delete_index(self, workbook_name: str) -> bool:
        """Delete RAG index."""
        if workbook_name in self.indices:
            del self.indices[workbook_name]
            return True
        return False
    
    def get_stats(self, workbook_name: str) -> Dict[str, Any]:
        """Get index statistics."""
        if workbook_name not in self.indices:
            return {"error": "Index not found"}
        
        return {
            "workbook": workbook_name,
            "chunks": len(self.indices[workbook_name])
        }
