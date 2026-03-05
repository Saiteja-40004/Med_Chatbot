"""
Vector Store for Excel Data using FAISS and Sentence Transformers
"""

import os
import json
import pickle
import re
import hashlib
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd

# Try to import FAISS and sentence transformers
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("⚠ FAISS not installed. Run: pip install faiss-cpu")

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    print("⚠ sentence-transformers not installed. Run: pip install sentence-transformers")


class VectorStore:
    """
    Vector database for storing and querying Excel data using semantic search.
    Uses FAISS for fast similarity search and Sentence Transformers for embeddings.
    """
    
    def __init__(
        self,
        store_dir: str = "vector_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 300
    ):
        """
        Initialize the vector store.
        
        Args:
            store_dir: Directory to store vector indices
            embedding_model: Sentence transformer model name
            chunk_size: Maximum characters per chunk
        """
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        local_model_path = os.getenv("EMBEDDING_MODEL_PATH", "").strip()
        embedding_local_only = os.getenv("EMBEDDING_LOCAL_ONLY", "false").strip().lower() in {"1", "true", "yes", "on"}
        model_source = local_model_path if local_model_path else embedding_model
        self.embedding_model_name = model_source
        
        # Load embedding model
        self.embedder = None
        if EMBEDDINGS_AVAILABLE:
            try:
                print(f"→ Loading embedding model: {model_source}")
                self.embedder = SentenceTransformer(model_source, local_files_only=embedding_local_only)
                self.embedding_dim = self.embedder.get_sentence_embedding_dimension()
                print(f"✓ Embedder loaded (dim={self.embedding_dim})")
            except Exception as e:
                print(f"✗ Failed to load embedder: {e}")
        
        # In-memory indices
        self.indices: Dict[str, faiss.IndexFlatIP] = {}
        self.chunks: Dict[str, List[Dict[str, Any]]] = {}
        self.query_embedding_cache: Dict[str, Tuple[float, np.ndarray]] = {}
        self.query_embedding_cache_ttl = float(os.getenv("VECTOR_QUERY_CACHE_TTL_SECONDS", "120"))
        
        # Load existing indices
        self._load_all_indices()

    def _cache_query_embedding(self, query: str, vector: np.ndarray) -> np.ndarray:
        key = str(query or "").strip().lower()
        now = time.time()
        self.query_embedding_cache[key] = (now, vector)
        if len(self.query_embedding_cache) > 1000:
            oldest_key = min(self.query_embedding_cache.items(), key=lambda item: item[1][0])[0]
            self.query_embedding_cache.pop(oldest_key, None)
        return vector

    def encode_query(self, query: str) -> Optional[np.ndarray]:
        """Encode a query once and reuse across dataset searches."""
        if not self.embedder:
            return None
        key = str(query or "").strip().lower()
        if not key:
            return None
        now = time.time()
        cached = self.query_embedding_cache.get(key)
        if cached and (now - cached[0]) <= self.query_embedding_cache_ttl:
            return cached[1]
        query_embedding = self.embedder.encode([query])
        query_embedding = np.array(query_embedding).astype("float32")
        faiss.normalize_L2(query_embedding)
        return self._cache_query_embedding(query, query_embedding)

    def search_with_embedding(
        self,
        workbook_name: str,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Search using a precomputed, normalized query embedding."""
        if workbook_name not in self.indices:
            return []
        if query_embedding is None:
            return []
        index = self.indices[workbook_name]
        chunks = self.chunks[workbook_name]
        k = min(top_k, len(chunks))
        if k <= 0:
            return []
        scores, indices = index.search(query_embedding, k)
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(chunks):
                result = chunks[idx].copy()
                result["score"] = float(scores[0][i])
                results.append(result)
        return results
    
    def _get_workbook_path(self, workbook_name: str) -> Path:
        """Get the storage path for a workbook's index."""
        base = workbook_name.replace('.xlsx', '').replace('.xls', '').strip()
        safe_name = re.sub(r'[^A-Za-z0-9._-]+', '_', base).strip('._-')
        if not safe_name:
            safe_name = "dataset"
        digest = hashlib.md5(base.encode('utf-8')).hexdigest()[:8]
        safe_name = f"{safe_name}__{digest}"
        return self.store_dir / safe_name

    @staticmethod
    def _cell_to_text(value: Any) -> str:
        """Normalize any dataframe cell (including JSON-like) to stable text."""
        if value is None:
            return ""
        try:
            missing = pd.isna(value)
            if isinstance(missing, (bool, np.bool_)) and bool(missing):
                return ""
        except Exception:
            pass
        if isinstance(value, (dict, list, tuple, set)):
            try:
                return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).strip()
            except Exception:
                return str(value).strip()
        return str(value).strip()
    
    def _load_all_indices(self):
        """Load all existing indices from disk."""
        if not self.store_dir.exists():
            return
        
        for folder in self.store_dir.iterdir():
            if folder.is_dir():
                index_file = folder / "index.faiss"
                chunks_file = folder / "chunks.pkl"
                
                if index_file.exists() and chunks_file.exists() and FAISS_AVAILABLE:
                    try:
                        workbook_name = folder.name
                        meta_file = folder / "metadata.json"
                        if meta_file.exists():
                            try:
                                with open(meta_file, 'r', encoding='utf-8') as mf:
                                    meta = json.load(mf)
                                    workbook_name = str(meta.get("workbook") or workbook_name)
                            except Exception:
                                pass
                        self.indices[workbook_name] = faiss.read_index(str(index_file))
                        with open(chunks_file, 'rb') as f:
                            self.chunks[workbook_name] = pickle.load(f)
                        print(f"✓ Loaded index for {workbook_name}")
                    except Exception as e:
                        print(f"✗ Failed to load index {folder.name}: {e}")
    
    def create_chunks(self, sheets_data: Dict[str, pd.DataFrame]) -> List[Dict[str, Any]]:
        """
        Convert Excel sheets data into chunks for embedding.
        
        Each chunk contains:
        - text: The textual content to embed
        - metadata: Sheet name, row index, column info
        """
        chunks = []
        
        for sheet_name, df in sheets_data.items():
            columns = list(df.columns)
            
            for idx, row in df.iterrows():
                # Create a readable text representation of the row
                row_parts = []
                for col in columns:
                    val_text = self._cell_to_text(row[col])
                    if val_text:
                        row_parts.append(f"{col}: {val_text}")
                
                if not row_parts:
                    continue
                
                text = " | ".join(row_parts)
                
                # Truncate if too long
                if len(text) > self.chunk_size:
                    text = text[:self.chunk_size] + "..."
                
                chunk = {
                    "text": text,
                    "metadata": {
                        "sheet": sheet_name,
                        "row_index": idx,
                        "columns": columns
                    },
                    "row_data": row.to_dict()  # Store original row data
                }
                chunks.append(chunk)
        
        return chunks
    
    def build_index(
        self,
        workbook_name: str,
        sheets_data: Dict[str, pd.DataFrame],
        force_rebuild: bool = False
    ) -> Dict[str, Any]:
        """
        Build a vector index for a workbook.
        
        Args:
            workbook_name: Name of the workbook
            sheets_data: Dict of sheet_name -> DataFrame
            force_rebuild: If True, rebuild even if index exists
        
        Returns:
            Stats about the created index
        """
        if not FAISS_AVAILABLE or not self.embedder:
            return {"error": "FAISS or embeddings not available"}
        
        # Check if already indexed
        if workbook_name in self.indices and not force_rebuild:
            return {
                "message": "Index already exists",
                "chunks": len(self.chunks.get(workbook_name, []))
            }
        
        print(f"→ Building vector index for {workbook_name}...")
        
        # Create chunks
        chunks = self.create_chunks(sheets_data)
        if not chunks:
            return {"error": "No data to index"}
        
        print(f"  Created {len(chunks)} chunks")
        
        # Generate embeddings
        texts = [c["text"] for c in chunks]
        print(f"  Generating embeddings...")
        embeddings = self.embedder.encode(texts, show_progress_bar=True)
        embeddings = np.array(embeddings).astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # Create FAISS index
        index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product (cosine after normalization)
        index.add(embeddings)
        
        # Store in memory
        self.indices[workbook_name] = index
        self.chunks[workbook_name] = chunks
        
        # Save to disk
        save_path = self._get_workbook_path(workbook_name)
        save_path.mkdir(parents=True, exist_ok=True)
        
        faiss.write_index(index, str(save_path / "index.faiss"))
        with open(save_path / "chunks.pkl", 'wb') as f:
            pickle.dump(chunks, f)
        
        # Save metadata
        meta = {
            "workbook": workbook_name,
            "num_chunks": len(chunks),
            "embedding_model": self.embedding_model_name,
            "embedding_dim": self.embedding_dim
        }
        with open(save_path / "metadata.json", 'w') as f:
            json.dump(meta, f, indent=2)
        
        print(f"✓ Index built and saved for {workbook_name}")
        
        return {
            "message": "Index created successfully",
            "chunks": len(chunks),
            "embedding_dim": self.embedding_dim
        }
    
    def search(
        self,
        workbook_name: str,
        query: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant chunks using semantic similarity.
        
        Args:
            workbook_name: Name of the workbook to search
            query: Search query
            top_k: Number of results to return
        
        Returns:
            List of relevant chunks with scores
        """
        if not self.embedder:
            return []
        
        if workbook_name not in self.indices:
            return []
        
        query_embedding = self.encode_query(query)
        return self.search_with_embedding(workbook_name, query_embedding, top_k=top_k)
    
    def hybrid_search(
        self,
        workbook_name: str,
        query: str,
        top_k: int = 5,
        keyword_boost: float = 0.3,
        query_embedding: Optional[np.ndarray] = None
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search combining semantic and keyword matching.
        
        Args:
            workbook_name: Name of the workbook
            query: Search query
            top_k: Number of results
            keyword_boost: Boost for keyword matches (0-1)
        
        Returns:
            List of relevant chunks with combined scores
        """
        # Get semantic results
        if query_embedding is None:
            query_embedding = self.encode_query(query)
        results = self.search_with_embedding(workbook_name, query_embedding, top_k=top_k * 2)
        
        if not results:
            return []
        
        # Boost scores for keyword matches
        query_lower = query.lower()
        query_terms = query_lower.split()
        
        for result in results:
            text_lower = result["text"].lower()
            keyword_score = 0
            
            for term in query_terms:
                if term in text_lower:
                    keyword_score += 1
            
            # Normalize and add keyword boost
            if query_terms:
                keyword_score = (keyword_score / len(query_terms)) * keyword_boost
            
            result["score"] = result["score"] + keyword_score
        
        # Re-sort by combined score
        results.sort(key=lambda x: x["score"], reverse=True)
        
        return results[:top_k]
    
    def get_context_for_query(
        self,
        workbook_name: str,
        query: str,
        max_chunks: int = 3
    ) -> str:
        """
        Get formatted context for LLM from relevant chunks.
        
        Args:
            workbook_name: Name of the workbook
            query: User query
            max_chunks: Maximum chunks to include
        
        Returns:
            Formatted context string for LLM
        """
        results = self.hybrid_search(workbook_name, query, top_k=max_chunks)
        
        if not results:
            return ""
        
        context_parts = ["Retrieved relevant data:"]
        for i, result in enumerate(results, 1):
            context_parts.append(f"\n[Match {i}] (score: {result['score']:.2f})")
            context_parts.append(result["text"])
        
        return "\n".join(context_parts)
    
    def delete_index(self, workbook_name: str) -> bool:
        """Delete a workbook's index."""
        # Remove from memory
        if workbook_name in self.indices:
            del self.indices[workbook_name]
        if workbook_name in self.chunks:
            del self.chunks[workbook_name]
        
        # Remove from disk
        save_path = self._get_workbook_path(workbook_name)
        if save_path.exists():
            import shutil
            shutil.rmtree(save_path)
        
        return True
    
    def get_stats(self, workbook_name: str) -> Dict[str, Any]:
        """Get statistics for a workbook's index."""
        if workbook_name not in self.chunks:
            return {"indexed": False}
        
        return {
            "indexed": True,
            "num_chunks": len(self.chunks[workbook_name]),
            "embedding_model": self.embedding_model_name,
            "embedding_dim": self.embedding_dim
        }
    
    def list_indexed_workbooks(self) -> List[str]:
        """List all indexed workbooks."""
        return list(self.indices.keys())


# Singleton instance
_vector_store = None

def get_vector_store() -> VectorStore:
    """Get or create the vector store singleton."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store

