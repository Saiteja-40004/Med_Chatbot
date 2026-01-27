"""
Graph RAG Utilities for Excel Chatbot
Uses NetworkX for knowledge graph construction and retrieval
"""

import networkx as nx
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json
import re
from sentence_transformers import SentenceTransformer
import numpy as np


class GraphRAGManager:
    """Manages Graph RAG operations using NetworkX."""
    
    def __init__(self, index_dir: str = "graph_index", chunk_size: int = 500):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.graphs: Dict[str, nx.DiGraph] = {}
        
        # Initialize sentence transformer for embeddings
        try:
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            print(f"Warning: Could not load embedder: {e}")
            self.embedder = None
    
    def _get_graph_path(self, workbook_name: str) -> Path:
        """Get path for graph file."""
        safe_name = Path(workbook_name).stem
        return self.index_dir / f"{safe_name}.graphml"
    
    def _simple_tokenize(self, text: str) -> int:
        """Simple token count estimation."""
        return len(str(text)) // 4
    
    def _extract_entities(self, text: str) -> List[Dict[str, str]]:
        """Extract entities from text."""
        entities = []
        
        # Extract numbers
        numbers = re.findall(r'\b\d+\.?\d*\b', str(text))
        for num in numbers:
            entities.append({"type": "NUMBER", "value": num})
        
        # Extract capitalized words (potential names/entities)
        words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', str(text))
        for word in words:
            entities.append({"type": "ENTITY", "value": word})
        
        return entities
    
    def build_graph(self, workbook_name: str, sheets_data: Dict[str, Any], force_rebuild: bool = False) -> nx.DiGraph:
        """Build knowledge graph from Excel data."""
        graph_path = self._get_graph_path(workbook_name)
        
        if graph_path.exists() and not force_rebuild:
            try:
                G = nx.read_graphml(graph_path)
                self.graphs[workbook_name] = G
                return G
            except Exception as e:
                print(f"Error loading graph: {e}")
        
        G = nx.DiGraph()
        
        # Add workbook node
        G.add_node(workbook_name, type="workbook", name=workbook_name)
        
        for sheet_name, df in sheets_data.items():
            # Add sheet node
            sheet_id = f"{workbook_name}_{sheet_name}"
            G.add_node(sheet_id, type="sheet", name=sheet_name)
            G.add_edge(workbook_name, sheet_id, relation="contains_sheet")
            
            # Add column nodes
            for col in df.columns:
                col_id = f"{sheet_id}_{col}"
                G.add_node(col_id, type="column", name=str(col))
                G.add_edge(sheet_id, col_id, relation="has_column")
                
                # Add sample values as nodes
                try:
                    unique_vals = df[col].dropna().unique()[:10]
                    for val in unique_vals:
                        val_str = str(val)[:100]
                        val_id = f"{col_id}_val_{hash(val_str) % 10000}"
                        G.add_node(val_id, type="value", value=val_str)
                        G.add_edge(col_id, val_id, relation="has_value")
                except Exception as e:
                    print(f"Error processing column {col}: {e}")
        
        # Save graph
        try:
            nx.write_graphml(G, graph_path)
        except Exception as e:
            print(f"Error saving graph: {e}")
        
        self.graphs[workbook_name] = G
        return G
    
    def retrieve(self, workbook_name: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve relevant entities from graph."""
        if workbook_name not in self.graphs:
            return []
        
        G = self.graphs[workbook_name]
        query_lower = query.lower()
        results = []
        
        for node, data in G.nodes(data=True):
            node_type = data.get('type', '')
            name = data.get('name', data.get('value', ''))
            
            if query_lower in str(name).lower():
                results.append({
                    "node": node,
                    "type": node_type,
                    "name": name,
                    "score": 1.0
                })
        
        return results[:top_k]
    
    def get_graph_stats(self, workbook_name: str) -> Dict[str, Any]:
        """Get statistics about the graph."""
        if workbook_name not in self.graphs:
            return {"error": "Graph not found"}
        
        G = self.graphs[workbook_name]
        return {
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "workbook": workbook_name
        }
    
    def delete_index(self, workbook_name: str) -> bool:
        """Delete graph index."""
        graph_path = self._get_graph_path(workbook_name)
        if graph_path.exists():
            graph_path.unlink()
            if workbook_name in self.graphs:
                del self.graphs[workbook_name]
            return True
        return False


def format_graph_context(entities: List[Dict[str, Any]], max_tokens: int = 2000) -> str:
    """Format retrieved entities as context string."""
    if not entities:
        return "No relevant entities found."
    
    context_parts = []
    for entity in entities:
        entity_type = entity.get('type', 'unknown')
        name = entity.get('name', entity.get('value', 'unknown'))
        context_parts.append(f"- {entity_type}: {name}")
    
    return "\n".join(context_parts)
