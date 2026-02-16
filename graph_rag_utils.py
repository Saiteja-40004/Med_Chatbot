"""
Graph RAG Utilities for Excel Chatbot
Uses NetworkX for knowledge graph construction and retrieval
"""

import networkx as nx
import pandas as pd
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
        """Extract entities from text dynamically - works for any data type."""
        entities = []
        text_str = str(text)
        
        # Extract numbers (IDs, quantities, dates, etc.)
        numbers = re.findall(r'\b\d+\.?\d*\b', text_str)
        for num in numbers[:5]:  # Limit to 5
            entities.append({"type": "NUMBER", "value": num})
        
        # Extract capitalized words/phrases (names, titles, entities)
        cap_words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text_str)
        for word in cap_words[:5]:
            entities.append({"type": "ENTITY", "value": word})
        
        # Extract email-like patterns
        emails = re.findall(r'[\w\.-]+@[\w\.-]+', text_str)
        for email in emails:
            entities.append({"type": "EMAIL", "value": email})
        
        # Extract date-like patterns
        dates = re.findall(r'\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b', text_str)
        for date in dates:
            entities.append({"type": "DATE", "value": date})
        
        return entities
    
    def build_graph(self, workbook_name: str, sheets_data: Dict[str, Any], force_rebuild: bool = False) -> nx.DiGraph:
        """Build knowledge graph from any Excel/data file - fully generic."""
        graph_path = self._get_graph_path(workbook_name)
        
        if graph_path.exists() and not force_rebuild:
            try:
                G = nx.read_graphml(graph_path)
                self.graphs[workbook_name] = G
                return G
            except Exception as e:
                print(f"Error loading graph: {e}")
        
        G = nx.DiGraph()
        
        # Add workbook as root node
        G.add_node(workbook_name, type="workbook", name=workbook_name)
        
        for sheet_name, df in sheets_data.items():
            # Add sheet node
            sheet_id = f"{workbook_name}_{sheet_name}"
            G.add_node(sheet_id, type="sheet", name=sheet_name)
            G.add_edge(workbook_name, sheet_id, relation="contains_sheet")
            
            columns = list(df.columns)
            
            # Add column nodes
            for col in columns:
                col_id = f"{sheet_id}_{col}"
                col_clean = str(col).replace('_', ' ')
                G.add_node(col_id, type="column", name=col_clean)
                G.add_edge(sheet_id, col_id, relation="has_column")
                
                # Add unique values as nodes (limit per column)
                try:
                    unique_vals = df[col].dropna().unique()[:15]  # Max 15 values per column
                    for val in unique_vals:
                        val_str = str(val)[:100]  # Truncate long values
                        val_id = f"{col_id}_val_{hash(val_str) % 100000}"
                        G.add_node(val_id, type="value", value=val_str, column=col_clean)
                        G.add_edge(col_id, val_id, relation="has_value")
                except Exception as e:
                    print(f"Error processing column {col}: {e}")
            
            # Create cross-column relationships for each row
            # This links values that appear in the same row (implicit relationships)
            for idx, row in df.head(50).iterrows():  # Limit to first 50 rows for performance
                row_values = []
                for col in columns:
                    val = row[col]
                    if pd.notna(val):
                        val_str = str(val)[:100]
                        val_id = f"{sheet_id}_{col}_val_{hash(val_str) % 100000}"
                        if G.has_node(val_id):
                            row_values.append(val_id)
                
                # Link values in the same row
                for i, v1 in enumerate(row_values):
                    for v2 in row_values[i+1:]:
                        if not G.has_edge(v1, v2):
                            G.add_edge(v1, v2, relation="same_row")
        
        # Save graph
        try:
            nx.write_graphml(G, graph_path)
        except Exception as e:
            print(f"Error saving graph: {e}")
        
        self.graphs[workbook_name] = G
        return G
    
    def retrieve(self, workbook_name: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve relevant entities from graph based on query - generic matching."""
        if workbook_name not in self.graphs:
            return []
        
        G = self.graphs[workbook_name]
        query_lower = query.lower()
        query_terms = query_lower.split()
        results = []
        
        for node, data in G.nodes(data=True):
            node_type = data.get('type', '')
            name = str(data.get('name', data.get('value', '')))
            name_lower = name.lower()
            
            # Calculate relevance score
            score = 0.0
            
            # Exact match (highest priority)
            if query_lower == name_lower:
                score = 1.0
            # Substring match
            elif query_lower in name_lower or name_lower in query_lower:
                score = 0.8
            # Any query term matches
            else:
                matching_terms = sum(1 for term in query_terms if term in name_lower and len(term) > 2)
                if matching_terms > 0:
                    score = 0.5 + (matching_terms / len(query_terms)) * 0.3
            
            if score > 0:
                # Boost score for value nodes (more specific)
                if node_type == 'value':
                    score *= 1.2
                
                results.append({
                    "node": node,
                    "type": node_type,
                    "name": name,
                    "column": data.get('column', ''),
                    "score": min(score, 1.0)
                })
        
        # Sort by score and return top_k
        results.sort(key=lambda x: x["score"], reverse=True)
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
    """Format retrieved entities as context string - generic and informative."""
    if not entities:
        return ""
    
    context_parts = []
    for entity in entities:
        entity_type = entity.get('type', 'unknown')
        name = entity.get('name', entity.get('value', 'unknown'))
        column = entity.get('column', '')
        score = entity.get('score', 0)
        
        if column:
            context_parts.append(f"- [{entity_type}] {column}: {name} (relevance: {score:.2f})")
        else:
            context_parts.append(f"- [{entity_type}] {name}")
    
    return "\n".join(context_parts)
