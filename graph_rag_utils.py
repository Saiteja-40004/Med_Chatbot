"""
Graph RAG Utilities for Excel Chatbot
Uses NetworkX for knowledge graph construction and retrieval
"""

import networkx as nx
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
import json
import re
import hashlib
import threading
from collections import defaultdict


class GraphRAGManager:
    """Manages Graph RAG operations using NetworkX."""
    
    def __init__(self, index_dir: str = "graph_index", chunk_size: int = 500):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.max_values_per_column = 50
        self.graphs: Dict[str, nx.DiGraph] = {}
        self.embedder = None
        self.global_graph_name = "__global_graph__"
        self.global_graph_path = self.index_dir / f"{self.global_graph_name}.graphml"
        self.global_graph: Optional[nx.DiGraph] = None
        self._graph_lock = threading.RLock()
        self.dataset_token_index: Dict[str, Dict[str, Set[str]]] = {}
    
    def _get_graph_path(self) -> Path:
        """All graph data is persisted to a single global graph file."""
        return self.global_graph_path

    def _load_or_create_graph(self) -> nx.DiGraph:
        """Load global graph from disk once, else create empty graph."""
        with self._graph_lock:
            if self.global_graph is not None:
                return self.global_graph
            graph_path = self._get_graph_path()
            if graph_path.exists():
                try:
                    self.global_graph = nx.read_graphml(graph_path)
                except Exception as e:
                    print(f"Error loading global graph: {e}")
                    self.global_graph = nx.DiGraph()
            else:
                self.global_graph = nx.DiGraph()
            self.graphs[self.global_graph_name] = self.global_graph
            for _, data in self.global_graph.nodes(data=True):
                dataset = data.get("dataset")
                if dataset:
                    self.graphs[str(dataset)] = self.global_graph
            return self.global_graph

    def _save_graph(self, G: nx.DiGraph) -> None:
        """Persist the global graph to disk."""
        with self._graph_lock:
            try:
                nx.write_graphml(G, self._get_graph_path())
            except Exception as e:
                print(f"Error saving graph: {e}")

    def _node_belongs_to_dataset(self, node: str, data: Dict[str, Any], dataset_id: str) -> bool:
        dataset = data.get("dataset")
        if dataset == dataset_id:
            return True
        return str(node).startswith(f"{dataset_id}_") or str(node) == dataset_id

    def _remove_dataset_subgraph(self, G: nx.DiGraph, dataset_id: str) -> None:
        """Remove existing nodes for one dataset before rebuilding it."""
        to_remove: List[str] = []
        for node, data in G.nodes(data=True):
            if self._node_belongs_to_dataset(str(node), data, dataset_id):
                to_remove.append(str(node))
        if to_remove:
            G.remove_nodes_from(to_remove)
        self.dataset_token_index.pop(dataset_id, None)

    def _tokenize_for_index(self, text: str) -> List[str]:
        tokens = [t for t in re.findall(r"[a-z0-9_]+", str(text or "").lower()) if len(t) > 2]
        return tokens[:16]

    def _rebuild_dataset_token_index(self, dataset_id: str, G: Optional[nx.DiGraph] = None) -> None:
        graph = G or self.global_graph
        if graph is None:
            return
        index: Dict[str, Set[str]] = defaultdict(set)
        for node, data in graph.nodes(data=True):
            node_id = str(node)
            if not self._node_belongs_to_dataset(node_id, data, dataset_id):
                continue
            name = str(data.get("name", data.get("value", "")))
            for tok in self._tokenize_for_index(name):
                index[tok].add(node_id)
        self.dataset_token_index[dataset_id] = dict(index)

    def _candidate_nodes(self, G: nx.DiGraph, dataset_scope: Optional[str], terms: List[str]) -> Optional[Set[str]]:
        if not dataset_scope:
            return None
        if dataset_scope not in self.dataset_token_index:
            self._rebuild_dataset_token_index(dataset_scope, G)
        token_index = self.dataset_token_index.get(dataset_scope, {})
        candidates: Set[str] = set()
        for term in terms:
            if len(term) <= 2:
                continue
            matches = token_index.get(term)
            if matches:
                candidates.update(matches)
        return candidates if candidates else None
    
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

    def _prioritize_unique_values(self, values: List[str], limit: Optional[int] = None) -> List[str]:
        """
        Keep unique values with priority for entity-like tokens (e.g., ACR50, DAS28),
        then fill remaining slots by first appearance order.
        """
        max_items = limit or self.max_values_per_column
        if not values:
            return []

        seen: Set[str] = set()
        uniq: List[str] = []
        for v in values:
            s = str(v).strip()
            if not s or s in seen:
                continue
            seen.add(s)
            uniq.append(s)

        # Prioritize medical/entity codes and concise label values.
        code_like = [
            v for v in uniq
            if re.search(r"\b[a-z]{2,}\d{1,4}\b", v.lower())
            or re.search(r"\b[a-z]{2,}\-\d{1,4}\b", v.lower())
            or (len(v) <= 24 and re.search(r"[a-zA-Z]", v) and re.search(r"\d", v))
        ]

        ordered: List[str] = []
        used: Set[str] = set()
        for v in code_like:
            if v not in used:
                ordered.append(v)
                used.add(v)
                if len(ordered) >= max_items:
                    return ordered
        for v in uniq:
            if v in used:
                continue
            ordered.append(v)
            if len(ordered) >= max_items:
                break
        return ordered

    def extract_query_entities(self, query: str, max_entities: int = 8) -> List[str]:
        """
        Extract normalized entities/terms from user query for graph seeding.
        Keeps important IDs, medical tokens, and quoted phrases.
        """
        q = str(query or "").strip()
        if not q:
            return []

        entities: List[str] = []
        seen: Set[str] = set()

        def add(term: str) -> None:
            t = str(term).strip().lower()
            if not t or len(t) < 2:
                return
            if t in seen:
                return
            seen.add(t)
            entities.append(t)

        # Keep quoted phrases intact.
        for phrase in re.findall(r'"([^"]+)"|\'([^\']+)\'', q):
            p = next((x for x in phrase if x), "")
            if p:
                add(p)

        # Use generic extractor + raw tokens.
        for ent in self._extract_entities(q):
            add(ent.get("value", ""))

        raw_tokens = re.findall(r"[A-Za-z0-9_\-\.]{2,}", q)
        stop = {
            "what", "which", "show", "list", "give", "provide", "about", "from", "with", "without",
            "that", "this", "those", "these", "the", "all", "for", "and", "or", "are", "is", "was",
            "were", "in", "on", "at", "to", "of", "by", "an", "a", "has", "have",
        }
        for tok in raw_tokens:
            low = tok.lower()
            if low in stop:
                continue
            add(low)

        return entities[:max_entities]

    def _is_missing_value(self, value: Any) -> bool:
        """Safe missing-value check that tolerates dict/list/json cells."""
        if value is None:
            return True
        try:
            missing = pd.isna(value)
            try:
                return bool(missing)
            except Exception:
                return False
        except Exception:
            return False

    def _normalize_value_text(self, value: Any, max_chars: int = 100) -> str:
        """Normalize any cell value (including JSON-like) to stable text."""
        if self._is_missing_value(value):
            return ""

        if isinstance(value, set):
            value = sorted(value, key=lambda x: str(x))

        if isinstance(value, (dict, list, tuple)):
            try:
                text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
            except Exception:
                text = str(value)
        else:
            text = str(value)

        return text.strip()[:max_chars]

    def _value_node_id(self, value_prefix: str, value_text: str) -> str:
        """Build deterministic node id from value text (stable across runs)."""
        digest = hashlib.md5(value_text.encode("utf-8")).hexdigest()[:12]
        return f"{value_prefix}_val_{digest}"
    
    def build_graph(self, workbook_name: str, sheets_data: Dict[str, Any], force_rebuild: bool = False) -> nx.DiGraph:
        """Build/merge one dataset into the global graph."""
        with self._graph_lock:
            G = self._load_or_create_graph()

            # Always refresh the dataset slice in global graph.
            self._remove_dataset_subgraph(G, workbook_name)

            # Add dataset root node
            G.add_node(workbook_name, type="workbook", name=workbook_name, dataset=workbook_name)

            for sheet_name, df in sheets_data.items():
                # Add sheet node
                sheet_id = f"{workbook_name}_{sheet_name}"
                G.add_node(sheet_id, type="sheet", name=sheet_name, dataset=workbook_name)
                G.add_edge(workbook_name, sheet_id, relation="contains_sheet")

                columns = list(df.columns)

                # Add column nodes
                for col in columns:
                    col_id = f"{sheet_id}_{col}"
                    col_clean = str(col).replace('_', ' ')
                    G.add_node(col_id, type="column", name=col_clean, dataset=workbook_name)
                    G.add_edge(sheet_id, col_id, relation="has_column")

                    # Add unique values as nodes (limit per column)
                    try:
                        normalized_vals = []
                        for val in df[col].tolist():
                            val_str = self._normalize_value_text(val, max_chars=100)
                            if val_str:
                                normalized_vals.append(val_str)
                        unique_vals = self._prioritize_unique_values(normalized_vals, limit=self.max_values_per_column)
                        for val_str in unique_vals:
                            val_id = self._value_node_id(col_id, val_str)
                            G.add_node(
                                val_id,
                                type="value",
                                value=val_str,
                                column=col_clean,
                                dataset=workbook_name,
                            )
                            G.add_edge(col_id, val_id, relation="has_value")
                    except Exception as e:
                        print(f"Error processing column {col}: {e}")

                # Create cross-column relationships for each row
                # This links values that appear in the same row (implicit relationships)
                for _, row in df.head(50).iterrows():  # Limit to first 50 rows for performance
                    row_values = []
                    for col in columns:
                        val_str = self._normalize_value_text(row[col], max_chars=100)
                        if val_str:
                            val_id = self._value_node_id(f"{sheet_id}_{col}", val_str)
                            if G.has_node(val_id):
                                row_values.append(val_id)

                    # Link values in the same row
                    for i, v1 in enumerate(row_values):
                        for v2 in row_values[i+1:]:
                            if not G.has_edge(v1, v2):
                                G.add_edge(v1, v2, relation="same_row")

            self._save_graph(G)
            self.global_graph = G
            self.graphs[self.global_graph_name] = G
            self.graphs[workbook_name] = G
            self._rebuild_dataset_token_index(workbook_name, G)
            return G
    
    def retrieve(self, workbook_name: str, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve relevant entities from global graph (optionally scoped to one dataset)."""
        with self._graph_lock:
            G = self._load_or_create_graph()
        if G.number_of_nodes() == 0:
            return []

        dataset_scope = workbook_name if workbook_name and workbook_name != self.global_graph_name else None
        query_lower = query.lower()
        query_terms = [t for t in re.findall(r"[a-z0-9_]+", query_lower) if len(t) > 2]
        candidate_nodes = self._candidate_nodes(G, dataset_scope, query_terms)
        results = []

        node_iter = candidate_nodes if candidate_nodes is not None else [str(node) for node in G.nodes()]
        for node in node_iter:
            data = G.nodes[node]
            if dataset_scope and not self._node_belongs_to_dataset(str(node), data, dataset_scope):
                continue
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
                    "dataset": data.get("dataset", ""),
                    "score": min(score, 1.0)
                })
        
        # Sort by score and return top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def retrieve_with_traversal(
        self,
        workbook_name: str,
        query: str,
        entities: Optional[List[str]] = None,
        top_k: int = 8,
        max_hops: int = 2,
    ) -> List[Dict[str, Any]]:
        """
        Entity-first graph retrieval:
        1) extract entities from query
        2) find seed nodes by lexical entity match
        3) traverse neighbors up to max_hops
        4) score and return merged relevant nodes
        """
        with self._graph_lock:
            G = self._load_or_create_graph()
        if G.number_of_nodes() == 0:
            return []

        dataset_scope = workbook_name if workbook_name and workbook_name != self.global_graph_name else None
        query_lower = str(query or "").lower()
        query_terms = [t for t in re.findall(r"[a-z0-9_]+", query_lower) if len(t) > 2]
        entity_terms = entities or self.extract_query_entities(query)
        if not entity_terms:
            return self.retrieve(workbook_name, query, top_k=top_k)

        seed_nodes: Dict[str, float] = {}
        seed_terms = [str(t).lower() for t in entity_terms if str(t).strip()]
        candidate_nodes = self._candidate_nodes(G, dataset_scope, seed_terms + query_terms)
        node_iter = candidate_nodes if candidate_nodes is not None else [str(node) for node in G.nodes()]
        for node in node_iter:
            data = G.nodes[node]
            if dataset_scope and not self._node_belongs_to_dataset(str(node), data, dataset_scope):
                continue
            name = str(data.get("name", data.get("value", ""))).lower()
            if not name:
                continue
            seed_score = 0.0
            for term in entity_terms:
                if term == name:
                    seed_score = max(seed_score, 1.0)
                elif term in name:
                    seed_score = max(seed_score, 0.85)
                elif len(term) > 3 and name in term:
                    seed_score = max(seed_score, 0.7)
            if seed_score > 0:
                seed_nodes[str(node)] = max(seed_nodes.get(str(node), 0.0), seed_score)

        if not seed_nodes:
            return self.retrieve(workbook_name, query, top_k=top_k)

        scored: Dict[str, Dict[str, Any]] = {}
        for seed, seed_score in seed_nodes.items():
            try:
                lengths = nx.single_source_shortest_path_length(G, seed, cutoff=max_hops)
            except Exception:
                continue
            for node, dist in lengths.items():
                data = G.nodes[node]
                if dataset_scope and not self._node_belongs_to_dataset(str(node), data, dataset_scope):
                    continue
                name = str(data.get("name", data.get("value", "")))
                name_lower = name.lower()
                lexical_overlap = 0.0
                if query_terms:
                    overlap = sum(1 for t in query_terms if t in name_lower)
                    lexical_overlap = min(1.0, overlap / max(1, len(query_terms)))
                distance_penalty = 0.20 * max(0, dist)
                score = max(0.0, (seed_score * 0.7) + (lexical_overlap * 0.5) - distance_penalty)
                if data.get("type") == "value":
                    score *= 1.1

                cur = scored.get(str(node))
                if cur and cur.get("score", 0.0) >= score:
                    continue
                scored[str(node)] = {
                    "node": str(node),
                    "type": data.get("type", ""),
                    "name": name,
                    "column": data.get("column", ""),
                    "dataset": data.get("dataset", ""),
                    "distance": int(dist),
                    "score": min(1.0, score),
                }

        merged = sorted(scored.values(), key=lambda x: float(x.get("score", 0.0)), reverse=True)
        return merged[:top_k]
    
    def get_graph_stats(self, workbook_name: str) -> Dict[str, Any]:
        """Get statistics about the graph."""
        with self._graph_lock:
            G = self._load_or_create_graph()
        if G.number_of_nodes() == 0:
            return {"error": "Graph not found"}

        if not workbook_name or workbook_name == self.global_graph_name:
            return {
                "nodes": G.number_of_nodes(),
                "edges": G.number_of_edges(),
                "workbook": self.global_graph_name,
                "path": str(self._get_graph_path()),
            }

        dataset_nodes = [
            str(node)
            for node, data in G.nodes(data=True)
            if self._node_belongs_to_dataset(str(node), data, workbook_name)
        ]
        if not dataset_nodes:
            return {"error": "Graph not found"}
        sub = G.subgraph(dataset_nodes)
        return {
            "nodes": sub.number_of_nodes(),
            "edges": sub.number_of_edges(),
            "workbook": workbook_name,
            "path": str(self._get_graph_path()),
        }
    
    def delete_index(self, workbook_name: str) -> bool:
        """Delete dataset slice from global graph; or whole graph for global key."""
        with self._graph_lock:
            G = self._load_or_create_graph()

            if workbook_name in {self.global_graph_name, "__all__", "*"}:
                graph_path = self._get_graph_path()
                if graph_path.exists():
                    graph_path.unlink()
                self.global_graph = nx.DiGraph()
                self.graphs = {}
                self.dataset_token_index = {}
                return True

            before = G.number_of_nodes()
            self._remove_dataset_subgraph(G, workbook_name)
            changed = G.number_of_nodes() < before
            if changed:
                self._save_graph(G)
            self.dataset_token_index.pop(workbook_name, None)
            self.graphs.pop(workbook_name, None)
            self.graphs[self.global_graph_name] = G
            return changed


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
