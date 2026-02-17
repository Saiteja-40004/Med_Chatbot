"""
DataMind - Medical and Clinical Data Chatbot
A clean, modular FastAPI application for querying any Excel file using AI.
With Vector Search and Graph RAG for enhanced accuracy.
"""

import ollama
import pandas as pd
import re
import hashlib
import os
import io
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple
from dotenv import load_dotenv
from sqlalchemy import select, delete

from db import SessionLocal, engine, Base
from models import ChatMessage, WorkbookFile

# Import RAG modules
from vector_store import VectorStore, get_vector_store
from graph_rag_utils import GraphRAGManager, format_graph_context

load_dotenv()

# ═══════════════════════════════════════════════════════════════════════════════
# APP SETUP
# ═══════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield


app = FastAPI(title="DataMind", version="3.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# Use small model that fits in limited RAM (6GB available)
# Options: llama3.2:1b (1.3GB), qwen2.5:1.5b (1.5GB), phi3:mini (2.3GB)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
MAX_HISTORY = 5
CACHE_SIZE = 100
VECTOR_MIN_SCORE = float(os.getenv("VECTOR_MIN_SCORE", "0.55"))
GRAPH_MIN_SCORE = float(os.getenv("GRAPH_MIN_SCORE", "0.65"))

# ═══════════════════════════════════════════════════════════════════════════════
# STATE
# ═══════════════════════════════════════════════════════════════════════════════

workbooks: Dict[str, Dict[str, pd.DataFrame]] = {}
cache: Dict[str, str] = {}

# Batch storage: batch_id -> {doc_name -> {sheet_name -> DataFrame}}
batches: Dict[str, Dict[str, Dict[str, pd.DataFrame]]] = {}
batch_metadata: Dict[str, dict] = {}

# Initialize Vector Store
try:
    vector_store = get_vector_store()
    print("✓ Vector Store initialized")
except Exception as e:
    vector_store = None
    print(f"✗ Vector Store failed: {e}")

# Initialize Graph RAG
try:
    graph_rag = GraphRAGManager(index_dir="graph_index")
    print("✓ Graph RAG initialized")
except Exception as e:
    graph_rag = None
    print(f"✗ Graph RAG failed: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════════════════════════════════════════

class ChatRequest(BaseModel):
    workbook: str
    message: str
    sheet: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    workbook: str
    sheet: Optional[str] = None
    sources: Optional[List[str]] = None   

# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def normalize_workbook_name(name: str) -> str:
    """Normalize workbook identifier to a safe file-like name."""
    return Path(str(name or "").strip()).name


def is_excel_file_name(name: str) -> bool:
    return Path(name).suffix.lower() in {".xlsx", ".xls"}


def load_workbook_bytes(file_name: str, file_data: bytes) -> Dict[str, pd.DataFrame]:
    """Load all sheets from an Excel binary payload."""
    suffix = Path(file_name).suffix.lower()
    if suffix not in {".xlsx", ".xls"}:
        raise ValueError("Only .xlsx and .xls files are supported")

    engine = "xlrd" if suffix == ".xls" else "openpyxl"
    stream = io.BytesIO(file_data)
    xls = pd.ExcelFile(stream, engine=engine)
    return {sheet: pd.read_excel(xls, sheet_name=sheet, engine=engine) for sheet in xls.sheet_names}


async def get_workbook_record(workbook: str) -> Optional[WorkbookFile]:
    """Fetch workbook binary payload from database by name."""
    wb_name = normalize_workbook_name(workbook)
    async with SessionLocal() as session:
        return await session.scalar(select(WorkbookFile).where(WorkbookFile.name == wb_name))


async def list_workbook_names_db() -> List[str]:
    """List all workbook names stored in database."""
    async with SessionLocal() as session:
        result = await session.execute(select(WorkbookFile.name).order_by(WorkbookFile.name.asc()))
        return list(result.scalars().all())


def clean(text: str) -> str:
    """Clean text for JSON response."""
    if not text:
        return ""
    return str(text).replace('\r', '').strip()


GREETINGS = {
    "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
    "how are you", "thanks", "thank you", "bye", "goodbye", "yo", "hola"
}

DATA_HINT_TERMS = {
    "data", "dataset", "file", "sheet", "row", "rows", "record", "records",
    "column", "columns", "value", "values", "count", "summary", "mean", "average",
    "min", "max", "null", "missing", "table", "schema", "unique", "distinct",
    "filter", "where", "id", "number", "date", "year", "name", "status", "type",
    "amount", "price", "total", "category", "group"
}

EXPLANATION_TERMS = {
    "why", "explain", "analysis", "analyze", "insight", "insights",
    "interpret", "reason", "because", "impact", "summary", "overview"
}

GENERAL_TOPIC_TERMS = {
    "weather", "climate", "rain", "news", "sports", "movie", "movies", "music",
    "song", "songs", "joke", "jokes", "story", "stories", "poem", "travel",
    "food", "recipe", "capital", "country", "history", "science", "space",
    "technology", "politics", "language", "meaning", "definition"
}


def normalize_key(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(text).lower())


def normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9]+', ' ', str(text).lower())).strip()


def has_data_hint_terms(message: str) -> bool:
    """Whether query includes data-analysis hint keywords."""
    msg = normalize_text(message)
    if not msg:
        return False
    return any(re.search(rf"\b{re.escape(term)}\b", msg) for term in DATA_HINT_TERMS)


def is_explicit_data_request(message: str) -> bool:
    """Detect explicit data-table intent independent of dataset domain."""
    msg = normalize_text(message)
    if not msg:
        return False

    patterns = [
        r'\b(in|from)\s+(this|the)?\s*(file|sheet|workbook|dataset|table)\b',
        r'\b(rows?|records?|entries?|columns?|fields?|schema)\b',
        r'\b(count|sum|average|mean|min|max|minimum|maximum|unique|distinct)\b',
        r'\b(filter|where|group|sort|top|bottom)\b',
        r'\bfor\s+(all|each|every)\b',
    ]
    return any(re.search(p, msg) for p in patterns)


def looks_like_general_conversation(message: str, sheets: Dict[str, pd.DataFrame]) -> bool:
    """Heuristic classifier for conversational/world-knowledge prompts."""
    msg = normalize_text(message)
    if not msg:
        return True

    if msg in GREETINGS:
        return True

    # If user explicitly references current workbook schema, this is data intent.
    if query_mentions_schema(msg, sheets):
        return False

    # Explicit table/data requests should stay on data path.
    if is_explicit_data_request(msg):
        return False

    words = set(msg.split())
    if words & GENERAL_TOPIC_TERMS:
        return True

    general_patterns = [
        r'^(who|what|when|where|why|how)\b',
        r'^tell me\b',
        r'^explain\b',
        r'^define\b',
        r'^can you\b',
        r'^could you\b',
        r'^would you\b',
    ]
    if any(re.match(p, msg) for p in general_patterns) and not has_data_hint_terms(msg):
        return True

    # Short conversational turns ("what about you", "can we chat")
    if re.search(r'\b(chat|talk|yourself|about you)\b', msg):
        return True

    # Personal-pronoun small-talk without data hints.
    if re.search(r'\b(i|me|my|you|your|we|us)\b', msg) and len(msg.split()) <= 12 and not has_data_hint_terms(msg):
        return True

    return False


def wants_explanation(query: str) -> bool:
    """Whether user explicitly asked for explanatory analysis."""
    q = normalize_text(query)
    return any(term in q.split() for term in EXPLANATION_TERMS) or any(
        phrase in q for phrase in ["what does this mean", "why is", "analyze this"]
    )


def polish_answer(answer: str, query: str, max_lines: int = 18) -> str:
    """Trim boilerplate and keep responses concise unless explanation is requested."""
    text = clean(answer)
    if not text:
        return text

    explanation_mode = wants_explanation(query)
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not raw_lines:
        return text

    skip_prefixes = (
        "based on the provided",
        "based on provided",
        "given the context",
        "from the context",
        "here is the analysis",
        "analysis requirements",
    )
    speculative_markers = (
        "educated guess",
        "i'll assume",
        "i will assume",
        "i assume",
        "i think",
        "might return",
    )

    filtered: List[str] = []
    for line in raw_lines:
        low = line.lower()
        if any(low.startswith(p) for p in skip_prefixes):
            continue
        if not explanation_mode and (low.startswith("analysis:") or low.startswith("insight:")):
            break
        if any(marker in low for marker in speculative_markers):
            continue
        filtered.append(line)

    if not filtered:
        filtered = raw_lines[:]

    # Keep direct answers compact for data retrieval style queries.
    if not explanation_mode:
        filtered = filtered[:max_lines]
        compact = "\n".join(filtered)
        return compact[:1500].strip()

    return "\n".join(filtered[: max_lines + 10]).strip()


def workbook_signature(sheets: Dict[str, pd.DataFrame]) -> str:
    """Stable lightweight signature to avoid stale cache answers."""
    parts = []
    for sheet_name in sorted(sheets.keys()):
        df = sheets[sheet_name]
        col_sig = "|".join(str(c) for c in df.columns)
        parts.append(f"{sheet_name}:{len(df)}:{col_sig}")
    payload = "||".join(parts)
    return hashlib.md5(payload.encode()).hexdigest()[:12]


def cache_key(workbook: str, msg: str, mode: str, signature: str) -> str:
    """Generate cache key scoped by workbook content and route mode."""
    base = f"{workbook}:{signature}:{mode}:{msg.lower().strip()}"
    return hashlib.md5(base.encode()).hexdigest()


def set_cache(key: str, value: str) -> None:
    """Set cache entry and keep cache size bounded."""
    if key in cache:
        del cache[key]
    cache[key] = value
    while len(cache) > CACHE_SIZE:
        oldest = next(iter(cache))
        del cache[oldest]


def find_sheet_mentions(query: str, sheets: Dict[str, pd.DataFrame]) -> List[str]:
    """Return sheet names mentioned in query."""
    query_norm = normalize_key(query)
    matches = []
    for sheet_name in sheets.keys():
        key = normalize_key(sheet_name)
        if key and key in query_norm:
            matches.append(sheet_name)
    return matches


def best_matching_column(query_text: str, sheets: Dict[str, pd.DataFrame], sheet_hint: Optional[str] = None) -> Optional[Tuple[str, str]]:
    """Find best matching column for free-form user text."""
    query_norm = normalize_key(query_text)
    query_words = set(normalize_text(query_text).split())
    if not query_norm and not query_words:
        return None

    best_score = 0
    best_match: Optional[Tuple[str, str]] = None
    target_sheets = [sheet_hint] if sheet_hint and sheet_hint in sheets else list(sheets.keys())

    for sheet_name in target_sheets:
        for col in sheets[sheet_name].columns:
            col_str = str(col)
            col_norm = normalize_key(col_str)
            col_words = set(normalize_text(col_str).split())

            score = 0
            if col_norm and col_norm == query_norm:
                score += 100
            if col_norm and col_norm in query_norm:
                score += 60
            if query_norm and query_norm in col_norm:
                score += 40

            overlap = len([w for w in col_words if len(w) > 2 and w in query_words])
            score += overlap * 10

            if score > best_score:
                best_score = score
                best_match = (sheet_name, col_str)

    return best_match if best_score >= 20 else None


def parse_condition(condition: str) -> Optional[Tuple[str, str, str]]:
    """Parse condition like 'age > 40' or 'status is active'."""
    cond = condition.strip()
    cond = re.sub(r'^\s*where\s+', '', cond, flags=re.IGNORECASE)

    regex = r'(.+?)\s*(>=|<=|>|<|==|=|is|equals|equal to|contains)\s*["\']?(.+?)["\']?$'
    match = re.match(regex, cond, flags=re.IGNORECASE)
    if not match:
        return None

    left = match.group(1).strip()
    op = match.group(2).strip().lower()
    right = match.group(3).strip().rstrip("?.!")

    if op in {"is", "equals", "equal to"}:
        op = "="
    return left, op, right


def apply_condition(df: pd.DataFrame, column: str, operator: str, value: str) -> pd.Series:
    """Build boolean mask for a dataframe condition."""
    series = df[column]

    if operator == "contains":
        return series.astype(str).str.contains(re.escape(value), case=False, na=False)

    # Numeric comparison if possible
    numeric_series = pd.to_numeric(series, errors="coerce")
    try:
        numeric_value = float(value)
        if operator == ">":
            return numeric_series > numeric_value
        if operator == "<":
            return numeric_series < numeric_value
        if operator == ">=":
            return numeric_series >= numeric_value
        if operator == "<=":
            return numeric_series <= numeric_value
        if operator in {"=", "=="}:
            return numeric_series == numeric_value
    except ValueError:
        pass

    # Text fallback
    normalized = series.astype(str).str.strip().str.lower()
    target = value.strip().lower()
    if operator in {"=", "=="}:
        return normalized == target
    return pd.Series([False] * len(df), index=df.index)


def infer_value_filter(
    df: pd.DataFrame,
    value_text: str,
    exclude_columns: Optional[List[str]] = None,
) -> Optional[Tuple[str, pd.Series]]:
    """
    Infer the most likely filter column for a free-form value (e.g., 'cancer').
    Returns (column_name, boolean_mask) when a likely match exists.
    """
    value = str(value_text or "").strip().strip('"\'')
    value_norm = normalize_text(value)
    if not value_norm:
        return None

    excluded = {str(c).strip().lower() for c in (exclude_columns or [])}
    best_score = -1.0
    best_col: Optional[str] = None
    best_mask: Optional[pd.Series] = None

    row_count = max(len(df), 1)
    for col in df.columns:
        col_name = str(col)
        if col_name.strip().lower() in excluded:
            continue

        series = df[col].astype(str).str.strip()
        lowered = series.str.lower()
        exact_mask = lowered == value_norm
        contains_mask = lowered.str.contains(re.escape(value_norm), case=False, na=False)
        exact_count = int(exact_mask.sum())
        contains_count = int(contains_mask.sum())
        if exact_count == 0 and contains_count == 0:
            continue

        # Avoid overly broad weak matches that cover almost all rows.
        coverage = contains_count / row_count
        if exact_count == 0 and coverage > 0.95:
            continue

        score = exact_count * 5 + contains_count
        col_low = col_name.lower()
        if any(k in col_low for k in ["condition", "disease", "diagnos", "indication", "reason", "type", "category", "group", "class", "status"]):
            score += 3

        if score > best_score:
            best_score = score
            best_col = col_name
            best_mask = exact_mask if exact_count > 0 else contains_mask

    if best_col is None or best_mask is None:
        return None
    return best_col, best_mask


def workbook_overview(sheets: Dict[str, pd.DataFrame]) -> str:
    """Deterministic workbook summary."""
    total_rows = sum(len(df) for df in sheets.values())
    total_cols = sum(len(df.columns) for df in sheets.values())
    lines = [
        f"Workbook overview: {len(sheets)} sheets, {total_rows} total rows, {total_cols} total columns.",
        "Per-sheet details:",
    ]
    for sheet_name, df in sheets.items():
        lines.append(f"- {sheet_name}: {len(df)} rows, {len(df.columns)} columns")
    return "\n".join(lines)


def column_snapshot(df: pd.DataFrame, column: str, top_n: int = 8) -> str:
    """Compact profile for a single column."""
    series = df[column]
    non_null = int(series.notna().sum())
    unique_count = int(series.nunique(dropna=True))
    lines = [
        f"Column: {column}",
        f"Non-null values: {non_null}",
        f"Unique values: {unique_count}",
    ]

    if non_null > 0:
        top_values = series.dropna().astype(str).str.strip().value_counts().head(top_n)
        if not top_values.empty:
            rendered = ", ".join(f"{idx} ({count})" for idx, count in top_values.items())
            lines.append(f"Top values: {rendered}")
    return "\n".join(lines)


def split_requested_fields(text: str) -> List[str]:
    """Split a multi-field request into likely column references."""
    cleaned = normalize_text(text)
    cleaned = re.sub(r'\b(the|all|column|columns|field|fields|value|values)\b', ' ', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    if not cleaned:
        return []

    parts = re.split(r'\s*(?:,| and | & |\+ )\s*', cleaned)
    return [p.strip() for p in parts if p.strip()]


def deterministic_data_answer(sheets: Dict[str, pd.DataFrame], query: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Answer common analytics queries deterministically with pandas.
    Returns (answer, method) or (None, None) if no deterministic match.
    """
    q = query.strip()
    q_lower = q.lower()
    sheet_mentions = find_sheet_mentions(q, sheets)
    sheet_hint = sheet_mentions[0] if sheet_mentions else None

    # Sheet listing
    if re.search(r'\b(list|show|what are|which)\b.*\bsheets?\b', q_lower):
        return f"Sheets: {', '.join(sheets.keys())}", "DeterministicSheets"

    # Row count
    if re.search(r'\b(how many|count|number of)\b.*\b(rows?|records?|entries?)\b', q_lower):
        if sheet_hint:
            return f"Sheet '{sheet_hint}' has {len(sheets[sheet_hint])} rows.", "DeterministicRowCount"

        total = sum(len(df) for df in sheets.values())
        parts = [f"{name}: {len(df)}" for name, df in sheets.items()]
        return f"Total rows across workbook: {total}. Breakdown -> {', '.join(parts)}.", "DeterministicRowCount"

    # Column list / schema
    if re.search(r'\b(columns?|schema|fields?)\b', q_lower) and re.search(r'\b(list|show|what|which|available)\b', q_lower):
        if sheet_hint:
            cols = ", ".join(str(c) for c in sheets[sheet_hint].columns)
            return f"Columns in '{sheet_hint}': {cols}", "DeterministicColumns"

        sheet_lines = []
        for sheet_name, df in sheets.items():
            sheet_lines.append(f"{sheet_name}: {', '.join(str(c) for c in df.columns)}")
        return "Workbook columns by sheet:\n" + "\n".join(sheet_lines), "DeterministicColumns"

    # Multi-column projection: "what are A and B for all C"
    projection_match = re.search(
        r'^(?:what are|show|list|give me|tell me)\s+(.+?)\s+(?:for|of)\s+(?:all|each|every)\s+(.+)$',
        q_lower,
    )
    if projection_match:
        target_text = projection_match.group(1).strip().rstrip("?.!")
        key_text = projection_match.group(2).strip().rstrip("?.!")
        key_text = re.sub(r'\b(the|all)\b', ' ', key_text)
        key_text = re.sub(r"\'s\b", "", key_text)
        key_text = re.sub(r'\s+', ' ', key_text).strip()

        target_refs = split_requested_fields(target_text)
        if target_refs and key_text:
            candidate_sheets = [sheet_hint] if sheet_hint else list(sheets.keys())
            for sheet_name in candidate_sheets:
                scoped = {sheet_name: sheets[sheet_name]}
                key_match = best_matching_column(key_text, scoped, sheet_hint=sheet_name)
                if not key_match:
                    continue

                _, key_col = key_match
                target_cols: List[str] = []
                failed = False
                for ref in target_refs:
                    col_match = best_matching_column(ref, scoped, sheet_hint=sheet_name)
                    if not col_match:
                        failed = True
                        break
                    _, col_name = col_match
                    target_cols.append(col_name)

                if failed or not target_cols:
                    continue

                selected_cols = [key_col]
                for col_name in target_cols:
                    if col_name not in selected_cols:
                        selected_cols.append(col_name)

                result_df = sheets[sheet_name][selected_cols].copy()
                result_df = result_df[result_df[key_col].notna()].drop_duplicates()
                if result_df.empty:
                    continue

                numeric_key = pd.to_numeric(result_df[key_col], errors="coerce")
                if numeric_key.notna().any():
                    result_df = result_df.assign(_sort=numeric_key).sort_values(by=["_sort", key_col]).drop(columns=["_sort"])
                else:
                    result_df = result_df.sort_values(by=key_col, key=lambda s: s.astype(str).str.lower())

                total_rows = len(result_df)
                max_rows = 300
                shown = result_df.head(max_rows)
                lines = [" | ".join(selected_cols)]
                for _, row in shown.iterrows():
                    values: List[str] = []
                    for col_name in selected_cols:
                        val = row[col_name]
                        if pd.isna(val):
                            values.append("")
                        elif isinstance(val, float) and val.is_integer():
                            values.append(str(int(val)))
                        else:
                            values.append(str(val))
                    lines.append(" | ".join(values))

                if total_rows > max_rows:
                    lines.append(f"... showing first {max_rows} of {total_rows} rows.")

                return (
                    f"Requested fields for all '{key_col}' values in '{sheet_name}' ({total_rows} rows):\n"
                    + "\n".join(lines),
                    "DeterministicProjection",
                )

    # Target-for-value lookup: "what is treatment for cancer"
    target_for_value_match = re.search(
        r'^(?:what is|what are|show|tell me|give me|list)\s+(.+?)\s+(?:given\s+)?for\s+(.+)$',
        q_lower,
    )
    if target_for_value_match:
        target_ref = target_for_value_match.group(1).strip().rstrip("?.!")
        condition_ref = target_for_value_match.group(2).strip().rstrip("?.!")
        condition_ref = re.sub(r'\b(the|a|an)\b', ' ', condition_ref)
        condition_ref = re.sub(r'\s+', ' ', condition_ref).strip()
        if target_ref and condition_ref:
            candidate_sheets = [sheet_hint] if sheet_hint else list(sheets.keys())
            for sheet_name in candidate_sheets:
                scoped = {sheet_name: sheets[sheet_name]}
                target_match = best_matching_column(target_ref, scoped, sheet_hint=sheet_name)
                if not target_match:
                    continue
                _, target_col = target_match

                inferred = infer_value_filter(sheets[sheet_name], condition_ref, exclude_columns=[target_col])
                if not inferred:
                    continue

                condition_col, mask = inferred
                rows = sheets[sheet_name][mask]
                if rows.empty:
                    continue

                values = rows[target_col].dropna().astype(str).str.strip()
                values = values[values != ""].unique().tolist()
                if not values:
                    continue

                values = sorted(values, key=lambda v: v.lower())
                if len(values) <= 30:
                    return (
                        f"{target_col} for {condition_col} matching '{condition_ref}' in '{sheet_name}': "
                        + ", ".join(values),
                        "DeterministicInferredLookup",
                    )
                return (
                    f"{target_col} for {condition_col} matching '{condition_ref}' in '{sheet_name}' has {len(values)} values. "
                    f"First 30: {', '.join(values[:30])}",
                    "DeterministicInferredLookup",
                )

    # Generic ID lookup:
    id_lookup_match = re.search(r'(?:\b[a-z]+\b\s*)?id\s*(\d+)', q_lower)
    if id_lookup_match:
        study_id = id_lookup_match.group(1)
        # Search for study_id in all sheets
        for sheet_name, df in sheets.items():
            id_cols = [c for c in df.columns if 'id' in str(c).lower()]
            for id_col in id_cols:
                try:
                    if pd.api.types.is_numeric_dtype(df[id_col]):
                        matches = df[df[id_col] == int(study_id)]
                    else:
                        matches = df[df[id_col].astype(str) == study_id]
                    if not matches.empty:
                        row = matches.iloc[0]
                        row_data = [f"{c}: {row[c]}" for c in df.columns if pd.notna(row[c])]
                        return f"Study ID {study_id} in '{sheet_name}':\n" + "\n".join(row_data[:15]), "DeterministicIDLookup"
                except Exception:
                    continue

    # Summary / overview (only if no numbers/IDs in query)
    if any(term in q_lower for term in ["summary", "overview", "describe the data", "data insights"]):
        # Don't show summary if query has specific IDs/numbers - let RAG handle it
        if re.search(r'\b\d+\b', q):
            pass  # Has numbers, let it go to RAG
        else:
            return workbook_overview(sheets), "DeterministicSummary"

    # Single-field intent: short query likely refers to a column name, e.g. "sponsors"
    short_tokens = normalize_text(q).split()
    has_question_verb = bool(re.search(r'\b(what|show|list|tell|give|how|which|find|get)\b', q_lower))
    if 1 <= len(short_tokens) <= 3 and not has_question_verb:
        match = best_matching_column(q, sheets, sheet_hint=sheet_hint)
        if match:
            sheet_name, col_name = match
            snapshot = column_snapshot(sheets[sheet_name], col_name, top_n=10)
            return (
                f"Interpreting '{q}' as column '{col_name}' in sheet '{sheet_name}'.\n{snapshot}",
                "DeterministicColumnIntent",
            )

    # List/show all values for a column, e.g. "list all sponsors in the file"
    list_values_intent = bool(re.search(r'\b(list|show|give|tell)\b', q_lower)) and bool(
        re.search(r'\b(all|values?)\b', q_lower)
    )
    if list_values_intent and not re.search(r'\b(rows?|records?|columns?|sheets?|where|summary|overview|count)\b', q_lower):
        match = best_matching_column(q, sheets, sheet_hint=sheet_hint)
        if match:
            sheet_name, col_name = match
            series = sheets[sheet_name][col_name].dropna().astype(str).str.strip()
            series = series[series != ""]
            unique_vals = sorted(series.unique().tolist(), key=lambda v: str(v).lower())
            if not unique_vals:
                return f"Column '{col_name}' in '{sheet_name}' has no non-empty values.", "DeterministicListValues"
            if len(unique_vals) <= 100:
                return (
                    f"All unique values in '{col_name}' ({sheet_name}) [{len(unique_vals)}]: "
                    + ", ".join(unique_vals),
                    "DeterministicListValues",
                )
            return (
                f"Column '{col_name}' ({sheet_name}) has {len(unique_vals)} unique values. "
                f"First 100 values: {', '.join(unique_vals[:100])}",
                "DeterministicListValues",
            )

    # Unique values for a column
    unique_match = re.search(r'(?:unique|distinct|different)\s+values?\s+(?:in|for|of)\s+(.+)$', q_lower)
    if unique_match:
        col_ref = unique_match.group(1).strip().rstrip("?.!")
        match = best_matching_column(col_ref, sheets, sheet_hint=sheet_hint)
        if match:
            sheet_name, col_name = match
            vals = sheets[sheet_name][col_name].dropna().astype(str).unique().tolist()
            if len(vals) <= 50:
                return f"Unique values in '{col_name}' ({sheet_name}): {', '.join(vals)}", "DeterministicUniqueValues"
            sample = ", ".join(vals[:50])
            return (
                f"Column '{col_name}' ({sheet_name}) has {len(vals)} unique values. "
                f"First 50 values: {sample}",
                "DeterministicUniqueValues",
            )

    # Missing values for a column
    stats_match = re.search(r'(average|mean|sum|min(?:imum)?|max(?:imum)?)\s+(?:of|for)?\s+(.+)$', q_lower)
    if stats_match:
        stat_name = stats_match.group(1)
        col_ref = stats_match.group(2).strip().rstrip("?.!")
        match = best_matching_column(col_ref, sheets, sheet_hint=sheet_hint)
        if match:
            sheet_name, col_name = match
            series = pd.to_numeric(sheets[sheet_name][col_name], errors="coerce").dropna()
            if series.empty:
                return f"Column '{col_name}' in '{sheet_name}' is not numeric.", "DeterministicNumericStats"
            if stat_name in {"average", "mean"}:
                return f"Average of '{col_name}' ({sheet_name}) is {series.mean():.4f}.", "DeterministicNumericStats"
            if stat_name == "sum":
                return f"Sum of '{col_name}' ({sheet_name}) is {series.sum():.4f}.", "DeterministicNumericStats"
            if stat_name.startswith("min"):
                return f"Minimum of '{col_name}' ({sheet_name}) is {series.min():.4f}.", "DeterministicNumericStats"
            return f"Maximum of '{col_name}' ({sheet_name}) is {series.max():.4f}.", "DeterministicNumericStats"

    # Conditional counts
    where_match = re.search(r'\bhow many\b.*\bwhere\b\s+(.+)$', q_lower)
    if where_match:
        cond = parse_condition(where_match.group(1))
        if cond:
            left, op, right = cond
            total = 0
            sheet_parts = []
            candidate_sheets = [sheet_hint] if sheet_hint else list(sheets.keys())
            for sheet_name in candidate_sheets:
                match = best_matching_column(left, {sheet_name: sheets[sheet_name]}, sheet_hint=sheet_name)
                if not match:
                    continue
                _, col_name = match
                mask = apply_condition(sheets[sheet_name], col_name, op, right)
                count = int(mask.sum())
                total += count
                sheet_parts.append(f"{sheet_name}: {count}")

            if sheet_parts:
                return f"Matching rows: {total}. Breakdown -> {', '.join(sheet_parts)}.", "DeterministicWhereCount"

    # Direct lookup: "what is X for Y = Z"
    lookup_match = re.search(r'^(?:what is|show|tell me|give me)\s+(.+?)\s+(?:for|of)\s+(.+)$', q_lower)
    if lookup_match:
        target_ref = lookup_match.group(1).strip()
        condition_ref = lookup_match.group(2).strip().rstrip("?.!")
        condition = parse_condition(condition_ref)

        if not condition:
            # Pattern like "customer id 1236" or "invoice id 42"
            number_match = re.search(r'(.+?)\s+(\d+(?:\.\d+)?)$', condition_ref)
            if number_match:
                condition = (number_match.group(1).strip(), "=", number_match.group(2).strip())

        if condition:
            left, op, right = condition
            candidate_sheets = [sheet_hint] if sheet_hint else list(sheets.keys())
            for sheet_name in candidate_sheets:
                target_match = best_matching_column(target_ref, {sheet_name: sheets[sheet_name]}, sheet_hint=sheet_name)
                key_match = best_matching_column(left, {sheet_name: sheets[sheet_name]}, sheet_hint=sheet_name)
                if not target_match or not key_match:
                    continue

                _, target_col = target_match
                _, key_col = key_match
                mask = apply_condition(sheets[sheet_name], key_col, op, right)
                rows = sheets[sheet_name][mask]
                if not rows.empty:
                    values = rows[target_col].dropna().astype(str).unique().tolist()
                    if not values:
                        return f"Found matching row in '{sheet_name}', but '{target_col}' is empty.", "DeterministicLookup"
                    if len(values) == 1:
                        return f"{target_col} for {key_col} {op} {right} in '{sheet_name}' is {values[0]}.", "DeterministicLookup"
                    return (
                        f"{target_col} for {key_col} {op} {right} in '{sheet_name}' has multiple values: "
                        + ", ".join(values[:10]),
                        "DeterministicLookup",
                    )

    return None, None

def query_mentions_schema(message: str, sheets: Dict[str, pd.DataFrame]) -> bool:
    """Check whether query directly references workbook sheet/column names."""
    q_norm = normalize_key(message)
    if not q_norm:
        return False

    for sheet_name, df in sheets.items():
        sheet_key = normalize_key(sheet_name)
        if sheet_key and sheet_key in q_norm:
            return True
        for col in df.columns:
            col_key = normalize_key(col)
            if len(col_key) >= 4 and col_key in q_norm:
                return True
    return False


def classify_query(message: str, sheets: Dict[str, pd.DataFrame]) -> str:
    """
    Route query to either data or general path.
    Default to 'data' because a workbook is selected in this app.
    """
    msg = message.strip().lower()
    if not msg:
        return "general"

    if looks_like_general_conversation(msg, sheets):
        return "general"

    if query_mentions_schema(msg, sheets):
        return "data"

    if is_explicit_data_request(msg) or has_data_hint_terms(msg):
        return "data"

    if re.search(r'\b\d+\b', msg) and any(t in msg for t in ["id", "row", "record", "value", "code", "number"]):
        return "data"

    return "data"


async def get_recent_history(workbook: str, limit: int = MAX_HISTORY * 2) -> List[Dict[str, str]]:
    """Fetch recent workbook conversation history from PostgreSQL."""
    async with SessionLocal() as session:
        result = await session.execute(
            select(ChatMessage)
            .where(ChatMessage.workbook == workbook)
            .order_by(ChatMessage.id.desc())
            .limit(limit)
        )
        rows = list(reversed(result.scalars().all()))
        return [{"role": row.role, "content": row.content} for row in rows]


async def save_turn(workbook: str, user_query: str, assistant_answer: str) -> None:
    """Store user and assistant turns for follow-up context."""
    async with SessionLocal() as session:
        session.add_all(
            [
                ChatMessage(workbook=workbook, role="user", content=user_query),
                ChatMessage(workbook=workbook, role="assistant", content=assistant_answer),
            ]
        )
        await session.commit()


async def clear_history_db(workbook: str) -> None:
    """Clear all chat history for a workbook."""
    async with SessionLocal() as session:
        await session.execute(delete(ChatMessage).where(ChatMessage.workbook == workbook))
        await session.commit()


async def ask_llm_general(question: str, workbook: Optional[str] = None) -> str:
    """Call LLM for general conversation and knowledge questions."""
    try:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are DataMind, a helpful assistant. "
                    "Answer general knowledge questions clearly and accurately. "
                    "If the user asks about workbook data, tell them you can analyze the selected file."
                ),
            }
        ]
        if workbook:
            messages.extend(await get_recent_history(workbook, MAX_HISTORY * 2))
        messages.append({"role": "user", "content": question})

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={
                "num_predict": 250,
                "temperature": 0.4,
            },
        )
        return response["message"]["content"].strip()
    except Exception as e:
        return f"Hello! I'm here to help. Error connecting to LLM: {e}"


# ═══════════════════════════════════════════════════════════════════════════════
# CORE: CONTEXT BUILDER (Vector Search + Graph RAG - Optimized for Speed)
# ═══════════════════════════════════════════════════════════════════════════════

def build_context(sheets: Dict[str, pd.DataFrame], query: str, workbook_name: str = "") -> Tuple[str, str]:
    """
    Build question-focused context for data LLM answer generation.
    Uses exact matches + filtered retrieval snippets with relevance thresholds.
    """
    ctx: List[str] = []
    methods: List[str] = []
    query_lower = query.lower()
    numbers = re.findall(r'\b\d+\b', query)
    query_terms = [term for term in re.findall(r'[a-z0-9]+', query_lower) if len(term) > 2]

    def has_term_overlap(text: str) -> bool:
        """Require meaningful lexical overlap to avoid noisy retrieval matches."""
        text_norm = normalize_text(text)
        if not text_norm:
            return False
        if query_terms and any(term in text_norm for term in query_terms):
            return True
        return len(query_lower) >= 4 and query_lower in text_norm

    summary_intent = any(
        term in query_lower
        for term in ["summary", "overview", "describe the data", "data insights", "distribution", "pattern"]
    )
    schema_intent = any(term in query_lower for term in ["columns", "schema", "fields", "sheet", "sheets"])
    tabular_intent = bool(re.search(r'\bfor\s+(all|each|every)\b', query_lower))
    short_query = len(normalize_text(query).split()) <= 3

    # Exact ID/value lookup hints
    if numbers:
        exact_hits = 0
        for sheet_name, df in sheets.items():
            cols = list(df.columns)
            id_cols = [c for c in cols if any(x in str(c).lower() for x in ['id', 'record', 'code', 'no', 'number', 'ref'])]
            search_cols = id_cols + [c for c in cols if c not in id_cols]

            for num in numbers:
                for col in search_cols:
                    if exact_hits >= 2:
                        break
                    try:
                        if pd.api.types.is_numeric_dtype(df[col]):
                            matches = df[df[col] == int(num)]
                        else:
                            matches = df[df[col].astype(str) == str(num)]
                        if matches.empty:
                            continue

                        methods.append("ExactMatch")
                        exact_hits += 1
                        row = matches.head(1).iloc[0]
                        ctx.append(f"--- Exact row match in sheet '{sheet_name}' for {col}={num} ---")
                        for c in cols:
                            val = row[c]
                            if pd.notna(val):
                                ctx.append(f"{c}: {val}")
                    except Exception:
                        continue

    # Column-oriented context for questions mentioning columns or very short field queries.
    if short_query or any(term in query_lower for term in ["column", "unique", "distinct", "values in", "values of"]):
        column_match = best_matching_column(query, sheets)
        if column_match:
            sheet_name, col_name = column_match
            series = sheets[sheet_name][col_name]
            non_null = int(series.notna().sum())
            unique_count = int(series.nunique(dropna=True))
            methods.append("ColumnMeta")
            ctx.append(f"--- Column metadata for '{col_name}' in '{sheet_name}' ---")
            ctx.append(f"Non-null count: {non_null}")
            ctx.append(f"Unique count: {unique_count}")
            top_values = series.dropna().astype(str).str.strip().value_counts().head(10)
            if not top_values.empty:
                rendered = ", ".join(f"{idx} ({count})" for idx, count in top_values.items())
                ctx.append("Top values: " + rendered)

    # Vector semantic retrieval
    if vector_store and workbook_name:
        try:
            vector_results = vector_store.hybrid_search(workbook_name, query, top_k=3)
            vector_results = [r for r in vector_results if r.get("score", 0.0) >= VECTOR_MIN_SCORE]
            if vector_results:
                methods.append("Vector")
                ctx.append("--- Top semantic matches ---")
                for res in vector_results[:2]:
                    text = res.get("text", "")
                    score = res.get("score", 0.0)
                    ctx.append(f"[score={score:.2f}] {text[:300]}")
        except Exception as e:
            print(f"Vector error: {e}")

    # Graph retrieval for relationship-style queries
    if graph_rag and workbook_name and not tabular_intent:
        try:
            if workbook_name not in graph_rag.graphs:
                graph_rag.build_graph(workbook_name, sheets)
            graph_results = graph_rag.retrieve(workbook_name, query, top_k=3)
            graph_results = [
                r for r in graph_results
                if r.get("score", 0.0) >= GRAPH_MIN_SCORE and has_term_overlap(str(r.get("name", "")))
            ]
            if graph_results:
                methods.append("Graph")
                graph_ctx = format_graph_context(graph_results, max_tokens=1000)
                if graph_ctx:
                    ctx.append("--- Graph relationships ---")
                    ctx.append(graph_ctx[:800])
        except Exception as e:
            print(f"Graph error: {e}")

    # Only include broad workbook summary when user asked for it explicitly.
    if summary_intent or schema_intent:
        total_rows = sum(len(df) for df in sheets.values())
        ctx.append(f"Workbook has {len(sheets)} sheets and {total_rows} total rows.")
        ctx.append("Sheet row counts: " + ", ".join(f"{name}={len(df)}" for name, df in sheets.items()))

        if summary_intent:
            ctx.append("--- Column Statistics for Analysis ---")
            for sheet_name, df in sheets.items():
                numeric_cols = df.select_dtypes(include=['number']).columns
                for col in numeric_cols[:5]:
                    stats = df[col].describe()
                    ctx.append(
                        f"{sheet_name}.{col}: mean={stats['mean']:.2f}, min={stats['min']:.2f}, max={stats['max']:.2f}"
                    )

        ctx.append("--- Workbook schema ---")
        for sheet_name, df in sheets.items():
            cols = ", ".join(str(c) for c in df.columns)
            ctx.append(f"{sheet_name}: {cols}")
    elif not methods:
        # Keep fallback lightweight; avoid encouraging generic dataset summaries.
        ctx.append("No high-confidence retrieval match for this query.")
        ctx.append("--- Workbook schema ---")
        for sheet_name, df in sheets.items():
            cols = [str(c) for c in df.columns[:25]]
            preview = ", ".join(cols) + (", ..." if len(df.columns) > 25 else "")
            ctx.append(f"{sheet_name}: {preview}")

    method_str = " + ".join(dict.fromkeys(methods)) if methods else "SchemaOnly"
    return "\n".join(ctx), method_str


# ===============================================================================
# CORE: LLM CALL
# ===============================================================================

SYSTEM_PROMPT = """You are DataMind, an intelligent data analyst assistant.

You are given DATA CONTEXT from workbooks. Answer the exact user question first.

RESPONSE REQUIREMENTS:
1. For specific lookups, return only the requested field(s) first.
2. Provide brief analysis only if user explicitly asks for explanation/analysis.
3. Do not provide a full workbook summary unless the user explicitly asks for summary/overview.
4. If the query is ambiguous or context is weak, say what is missing and ask one concise clarification.
5. Connect related context only when it clearly helps answer the question.

Always:
- Use the exact data from context to support your analysis.
- Be specific about sheet/column sources.
- Never fabricate or guess or hallucinate.
- Never use speculative phrasing like "educated guess", "I assume", or "might be".
- If data is missing, note it and focus on what's available."""


async def ask_llm(context: str, question: str, workbook: str) -> str:
    """Call LLM for data questions with retrieved context and conversation memory."""
    try:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(await get_recent_history(workbook, MAX_HISTORY * 2))
        messages.append({"role": "user", "content": f"WORKBOOK DATA CONTEXT:\n{context}\n\nQuestion: {question}"})

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={
                "num_predict": 200,
                "temperature": 0.1,
            },
        )
        return response["message"]["content"].strip()
    except Exception as e:
        return f"Error: {e}"


def index_workbook(workbook: str, sheets: Dict[str, pd.DataFrame], force_rebuild: bool = False) -> Dict[str, str]:
    """Build all retrieval artifacts for a workbook."""
    status = {"vector": "not available", "graph": "not available"}

    if vector_store:
        try:
            result = vector_store.build_index(workbook, sheets, force_rebuild=force_rebuild)
            status["vector"] = f"indexed ({result.get('chunks', 0)} chunks)"
        except Exception as e:
            status["vector"] = f"error: {e}"

    if graph_rag:
        try:
            graph_rag.build_graph(workbook, sheets, force_rebuild=force_rebuild)
            stats = graph_rag.get_graph_stats(workbook)
            status["graph"] = f"built ({stats.get('nodes', 0)} nodes)"
        except Exception as e:
            status["graph"] = f"error: {e}"

    return status


async def ensure_workbook_loaded(workbook: str) -> Tuple[Optional[Dict[str, pd.DataFrame]], Optional[JSONResponse]]:
    """Load workbook into memory from database when needed."""
    wb_name = normalize_workbook_name(workbook)
    if not wb_name:
        return None, JSONResponse({"error": "Workbook not provided"}, status_code=400)

    if wb_name in workbooks:
        return workbooks[wb_name], None

    record = await get_workbook_record(wb_name)
    if not record:
        return None, JSONResponse({"error": "Workbook not found"}, status_code=404)

    try:
        sheets = load_workbook_bytes(wb_name, record.file_data)
    except Exception as e:
        return None, JSONResponse({"error": f"Failed to parse workbook: {e}"}, status_code=400)

    workbooks[wb_name] = sheets
    index_workbook(wb_name, sheets)
    return workbooks[wb_name], None


async def remember_turn(workbook: str, user_query: str, assistant_answer: str) -> None:
    """Persist dialogue turn for context in follow-up questions."""
    await save_turn(workbook, user_query, assistant_answer)


# ===============================================================================
# API ENDPOINTS
# ===============================================================================
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/api/workbooks/upload")
async def upload_workbook(file: UploadFile = File(...)):
    """Upload an Excel workbook into PostgreSQL and index it for chat."""
    wb_name = normalize_workbook_name(file.filename or "")
    if not wb_name:
        return JSONResponse({"error": "Filename is required"}, status_code=400)
    if not is_excel_file_name(wb_name):
        return JSONResponse({"error": "Only .xlsx and .xls files are supported"}, status_code=400)

    file_data = await file.read()
    if not file_data:
        return JSONResponse({"error": "Uploaded file is empty"}, status_code=400)

    try:
        sheets = load_workbook_bytes(wb_name, file_data)
    except Exception as e:
        return JSONResponse({"error": f"Invalid Excel file: {e}"}, status_code=400)

    replaced = False
    async with SessionLocal() as session:
        existing = await session.scalar(select(WorkbookFile).where(WorkbookFile.name == wb_name))
        if existing:
            existing.file_data = file_data
            existing.content_type = file.content_type
            replaced = True
        else:
            session.add(
                WorkbookFile(
                    name=wb_name,
                    file_data=file_data,
                    content_type=file.content_type,
                )
            )
        await session.commit()

    workbooks[wb_name] = sheets
    await clear_history_db(wb_name)
    cache.clear()
    status = index_workbook(wb_name, sheets, force_rebuild=True)

    return {
        "message": "Workbook uploaded and indexed",
        "workbook": wb_name,
        "replaced": replaced,
        "sheets": list(sheets.keys()),
        "total_rows": sum(len(df) for df in sheets.values()),
        "vector_index": status["vector"],
        "graph_index": status["graph"],
    }


@app.get("/api/workbooks")
async def list_workbooks():
    """List workbooks stored in database."""
    return {"workbooks": await list_workbook_names_db()}


@app.get("/api/workbooks/{workbook}/sheets")
async def get_sheets(workbook: str):
    """Get sheet names for a workbook stored in database."""
    wb_name = normalize_workbook_name(workbook)
    if wb_name in workbooks:
        return {"sheets": list(workbooks[wb_name].keys())}

    record = await get_workbook_record(wb_name)
    if not record:
        return JSONResponse({"error": "Not found"}, status_code=404)

    try:
        sheets = load_workbook_bytes(wb_name, record.file_data)
    except Exception as e:
        return JSONResponse({"error": f"Failed to parse workbook: {e}"}, status_code=400)

    return {"sheets": list(sheets.keys())}


@app.post("/api/workbooks/{workbook}/select")
async def select_workbook(workbook: str):
    """Load workbook from database into memory and build indexes."""
    wb_name = normalize_workbook_name(workbook)
    sheets, error = await ensure_workbook_loaded(wb_name)
    if error:
        return error

    await clear_history_db(wb_name)
    cache.clear()
    status = index_workbook(wb_name, sheets)

    return {
        "message": "Loaded and indexed",
        "workbook": wb_name,
        "sheets": list(sheets.keys()),
        "total_rows": sum(len(df) for df in sheets.values()),
        "vector_index": status["vector"],
        "graph_index": status["graph"]
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    """Main chat endpoint with deterministic + RAG + general routing."""
    workbook_name = normalize_workbook_name(request.workbook)
    if not workbook_name:
        return JSONResponse({"error": "Workbook not provided"}, status_code=400)

    sheets, error = await ensure_workbook_loaded(workbook_name)
    if error:
        return error

    query = request.message.strip()
    if not query:
        return {"response": "Please enter a question.", "source": "Validation"}

    mode = classify_query(query, sheets)
    signature = workbook_signature(sheets)
    key = cache_key(workbook_name, query, mode, signature)
    if key in cache:
        return {"response": cache[key], "source": "Cached"}

    if mode == "general":
        answer = await ask_llm_general(query, workbook=workbook_name)
        set_cache(key, answer)
        await remember_turn(workbook_name, query, answer)
        return {"response": answer, "source": f"AI ({OLLAMA_MODEL}) - General"}

    # Deterministic data path first
    deterministic_answer, deterministic_method = deterministic_data_answer(sheets, query)
    if deterministic_answer:
        set_cache(key, deterministic_answer)
        await remember_turn(workbook_name, query, deterministic_answer)
        return {"response": deterministic_answer, "source": deterministic_method}

    # Build RAG context and ask LLM
    context, methods = build_context(sheets, query, workbook_name)
    if methods == "SchemaOnly":
        clarification = (
            f"I could not find a high-confidence match for '{query}' in the selected workbook. "
            "Try one of: 'What columns are available?', 'Unique values in <column>', "
            "or 'What is <target column> for <key column> = <value>?'."
        )
        set_cache(key, clarification)
        await remember_turn(workbook_name, query, clarification)
        return {"response": clarification, "source": "SchemaOnlyFallback"}

    answer = await ask_llm(context, query, workbook_name)

    # Fallback to general answer only when user likely asked knowledge question
    answer_lower = answer.lower() if answer else ""
    low_confidence = (
        not answer
        or answer_lower.startswith("error:")
        or "no data found" in answer_lower
        or "i don't know" in answer_lower
        or "educated guess" in answer_lower
        or "i'll assume" in answer_lower
        or "i will assume" in answer_lower
        or "might return" in answer_lower
    )
    is_data_query = query_mentions_schema(query, sheets) or is_explicit_data_request(query)
    if low_confidence and is_data_query:
        answer = (
            "I could not produce a reliable data-grounded answer for that query. "
            "Try: 'Show <column A> and <column B> for all <key column>' "
            "or 'What is <target column> for <key column> = <value>?'."
        )
        methods = "LowConfidenceFallback"
    if low_confidence and not is_data_query:
        answer = await ask_llm_general(query, workbook=workbook_name)
        methods = "GeneralFallback"

    answer = polish_answer(answer, query)
    set_cache(key, answer)
    await remember_turn(workbook_name, query, answer)
    return {"response": answer, "source": f"AI ({OLLAMA_MODEL}) + {methods}"}


@app.post("/chat/local")
async def chat_local(request: ChatRequest):
    """Local mode: deterministic data answering and lightweight retrieval."""
    workbook_name = normalize_workbook_name(request.workbook)
    if not workbook_name:
        return JSONResponse({"error": "Workbook not provided"}, status_code=400)

    sheets, error = await ensure_workbook_loaded(workbook_name)
    if error:
        return error

    query = request.message.strip()
    if not query:
        return {"response": "Please enter a question.", "source": "Validation"}

    deterministic_answer, deterministic_method = deterministic_data_answer(sheets, query)
    if deterministic_answer:
        return {"response": deterministic_answer, "source": f"Local ({deterministic_method})"}

    context, methods = build_context(sheets, query, workbook_name)
    if context:
        lines = [line.strip() for line in context.split('\n') if line.strip() and ":" in line]
        if lines:
            return {"response": "\n".join(lines[:12]), "source": f"Local ({methods})"}

    return {"response": "No strong local match found. Try AI mode.", "source": "Local Search"}


@app.get("/api/workbooks/{workbook}/analyze")
async def analyze_workbook(workbook: str):
    """Analyze workbook structure and relationships."""
    wb_name = normalize_workbook_name(workbook)
    sheets, error = await ensure_workbook_loaded(wb_name)
    if error:
        return error

    analysis = {"sheets": {}, "relationships": []}
    
    for name, df in sheets.items():
        cols = list(df.columns)
        # Find potential keys (unique columns)
        keys = [c for c in cols if df[c].nunique() == len(df)]
        
        analysis["sheets"][name] = {
            "rows": len(df),
            "columns": cols,
            "potential_keys": keys,
            "column_types": {c: str(df[c].dtype) for c in cols}
        }
    
    # Find relationships (common columns between sheets)
    sheet_names = list(sheets.keys())
    for i, s1 in enumerate(sheet_names):
        for s2 in sheet_names[i+1:]:
            common = set(sheets[s1].columns) & set(sheets[s2].columns)
            if common:
                analysis["relationships"].append({
                    "sheets": [s1, s2],
                    "common_columns": list(common)
                })
    
    return analysis


@app.delete("/api/cache")
async def clear_cache():
    """Clear response cache."""
    cache.clear()
    return {"message": "Cache cleared"}


@app.delete("/api/workbooks/{workbook}/history")
async def clear_workbook_history(workbook: str):
    """Clear conversation history for a workbook."""
    wb_name = normalize_workbook_name(workbook)
    await clear_history_db(wb_name)
    cache.clear()
    return {"message": "History cleared", "workbook": wb_name}


@app.get("/api/status")
async def get_status():
    """Get system status including active RAG components."""
    return {
        "version": "3.2.0",
        "model": OLLAMA_MODEL,
        "vector_store": "available" if vector_store else "not available",
        "graph_rag": "available" if graph_rag else "not available",
        "loaded_workbooks": list(workbooks.keys()),
        "cache_size": len(cache)
    }


@app.get("/api/workbooks/{workbook}/vector/stats")
async def vector_stats(workbook: str):
    """Get vector index stats for a workbook."""
    if not vector_store:
        return {"error": "Vector store not available"}
    wb_name = normalize_workbook_name(workbook)
    return vector_store.get_stats(wb_name)


@app.get("/api/workbooks/{workbook}/graph/stats")
async def graph_stats(workbook: str):
    """Get graph index stats for a workbook."""
    if not graph_rag:
        return {"error": "Graph RAG not available"}
    wb_name = normalize_workbook_name(workbook)
    return graph_rag.get_graph_stats(wb_name)


@app.get("/")
async def root():
    """Serve frontend."""
    if Path("index.html").exists():
        return FileResponse("index.html")
    return {"message": "DataMind API", "version": "3.1.0"}


@app.get("/{path:path}")
async def static(path: str):
    """Serve static files."""
    if Path(path).exists():
        return FileResponse(path)
    return FileResponse("index.html")

# ═══════════════════════════════════════════════════════════════════════════════
# STARTUP
# ═══════════════════════════════════════════════════════════════════════════════

print(f"✓ DataMind v3.2")
print("  Workbook source: PostgreSQL")
print(f"  Model: {OLLAMA_MODEL}")
print(f"  Vector Store: {'✓' if vector_store else '✗'}")
print(f"  Graph RAG: {'✓' if graph_rag else '✗'}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
