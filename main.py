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
from fastapi import FastAPI
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple
from dotenv import load_dotenv
from sqlalchemy import select, delete, text

from db import SessionLocal, engine, Base
from models import ChatMessage

# Import RAG modules
from vector_store import VectorStore, get_vector_store
from graph_rag_utils import GraphRAGManager, format_graph_context
from exact_engine import detect_query_intent, answer_exact_intent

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
DEFAULT_FILE_SOURCE_TABLE = os.getenv("FILE_SOURCE_TABLE", "workbook_files")
DB_SCHEMA = os.getenv("SCHEMA", "clinical_lilly")

# ═══════════════════════════════════════════════════════════════════════════════
# STATE
# ═══════════════════════════════════════════════════════════════════════════════

workbooks: Dict[str, Dict[str, pd.DataFrame]] = {}
cache: Dict[str, str] = {}
table_file_columns: Dict[str, Tuple[str, str]] = {}

# Batch storage: batch_id -> {doc_name -> {sheet_name -> DataFrame}}
batches: Dict[str, Dict[str, Dict[str, pd.DataFrame]]] = {}
batch_metadata: Dict[str, dict] = {}

# Initialize Vector Store
try:
    vector_store = get_vector_store()
    if getattr(vector_store, "embedder", None):
        print("Vector Store initialized (embeddings ready)")
    else:
        print("Vector Store initialized (embeddings unavailable; using existing indices only)")
except Exception as e:
    vector_store = None
    print(f"Vector Store failed: {e}")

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
    table_name: Optional[str] = None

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


def normalize_table_name(name: Optional[str]) -> str:
    """Normalize source table name and fallback to default."""
    table_name = str(name or DEFAULT_FILE_SOURCE_TABLE).strip()
    if not table_name:
        return DEFAULT_FILE_SOURCE_TABLE
    return table_name


def is_valid_identifier(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name or ""))


def dataset_key(table_name: str, workbook: str) -> str:
    return f"{table_name}:{workbook}"


def pick_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def load_workbook_bytes(file_name: str, file_data: bytes) -> Dict[str, pd.DataFrame]:
    """Load all sheets from an Excel binary payload."""
    suffix = Path(file_name).suffix.lower()
    if suffix not in {".xlsx", ".xls"}:
        raise ValueError("Only .xlsx and .xls files are supported")

    engine = "xlrd" if suffix == ".xls" else "openpyxl"
    stream = io.BytesIO(file_data)
    xls = pd.ExcelFile(stream, engine=engine)
    return {sheet: pd.read_excel(xls, sheet_name=sheet, engine=engine) for sheet in xls.sheet_names}

async def list_table_columns(table_name: str) -> List[str]:
    if not is_valid_identifier(table_name):
        raise ValueError("Invalid table name")
    async with SessionLocal() as session:
        result = await session.execute(
            text(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = :schema_name
                  AND table_name = :table_name
                ORDER BY ordinal_position
                """
            ),
            {"schema_name": DB_SCHEMA, "table_name": table_name},
        )
        return [row[0] for row in result.all()]


async def resolve_file_columns(table_name: str) -> Tuple[str, str]:
    """Resolve name/file_data columns for a source table."""
    if table_name in table_file_columns:
        return table_file_columns[table_name]

    columns = await list_table_columns(table_name)
    if not columns:
        raise ValueError(f"Table '{table_name}' not found in schema '{DB_SCHEMA}'")

    name_col = pick_column(
        columns,
        ["name", "file_name", "filename", "workbook", "workbook_name", "title"],
    )
    data_col = pick_column(
        columns,
        ["file_data", "data", "content", "blob_data", "file_blob", "bytes"],
    )

    if not name_col or not data_col:
        raise ValueError(
            f"Table '{table_name}' is not a file table. "
            f"Detected columns: {', '.join(columns)}"
        )

    table_file_columns[table_name] = (name_col, data_col)
    return name_col, data_col


async def table_exists(table_name: str) -> bool:
    return bool(await list_table_columns(table_name))


async def get_workbook_record_from_table(
    workbook: str, table_name: Optional[str]
) -> Optional[Dict[str, Any]]:
    """Fetch workbook binary payload from a specific table by name."""
    wb_name = normalize_workbook_name(workbook)
    source_table = normalize_table_name(table_name)
    if not wb_name:
        return None

    name_col, data_col = await resolve_file_columns(source_table)
    sql = text(
        f"""
        SELECT "{name_col}" AS name, "{data_col}" AS file_data
        FROM "{DB_SCHEMA}"."{source_table}"
        WHERE "{name_col}" = :workbook_name
        LIMIT 1
        """
    )
    async with SessionLocal() as session:
        row = (await session.execute(sql, {"workbook_name": wb_name})).mappings().first()
    return dict(row) if row else None


async def load_relational_table_sheets(table_name: str) -> Dict[str, pd.DataFrame]:
    """Load a regular SQL table as one dataframe sheet."""
    if not await table_exists(table_name):
        raise ValueError(f"Table '{table_name}' not found in schema '{DB_SCHEMA}'")
    sql = text(f'SELECT * FROM "{DB_SCHEMA}"."{table_name}"')
    async with SessionLocal() as session:
        rows = (await session.execute(sql)).mappings().all()
    df = pd.DataFrame([dict(r) for r in rows]) if rows else pd.DataFrame()
    return {table_name: df}


async def list_workbook_names_db(table_name: Optional[str] = None) -> List[str]:
    """List workbook names from a file table; fallback to relational table name."""
    source_table = normalize_table_name(table_name)
    try:
        name_col, _ = await resolve_file_columns(source_table)
        sql = text(f'SELECT "{name_col}" FROM "{DB_SCHEMA}"."{source_table}" ORDER BY "{name_col}" ASC')
        async with SessionLocal() as session:
            result = await session.execute(sql)
            return list(result.scalars().all())
    except Exception:
        if await table_exists(source_table):
            return [source_table]
        raise


async def preload_workbooks_from_db(table_name: Optional[str] = None) -> None:
    """Preload only file-table records at startup; relational tables are lazy-loaded."""
    source_table = normalize_table_name(table_name)
    try:
        name_col, data_col = await resolve_file_columns(source_table)
    except Exception as e:
        print(f"? DB preload skipped for table '{source_table}': {e}")
        return

    sql = text(f'SELECT "{name_col}" AS name, "{data_col}" AS file_data FROM "{DB_SCHEMA}"."{source_table}"')
    async with SessionLocal() as session:
        records = (await session.execute(sql)).all()

    loaded = 0
    failed = 0
    for wb_name, file_data in records:
        safe_name = normalize_workbook_name(wb_name)
        if not safe_name:
            failed += 1
            continue
        key = dataset_key(source_table, safe_name)
        try:
            sheets = load_workbook_bytes(safe_name, file_data)
            workbooks[key] = sheets
            index_workbook(key, sheets)
            loaded += 1
        except Exception as e:
            failed += 1
            print(f"? Failed to preload '{safe_name}': {e}")

    print(f"? DB preload complete ({source_table}): loaded={loaded}, failed={failed}")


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

SUMMARY_INTENT_PHRASES = [
    "summary",
    "overview",
    "describe the data",
    "data insights",
    "what is this file about",
    "what is this dataset about",
    "about this file",
    "about this dataset",
    "anything about this file",
    "anything about this dataset",
]

QUERY_SYNONYMS: Dict[str, str] = {
    "file": "dataset",
    "workbook": "dataset",
    "sheet": "table",
    "about": "summary",
}


def normalize_key(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(text).lower())


def normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9]+', ' ', str(text).lower())).strip()


def apply_query_synonyms(text: str) -> str:
    """Normalize intent phrasing so regex/classifiers are less brittle."""
    msg = normalize_text(text)
    if not msg:
        return msg
    msg = re.sub(r"\b(anything|everything)\s+(about)\b", r"summary", msg)
    for src, dst in QUERY_SYNONYMS.items():
        msg = re.sub(rf"\b{re.escape(src)}\b", dst, msg)
    msg = re.sub(r"\s+", " ", msg).strip()
    return msg


def is_summary_like_query(text: str) -> bool:
    msg = apply_query_synonyms(text)
    return any(phrase in msg for phrase in SUMMARY_INTENT_PHRASES)


def compact_schema_context(sheets: Dict[str, pd.DataFrame], max_cols: int = 20) -> str:
    """Small schema-only context for final LLM fallback."""
    lines = ["Compact schema context:"]
    for sheet_name, df in sheets.items():
        cols = [str(c) for c in df.columns[:max_cols]]
        suffix = ", ..." if len(df.columns) > max_cols else ""
        lines.append(f"{sheet_name}: rows={len(df)}, columns={', '.join(cols)}{suffix}")
    return "\n".join(lines)


def log_route_decision(dataset_id: str, query: str, steps: List[str]) -> None:
    print(f"[route] dataset={dataset_id} query={query!r} steps={' > '.join(steps)}")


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


def should_use_deterministic(query: str, method: Optional[str]) -> bool:
    """
    Decide whether a deterministic result should be returned directly.
    Deterministic should be used for explicit exact-intent queries.
    """
    if not method:
        return False

    q = apply_query_synonyms(query)
    exact_intent = bool(
        re.search(
            r"\b("
            r"id\s*\d+|where|how many|count|sum|average|mean|min|max|minimum|maximum|"
            r"unique|distinct|columns?|schema|fields?|sheets?|rows?|records?|entries?|"
            r"for\s+(all|each|every)|\bwhat is\b|\bshow\b|\blist\b"
            r")\b",
            q,
        )
    )

    always_exact = {
        "DeterministicIDLookup",
        "DeterministicLookup",
        "DeterministicWhereCount",
        "DeterministicNumericStats",
        "DeterministicIDList",
    }
    explicit_ops = {
        "DeterministicColumns",
        "DeterministicSheets",
        "DeterministicRowCount",
        "DeterministicListValues",
    }

    if method in always_exact:
        return True
    if method in explicit_ops:
        return exact_intent
    if method == "DeterministicSummary":
        return is_summary_like_query(q) and not wants_explanation(q)
    return False




def polish_answer(answer: str, query: str, max_lines: int = 30) -> str:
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
        return compact[:2500].strip()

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


def deterministic_data_answer(sheets: Dict[str, pd.DataFrame], query: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Backward-compatible deterministic entrypoint.
    Uses the generic exact-intent engine and only minimal summary/schema logic.
    """
    q = apply_query_synonyms(query)
    answer, method = answer_exact_intent(
        sheets,
        q,
        apply_query_synonyms=apply_query_synonyms,
        is_summary_like_query=is_summary_like_query,
        wants_explanation=wants_explanation,
        find_sheet_mentions=find_sheet_mentions,
        best_matching_column=best_matching_column,
        parse_condition=parse_condition,
        apply_condition=apply_condition,
        normalize_key=normalize_key,
    )
    if answer:
        return answer, method

    # Keep only minimal deterministic summary/schema paths.
    if is_summary_like_query(q) and not re.search(r"\b\d+\b", q):
        return workbook_overview(sheets), "DeterministicSummary"

    if re.search(r'\b(columns?|schema|fields?)\b', q) and re.search(r'\b(list|show|what|which|available)\b', q):
        sheet_mentions = find_sheet_mentions(q, sheets)
        sheet_hint = sheet_mentions[0] if sheet_mentions else None
        if sheet_hint:
            cols = ", ".join(str(c) for c in sheets[sheet_hint].columns)
            return f"Columns in '{sheet_hint}': {cols}", "DeterministicColumns"
        sheet_lines = [f"{sheet_name}: {', '.join(str(c) for c in df.columns)}" for sheet_name, df in sheets.items()]
        return "Workbook columns by sheet:\n" + "\n".join(sheet_lines), "DeterministicColumns"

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

    semantic_msg = apply_query_synonyms(msg)

    if is_summary_like_query(semantic_msg):
        return "data"

    if looks_like_general_conversation(semantic_msg, sheets):
        return "general"

    if query_mentions_schema(semantic_msg, sheets):
        return "data"

    if is_explicit_data_request(semantic_msg) or has_data_hint_terms(semantic_msg):
        return "data"

    if re.search(r'\b\d+\b', semantic_msg) and any(t in semantic_msg for t in ["id", "row", "record", "value", "code", "number"]):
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


async def rewrite_query_for_data(question: str, workbook: Optional[str] = None) -> str:
    """Use LLM to rewrite vague prompts into concise data-oriented queries."""
    try:
        messages = [
            {
                "role": "system",
                "content": (
                    "Rewrite the user message into one concise data-analysis query for a tabular dataset. "
                    "Keep meaning intact, do not invent columns, output only rewritten query."
                ),
            },
            {"role": "user", "content": question},
        ]
        if workbook:
            history = await get_recent_history(workbook, 4)
            if history:
                messages[1:1] = history

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            options={
                "num_predict": 60,
                "temperature": 0.1,
            },
        )
        rewritten = clean(response["message"]["content"])
        return rewritten or question
    except Exception:
        return question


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
    query_lower = apply_query_synonyms(query)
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

    summary_intent = is_summary_like_query(query_lower) or any(
        term in query_lower for term in ["distribution", "pattern"]
    )
    schema_intent = any(term in query_lower for term in ["columns", "schema", "fields", "sheet", "sheets"])
    tabular_intent = bool(re.search(r'\bfor\s+(all|each|every)\b', query_lower))
    short_query = len(normalize_text(query).split()) <= 3
    soft_intent = summary_intent or bool(re.search(r"\b(about|describe|high level|overall|anything)\b", query_lower))
    vector_threshold = max(0.30, VECTOR_MIN_SCORE - 0.15) if soft_intent else VECTOR_MIN_SCORE
    graph_threshold = max(0.35, GRAPH_MIN_SCORE - 0.15) if soft_intent else GRAPH_MIN_SCORE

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
            vector_results = [r for r in vector_results if r.get("score", 0.0) >= vector_threshold]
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
                if r.get("score", 0.0) >= graph_threshold and has_term_overlap(str(r.get("name", "")))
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

You are given DATA CONTEXT from workbooks. Understand the user's question and answer it based on approach that you need to follow for that query.

RESPONSE REQUIREMENTS:
1. For specific lookups, return only the requested field(s) first.
2. Provide brief analysis only if user explicitly asks for explanation/analysis.
3. Do not provide a full workbook summary unless the user explicitly asks for summary/overview.
4. If the query is ambiguous or context is weak, say what is missing and ask one concise clarification.
5. Connect related context only when it clearly helps answer the question.

Always:
- Use the exact data from context to support your analysis.
- Be specific about sheet/column sources.
- Never fabricate or guess or hallucinate the answer.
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
                "num_predict": 500,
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
            if isinstance(result, dict) and result.get("error"):
                status["vector"] = f"error: {result['error']}"
            elif isinstance(result, dict) and result.get("message") == "Index already exists":
                status["vector"] = f"already indexed ({result.get('chunks', 0)} chunks)"
            else:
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


async def ensure_workbook_loaded(
    workbook: str, table_name: Optional[str] = None
) -> Tuple[Optional[Dict[str, pd.DataFrame]], Optional[JSONResponse], Optional[str]]:
    """Auto-load either workbook bytes from file table or rows from SQL table."""
    wb_name = normalize_workbook_name(workbook)
    source_table = normalize_table_name(table_name)
    key = dataset_key(source_table, wb_name)
    if not wb_name:
        return None, JSONResponse({"error": "Workbook not provided"}, status_code=400), None

    if not is_valid_identifier(source_table):
        return None, JSONResponse({"error": "Invalid table_name"}, status_code=400), None

    if key in workbooks:
        return workbooks[key], None, key

    # Mode 1: file-table row with workbook bytes
    try:
        record = await get_workbook_record_from_table(wb_name, source_table)
        if record:
            sheets = load_workbook_bytes(wb_name, record["file_data"])
            workbooks[key] = sheets
            index_workbook(key, sheets)
            return workbooks[key], None, key
    except Exception:
        pass

    # Mode 2: relational table rows -> dataframe sheet
    relational_table = wb_name if await table_exists(wb_name) else source_table
    try:
        sheets = await load_relational_table_sheets(relational_table)
    except Exception as e:
        return None, JSONResponse({"error": str(e)}, status_code=404), None

    rel_key = dataset_key(relational_table, relational_table)
    workbooks[rel_key] = sheets
    index_workbook(rel_key, sheets)
    return workbooks[rel_key], None, rel_key


async def remember_turn(workbook: str, user_query: str, assistant_answer: str) -> None:
    """Persist dialogue turn for context in follow-up questions."""
    await save_turn(workbook, user_query, assistant_answer)


# ===============================================================================
# API ENDPOINTS
# ===============================================================================
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/api/workbooks")
async def list_workbooks(table_name: Optional[str] = None):
    """List workbooks stored in database."""
    try:
        names = await list_workbook_names_db(table_name)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"table_name": normalize_table_name(table_name), "workbooks": names}


@app.get("/api/workbooks/{workbook}/sheets")
async def get_sheets(workbook: str, table_name: Optional[str] = None):
    """Get sheet names for a workbook stored in database."""
    wb_name = normalize_workbook_name(workbook)
    source_table = normalize_table_name(table_name)
    key = dataset_key(source_table, wb_name)
    if key in workbooks:
        return {"table_name": source_table, "sheets": list(workbooks[key].keys())}

    sheets, error, _ = await ensure_workbook_loaded(wb_name, source_table)
    if error:
        return error
    return {"table_name": source_table, "sheets": list(sheets.keys())}


@app.post("/api/workbooks/{workbook}/select")
async def select_workbook(workbook: str, table_name: Optional[str] = None):
    """Load workbook from database into memory and build indexes."""
    wb_name = normalize_workbook_name(workbook)
    source_table = normalize_table_name(table_name)
    sheets, error, dataset_id = await ensure_workbook_loaded(wb_name, source_table)
    if error:
        return error

    status = index_workbook(dataset_id, sheets)
    history = await get_recent_history(dataset_id, limit=MAX_HISTORY * 4)

    return {
        "message": "Loaded and indexed",
        "workbook": wb_name,
        "table_name": source_table,
        "dataset_id": dataset_id,
        "sheets": list(sheets.keys()),
        "total_rows": sum(len(df) for df in sheets.values()),
        "vector_index": status["vector"],
        "graph_index": status["graph"],
        "history": history,
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    """Main chat endpoint with deterministic + RAG + general routing."""
    workbook_name = normalize_workbook_name(request.workbook)
    source_table = normalize_table_name(request.table_name)
    if not workbook_name:
        return JSONResponse({"error": "Workbook not provided"}, status_code=400)

    sheets, error, dataset_id = await ensure_workbook_loaded(workbook_name, source_table)
    if error:
        return error

    query = request.message.strip()
    if not query:
        return {"response": "Please enter a question.", "source": "Validation"}

    route_steps: List[str] = []
    semantic_query = apply_query_synonyms(query)
    mode = classify_query(semantic_query, sheets)
    intent = detect_query_intent(
        semantic_query,
        apply_query_synonyms=apply_query_synonyms,
        is_summary_like_query=is_summary_like_query,
        wants_explanation=wants_explanation,
    )
    route_steps.append(f"classify:{mode}")
    route_steps.append(f"intent:{intent}")
    signature = workbook_signature(sheets)
    cache_id = cache_key(dataset_id, semantic_query, mode, signature)
    if cache_id in cache:
        route_steps.append("cache:hit")
        log_route_decision(dataset_id, query, route_steps)
        return {"response": cache[cache_id], "source": "Cached"}

    if mode == "general":
        route_steps.append("llm:general")
        answer = await ask_llm_general(query, workbook=dataset_id)
        set_cache(cache_id, answer)
        await remember_turn(dataset_id, query, answer)
        log_route_decision(dataset_id, query, route_steps)
        return {"response": answer, "source": f"AI ({OLLAMA_MODEL}) - General"}

    # Deterministic exact-intent path first (lookup/aggregate/list only).
    deterministic_answer: Optional[str] = None
    deterministic_method: Optional[str] = None
    if intent in {"lookup", "aggregate", "list"}:
        deterministic_answer, deterministic_method = answer_exact_intent(
            sheets,
            semantic_query,
            apply_query_synonyms=apply_query_synonyms,
            is_summary_like_query=is_summary_like_query,
            wants_explanation=wants_explanation,
            find_sheet_mentions=find_sheet_mentions,
            best_matching_column=best_matching_column,
            parse_condition=parse_condition,
            apply_condition=apply_condition,
            normalize_key=normalize_key,
        )
        route_steps.append("deterministic_engine:exact")
    else:
        route_steps.append("deterministic_engine:skipped")

    if deterministic_answer:
        if should_use_deterministic(query, deterministic_method):
            route_steps.append(f"deterministic:{deterministic_method}")
            set_cache(cache_id, deterministic_answer)
            await remember_turn(dataset_id, query, deterministic_answer)
            log_route_decision(dataset_id, query, route_steps)
            return {"response": deterministic_answer, "source": deterministic_method}
        route_steps.append(f"deterministic:deferred({deterministic_method})")

    # Build RAG context and ask LLM
    route_steps.append("deterministic:none")
    context, methods = build_context(sheets, semantic_query, dataset_id)
    route_steps.append(f"context:{methods}")
    if methods == "SchemaOnly":
        rewritten = await rewrite_query_for_data(semantic_query, workbook=dataset_id)
        if normalize_text(rewritten) != normalize_text(semantic_query):
            route_steps.append(f"rewrite:{rewritten}")
            deterministic_answer, deterministic_method = deterministic_data_answer(sheets, rewritten)
            if deterministic_answer:
                route_steps.append(f"deterministic_rewrite:{deterministic_method}")
                set_cache(cache_id, deterministic_answer)
                await remember_turn(dataset_id, query, deterministic_answer)
                log_route_decision(dataset_id, query, route_steps)
                return {"response": deterministic_answer, "source": f"{deterministic_method} (Rewritten)"}

            context, methods = build_context(sheets, rewritten, dataset_id)
            route_steps.append(f"context_rewrite:{methods}")
            semantic_query = rewritten

        if methods == "SchemaOnly":
            route_steps.append("llm:schema_fallback")
            context = compact_schema_context(sheets)
            answer = await ask_llm(context, semantic_query, dataset_id)
            answer = polish_answer(answer, semantic_query)
            set_cache(cache_id, answer)
            await remember_turn(dataset_id, query, answer)
            log_route_decision(dataset_id, query, route_steps)
            return {"response": answer, "source": "LLMSchemaFallback"}

    route_steps.append("llm:data")
    answer = await ask_llm(context, semantic_query, dataset_id)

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
    is_data_query = query_mentions_schema(semantic_query, sheets) or is_explicit_data_request(semantic_query)
    if low_confidence and is_data_query:
        route_steps.append("low_confidence:data_retry_schema")
        answer = await ask_llm(compact_schema_context(sheets), semantic_query, dataset_id)
        methods = "LowConfidenceSchemaRetry"
    if low_confidence and not is_data_query:
        route_steps.append("low_confidence:general")
        answer = await ask_llm_general(query, workbook=dataset_id)
        methods = "GeneralFallback"

    answer = polish_answer(answer, query)
    set_cache(cache_id, answer)
    await remember_turn(dataset_id, query, answer)
    log_route_decision(dataset_id, query, route_steps)
    return {"response": answer, "source": f"AI ({OLLAMA_MODEL}) + {methods}"}


@app.post("/chat/local")
async def chat_local(request: ChatRequest):
    """Local mode: deterministic data answering and lightweight retrieval."""
    workbook_name = normalize_workbook_name(request.workbook)
    source_table = normalize_table_name(request.table_name)
    if not workbook_name:
        return JSONResponse({"error": "Workbook not provided"}, status_code=400)

    sheets, error, dataset_id = await ensure_workbook_loaded(workbook_name, source_table)
    if error:
        return error

    query = request.message.strip()
    if not query:
        return {"response": "Please enter a question.", "source": "Validation"}

    deterministic_answer, deterministic_method = deterministic_data_answer(sheets, query)
    if deterministic_answer:
        return {"response": deterministic_answer, "source": f"Local ({deterministic_method})"}

    context, methods = build_context(sheets, query, dataset_id)
    if context:
        lines = [line.strip() for line in context.split('\n') if line.strip() and ":" in line]
        if lines:
            return {"response": "\n".join(lines[:12]), "source": f"Local ({methods})"}

    return {"response": "No strong local match found. Try AI mode.", "source": "Local Search"}


@app.get("/api/workbooks/{workbook}/analyze")
async def analyze_workbook(workbook: str, table_name: Optional[str] = None):
    """Analyze workbook structure and relationships."""
    wb_name = normalize_workbook_name(workbook)
    sheets, error, _ = await ensure_workbook_loaded(wb_name, table_name)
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
async def clear_workbook_history(workbook: str, table_name: Optional[str] = None):
    """Clear conversation history for a workbook."""
    wb_name = normalize_workbook_name(workbook)
    source_table = normalize_table_name(table_name)
    _, error, dataset_id = await ensure_workbook_loaded(wb_name, source_table)
    if error:
        return error
    await clear_history_db(dataset_id)
    cache.clear()
    return {"message": "History cleared", "workbook": wb_name, "table_name": source_table}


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
async def vector_stats(workbook: str, table_name: Optional[str] = None):
    """Get vector index stats for a workbook."""
    if not vector_store:
        return {"error": "Vector store not available"}
    wb_name = normalize_workbook_name(workbook)
    return vector_store.get_stats(dataset_key(normalize_table_name(table_name), wb_name))


@app.get("/api/workbooks/{workbook}/graph/stats")
async def graph_stats(workbook: str, table_name: Optional[str] = None):
    """Get graph index stats for a workbook."""
    if not graph_rag:
        return {"error": "Graph RAG not available"}
    wb_name = normalize_workbook_name(workbook)
    return graph_rag.get_graph_stats(dataset_key(normalize_table_name(table_name), wb_name))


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
print(f"  Default file source table: {DEFAULT_FILE_SOURCE_TABLE}")
print(f"  Model: {OLLAMA_MODEL}")
print(f"  Vector Store: {'✓' if vector_store else '✗'}")
print(f"  Graph RAG: {'✓' if graph_rag else '✗'}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)



