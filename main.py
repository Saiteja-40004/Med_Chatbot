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
import asyncio
import time
from difflib import SequenceMatcher
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple
from dotenv import load_dotenv
from sqlalchemy import select, delete, text
try:
    from openai import AzureOpenAI
except ImportError:
    AzureOpenAI = None

from db import SessionLocal, engine, Base
from models import ChatMessage

# Import RAG modules
from vector_store import get_vector_store
from graph_rag_utils import GraphRAGManager, format_graph_context
from exact_engine import detect_query_intent, answer_exact_intent, best_id_column
from chat_quality import (
    parse_evidence_lines,
    context_to_fast_answer,
    compute_confidence,
    score_answer_accuracy,
)

load_dotenv()

# ═══════════════════════════════════════════════════════════════════════════════
# APP SETUP
# ═══════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    global startup_warmup_task, schema_watch_task
    startup_warmup_task = asyncio.create_task(startup_schema_warmup())
    schema_watch_task = asyncio.create_task(schema_change_watcher())
    yield
    for task in (startup_warmup_task, schema_watch_task):
        if task and not task.done():
            task.cancel()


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

# LLM provider configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "azure_openai").strip().lower()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
AZURE_OPENAI_API_DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_API_DEPLOYMENT_NAME", "").strip()
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview").strip()
LLM_MODEL = (
    AZURE_OPENAI_API_DEPLOYMENT_NAME
    if LLM_PROVIDER == "azure_openai"
    else OLLAMA_MODEL
)
AZURE_LENGTH_RETRY_MULTIPLIER = float(os.getenv("AZURE_LENGTH_RETRY_MULTIPLIER", "2.0"))
AZURE_LENGTH_RETRY_MAX_TOKENS = int(os.getenv("AZURE_LENGTH_RETRY_MAX_TOKENS", "2200"))
MAX_HISTORY = 5
CACHE_SIZE = 100
VECTOR_MIN_SCORE = float(os.getenv("VECTOR_MIN_SCORE", "0.55"))
GRAPH_MIN_SCORE = float(os.getenv("GRAPH_MIN_SCORE", "0.65"))
DATA_NUM_PREDICT = int(os.getenv("DATA_NUM_PREDICT", "260"))
DATA_NUM_PREDICT_LARGE = int(os.getenv("DATA_NUM_PREDICT_LARGE", "900"))
GENERAL_NUM_PREDICT = int(os.getenv("GENERAL_NUM_PREDICT", "180"))
MAX_LLM_HISTORY_TURNS = int(os.getenv("MAX_LLM_HISTORY_TURNS", "3"))
MAX_LLM_HISTORY_MSG_CHARS = int(os.getenv("MAX_LLM_HISTORY_MSG_CHARS", "700"))
MAX_LLM_CONTEXT_CHARS = int(os.getenv("MAX_LLM_CONTEXT_CHARS", "4500"))
MAX_LLM_RETRY_CONTEXT_CHARS = int(os.getenv("MAX_LLM_RETRY_CONTEXT_CHARS", "1800"))
VECTOR_TOP_K = int(os.getenv("VECTOR_TOP_K", "4"))
GRAPH_TOP_K = int(os.getenv("GRAPH_TOP_K", "2"))
GLOBAL_GRAPH_DATASETS = int(os.getenv("GLOBAL_GRAPH_DATASETS", "3"))
GRAPH_TRAVERSAL_HOPS = int(os.getenv("GRAPH_TRAVERSAL_HOPS", "2"))
VECTOR_SNIPPET_CHARS = int(os.getenv("VECTOR_SNIPPET_CHARS", "220"))
GRAPH_CONTEXT_CHARS = int(os.getenv("GRAPH_CONTEXT_CHARS", "520"))
POSTPROCESS_MAX_LINES = int(os.getenv("POSTPROCESS_MAX_LINES", "30"))
POSTPROCESS_MAX_CHARS = int(os.getenv("POSTPROCESS_MAX_CHARS", "2500"))
POSTPROCESS_LIST_MAX_LINES = int(os.getenv("POSTPROCESS_LIST_MAX_LINES", "220"))
POSTPROCESS_LIST_MAX_CHARS = int(os.getenv("POSTPROCESS_LIST_MAX_CHARS", "24000"))
GLOBAL_DATASET_REFRESH_SECONDS = int(os.getenv("GLOBAL_DATASET_REFRESH_SECONDS", "120"))
GLOBAL_RANK_CACHE_TTL_SECONDS = int(os.getenv("GLOBAL_RANK_CACHE_TTL_SECONDS", "90"))
GLOBAL_RANK_SCAN_LIMIT = int(os.getenv("GLOBAL_RANK_SCAN_LIMIT", "18"))
GLOBAL_QUERY_DATASETS = int(os.getenv("GLOBAL_QUERY_DATASETS", "8"))
GLOBAL_EXACT_MAX_DATASETS = int(os.getenv("GLOBAL_EXACT_MAX_DATASETS", "6"))
GLOBAL_EXACT_SAMPLE_ROWS = int(os.getenv("GLOBAL_EXACT_SAMPLE_ROWS", "3"))
GLOBAL_EXACT_TOP_VALUES = int(os.getenv("GLOBAL_EXACT_TOP_VALUES", "6"))
GLOBAL_EXACT_MAX_LINES = int(os.getenv("GLOBAL_EXACT_MAX_LINES", "24"))
AUTO_SCHEMA_WATCH_SECONDS = int(os.getenv("AUTO_SCHEMA_WATCH_SECONDS", "120"))
SCHEMA_TABLE_LIST_RETRIES = int(os.getenv("SCHEMA_TABLE_LIST_RETRIES", "3"))
SCHEMA_TABLE_RETRY_DELAY_SECONDS = float(os.getenv("SCHEMA_TABLE_RETRY_DELAY_SECONDS", "1.0"))
CHAT_MAX_LATENCY_SECONDS = float(os.getenv("CHAT_MAX_LATENCY_SECONDS", "5.0"))
CHAT_LLM_TIMEOUT_SECONDS = float(os.getenv("CHAT_LLM_TIMEOUT_SECONDS", "3.8"))
GLOBAL_CONTEXT_TIMEOUT_SECONDS = float(os.getenv("GLOBAL_CONTEXT_TIMEOUT_SECONDS", "2.0"))
QUERY_REWRITE_TIMEOUT_SECONDS = float(os.getenv("QUERY_REWRITE_TIMEOUT_SECONDS", "0.8"))
MAX_LOADED_DATASETS = int(os.getenv("MAX_LOADED_DATASETS", "80"))
DEFAULT_FILE_SOURCE_TABLE = os.getenv("FILE_SOURCE_TABLE", "workbook_files")
DB_SCHEMA = os.getenv("SCHEMA", "clinical_lilly")

# ═══════════════════════════════════════════════════════════════════════════════
# STATE
# ═══════════════════════════════════════════════════════════════════════════════

workbooks: Dict[str, Dict[str, pd.DataFrame]] = {}
cache: Dict[str, str] = {}
table_file_columns: Dict[str, Tuple[str, str]] = {}
indexed_signatures: Dict[str, str] = {}
indexing_tasks: Dict[str, asyncio.Task] = {}
startup_warmup_task: Optional[asyncio.Task] = None
schema_watch_task: Optional[asyncio.Task] = None
global_dataset_ids_cache: List[str] = []
global_dataset_cache_ts: float = 0.0
global_dataset_refresh_task: Optional[asyncio.Task] = None
global_rank_cache: Dict[str, Tuple[float, List[str]]] = {}
dataset_access_ts: Dict[str, float] = {}
reindex_task: Optional[asyncio.Task] = None
reindex_state: Dict[str, Any] = {
    "running": False,
    "completed": False,
    "processed": 0,
    "total": 0,
    "errors": [],
}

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
    workbook: Optional[str] = "__all__"
    message: str
    sheet: Optional[str] = None
    table_name: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    workbook: str
    sheet: Optional[str] = None
    sources: Optional[List[str]] = None


class AccuracyCheckRequest(BaseModel):
    expected: str
    predicted: str


class AccuracyBenchmarkItem(BaseModel):
    expected: str
    predicted: str


class AccuracyBenchmarkRequest(BaseModel):
    items: List[AccuracyBenchmarkItem]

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


def touch_dataset_access(dataset_id: str) -> None:
    """Track most-recently-used datasets for bounded in-memory footprint."""
    if not dataset_id:
        return
    dataset_access_ts[dataset_id] = time.time()


def enforce_workbook_memory_limit(protected: Optional[List[str]] = None) -> None:
    """Evict least-recently-used datasets when in-memory cache exceeds target."""
    if MAX_LOADED_DATASETS <= 0:
        return
    protected_ids = set(protected or [])
    while len(workbooks) > MAX_LOADED_DATASETS:
        candidates = [
            (dataset_access_ts.get(ds, 0.0), ds)
            for ds in workbooks.keys()
            if ds not in protected_ids
        ]
        if not candidates:
            break
        _, evict_ds = min(candidates, key=lambda item: item[0])
        workbooks.pop(evict_ds, None)
        dataset_access_ts.pop(evict_ds, None)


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


def is_transient_db_error(exc: Exception) -> bool:
    """Heuristic check for transient network/database connectivity failures."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    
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


async def list_schema_tables() -> List[str]:
    """List all base tables in configured schema."""
    max_attempts = max(1, SCHEMA_TABLE_LIST_RETRIES)
    for attempt in range(1, max_attempts + 1):
        try:
            async with SessionLocal() as session:
                result = await session.execute(
                    text(
                        """
                        SELECT table_name
                        FROM information_schema.tables
                        WHERE table_schema = :schema_name
                          AND table_type = 'BASE TABLE'
                        ORDER BY table_name
                        """
                    ),
                    {"schema_name": DB_SCHEMA},
                )
                return [row[0] for row in result.all()]
        except Exception as e:
            is_last_attempt = attempt >= max_attempts
            if is_last_attempt or not is_transient_db_error(e):
                raise

            # Dispose pooled connections before retrying to avoid stale sockets.
            await engine.dispose()
            delay = SCHEMA_TABLE_RETRY_DELAY_SECONDS * attempt
            print(
                f"Schema table listing retry {attempt}/{max_attempts - 1} "
                f"after transient DB error: {e}"
            )
            await asyncio.sleep(delay)

    return []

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
    columns = await list_table_columns(table_name)
    if not columns:
        raise ValueError(f"Table '{table_name}' not found in schema '{DB_SCHEMA}'")
    sql = text(f'SELECT * FROM "{DB_SCHEMA}"."{table_name}"')
    async with SessionLocal() as session:
        rows = (await session.execute(sql)).mappings().all()
    if rows:
        df = pd.DataFrame([dict(r) for r in rows])
    else:
        # Preserve schema for empty tables so graph/schema features still work.
        df = pd.DataFrame(columns=columns)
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
    "mean percentage": "outcome value",
}

COLUMN_ALIAS_HINTS: Dict[str, List[str]] = {
    "id": ["identifier", "code", "ref", "reference", "number", "key"],
    "date": ["day", "time", "timestamp", "month", "year"],
    "name": ["title", "label", "description"],
    "count": ["total", "n", "frequency"],
    "value": ["amount", "score", "metric", "measure"],
    "status": ["state", "flag", "condition"],
}


def normalize_key(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(text).lower())


def normalize_text(text: str) -> str:
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9]+', ' ', str(text).lower())).strip()


def is_missing_cell(value: Any) -> bool:
    """Safe NA check for scalar and JSON-like cell values."""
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


def normalize_cell_text(value: Any) -> str:
    """Normalize any cell value to text for robust categorical ops."""
    if is_missing_cell(value):
        return ""
    return str(value).strip()


def truncate_text_at_boundary(text: str, limit: int) -> str:
    """Trim text at a natural boundary to avoid broken mid-token snippets."""
    value = clean(text)
    if limit <= 0 or len(value) <= limit:
        return value

    suffix = " ..."
    budget = max(1, limit - len(suffix))
    min_keep = max(1, int(limit * 0.6))
    split_idx = value.rfind(" | ", 0, budget + 1)
    if split_idx >= min_keep:
        return value[:split_idx].rstrip() + suffix

    split_idx = value.rfind(" ", 0, budget + 1)
    if split_idx >= min_keep:
        return value[:split_idx].rstrip() + suffix

    return value[:budget].rstrip() + suffix


def trim_prompt_text(text: str, limit: int) -> str:
    """Trim prompt context without cutting through structured lines/tokens."""
    value = clean(text)
    if limit <= 0 or len(value) <= limit:
        return value

    min_keep = max(1, int(limit * 0.6))
    split_idx = value.rfind("\n", 0, limit + 1)
    if split_idx >= min_keep:
        return value[:split_idx].rstrip()

    split_idx = value.rfind(" | ", 0, limit + 1)
    if split_idx >= min_keep:
        return value[:split_idx].rstrip()

    split_idx = value.rfind(" ", 0, limit + 1)
    if split_idx >= min_keep:
        return value[:split_idx].rstrip()

    return value[:limit].rstrip()


def compact_vector_hit_text(hit: Dict[str, Any], query: str, limit: int) -> str:
    """
    Build a compact vector snippet without mid-value truncation.
    Prefers query-relevant row_data fields when available.
    """
    raw_text = clean(str(hit.get("text", "")))
    row_data = hit.get("row_data")
    if not isinstance(row_data, dict) or not row_data:
        return truncate_text_at_boundary(raw_text, limit)

    query_terms = [t for t in normalize_text(query).split() if len(t) >= 3]
    if not query_terms:
        return truncate_text_at_boundary(raw_text, limit)

    scored: List[Tuple[int, int, str]] = []
    for idx, (col, val) in enumerate(row_data.items()):
        val_text = normalize_cell_text(val)
        if not val_text:
            continue
        col_text = str(col)
        col_norm = normalize_text(col_text)
        val_norm = normalize_text(val_text)
        score = 0
        for term in query_terms:
            if term in col_norm:
                score += 3
            elif term in val_norm:
                score += 1
        if score <= 0:
            continue
        scored.append((score, idx, f"{col_text}: {val_text}"))

    if not scored:
        return truncate_text_at_boundary(raw_text, limit)

    scored.sort(key=lambda item: (-item[0], item[1]))
    selected_parts = [part for _, _, part in scored[:3]]
    joined = " | ".join(selected_parts)
    return truncate_text_at_boundary(joined, limit)


def normalized_non_empty_text_series(series: pd.Series) -> pd.Series:
    """Return normalized non-empty text values from a series."""
    if series is None or series.empty:
        return pd.Series(dtype="object")
    normalized = series.map(normalize_cell_text)
    normalized = normalized[normalized != ""]
    return normalized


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


def wants_large_output(query: str) -> bool:
    """Whether user likely expects a long/full list style response."""
    q = normalize_text(query)
    if not q:
        return False
    return bool(
        re.search(
            r"\b(list|all|every|complete|full|entire|show all|give all|include all|not truncated)\b",
            q,
        )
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


def should_use_global_deterministic_fastpath(query: str) -> bool:
    """
    Strict gate for global deterministic fast-path.
    Use only for explicit record/column operations.
    """
    q = normalize_text(query)
    if not q:
        return False
    if wants_explanation(q):
        return False

    # Semantic information/discovery requests should go retrieval + LLM path.
    if re.search(r"\b(info|information|about|overview|summary|explain|insight|insights|describe)\b", q):
        return False
    if re.search(r"\b(list|show|which|find)\b", q) and not re.search(
        r"\b(columns?|schema|fields?|rows?|records?|entries?)\b", q
    ):
        return False

    # Column/schema/shape requests.
    if re.search(r"\b(columns?|schema|fields?|field names?|sheet names?)\b", q):
        return True
    if re.search(r"\b(how many|count|number of|total)\b.*\b(rows?|records?|entries?)\b", q):
        return True

    # Explicit lookup by identifier.
    if re.search(r"\b(id|ref_id|study_id|record_id|nct_id|trial_id)\s*[:=]?\s*[a-z0-9_-]+\b", q):
        return True

    # Explicit filter conditions.
    if re.search(
        r"\bwhere\b.+\b(=|==|>|<|>=|<=|contains|between|at least|at most|less than|greater than)\b",
        q,
    ):
        return True
    if parse_condition(q):
        return True
    if _extract_relative_threshold(q):
        return True

    # Semantic/discovery list queries should use retrieval+LLM path.
    if re.search(r"\b(list|show|which|find)\b", q):
        return False

    return False




def polish_answer(answer: str, query: str, max_lines: int = POSTPROCESS_MAX_LINES) -> str:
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

    long_output_mode = wants_large_output(query)

    # Keep direct answers compact for short responses, but allow long list outputs.
    if not explanation_mode:
        line_limit = POSTPROCESS_LIST_MAX_LINES if long_output_mode else max_lines
        char_limit = POSTPROCESS_LIST_MAX_CHARS if long_output_mode else POSTPROCESS_MAX_CHARS
        filtered = filtered[:line_limit]
        compact = "\n".join(filtered)
        return truncate_text_at_boundary(compact, char_limit).strip()

    expl_line_limit = POSTPROCESS_LIST_MAX_LINES if long_output_mode else (max_lines + 10)
    expl_char_limit = POSTPROCESS_LIST_MAX_CHARS if long_output_mode else max(POSTPROCESS_MAX_CHARS, 6000)
    verbose = "\n".join(filtered[:expl_line_limit]).strip()
    return truncate_text_at_boundary(verbose, expl_char_limit).strip()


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
    query_clean = normalize_text(query_text)
    query_norm = normalize_key(query_clean)
    query_words = set(query_clean.split())
    if not query_norm and not query_words:
        return None

    expanded_terms = set(query_words)
    for base, variants in COLUMN_ALIAS_HINTS.items():
        if base in query_words:
            expanded_terms.update(variants)
        if any(v in query_words for v in variants):
            expanded_terms.add(base)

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

            overlap = len([w for w in col_words if len(w) > 2 and w in expanded_terms])
            score += overlap * 14
            fuzzy = SequenceMatcher(None, query_clean, normalize_text(col_str)).ratio()
            score += int(fuzzy * 30)
            if any(w in col_norm for w in expanded_terms if len(w) > 2):
                score += 8

            if score > best_score:
                best_score = score
                best_match = (sheet_name, col_str)

    return best_match if best_score >= 24 else None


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


def is_ambiguous_followup_query(message: str) -> bool:
    """Detect short follow-up turns that depend on previous query context."""
    msg = normalize_text(message)
    if not msg:
        return False
    if is_explicit_data_request(msg):
        return False
    if re.search(r"\b(rows?|records?|entries?|columns?|fields?|schema|sheet|sheets)\b", msg):
        return False
    followup_patterns = (
        r"^(all|everything)$",
        r"^all of (them|those|it|these)$",
        r"^(all details|all info|all information|all fields)$",
        r"^(same|same thing|same one)$",
        r"^(what about (them|those|it|this))$",
    )
    return any(re.fullmatch(p, msg) for p in followup_patterns)


def extract_followup_anchors(text: str, max_items: int = 3) -> List[str]:
    """Extract stable entity anchors (codes/IDs/quoted terms) from prior turns."""
    raw = clean(text)
    if not raw:
        return []

    anchors: List[str] = []
    seen = set()

    def add(anchor: str) -> None:
        a = str(anchor).strip()
        if not a:
            return
        key = a.lower()
        if key in seen:
            return
        seen.add(key)
        anchors.append(a)

    # Quoted phrases.
    for m in re.findall(r'"([^"]+)"|\'([^\']+)\'', raw):
        phrase = next((x for x in m if x), "").strip()
        if len(phrase) >= 3:
            add(phrase)
        if len(anchors) >= max_items:
            return anchors

    # Code-like entities such as KPL-404-C211.
    for token in re.findall(r"\b[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+\b", raw):
        if any(ch.isdigit() for ch in token):
            add(token)
        if len(anchors) >= max_items:
            return anchors

    # ID patterns such as study_id: 606.
    for m in re.findall(r"\b(?:id|study[_ ]?id|ref[_ ]?id)\s*[:=]?\s*([A-Za-z0-9_-]+)\b", raw, flags=re.IGNORECASE):
        add(m)
        if len(anchors) >= max_items:
            return anchors

    return anchors


def resolve_followup_query(query: str, history: List[Dict[str, str]]) -> Tuple[str, Optional[str]]:
    """
    Expand ambiguous follow-up queries using the previous user turn anchor.
    Returns (effective_query, anchor_used).
    """
    if not is_ambiguous_followup_query(query):
        return query, None

    previous_user_turn = ""
    for turn in reversed(history):
        if str(turn.get("role", "")).strip().lower() == "user":
            content = clean(turn.get("content", ""))
            if content and normalize_text(content) != normalize_text(query):
                previous_user_turn = content
                break

    if not previous_user_turn:
        return query, None

    anchors = extract_followup_anchors(previous_user_turn, max_items=2)
    if not anchors:
        return query, None

    anchor = anchors[0]
    msg = normalize_text(query)
    if msg in {"all", "everything", "all of them", "all of those", "all of it", "all of these"}:
        return (
            "For "
            f"{anchor}, list all available details from dataset context, including trial acronym/title, "
            "sponsor, treatment arms, outcomes, inclusion/exclusion criteria, and related IDs.",
            anchor,
        )
    return f"{query} for {anchor}", anchor


def dataset_label(dataset_id: str) -> str:
    """Human-readable dataset label from dataset key."""
    ds = str(dataset_id or "").strip()
    if ":" in ds:
        return ds.split(":", 1)[1]
    return ds or "dataset"


def build_scope_sheets_index(dataset_ids: List[str], max_datasets: int = 4, max_sheets_per_dataset: int = 2) -> Dict[str, pd.DataFrame]:
    """Collect a lightweight sheet map for scope/schema checks in global mode."""
    scoped: Dict[str, pd.DataFrame] = {}
    for ds in dataset_ids[:max_datasets]:
        ds_sheets = workbooks.get(ds) or {}
        if not ds_sheets:
            continue
        touch_dataset_access(ds)
        ds_label = dataset_label(ds)
        added = 0
        for sheet_name, df in ds_sheets.items():
            key = str(sheet_name)
            if key in scoped:
                key = f"{sheet_name}_{ds_label}"
            scoped[key] = df
            added += 1
            if added >= max_sheets_per_dataset:
                break
    return scoped


def should_return_data_scope_guidance(message: str, sheets: Dict[str, pd.DataFrame]) -> bool:
    """
    Detect clearly out-of-scope topical prompts (e.g., weather/news) for data-only guidance.
    Keeps data-oriented prompts on existing retrieval paths.
    """
    msg = normalize_text(message)
    if not msg:
        return False

    if query_mentions_schema(msg, sheets):
        return False
    if is_explicit_data_request(msg) or has_data_hint_terms(msg):
        return False

    words = set(msg.split())
    if words & GENERAL_TOPIC_TERMS:
        return True
    return False


def build_data_scope_guidance_response(
    query: str,
    dataset_ids: List[str],
    sheets: Dict[str, pd.DataFrame],
) -> str:
    """Polite response for queries outside currently loaded dataset scope."""
    msg = normalize_text(query)
    words = msg.split()
    topic = next((w for w in words if w in GENERAL_TOPIC_TERMS), "general-knowledge")

    labels: List[str] = []
    seen_labels = set()
    for ds in dataset_ids:
        label = dataset_label(ds)
        if label in seen_labels:
            continue
        seen_labels.add(label)
        labels.append(label)
        if len(labels) >= 5:
            break
    dataset_preview = ", ".join(labels) if labels else "No datasets are currently loaded."

    sample_lines: List[str] = []
    for sheet_name, df in sheets.items():
        cols = [str(c) for c in list(df.columns)[:6]]
        if not cols:
            continue
        sample_lines.append(f"{sheet_name}: {', '.join(cols)}")
        if len(sample_lines) >= 2:
            break
    field_preview = " | ".join(sample_lines) if sample_lines else "Use 'show columns' to inspect available fields."

    return (
        f"I can help with questions grounded in the loaded datasets, but I cannot directly answer this {topic} request.\n"
        "Why: this chatbot answers from dataset content and does not use live external feeds (for example weather/news APIs).\n"
        f"Available datasets: {dataset_preview}\n"
        f"Example fields I can analyze: {field_preview}\n"
        "Try asking:\n"
        "1. show columns in <dataset>\n"
        "2. find <field> for <id_column> <id_value>\n"
        "3. filter rows where <column> = <value>\n"
        "If you share external data in a table/file, I can analyze it for you."
    )


def should_attempt_query_rewrite(message: str, sheets: Dict[str, pd.DataFrame]) -> bool:
    """Only rewrite broad/ambiguous prompts to avoid unnecessary LLM hops."""
    msg = normalize_text(message)
    if not msg:
        return False
    if len(msg.split()) < 4:
        return False
    if query_mentions_schema(msg, sheets):
        return False
    if is_explicit_data_request(msg):
        return False
    if re.search(r"\b(where|count|sum|mean|average|min|max|unique|distinct|columns?|schema)\b", msg):
        return False
    return True


async def maybe_rewrite_query(
    message: str,
    workbook: str,
    sheets: Dict[str, pd.DataFrame],
) -> Tuple[str, Optional[str]]:
    """Best-effort rewrite for schema-agnostic user phrasing."""
    if not should_attempt_query_rewrite(message, sheets):
        return message, None
    try:
        rewritten = await asyncio.wait_for(
            rewrite_query_for_data(message, workbook),
            timeout=max(0.2, QUERY_REWRITE_TIMEOUT_SECONDS),
        )
    except Exception:
        return message, None

    rewritten_clean = clean(rewritten)
    if not rewritten_clean:
        return message, None
    if normalize_text(rewritten_clean) == normalize_text(message):
        return message, None
    return rewritten_clean, rewritten_clean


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


def llm_source_label() -> str:
    return LLM_MODEL or ("azure_openai" if LLM_PROVIDER == "azure_openai" else "ollama")


_azure_client: Optional[AzureOpenAI] = None
AZURE_REASONING_MIN_TOKENS = int(os.getenv("AZURE_REASONING_MIN_TOKENS", "260"))


def get_azure_client() -> AzureOpenAI:
    """Create (or reuse) Azure OpenAI client from environment config."""
    global _azure_client
    if _azure_client is not None:
        return _azure_client
    if AzureOpenAI is None:
        raise RuntimeError("openai package is not installed. Add 'openai' to requirements.")
    if not AZURE_OPENAI_ENDPOINT or not AZURE_OPENAI_API_KEY or not AZURE_OPENAI_API_DEPLOYMENT_NAME:
        raise RuntimeError(
            "Azure OpenAI is not configured. Set AZURE_OPENAI_ENDPOINT, "
            "AZURE_OPENAI_API_KEY, and AZURE_OPENAI_API_DEPLOYMENT_NAME in .env."
        )
    _azure_client = AzureOpenAI(
        api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_version=AZURE_OPENAI_API_VERSION,
    )
    return _azure_client


def _extract_chat_completion_text(response: Any) -> str:
    """Best-effort extraction for different SDK/model response shapes."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    if message is None:
        return ""

    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                if part.strip():
                    parts.append(part)
                continue
            if isinstance(part, dict):
                txt = part.get("text") or part.get("content")
                if txt:
                    parts.append(str(txt))
                continue
            txt = getattr(part, "text", None) or getattr(part, "content", None)
            if txt:
                parts.append(str(txt))
        joined = "".join(parts).strip()
        if joined:
            return joined

    refusal = getattr(message, "refusal", None)
    if refusal:
        return str(refusal).strip()
    output_text = getattr(response, "output_text", None)
    if output_text:
        return str(output_text).strip()
    return ""


def _is_reasoning_deployment(name: str) -> bool:
    n = (name or "").strip().lower()
    return n.startswith("o1") or n.startswith("o3")


def _chat_azure(messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> str:
    client = get_azure_client()
    requested_tokens = max_tokens
    if _is_reasoning_deployment(AZURE_OPENAI_API_DEPLOYMENT_NAME):
        requested_tokens = max(requested_tokens, AZURE_REASONING_MIN_TOKENS)
    base_kwargs: Dict[str, Any] = {
        "model": AZURE_OPENAI_API_DEPLOYMENT_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_completion_tokens": requested_tokens,
    }

    def call_with_compat(kwargs: Dict[str, Any]) -> Any:
        request_kwargs = dict(kwargs)
        for _ in range(3):
            try:
                return client.chat.completions.create(**request_kwargs)
            except Exception as e:
                msg = str(e).lower()
                changed = False

                # Some Azure/OpenAI models reject temperature.
                if (
                    "temperature" in request_kwargs
                    and "temperature" in msg
                    and ("not supported" in msg or "unsupported" in msg)
                ):
                    request_kwargs.pop("temperature", None)
                    changed = True

                # Never fall back to max_tokens; if max_completion_tokens is unsupported, retry uncapped.
                if (
                    "max_completion_tokens" in request_kwargs
                    and "max_completion_tokens" in msg
                    and (
                        "unexpected keyword" in msg
                        or "unknown parameter" in msg
                        or "not supported" in msg
                        or "unsupported" in msg
                    )
                ):
                    request_kwargs.pop("max_completion_tokens", None)
                    changed = True

                if not changed:
                    raise
        return client.chat.completions.create(**request_kwargs)

    response = call_with_compat(base_kwargs)
    text = _extract_chat_completion_text(response)
    finish_reason = ""
    try:
        finish_reason = str(getattr(response.choices[0], "finish_reason", "")).lower()
    except Exception:
        finish_reason = ""
    if text and finish_reason != "length":
        return text
    if finish_reason == "length":
        retry_messages = list(messages) + [
            {
                "role": "system",
                "content": (
                    "Return only the final complete answer in under 8 concise lines. "
                    "Do not end mid-sentence and do not include analysis preface."
                ),
            }
        ]
        retry_kwargs = dict(base_kwargs)
        retry_kwargs["messages"] = retry_messages
        if "max_completion_tokens" in retry_kwargs:
            current = int(retry_kwargs["max_completion_tokens"])
            bumped = int(max(current + 1, current * AZURE_LENGTH_RETRY_MULTIPLIER))
            retry_kwargs["max_completion_tokens"] = min(bumped, AZURE_LENGTH_RETRY_MAX_TOKENS)
        retry_response = call_with_compat(retry_kwargs)
        retry_text = _extract_chat_completion_text(retry_response)
        if retry_text:
            return retry_text
        if text:
            return text
        return (
            "The model exhausted completion tokens before producing visible text. "
            "Please retry with a more specific question."
        )
    if text:
        return text
    return "The configured model returned no text output. Please retry or switch deployment/model settings."


def _chat_ollama(messages: List[Dict[str, str]], temperature: float, num_predict: int) -> str:
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=messages,
        options={
            "num_predict": num_predict,
            "temperature": temperature,
        },
    )
    return response["message"]["content"].strip()


async def call_llm(messages: List[Dict[str, str]], *, temperature: float, max_tokens: int) -> str:
    """Route chat completion through configured LLM provider."""
    if LLM_PROVIDER == "azure_openai":
        return await asyncio.to_thread(_chat_azure, messages, temperature, max_tokens)
    return await asyncio.to_thread(_chat_ollama, messages, temperature, max_tokens)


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

        return await call_llm(
            messages,
            temperature=0.4,
            max_tokens=GENERAL_NUM_PREDICT,
        )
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

        rewritten = clean(
            await call_llm(
                messages,
                temperature=0.1,
                max_tokens=60,
            )
        )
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
            normalized_series = normalized_non_empty_text_series(series)
            unique_count = int(normalized_series.nunique(dropna=True))
            methods.append("ColumnMeta")
            ctx.append(f"--- Column metadata for '{col_name}' in '{sheet_name}' ---")
            ctx.append(f"Non-null count: {non_null}")
            ctx.append(f"Unique count: {unique_count}")
            top_values = normalized_series.value_counts().head(10)
            if not top_values.empty:
                rendered = ", ".join(f"{idx} ({count})" for idx, count in top_values.items())
                ctx.append("Top values: " + rendered)

    # Vector semantic retrieval
    if vector_store and workbook_name:
        try:
            query_embedding = vector_store.encode_query(query)
            vector_results = vector_store.hybrid_search(
                workbook_name,
                query,
                top_k=3,
                query_embedding=query_embedding,
            )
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
        history = await get_recent_history(workbook, MAX_HISTORY * 2)
        for turn in history[-MAX_LLM_HISTORY_TURNS:]:
            role = str(turn.get("role", "")).strip().lower()
            if role not in {"user", "assistant", "system"}:
                continue
            content = clean(turn.get("content", ""))[:MAX_LLM_HISTORY_MSG_CHARS]
            if content:
                messages.append({"role": role, "content": content})

        context_text = trim_prompt_text(context, MAX_LLM_CONTEXT_CHARS)
        messages.append({"role": "user", "content": f"WORKBOOK DATA CONTEXT:\n{context_text}\n\nQuestion: {question}"})
        num_predict = DATA_NUM_PREDICT_LARGE if wants_large_output(question) else DATA_NUM_PREDICT

        answer = await call_llm(
            messages,
            temperature=0.1,
            max_tokens=num_predict,
        )
        low = clean(answer).lower()
        exhausted = "exhausted completion tokens" in low or "hit its completion-token limit" in low
        no_output = "returned no text output" in low
        if exhausted or no_output:
            retry_context = trim_prompt_text(context_text, MAX_LLM_RETRY_CONTEXT_CHARS)
            retry_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are DataMind. Return only the final answer. "
                        "Keep it concise, factual, and directly tied to the dataset context."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"CONTEXT:\n{retry_context}\n\n"
                        f"QUESTION: {question}\n\n"
                        "Respond in at most 8 lines."
                    ),
                },
            ]
            retry_answer = await call_llm(
                retry_messages,
                temperature=0.0,
                max_tokens=max(num_predict, 300),
            )
            if clean(retry_answer):
                return retry_answer
        return answer
    except Exception as e:
        return f"Error: {e}"


def index_workbook(
    workbook: str,
    sheets: Dict[str, pd.DataFrame],
    force_rebuild: bool = False,
    include_graph: bool = True,
) -> Dict[str, str]:
    """Build all retrieval artifacts for a workbook."""
    status = {"vector": "not available", "graph": "skipped"}

    if vector_store:
        try:
            result = vector_store.build_index(workbook, sheets, force_rebuild=force_rebuild)
            if isinstance(result, dict) and result.get("error"):
                err = str(result["error"]).strip()
                # Empty tables are valid in schema-wide indexing; avoid treating as hard failures.
                if err.lower() == "no data to index":
                    status["vector"] = "indexed-empty (0 chunks)"
                else:
                    status["vector"] = f"error: {err}"
            elif isinstance(result, dict) and result.get("message") == "Index already exists":
                status["vector"] = f"already indexed ({result.get('chunks', 0)} chunks)"
            else:
                status["vector"] = f"indexed ({result.get('chunks', 0)} chunks)"
        except Exception as e:
            status["vector"] = f"error: {e}"

    if graph_rag and include_graph:
        try:
            graph_rag.build_graph(workbook, sheets, force_rebuild=force_rebuild)
            stats = graph_rag.get_graph_stats(workbook)
            status["graph"] = f"built ({stats.get('nodes', 0)} nodes)"
        except Exception as e:
            status["graph"] = f"error: {e}"

    return status


async def _run_index_build(
    dataset_id: str,
    sheets: Dict[str, pd.DataFrame],
    signature: str,
    force_rebuild: bool = False,
) -> None:
    try:
        status = await asyncio.to_thread(
            index_workbook,
            dataset_id,
            sheets,
            force_rebuild,
            True,
        )
        vector_status = str(status.get("vector", "")).lower() if isinstance(status, dict) else ""
        graph_status = str(status.get("graph", "")).lower() if isinstance(status, dict) else ""
        has_error = ("error:" in vector_status) or ("error:" in graph_status)
        if has_error:
            print(f"Index build reported errors for {dataset_id}: {status}")
        else:
            indexed_signatures[dataset_id] = signature
    except Exception as e:
        print(f"Index build failed for {dataset_id}: {e}")
    finally:
        indexing_tasks.pop(dataset_id, None)


def schedule_index_build(
    dataset_id: str,
    sheets: Dict[str, pd.DataFrame],
    force_rebuild: bool = False,
) -> None:
    """Build vector/graph index in background and skip unchanged datasets."""
    signature = workbook_signature(sheets)
    if not force_rebuild and indexed_signatures.get(dataset_id) == signature:
        return
    task = indexing_tasks.get(dataset_id)
    if task and not task.done():
        return
    indexing_tasks[dataset_id] = asyncio.create_task(
        _run_index_build(dataset_id, sheets, signature, force_rebuild)
    )


async def ensure_workbook_loaded(
    workbook: str,
    table_name: Optional[str] = None,
    force_refresh: bool = False,
) -> Tuple[Optional[Dict[str, pd.DataFrame]], Optional[JSONResponse], Optional[str]]:
    """Auto-load either workbook bytes from file table or rows from SQL table."""
    wb_name = normalize_workbook_name(workbook)
    source_table = normalize_table_name(table_name)
    key = dataset_key(source_table, wb_name)
    if not wb_name:
        return None, JSONResponse({"error": "Workbook not provided"}, status_code=400), None

    if not is_valid_identifier(source_table):
        return None, JSONResponse({"error": "Invalid table_name"}, status_code=400), None

    rel_key_hint = dataset_key(wb_name, wb_name)
    if not force_refresh and key in workbooks:
        touch_dataset_access(key)
        schedule_index_build(key, workbooks[key])
        return workbooks[key], None, key
    if not force_refresh and rel_key_hint in workbooks:
        touch_dataset_access(rel_key_hint)
        schedule_index_build(rel_key_hint, workbooks[rel_key_hint])
        return workbooks[rel_key_hint], None, rel_key_hint

    # Mode 1: file-table row with workbook bytes
    try:
        record = await get_workbook_record_from_table(wb_name, source_table)
        if record:
            sheets = load_workbook_bytes(wb_name, record["file_data"])
            workbooks[key] = sheets
            touch_dataset_access(key)
            enforce_workbook_memory_limit(protected=[key])
            schedule_index_build(key, sheets)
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
    touch_dataset_access(rel_key)
    enforce_workbook_memory_limit(protected=[rel_key])
    schedule_index_build(rel_key, sheets)
    return workbooks[rel_key], None, rel_key


async def ensure_all_schema_datasets_loaded(force_refresh: bool = False) -> List[str]:
    """Load all schema tables lazily and return dataset ids."""
    dataset_ids: List[str] = []
    try:
        table_names = await list_schema_tables()
    except Exception as e:
        print(f"Schema table listing failed: {e}")
        return dataset_ids

    for table_name in table_names:
        sheets, error, dataset_id = await ensure_workbook_loaded(
            table_name,
            None,
            force_refresh=force_refresh,
        )
        if error or not sheets or not dataset_id:
            continue
        dataset_ids.append(dataset_id)
    return dataset_ids


async def _refresh_global_dataset_cache(force_refresh: bool = False) -> None:
    """Refresh loaded dataset list and reset rank cache."""
    global global_dataset_ids_cache, global_dataset_cache_ts, global_dataset_refresh_task, global_rank_cache
    try:
        dataset_ids = await ensure_all_schema_datasets_loaded(force_refresh=force_refresh)
        global_dataset_ids_cache = dataset_ids
        global_dataset_cache_ts = time.time()
        global_rank_cache.clear()
    finally:
        global_dataset_refresh_task = None


async def get_global_dataset_ids_cached() -> List[str]:
    """Fast dataset list path for chat requests."""
    global global_dataset_refresh_task
    now = time.time()
    age = now - global_dataset_cache_ts
    if global_dataset_ids_cache and age <= GLOBAL_DATASET_REFRESH_SECONDS:
        return global_dataset_ids_cache
    if not global_dataset_ids_cache:
        await _refresh_global_dataset_cache(force_refresh=False)
        return global_dataset_ids_cache
    if not global_dataset_refresh_task or global_dataset_refresh_task.done():
        global_dataset_refresh_task = asyncio.create_task(
            _refresh_global_dataset_cache(force_refresh=False)
        )
    return global_dataset_ids_cache


def should_use_graph_rag(query: str) -> bool:
    q = normalize_text(query)
    if not q:
        return False
    if re.search(r"\b(id|value|count|sum|mean|average|min|max|column|columns|schema)\b", q):
        return False
    return bool(re.search(r"\b(relationship|related|relation|connect|path|link|dependency)\b", q))


def _extract_relative_threshold(query: str) -> Optional[Tuple[str, float]]:
    """Parse natural-language numeric thresholds (e.g., below 30, above 0.5)."""
    q = normalize_text(query)
    patterns = [
        (r"\b(below|under|less than|lower than)\s+(-?\d+(?:\.\d+)?)\b", "<"),
        (r"\b(at most|up to|no more than)\s+(-?\d+(?:\.\d+)?)\b", "<="),
        (r"\b(above|over|greater than|more than|higher than)\s+(-?\d+(?:\.\d+)?)\b", ">"),
        (r"\b(at least|no less than|minimum of)\s+(-?\d+(?:\.\d+)?)\b", ">="),
    ]
    for pattern, op in patterns:
        m = re.search(pattern, q)
        if not m:
            continue
        try:
            return op, float(m.group(2))
        except Exception:
            continue
    return None


def _select_preview_columns(
    df: pd.DataFrame,
    target_col: str,
    max_cols: int = 6,
    query: str = "",
) -> List[str]:
    """Prioritize target + query-relevant business fields for readable evidence rows."""
    cols = [str(c) for c in df.columns]
    if not cols:
        return []

    preferred_tokens = ("study", "trial", "name", "title", "arm", "treatment", "outcome", "phase", "sponsor", "condition")
    technical_id_tokens = ("run_id", "batch_id", "document_id", "manual_upload_id", "chunk", "row")
    query_terms = [t for t in normalize_text(query).split() if len(t) > 2]

    scored: List[Tuple[float, str]] = []
    for c in cols:
        low = c.lower()
        score = 0.0
        if c == target_col:
            score += 200.0
        if any(tok in low for tok in preferred_tokens):
            score += 18.0
        if any(tok in low for tok in technical_id_tokens):
            score -= 20.0
        overlap = sum(1 for term in query_terms if term in low)
        score += overlap * 12.0
        if low.endswith("_id"):
            score += 4.0
        scored.append((score, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    ordered = [c for _, c in scored[: max_cols + 2]]
    if target_col in cols and target_col not in ordered:
        ordered.insert(0, target_col)

    seen = set()
    result: List[str] = []
    for c in ordered:
        if c in seen:
            continue
        seen.add(c)
        result.append(c)
        if len(result) >= max_cols:
            break
    return result


def _extract_list_target_token(query: str) -> str:
    """Best-effort noun target for list/show/which queries."""
    q = normalize_text(query)
    patterns = [
        r"\blist\s+(?:all\s+)?(?:the\s+)?([a-z_]+)\b",
        r"\bshow\s+(?:all\s+)?(?:the\s+)?([a-z_]+)\b",
        r"\bwhich\s+([a-z_]+)\b",
    ]
    for pattern in patterns:
        m = re.search(pattern, q)
        if not m:
            continue
        token = normalize_key(m.group(1))
        if token and token not in {"all", "the", "matching", "results", "records", "entries", "rows", "data"}:
            if token.endswith("s") and len(token) > 3:
                token = token[:-1]
            return token
    return ""


def _extract_identifier_lookup(query: str) -> Optional[Tuple[str, str]]:
    """Extract explicit identifier lookup (e.g., ref id 12345, study_id=ABC-7)."""
    q = normalize_text(query)
    patterns = [
        r"\b(ref[\s_]*id|study[\s_]*id|record[\s_]*id|trial[\s_]*id|nct[\s_]*id|id)\b\s*(?:[:=#]|is|=)?\s*([a-z0-9_\-]{2,})\b",
        r"\bfor\s+(ref[\s_]*id|study[\s_]*id|record[\s_]*id|trial[\s_]*id|nct[\s_]*id|id)\s*([a-z0-9_\-]{2,})\b",
    ]
    for pattern in patterns:
        m = re.search(pattern, q, flags=re.IGNORECASE)
        if not m:
            continue
        key = normalize_key(m.group(1))
        value = (m.group(2) or "").strip().strip("?.!,;")
        if key and value:
            return key, value
    return None


def _is_metric_like_column(col_name: str) -> bool:
    low = str(col_name or "").lower()
    metric_tokens = ("value", "score", "count", "number", "rate", "percent", "pct", "amount", "mean", "average")
    return any(tok in low for tok in metric_tokens)


def _choose_list_display_column(df: pd.DataFrame, fallback_col: str, list_target: str) -> str:
    """Pick an entity-style display column for list queries."""
    cols = [str(c) for c in df.columns]
    if not cols:
        return fallback_col
    if not list_target and not _is_metric_like_column(fallback_col):
        return fallback_col

    descriptor_tokens = ("name", "title", "label", "acronym", "trial", "study", "sponsor", "type", "category", "arm", "treatment")
    candidates: List[Tuple[float, str]] = []
    for c in cols:
        low = c.lower()
        score = 0.0
        if c == fallback_col:
            score += 1.0
        if list_target and list_target in normalize_key(low):
            score += 3.0
        if any(tok in low for tok in descriptor_tokens):
            score += 2.0
        if low.endswith("_id"):
            score += 0.3
        if _is_metric_like_column(low):
            score -= 2.0
        try:
            series = df[c]
            alpha_ratio = float(series.astype(str).str.contains(r"[A-Za-z]", regex=True, na=False).mean())
            score += alpha_ratio
        except Exception:
            pass
        candidates.append((score, c))

    candidates.sort(key=lambda x: x[0], reverse=True)
    best = candidates[0][1] if candidates else fallback_col
    return best or fallback_col


def _build_exact_global_evidence(ranked_ids: List[str], query: str) -> List[str]:
    """Build deterministic column/row evidence across top-ranked datasets."""
    lines: List[str] = []
    threshold = _extract_relative_threshold(query)
    query_norm = normalize_text(query)
    identifier_lookup = _extract_identifier_lookup(query_norm)
    list_like_query = bool(
        re.search(r"\b(list|show|top|unique|distinct|distribution|breakdown|values?)\b", query_norm)
    )
    list_target = _extract_list_target_token(query_norm)
    entity_terms = [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9_\-]{3,}", str(query or ""))
        if ("-" in t or any(ch.isdigit() for ch in t))
    ][:8]
    stop_words = {
        "list", "show", "give", "provide", "about", "with", "that", "this", "from", "across",
        "all", "the", "has", "have", "for", "data", "dataset", "table", "file", "value", "values",
    }
    query_tokens = [t for t in normalize_text(query).split() if len(t) >= 4 and t not in stop_words]
    query_token_set = set(query_tokens)

    def score_column_for_threshold(df: pd.DataFrame, col_name: str) -> float:
        col_norm = normalize_text(col_name)
        col_words = set(col_norm.split())
        if not col_words:
            return 0.0
        try:
            numeric_ratio = float(pd.to_numeric(df[col_name], errors="coerce").notna().mean())
        except Exception:
            numeric_ratio = 0.0
        if numeric_ratio <= 0.0:
            return 0.0
        overlap = len([w for w in query_token_set if w in col_words or w in col_norm])
        # Generic scoring: lexical overlap + numeric readiness.
        return (overlap * 2.0) + (numeric_ratio * 2.0)

    if identifier_lookup:
        id_key, id_value = identifier_lookup
        id_value_low = id_value.lower()
        requested_ref = re.sub(
            r"\b(ref[\s_]*id|study[\s_]*id|record[\s_]*id|trial[\s_]*id|nct[\s_]*id|id)\b\s*(?:[:=#]|is|=)?\s*"
            + re.escape(id_value_low),
            " ",
            query_norm,
            flags=re.IGNORECASE,
        )
        requested_ref = re.sub(
            r"\b(what|is|are|show|tell|give|me|for|of|in|with|where|details?|record|row|the)\b",
            " ",
            requested_ref,
        )
        requested_ref = re.sub(r"[^a-z0-9_ ]+", " ", requested_ref)
        requested_ref = re.sub(r"\s+", " ", requested_ref).strip()

        for ds in ranked_ids[:GLOBAL_EXACT_MAX_DATASETS]:
            sheets = workbooks.get(ds) or {}
            if not sheets:
                continue
            touch_dataset_access(ds)

            for sheet_name, df in sheets.items():
                if df is None or df.empty:
                    continue

                id_like_cols = [
                    str(c)
                    for c in df.columns
                    if any(tok in normalize_key(str(c)) for tok in ("id", "identifier", "ref", "study", "record", "trial", "nct", "code", "key", "number"))
                ]
                preferred_col = best_id_column(df, normalize_key)
                if preferred_col and preferred_col in df.columns and preferred_col not in id_like_cols:
                    id_like_cols.insert(0, preferred_col)
                if not id_like_cols:
                    continue

                ranked_cols: List[Tuple[float, str]] = []
                for col in id_like_cols:
                    col_key = normalize_key(col)
                    score = 0.0
                    if id_key and id_key in col_key:
                        score += 5.0
                    if col_key in {"id", "recordid", "studyid", "refid", "trialid", "nctid"}:
                        score += 2.5
                    if col_key.endswith("id"):
                        score += 1.0
                    ranked_cols.append((score, col))
                ranked_cols.sort(key=lambda x: x[0], reverse=True)

                matched_rows = pd.DataFrame()
                matched_id_col = ""
                for _, id_col in ranked_cols[:8]:
                    try:
                        text_mask = df[id_col].astype(str).str.strip().str.lower() == id_value_low
                    except Exception:
                        text_mask = pd.Series([False] * len(df), index=df.index)

                    numeric_mask = pd.Series([False] * len(df), index=df.index)
                    if re.fullmatch(r"-?\d+(?:\.\d+)?", id_value):
                        try:
                            numeric_mask = pd.to_numeric(df[id_col], errors="coerce") == float(id_value)
                        except Exception:
                            numeric_mask = pd.Series([False] * len(df), index=df.index)

                    mask = text_mask | numeric_mask
                    if bool(mask.any()):
                        matched_rows = df[mask].head(GLOBAL_EXACT_SAMPLE_ROWS)
                        matched_id_col = id_col
                        break

                if matched_rows.empty:
                    continue

                display_col = matched_id_col
                if requested_ref:
                    col_match = best_matching_column(requested_ref, {sheet_name: df}, sheet_name)
                    if col_match:
                        _, display_col = col_match

                lines.append(
                    f"[dataset={ds}] exact match {sheet_name}.{matched_id_col} = {id_value} -> {len(matched_rows)} rows"
                )
                preview_cols = _select_preview_columns(df, display_col, query=query)
                if matched_id_col not in preview_cols:
                    preview_cols.insert(0, matched_id_col)
                    preview_cols = preview_cols[:6]
                for _, row in matched_rows.iterrows():
                    rendered: List[str] = []
                    for c in preview_cols:
                        val = normalize_cell_text(row.get(c))
                        if val:
                            rendered.append(f"{c}: {val}")
                    if rendered:
                        lines.append(" | ".join(rendered))
                if lines:
                    return lines[:GLOBAL_EXACT_MAX_LINES]

        return [f"No exact row found for {id_key} = {id_value} in the indexed datasets."]

    for ds in ranked_ids[:GLOBAL_EXACT_MAX_DATASETS]:
        sheets = workbooks.get(ds) or {}
        if not sheets:
            continue
        touch_dataset_access(ds)
        candidates: List[Tuple[float, str, str]] = []
        if threshold:
            for sheet_name, df in sheets.items():
                if df is None or df.empty:
                    continue
                for col in df.columns:
                    col_name = str(col)
                    score = score_column_for_threshold(df, col_name)
                    if score > 0:
                        candidates.append((score, sheet_name, col_name))
            candidates.sort(key=lambda x: x[0], reverse=True)
            candidates = candidates[:3]
        else:
            col_match = best_matching_column(query, sheets)
            if col_match:
                candidates = [(1.0, col_match[0], col_match[1])]
            elif list_like_query and list_target:
                for sheet_name, df in sheets.items():
                    if df is None or df.empty:
                        continue
                    for col in list(df.columns)[:80]:
                        col_name = str(col)
                        key = normalize_key(col_name)
                        if list_target in key:
                            candidates.append((1.2, sheet_name, col_name))
            if entity_terms:
                for sheet_name, df in sheets.items():
                    if df is None or df.empty:
                        continue
                    for col in list(df.columns)[:60]:
                        col_name = str(col)
                        try:
                            text_series = df[col_name].astype(str).str.lower()
                            hit_count = 0
                            for term in entity_terms[:4]:
                                hit_count += int(text_series.str.contains(re.escape(term), na=False).sum())
                            if hit_count > 0:
                                candidates.append((0.7 + min(2.0, hit_count / 10.0), sheet_name, col_name))
                        except Exception:
                            continue
                if candidates:
                    candidates.sort(key=lambda x: x[0], reverse=True)
                    candidates = candidates[:4]

        for _, sheet_name, col_name in candidates:
            df = sheets.get(sheet_name)
            if df is None or df.empty or col_name not in df.columns:
                continue

            display_col = col_name
            if list_like_query:
                display_col = _choose_list_display_column(df, col_name, list_target)

            if threshold:
                op, value = threshold
                try:
                    mask = apply_condition(df, col_name, op, str(value))
                    matched = df[mask].head(GLOBAL_EXACT_SAMPLE_ROWS)
                except Exception:
                    matched = pd.DataFrame()
                if not matched.empty:
                    lines.append(
                        f"[dataset={ds}] filter {sheet_name}.{col_name} ({op} {value:g}) -> {int(mask.sum())} rows"
                    )
                    preview_cols = _select_preview_columns(df, display_col, query=query)
                    for _, row in matched.iterrows():
                        rendered: List[str] = []
                        for c in preview_cols:
                            val = normalize_cell_text(row.get(c))
                            if val:
                                rendered.append(f"{c}: {val}")
                        if rendered:
                            lines.append(" | ".join(rendered))
                    if len(lines) >= GLOBAL_EXACT_MAX_LINES:
                        break
                    continue

            # Text-match fallback for condition-free evidence queries.
            try:
                mask = pd.Series(False, index=df.index)
                search_terms = list(dict.fromkeys(query_tokens[:6] + entity_terms[:4]))
                if list_like_query and list_target:
                    generic_list_terms = {"trial", "trials", "study", "studies", "sponsor", "sponsors", list_target}
                    active_terms = [t for t in search_terms if t not in generic_list_terms]
                else:
                    active_terms = search_terms

                if list_like_query and not active_terms:
                    # No explicit filter term (e.g. "list all sponsors"): return representative rows.
                    mask = pd.Series(True, index=df.index)
                else:
                    search_cols: List[str] = [col_name, display_col]
                    descriptor_cols = [
                        str(c) for c in df.columns
                        if any(tok in str(c).lower() for tok in ("type", "category", "name", "title", "acronym", "sponsor", "study", "trial", "arm", "treatment", "outcome"))
                    ]
                    search_cols.extend(descriptor_cols[:10])
                    seen_cols = set()
                    compact_cols: List[str] = []
                    for c in search_cols:
                        if c in seen_cols or c not in df.columns:
                            continue
                        seen_cols.add(c)
                        compact_cols.append(c)
                    for sc in compact_cols:
                        series = df[sc].astype(str).str.lower()
                        for tok in active_terms:
                            mask = mask | series.str.contains(re.escape(tok), na=False)

                sample_rows = max(GLOBAL_EXACT_SAMPLE_ROWS, 12 if list_like_query else GLOBAL_EXACT_SAMPLE_ROWS)
                matched_text = df[mask].head(sample_rows) if mask.any() else pd.DataFrame()
            except Exception:
                matched_text = pd.DataFrame()

            if not matched_text.empty:
                lines.append(
                    f"[dataset={ds}] matches in {sheet_name}.{display_col} -> {int(mask.sum())} rows"
                )
                preview_cols = _select_preview_columns(df, display_col, query=query)
                for _, row in matched_text.iterrows():
                    rendered: List[str] = []
                    for c in preview_cols:
                        val = normalize_cell_text(row.get(c))
                        if val:
                            rendered.append(f"{c}: {val}")
                    if rendered:
                        lines.append(" | ".join(rendered))
                if len(lines) >= GLOBAL_EXACT_MAX_LINES:
                    break
                continue

            if entity_terms and not list_like_query:
                # For entity lookups, avoid noisy global top-values dumps.
                continue

            if list_like_query and _is_metric_like_column(display_col):
                # Avoid emitting metric-only top values when user asked for list entities.
                continue
            value_counts = normalized_non_empty_text_series(df[display_col]).value_counts().head(GLOBAL_EXACT_TOP_VALUES)
            if not value_counts.empty:
                rendered = ", ".join(f"{idx} ({count})" for idx, count in value_counts.items())
                lines.append(f"[dataset={ds}] top values in {sheet_name}.{display_col}: {rendered}")
                if len(lines) >= GLOBAL_EXACT_MAX_LINES:
                    break

        if len(lines) >= GLOBAL_EXACT_MAX_LINES:
            break

    return lines[:GLOBAL_EXACT_MAX_LINES]


def rank_datasets_for_query(dataset_ids: List[str], query: str, max_datasets: int = GLOBAL_QUERY_DATASETS) -> List[str]:
    """Rank datasets using quick vector score + schema hints, memoized by query."""
    if not dataset_ids:
        return []

    query_key = normalize_text(query)
    rank_key = f"{query_key}|{','.join(sorted(dataset_ids))}|{max_datasets}"
    now = time.time()
    cached = global_rank_cache.get(rank_key)
    if cached and (now - cached[0] <= GLOBAL_RANK_CACHE_TTL_SECONDS):
        return cached[1]

    candidate_ids = dataset_ids[:GLOBAL_RANK_SCAN_LIMIT]
    query_terms = [t for t in query_key.split() if len(t) > 2]
    hinted = [
        ds for ds in dataset_ids
        if any(t in normalize_text(ds) for t in query_terms)
           or (workbooks.get(ds) and query_mentions_schema(query, workbooks.get(ds) or {}))
    ]
    for ds in hinted:
        if ds not in candidate_ids:
            candidate_ids.append(ds)

    query_embedding = None
    if vector_store:
        try:
            query_embedding = vector_store.encode_query(query)
        except Exception:
            query_embedding = None

    ranked: List[Tuple[float, str]] = []
    for ds in candidate_ids:
        score = 0.0
        if vector_store:
            try:
                hits = vector_store.hybrid_search(ds, query, top_k=1, query_embedding=query_embedding)
                if hits:
                    score = max(score, float(hits[0].get("score", 0.0)))
            except Exception:
                pass
        sheets = workbooks.get(ds) or {}
        if sheets and query_mentions_schema(query, sheets):
            score += 0.15
        ranked.append((score, ds))

    ranked.sort(key=lambda x: x[0], reverse=True)
    top = [ds for _, ds in ranked[:max_datasets]]
    result = top if top else candidate_ids[:max_datasets]
    global_rank_cache[rank_key] = (now, result)
    if len(global_rank_cache) > 500:
        oldest = min(global_rank_cache.items(), key=lambda kv: kv[1][0])[0]
        del global_rank_cache[oldest]
    return result


def build_global_context(dataset_ids: List[str], query: str) -> Tuple[str, str]:
    """Build compact multi-dataset context from top ranked datasets only."""
    ctx: List[str] = []
    methods: List[str] = []
    ranked_ids = rank_datasets_for_query(dataset_ids, query, max_datasets=GLOBAL_QUERY_DATASETS)
    entities: List[str] = []
    use_graph = should_use_graph_rag(query)
    query_embedding = None
    if vector_store:
        try:
            query_embedding = vector_store.encode_query(query)
        except Exception:
            query_embedding = None

    # Step 2: extract entities from query
    if graph_rag and use_graph:
        try:
            entities = graph_rag.extract_query_entities(query)
        except Exception:
            entities = []
    else:
        entities = [t for t in re.findall(r"[A-Za-z0-9_\-]{3,}", query) if any(ch.isalpha() for ch in t)][:6]

    if entities:
        methods.append("EntityExtract")

    # Generic structured evidence for condition/filter style questions.
    condition_like = bool(
        _extract_relative_threshold(query)
        or parse_condition(query)
        or re.search(
            r"\b(where|contains|equals|equal to|between|above|below|under|over|less than|greater than|at least|at most)\b",
            normalize_text(query),
        )
    )
    if condition_like:
        exact_lines = _build_exact_global_evidence(ranked_ids, query)
        if exact_lines:
            methods.append("GlobalStructuredEvidence")
            ctx.append("--- Structured row evidence ---")
            ctx.extend(exact_lines)

    # Step 3: graph traversal from extracted entities
    if graph_rag and use_graph:
        graph_hits: List[Dict[str, Any]] = []
        for ds in ranked_ids[:GLOBAL_GRAPH_DATASETS]:
            touch_dataset_access(ds)
            try:
                if ds not in graph_rag.graphs:
                    ds_sheets = workbooks.get(ds)
                    if ds_sheets:
                        graph_rag.build_graph(ds, ds_sheets)
                hits = graph_rag.retrieve_with_traversal(
                    ds,
                    query,
                    entities=entities,
                    top_k=max(3, GRAPH_TOP_K * 2),
                    max_hops=GRAPH_TRAVERSAL_HOPS,
                )
                for h in hits:
                    item = dict(h)
                    item["dataset_id"] = ds
                    graph_hits.append(item)
            except Exception:
                continue
        if graph_hits:
            methods.append("GlobalGraphTraversal")
            graph_hits.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
            if entities:
                methods.append("GraphEntityTraversal")
                ctx.append(f"--- Graph entity traversal ({', '.join(entities[:6])}) ---")
            else:
                ctx.append("--- Cross-table graph links ---")
            for hit in graph_hits[: max(3, GRAPH_TOP_K * 2)]:
                name = str(hit.get("name", ""))[:120]
                col = hit.get("column", "")
                ds = hit.get("dataset_id", "")
                score = float(hit.get("score", 0.0))
                label = f"{col}: {name}" if col else name
                ctx.append(f"[dataset={ds} score={score:.2f}] {label}")

    # Step 4: FAISS retrieval (question + key entities)
    if vector_store:
        vector_hits: List[Dict[str, Any]] = []
        for ds in ranked_ids:
            touch_dataset_access(ds)
            try:
                hits = vector_store.hybrid_search(
                    ds,
                    query,
                    top_k=VECTOR_TOP_K,
                    query_embedding=query_embedding,
                )
            except Exception:
                hits = []
            # Entity-expanded retrieval improves acronym/code recall (e.g., ACR50).
            for ent in entities[:4]:
                try:
                    ent_hits = vector_store.hybrid_search(ds, ent, top_k=1)
                    if ent_hits:
                        hits.extend(ent_hits)
                except Exception:
                    continue
            for h in hits:
                entry = dict(h)
                entry["dataset_id"] = ds
                vector_hits.append(entry)
        # De-duplicate by dataset+text and add lexical bonus for entity overlap.
        dedup: Dict[str, Dict[str, Any]] = {}
        for h in vector_hits:
            ds = str(h.get("dataset_id", ""))
            text = str(h.get("text", ""))
            key = f"{ds}|{hashlib.md5(text.encode('utf-8', errors='ignore')).hexdigest()[:12]}"
            prev = dedup.get(key)
            if (prev is None) or (float(h.get("score", 0.0)) > float(prev.get("score", 0.0))):
                dedup[key] = h
        scored_hits: List[Dict[str, Any]] = []
        for h in dedup.values():
            text_low = str(h.get("text", "")).lower()
            base = float(h.get("score", 0.0))
            overlap = sum(1 for e in entities[:6] if e and e in text_low)
            h["rank_score"] = base + (0.08 * overlap)
            scored_hits.append(h)
        scored_hits.sort(key=lambda x: float(x.get("rank_score", 0.0)), reverse=True)
        vector_hits = scored_hits[: max(8, VECTOR_TOP_K * 3)]
        if vector_hits:
            methods.append("GlobalVector")
            ctx.append("--- Global semantic matches ---")
            for hit in vector_hits:
                score = float(hit.get("score", 0.0))
                ds = hit.get("dataset_id", "")
                text = compact_vector_hit_text(hit, query, VECTOR_SNIPPET_CHARS)
                ctx.append(f"[dataset={ds} score={score:.2f}] {text}")

    if not methods:
        methods.append("NoRelevantRetrieval")

    # Step 5+6: merged relevant graph+vector context for LLM
    return "\n".join(ctx), " + ".join(dict.fromkeys(methods))


async def _run_full_reindex(force_rebuild: bool = True) -> None:
    global reindex_state
    reindex_state = {"running": True, "completed": False, "processed": 0, "total": 0, "errors": []}
    try:
        dataset_ids = await ensure_all_schema_datasets_loaded(force_refresh=True)
        reindex_state["total"] = len(dataset_ids)
        for ds in dataset_ids:
            sheets = workbooks.get(ds) or {}
            if not sheets:
                continue
            try:
                await asyncio.to_thread(index_workbook, ds, sheets, force_rebuild, True)
                indexed_signatures[ds] = workbook_signature(sheets)
            except Exception as e:
                reindex_state["errors"].append(f"{ds}: {e}")
            finally:
                reindex_state["processed"] += 1
    finally:
        reindex_state["running"] = False
        reindex_state["completed"] = True


async def startup_schema_warmup() -> None:
    """Non-blocking startup warmup for all schema datasets."""
    try:
        await _refresh_global_dataset_cache(force_refresh=True)
        for ds in list(global_dataset_ids_cache):
            sheets = workbooks.get(ds)
            if sheets:
                schedule_index_build(ds, sheets)
        print(f"✓ Startup warmup: loaded={len(global_dataset_ids_cache)}")
    except Exception as e:
        print(f"✗ Startup warmup failed: {e}")


async def schema_change_watcher() -> None:
    """Periodically refresh schema datasets and auto-index only changed ones."""
    while True:
        try:
            await asyncio.sleep(max(15, AUTO_SCHEMA_WATCH_SECONDS))
            await _refresh_global_dataset_cache(force_refresh=True)
            for ds in list(global_dataset_ids_cache):
                sheets = workbooks.get(ds)
                if sheets:
                    schedule_index_build(ds, sheets)
        except asyncio.CancelledError:
            break
        except Exception as e:
            print(f"Schema watcher error: {e}")


async def remember_turn(workbook: str, user_query: str, assistant_answer: str) -> None:
    """Persist dialogue turn for context in follow-up questions."""
    await save_turn(workbook, user_query, assistant_answer)


# ===============================================================================
# API ENDPOINTS
# ===============================================================================
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/api/workbooks")
async def list_workbooks(table_name: Optional[str] = None):
    """List data sources. Without table_name, return schema tables."""
    global global_dataset_refresh_task
    try:
        if table_name and table_name.strip():
            names = await list_workbook_names_db(table_name)
            source = normalize_table_name(table_name)
        else:
            names = await list_schema_tables()
            source = DB_SCHEMA
            if not global_dataset_ids_cache and not global_dataset_refresh_task:
                # Do not block response; warm cache in background.
                global_dataset_refresh_task = asyncio.create_task(_refresh_global_dataset_cache())
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"table_name": source, "workbooks": names}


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

    schedule_index_build(dataset_id, sheets)
    is_indexing = dataset_id in indexing_tasks and not indexing_tasks[dataset_id].done()
    signature = workbook_signature(sheets)
    already_indexed = indexed_signatures.get(dataset_id) == signature
    history = await get_recent_history(dataset_id, limit=MAX_HISTORY * 4)

    return {
        "message": "Loaded and indexed",
        "workbook": wb_name,
        "table_name": source_table,
        "dataset_id": dataset_id,
        "sheets": list(sheets.keys()),
        "total_rows": sum(len(df) for df in sheets.values()),
        "vector_index": "indexing in background" if is_indexing else ("ready" if already_indexed else "scheduled"),
        "graph_index": "indexing in background" if is_indexing else ("ready" if already_indexed else "scheduled"),
        "history": history,
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    """Global chat endpoint over all indexed schema datasets."""
    dataset_id = "__global__"
    started_at = time.perf_counter()

    query = request.message.strip()
    if not query:
        return {"response": "Please enter a question.", "source": "Validation"}

    route_steps: List[str] = []
    history = await get_recent_history(dataset_id, limit=MAX_HISTORY * 4)
    effective_query, followup_anchor = resolve_followup_query(query, history)
    semantic_query = apply_query_synonyms(effective_query)
    routing_query = semantic_query
    mode = "global_rag_pipeline_v4"
    route_steps.append("pipeline:global_graph+vector")
    if followup_anchor:
        route_steps.append(f"followup:anchored:{followup_anchor}")
    signature = "global"
    cache_id = cache_key(dataset_id, semantic_query, mode, signature)
    if cache_id in cache:
        route_steps.append("cache:hit")
        log_route_decision(dataset_id, query, route_steps)
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        return {
            "response": cache[cache_id],
            "source": "Cached",
            "confidence": 0.72,
            "evidence": [],
            "latency_ms": latency_ms,
            "query_used": semantic_query,
        }

    route_steps.append("scope:global")
    dataset_ids = await get_global_dataset_ids_cached()
    if not dataset_ids:
        return {"response": "No datasets are available to query.", "source": "GlobalRAG"}

    scope_sheets = build_scope_sheets_index(dataset_ids)
    semantic_query, rewritten = await maybe_rewrite_query(semantic_query, dataset_id, scope_sheets)
    if rewritten:
        route_steps.append("query:rewritten")
        cache_id = cache_key(dataset_id, semantic_query, mode, signature)
        if cache_id in cache:
            route_steps.append("cache:hit:rewritten")
            log_route_decision(dataset_id, query, route_steps)
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            return {
                "response": cache[cache_id],
                "source": "Cached",
                "confidence": 0.72,
                "evidence": [],
                "latency_ms": latency_ms,
                "query_used": semantic_query,
            }

    if should_return_data_scope_guidance(semantic_query, scope_sheets):
        answer = build_data_scope_guidance_response(query, dataset_ids, scope_sheets)
        set_cache(cache_id, answer)
        await remember_turn(dataset_id, query, answer)
        route_steps.append("fallback:data_scope_guidance")
        log_route_decision(dataset_id, query, route_steps)
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        return {
            "response": answer,
            "source": "Guidance (Data Scope)",
            "confidence": 0.85,
            "evidence": [],
            "latency_ms": latency_ms,
            "query_used": semantic_query,
        }

    exact_intent = should_use_global_deterministic_fastpath(routing_query)
    fast_exact_lines: List[str] = []
    if exact_intent:
        ranked_for_exact = rank_datasets_for_query(
            dataset_ids,
            semantic_query,
            max_datasets=min(4, GLOBAL_QUERY_DATASETS),
        )
        fast_exact_lines = _build_exact_global_evidence(ranked_for_exact, semantic_query)
    if fast_exact_lines and exact_intent and not wants_explanation(semantic_query):
        answer_context = "\n".join(fast_exact_lines[:GLOBAL_EXACT_MAX_LINES])
        answer = context_to_fast_answer(answer_context, query=effective_query, max_lines=10)
        if not clean(answer):
            answer = answer_context
        evidence = parse_evidence_lines(answer_context)
        confidence = compute_confidence(
            methods="GlobalStructuredEvidence+Deterministic",
            deterministic_method="GlobalStructuredEvidence",
            evidence=evidence,
            answer_text=answer,
        )
        set_cache(cache_id, answer)
        await remember_turn(dataset_id, query, answer)
        route_steps.append("fastpath:deterministic_global")
        log_route_decision(dataset_id, query, route_steps)
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        return {
            "response": answer,
            "source": "Deterministic Global Evidence",
            "confidence": confidence,
            "evidence": evidence,
            "latency_ms": latency_ms,
            "query_used": semantic_query,
        }

    methods = "NoRelevantRetrieval"
    context = "\n".join(fast_exact_lines) if (fast_exact_lines and exact_intent) else ""
    context_query = semantic_query if exact_intent else routing_query
    try:
        context, methods = await asyncio.wait_for(
            asyncio.to_thread(build_global_context, dataset_ids, context_query),
            timeout=max(0.5, GLOBAL_CONTEXT_TIMEOUT_SECONDS),
        )
    except asyncio.TimeoutError:
        route_steps.append("context:timeout_fallback")
        if not context and fast_exact_lines:
            context = "\n".join(fast_exact_lines)
            methods = "GlobalStructuredEvidence"

    if not clean(context):
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        return {
            "response": "I could not find relevant graph/vector evidence for this question. Please add a key term, entity, ID, or column hint.",
            "source": "GlobalRAG-NoEvidence",
            "confidence": 0.12,
            "evidence": [],
            "latency_ms": latency_ms,
            "query_used": semantic_query,
        }

    route_steps.append(f"context:{methods}")
    llm_timed_out = False
    answer = ""

    elapsed = time.perf_counter() - started_at
    remaining_budget = CHAT_MAX_LATENCY_SECONDS - elapsed
    semantic_info_query = bool(
        re.search(r"\b(info|information|about|overview|summary|explain|describe)\b", normalize_text(effective_query))
    )
    base_timeout = CHAT_LLM_TIMEOUT_SECONDS
    if semantic_info_query:
        base_timeout = min(CHAT_MAX_LATENCY_SECONDS - 0.1, max(base_timeout, 4.5))
    llm_timeout = min(base_timeout, max(0.0, remaining_budget - 0.15))

    if llm_timeout >= 0.8:
        try:
            answer = await asyncio.wait_for(
                ask_llm(context, effective_query, dataset_id),
                timeout=llm_timeout,
            )
            route_steps.append("llm:global_data")
        except asyncio.TimeoutError:
            llm_timed_out = True
            route_steps.append("llm:timeout")

    if llm_timed_out or not clean(answer):
        answer = context_to_fast_answer(context, query=effective_query, max_lines=12)
        if not clean(answer):
            answer = "I could not generate a response within the latency budget. Please retry with a more specific question."
        route_steps.append("fallback:context_fast_answer")

    answer = polish_answer(answer, query)
    if not clean(answer):
        answer = "I could not generate a text response for this request. Please retry."

    evidence = parse_evidence_lines(context)
    confidence = compute_confidence(
        methods=methods,
        evidence=evidence,
        llm_timeout=llm_timed_out,
        answer_text=answer,
    )
    set_cache(cache_id, answer)
    await remember_turn(dataset_id, query, answer)
    log_route_decision(dataset_id, query, route_steps)
    latency_ms = int((time.perf_counter() - started_at) * 1000)
    return {
        "response": answer,
        "source": f"AI ({llm_source_label()}) + {methods}",
        "confidence": confidence,
        "evidence": evidence,
        "latency_ms": latency_ms,
        "query_used": semantic_query,
    }


@app.post("/chat/local")
async def chat_local(request: ChatRequest):
    """Local mode: deterministic data answering and lightweight retrieval."""
    started_at = time.perf_counter()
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

    history = await get_recent_history(dataset_id, limit=MAX_HISTORY * 4)
    effective_query, _ = resolve_followup_query(query, history)
    effective_query, rewritten = await maybe_rewrite_query(effective_query, dataset_id, sheets)

    if should_return_data_scope_guidance(effective_query, sheets):
        guidance = build_data_scope_guidance_response(query, [dataset_id], sheets)
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        return {
            "response": guidance,
            "source": "Local (Data Scope Guidance)",
            "confidence": 0.85,
            "evidence": [],
            "latency_ms": latency_ms,
            "query_used": effective_query,
        }

    deterministic_answer, deterministic_method = deterministic_data_answer(sheets, effective_query)
    if deterministic_answer:
        evidence = parse_evidence_lines(deterministic_answer)
        confidence = compute_confidence(
            methods=f"Local:{deterministic_method}",
            deterministic_method=deterministic_method,
            evidence=evidence,
            answer_text=deterministic_answer,
        )
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        return {
            "response": deterministic_answer,
            "source": f"Local ({deterministic_method})",
            "confidence": confidence,
            "evidence": evidence,
            "latency_ms": latency_ms,
            "query_used": effective_query,
            "rewritten": bool(rewritten),
        }

    context, methods = build_context(sheets, effective_query, dataset_id)
    if context:
        local_line_limit = 40 if wants_large_output(effective_query) else 12
        answer = context_to_fast_answer(context, query=effective_query, max_lines=local_line_limit)
        if clean(answer):
            evidence = parse_evidence_lines(context)
            confidence = compute_confidence(
                methods=f"Local:{methods}",
                evidence=evidence,
                answer_text=answer,
            )
            latency_ms = int((time.perf_counter() - started_at) * 1000)
            return {
                "response": answer,
                "source": f"Local ({methods})",
                "confidence": confidence,
                "evidence": evidence,
                "latency_ms": latency_ms,
                "query_used": effective_query,
                "rewritten": bool(rewritten),
            }

    latency_ms = int((time.perf_counter() - started_at) * 1000)
    return {
        "response": "No strong local match found. Try AI mode.",
        "source": "Local Search",
        "confidence": 0.2,
        "evidence": [],
        "latency_ms": latency_ms,
        "query_used": effective_query,
        "rewritten": bool(rewritten),
    }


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
        row_count = len(df)
        keys = []
        if row_count > 0:
            for c in cols:
                col_values = normalized_non_empty_text_series(df[c])
                if int(col_values.nunique(dropna=True)) == row_count:
                    keys.append(c)
        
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


@app.post("/api/workbooks/refresh")
async def refresh_workbooks():
    """Refresh schema table cache and trigger background indexing for newly loaded datasets."""
    await _refresh_global_dataset_cache(force_refresh=True)
    for ds in list(global_dataset_ids_cache):
        sheets = workbooks.get(ds)
        if sheets:
            schedule_index_build(ds, sheets)
    return {
        "message": "Schema datasets refreshed",
        "count": len(global_dataset_ids_cache),
        "datasets": global_dataset_ids_cache,
    }


@app.post("/api/reindex/all")
async def reindex_all(force_rebuild: bool = False):
    """Start background reindex for all the datasets which are not indexed."""
    global reindex_task
    if reindex_task and not reindex_task.done():
        return {"message": "Reindex already running", **reindex_state}
    reindex_task = asyncio.create_task(_run_full_reindex(force_rebuild=force_rebuild))
    return {"message": "Reindex started", **reindex_state}


@app.get("/api/reindex/status")
async def reindex_status():
    """Get reindex progress."""
    return dict(reindex_state)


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


@app.delete("/api/history/global")
async def clear_global_history():
    """Clear global AI chat history (cross-dataset mode)."""
    await clear_history_db("__global__")
    cache.clear()
    return {"message": "Global history cleared", "workbook": "__global__"}


@app.post("/api/accuracy/check")
async def accuracy_check(request: AccuracyCheckRequest):
    """Score one predicted answer against expected answer."""
    metrics = score_answer_accuracy(request.expected, request.predicted)
    return {
        "expected": request.expected,
        "predicted": request.predicted,
        "metrics": metrics,
    }


@app.post("/api/accuracy/benchmark")
async def accuracy_benchmark(request: AccuracyBenchmarkRequest):
    """Aggregate lexical accuracy metrics over multiple answer pairs."""
    if not request.items:
        return JSONResponse({"error": "No benchmark items provided"}, status_code=400)

    rows: List[Dict[str, Any]] = []
    sum_precision = 0.0
    sum_recall = 0.0
    sum_f1 = 0.0
    exact_matches = 0
    contains_matches = 0

    for idx, item in enumerate(request.items, start=1):
        metrics = score_answer_accuracy(item.expected, item.predicted)
        rows.append({"index": idx, "metrics": metrics})
        sum_precision += float(metrics.get("token_precision", 0.0))
        sum_recall += float(metrics.get("token_recall", 0.0))
        sum_f1 += float(metrics.get("token_f1", 0.0))
        exact_matches += int(bool(metrics.get("exact_match")))
        contains_matches += int(bool(metrics.get("contains_expected")))

    total = len(request.items)
    return {
        "total": total,
        "exact_match_rate": round(exact_matches / total, 3),
        "contains_expected_rate": round(contains_matches / total, 3),
        "avg_token_precision": round(sum_precision / total, 3),
        "avg_token_recall": round(sum_recall / total, 3),
        "avg_token_f1": round(sum_f1 / total, 3),
        "items": rows,
    }


@app.get("/api/status")
async def get_status():
    """Get system status including active RAG components."""
    return {
        "version": "3.2.0",
        "model": llm_source_label(),
        "llm_provider": LLM_PROVIDER,
        "vector_store": "available" if vector_store else "not available",
        "graph_rag": "available" if graph_rag else "not available",
        "loaded_workbooks": list(workbooks.keys()),
        "cache_size": len(cache),
        "dataset_cache_count": len(global_dataset_ids_cache),
        "indexing_active": len([1 for t in indexing_tasks.values() if not t.done()]),
        "max_loaded_datasets": MAX_LOADED_DATASETS,
        "chat_latency_budget_seconds": CHAT_MAX_LATENCY_SECONDS,
        "llm_timeout_seconds": CHAT_LLM_TIMEOUT_SECONDS,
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
print(f"  LLM provider: {LLM_PROVIDER}")
print(f"  Model: {llm_source_label()}")
print(f"  Vector Store: {'✓' if vector_store else '✗'}")
print(f"  Graph RAG: {'✓' if graph_rag else '✗'}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)



