from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from typing import Optional, Dict, List
import pandas as pd
import os
from difflib import SequenceMatcher
from dotenv import load_dotenv
from graph_rag_utils import GraphRAGManager, format_graph_context
from vector_store import VectorStore, get_vector_store
from huggingface_hub import InferenceClient

load_dotenv()

# ═══════════════════════════════════════════════════════════════
# FASTAPI APP INITIALIZATION
# ═══════════════════════════════════════════════════════════════

app = FastAPI(title="Excel Chatbot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

# Data folder - files are loaded from here (no uploads)
DATA_DIR = Path("../datasets")  # Points to datasets folder
if not DATA_DIR.exists():
    DATA_DIR = Path("datasets")  # Fallback
    DATA_DIR.mkdir(exist_ok=True)

print(f"→ Data folder: {DATA_DIR.absolute()}")

# ═══════════════════════════════════════════════════════════════
# LLM CONFIGURATION - Hugging Face
# ═══════════════════════════════════════════════════════════════

HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-72B-Instruct")  # This model supports chat!

hf_client = None
if HF_TOKEN:
    try:
        hf_client = InferenceClient(token=HF_TOKEN)
        print(f"✓ Hugging Face client initialized with model: {HF_MODEL}")
    except Exception as e:
        print(f"✗ Hugging Face initialization failed: {e}")
else:
    print("✗ No HF_TOKEN found in .env - AI Mode will not work")

loaded_workbooks: Dict[str, Dict[str, pd.DataFrame]] = {}

# Initialize Graph RAG Manager
graph_rag = GraphRAGManager(index_dir="graph_index")

# Initialize Vector Store
try:
    vector_store = get_vector_store()
    print("✓ Vector Store initialized")
except Exception as e:
    vector_store = None
    print(f"✗ Vector Store initialization failed: {e}")

# ═══════════════════════════════════════════════════════════════
# AUTO-INDEX DATASETS ON STARTUP
# ═══════════════════════════════════════════════════════════════

def auto_index_datasets():
    """Auto-index all Excel files in DATA_DIR on startup."""
    if not vector_store:
        print("⚠ Vector store not available, skipping auto-index")
        return
    
    print("\n→ Auto-indexing datasets...")
    indexed = 0
    
    for ext in ['*.xlsx', '*.xls']:
        for filepath in DATA_DIR.glob(ext):
            if filepath.name.startswith('~$'):  # Skip temp files
                continue
            
            workbook_name = filepath.name
            
            # Check if already indexed
            stats = vector_store.get_stats(workbook_name)
            if stats.get("indexed"):
                print(f"  ✓ {workbook_name} already indexed ({stats.get('num_chunks', 0)} chunks)")
                indexed += 1
                continue
            
            # Build index
            try:
                print(f"  → Indexing {workbook_name}...")
                sheets_data = {}
                engine = "xlrd" if filepath.suffix.lower() == ".xls" else "openpyxl"
                xls = pd.ExcelFile(filepath, engine=engine)
                for sheet_name in xls.sheet_names:
                    sheets_data[sheet_name] = pd.read_excel(filepath, sheet_name=sheet_name, engine=engine)
                
                result = vector_store.build_index(workbook_name, sheets_data)
                if "error" not in result:
                    print(f"  ✓ {workbook_name} indexed ({result.get('chunks', 0)} chunks)")
                    indexed += 1
                else:
                    print(f"  ✗ {workbook_name} failed: {result.get('error')}")
            except Exception as e:
                print(f"  ✗ {workbook_name} error: {e}")
    
    print(f"→ Auto-indexing complete: {indexed} files indexed\n")

# Run auto-index on startup
auto_index_datasets()

# ═══════════════════════════════════════════════════════════════
# CONVERSATION HISTORY (for follow-up questions)
# ═══════════════════════════════════════════════════════════════

# Store conversation history per workbook (in-memory)
# Format: {workbook_name: [{"role": "user/assistant", "content": "..."}]}
conversation_history: Dict[str, List[Dict[str, str]]] = {}
MAX_HISTORY_LENGTH = 10  # Keep last 10 messages per workbook

def get_conversation_history(workbook: str) -> List[Dict[str, str]]:
    """Get conversation history for a workbook."""
    return conversation_history.get(workbook, [])

def add_to_history(workbook: str, role: str, content: str):
    """Add a message to conversation history."""
    if workbook not in conversation_history:
        conversation_history[workbook] = []
    
    conversation_history[workbook].append({"role": role, "content": content})
    
    # Keep only last N messages
    if len(conversation_history[workbook]) > MAX_HISTORY_LENGTH:
        conversation_history[workbook] = conversation_history[workbook][-MAX_HISTORY_LENGTH:]

def clear_history(workbook: str):
    """Clear conversation history for a workbook."""
    if workbook in conversation_history:
        conversation_history[workbook] = []

# ═══════════════════════════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════════════════════════

class ChatRequest(BaseModel):
    workbook: str
    message: str
    sheet: Optional[str] = None

# ═══════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """Sanitize text for JSON serialization."""
    if not text:
        return ""
    text = str(text)
    # Remove all problematic characters
    text = text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
    text = text.replace('|', ' ')
    text = text.replace('**', '').replace('*', '')
    text = text.replace('`', '').replace('"', "'")
    text = text.replace('\\', '/')
    # Remove extra spaces
    text = ' '.join(text.split())
    return text

def get_workbook_path(workbook_name: str) -> Path:
    """Get workbook file path from DATA_DIR."""
    safe_name = Path(workbook_name).name
    if not safe_name.lower().endswith(('.xls', '.xlsx')):
        safe_name += '.xlsx'
    return DATA_DIR / safe_name

def get_excel_engine(path: Path) -> str:
    """Get appropriate pandas excel engine."""
    return "xlrd" if path.suffix.lower() == ".xls" else "openpyxl"

def load_excel_file(path: Path) -> Dict[str, pd.DataFrame]:
    """Load all sheets from Excel file."""
    try:
        engine = get_excel_engine(path)
        xls = pd.ExcelFile(path, engine=engine)
        sheets_data = {}
        
        for sheet_name in xls.sheet_names:
            try:
                df = pd.read_excel(path, sheet_name=sheet_name, engine=engine)
                sheets_data[sheet_name] = df
            except Exception as e:
                print(f"Error reading sheet {sheet_name}: {e}")
                continue
        
        return sheets_data
    except Exception as e:
        print(f"Error loading Excel file: {e}")
        return {}

def find_column(query: str, available_cols: list) -> Optional[str]:
    """Find best matching column using fuzzy matching."""
    if not query or not available_cols:
        return None
    
    # Remove trailing numbers that might be filter values stuck to column name
    import re
    query_clean = re.sub(r'\d+$', '', query).strip()
    query_lower = query_clean.lower().replace('_', ' ').replace('-', ' ').strip()
    
    # Also try original query
    original_lower = query.lower().replace('_', ' ').replace('-', ' ').strip()
    
    print(f"[FIND_COL] Query: '{query}' -> normalized: '{query_lower}' (original: '{original_lower}')")
    
    # Try both cleaned and original versions
    for q in [query_lower, original_lower]:
        if not q:
            continue
            
        # Exact match
        for col in available_cols:
            if q == col.lower():
                print(f"[FIND_COL] Exact match found: {col}")
                return col
        
        # Normalized match (spaces/underscores)
        for col in available_cols:
            col_norm = col.lower().replace('_', ' ').replace('-', ' ')
            if q == col_norm:
                print(f"[FIND_COL] Normalized match found: {col}")
                return col
        
        # Substring match (bidirectional)
        for col in available_cols:
            col_lower = col.lower()
            if q in col_lower or col_lower in q:
                print(f"[FIND_COL] Substring match found: {col}")
                return col
    
    # Fuzzy similarity (try both)
    for q in [query_lower, original_lower]:
        if not q:
            continue
        for col in available_cols:
            ratio = SequenceMatcher(None, q, col.lower().replace('_', ' ')).ratio()
            if ratio > 0.6:
                print(f"[FIND_COL] Fuzzy match found: {col} (ratio: {ratio:.2f})")
                return col
    
    print(f"[FIND_COL] No match found for '{query}'")
    return None

# ═══════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.get("/api/workbooks")
async def list_workbooks():
    """List available workbooks from DATA_DIR."""
    files = []
    
    if DATA_DIR.exists():
        for ext in ['*.xls', '*.xlsx']:
            for p in DATA_DIR.glob(ext):
                # Skip temp files (starting with ~$)
                if not p.name.startswith('~$'):
                    files.append(p.name)
    
    return JSONResponse({"workbooks": sorted(set(files))})

@app.get("/api/workbooks/{workbook}/sheets")
async def get_sheets(workbook: str):
    """Get sheet names in workbook."""
    try:
        path = get_workbook_path(workbook)
        if not path.exists():
            return JSONResponse({"error": "Workbook not found"}, status_code=404)
        
        engine = get_excel_engine(path)
        xls = pd.ExcelFile(path, engine=engine)
        return JSONResponse({"sheets": xls.sheet_names})
    except Exception as e:
        return JSONResponse({"error": clean_text(str(e))}, status_code=400)

# Upload endpoint removed - files are loaded from DATA_DIR only

@app.post("/api/workbooks/{workbook}/select")
async def select_workbook(workbook: str):
    """Load workbook into memory and build vector index."""
    try:
        path = get_workbook_path(workbook)
        if not path.exists():
            return JSONResponse({"error": "Workbook not found"}, status_code=404)
        
        sheets_data = load_excel_file(path)
        loaded_workbooks[workbook] = sheets_data
        
        # Clear conversation history when switching workbooks
        clear_history(workbook)
        
        # Build vector index for semantic search
        vector_stats = {}
        if vector_store:
            try:
                vector_stats = vector_store.build_index(workbook, sheets_data)
                print(f"✓ Vector index built for {workbook}")
            except Exception as e:
                print(f"✗ Vector index failed: {e}")
                vector_stats = {"error": str(e)}
        
        return JSONResponse({
            "message": "Workbook loaded and indexed",
            "workbook": workbook,
            "sheets": list(sheets_data.keys()),
            "vector_index": vector_stats
        })
    except Exception as e:
        return JSONResponse({"error": clean_text(str(e))}, status_code=400)

@app.delete("/api/workbooks/{workbook}/history")
async def clear_chat_history(workbook: str):
    """Clear conversation history for a workbook."""
    clear_history(workbook)
    return JSONResponse({"message": f"Conversation history cleared for {workbook}"})

@app.get("/api/workbooks/{workbook}/history")
async def get_chat_history(workbook: str):
    """Get conversation history for a workbook."""
    history = get_conversation_history(workbook)
    return JSONResponse({"workbook": workbook, "history": history, "count": len(history)})

@app.post("/chat/local")
async def chat_local(request: ChatRequest):
    """Local search without AI - works with ANY Excel file."""
    try:
        path = get_workbook_path(request.workbook)
        if not path.exists():
            return JSONResponse({"response": "Workbook not found", "source": "error"}, status_code=404)
        
        sheets_data = load_excel_file(path)
        if not sheets_data:
            return JSONResponse({"response": "Could not read workbook", "source": "error"})
        
        query = request.message.lower().strip().rstrip('?')
        
        # Get all columns from all sheets
        all_columns = []
        for df in sheets_data.values():
            all_columns.extend(df.columns.tolist())
        all_columns = list(set(all_columns))
        
        print(f"[DEBUG] Query: '{query}'")
        print(f"[DEBUG] Available columns: {all_columns}")
        
        # ═══════════════════════════════════════════════════════════════
        # GENERAL QUESTIONS - "what data is available", "show columns", etc.
        # ═══════════════════════════════════════════════════════════════
        
        general_queries = [
            'what data is available', 'what data available', 'data available',
            'show data', 'show columns', 'list columns', 'available columns',
            'what columns', 'show me the data', 'describe data', 'data overview',
            'help', 'what can i ask', 'show all', 'list all', 'show sheets',
            'available data', 'what is in this file', 'file contents', 'overview'
        ]
        
        if any(gq in query for gq in general_queries):
            # Build data overview
            overview_parts = []
            for sheet_name, df in sheets_data.items():
                cols = ', '.join(df.columns.tolist()[:10])
                if len(df.columns) > 10:
                    cols += f'... (+{len(df.columns)-10} more)'
                overview_parts.append(f"Sheet '{sheet_name}': {len(df)} rows, Columns: {cols}")
            
            overview = ". ".join(overview_parts)
            return JSONResponse({
                "response": clean_text(f"Data Overview - {overview}"),
                "source": "Data Summary"
            })
        
        # ═══════════════════════════════════════════════════════════════
        # PARSE QUERY - Support multiple patterns
        # "what is X for Y Z", "what is X of Y Z", "X where Y = Z"
        # ═══════════════════════════════════════════════════════════════
        
        # Normalize query - remove common words
        clean_query = query.replace('what is', '').replace('what are', '').replace('the', '').replace('?', '').strip()
        
        # Detect split keywords
        split_keyword = None
        for kw in [' for ', ' of ', ' where ', ' when ', ' with ', ' if ']:
            if kw in clean_query:
                split_keyword = kw
                break
        
        if split_keyword:
            parts = clean_query.split(split_keyword, 1)
            left = parts[0].strip()
            right = parts[1].strip()
            
            print(f"[DEBUG] Split by '{split_keyword.strip()}': left='{left}', right='{right}'")
            
            # Detect operations in left part
            operation = None
            target_col = left
            ops = {
                'average': ['average', 'avg', 'mean'],
                'sum': ['sum', 'total'],
                'count': ['count', 'how many', 'number of'],
                'max': ['max', 'maximum', 'highest', 'largest', 'biggest'],
                'min': ['min', 'minimum', 'lowest', 'smallest']
            }
            
            for op_name, keywords in ops.items():
                for kw in keywords:
                    if kw in left:
                        operation = op_name
                        target_col = left.replace(kw, '').strip()
                        break
                if operation:
                    break
            
            # Parse right side to find filter column and value
            right_words = right.split()
            filter_col = None
            filter_val = None
            
            # First, extract any number at the end as potential filter value
            # Handle patterns like "study id1538" or "study id 1538"
            import re
            number_match = re.search(r'(\d+)\s*$', right)
            if number_match:
                filter_val = number_match.group(1)
                right_without_num = right[:number_match.start()].strip()
                # Now find the column in the remaining text
                for df in sheets_data.values():
                    matched = find_column(right_without_num, df.columns.tolist())
                    if matched:
                        filter_col = matched
                        break
                print(f"[DEBUG] Number extraction: col='{filter_col}', val='{filter_val}'")
            
            # Strategy 1: Try to match known columns (if number extraction didn't work)
            if not filter_col:
                for i in range(len(right_words) - 1, 0, -1):
                    potential_col = ' '.join(right_words[:i])
                    potential_val = ' '.join(right_words[i:])
                    
                    for df in sheets_data.values():
                        matched = find_column(potential_col, df.columns.tolist())
                        if matched:
                            filter_col = matched
                            filter_val = potential_val
                            break
                    if filter_col:
                        break
            
            # Strategy 2: Fallback - first word(s) = column, last word = value
            if not filter_col and len(right_words) >= 2:
                for df in sheets_data.values():
                    # Try first word as column
                    matched = find_column(right_words[0], df.columns.tolist())
                    if matched:
                        filter_col = matched
                        filter_val = ' '.join(right_words[1:])
                        break
            
            print(f"[DEBUG] Parsed: target='{target_col}', filter_col='{filter_col}', filter_val='{filter_val}'")
            
            # Search in all sheets
            if target_col and filter_col and filter_val:
                for sheet_name, df in sheets_data.items():
                    col_target = find_column(target_col, df.columns.tolist())
                    col_filter = find_column(filter_col, df.columns.tolist()) if isinstance(filter_col, str) else filter_col
                    
                    if not col_target:
                        # Maybe target is the filter value in this context
                        col_target = find_column(left, df.columns.tolist())
                    
                    print(f"[DEBUG] Sheet '{sheet_name}': target={col_target}, filter={col_filter}")
                    
                    if not col_target or not col_filter:
                        continue
                    
                    try:
                        # Convert filter value
                        fval = filter_val.strip()
                        try:
                            fval_num = int(fval) if fval.isdigit() else float(fval)
                            filtered = df[pd.to_numeric(df[col_filter], errors='coerce') == fval_num]
                        except:
                            filtered = df[df[col_filter].astype(str).str.lower().str.strip() == fval.lower()]
                        
                        print(f"[DEBUG] Filtered {len(filtered)} rows for {col_filter}={fval}")
                        
                        if filtered.empty:
                            continue
                        
                        target_data = filtered[col_target]
                        
                        if operation:
                            numeric_data = pd.to_numeric(target_data, errors='coerce').dropna()
                            if numeric_data.empty:
                                continue
                            
                            if operation == 'average':
                                result = f"Average {col_target} for {col_filter}={fval} is {numeric_data.mean():.2f}"
                            elif operation == 'sum':
                                result = f"Sum of {col_target} for {col_filter}={fval} is {numeric_data.sum():.2f}"
                            elif operation == 'count':
                                result = f"Count of {col_target} for {col_filter}={fval} is {len(numeric_data)}"
                            elif operation == 'max':
                                result = f"Maximum {col_target} for {col_filter}={fval} is {numeric_data.max():.2f}"
                            elif operation == 'min':
                                result = f"Minimum {col_target} for {col_filter}={fval} is {numeric_data.min():.2f}"
                            else:
                                result = "Unknown operation"
                        else:
                            values = target_data.dropna().unique()
                            if len(values) == 1:
                                result = f"{col_target} for {col_filter}={fval} is {values[0]}"
                            elif len(values) <= 5:
                                vals = ", ".join([str(v) for v in values])
                                result = f"{col_target} for {col_filter}={fval}: {vals}"
                            else:
                                vals = ", ".join([str(v) for v in values[:5]])
                                result = f"{col_target} for {col_filter}={fval} has {len(values)} values: {vals}..."
                        
                        return JSONResponse({"response": clean_text(result), "source": f"Found in {sheet_name}"})
                    
                    except Exception as e:
                        print(f"[DEBUG] Error: {e}")
                        continue
        
        # ═══════════════════════════════════════════════════════════════
        # SIMPLE QUERY: Just a column name or value search
        # ═══════════════════════════════════════════════════════════════
        
        # Try to find column by name
        for sheet_name, df in sheets_data.items():
            col_match = find_column(clean_query, df.columns.tolist())
            if col_match:
                values = df[col_match].dropna().unique()[:10]
                vals_str = ", ".join([str(v) for v in values])
                return JSONResponse({
                    "response": clean_text(f"{col_match} values: {vals_str}"),
                    "source": f"Column in {sheet_name}"
                })
        
        # Search in column names (substring)
        for sheet_name, df in sheets_data.items():
            for col in df.columns:
                if clean_query in col.lower():
                    values = df[col].dropna().unique()[:10]
                    vals_str = ", ".join([str(v) for v in values])
                    return JSONResponse({
                        "response": clean_text(f"{col}: {vals_str}"),
                        "source": f"Column search in {sheet_name}"
                    })
        
        # Search in data values
        for sheet_name, df in sheets_data.items():
            for col in df.columns:
                try:
                    matches = df[df[col].astype(str).str.lower().str.contains(clean_query, na=False, regex=False)]
                    if not matches.empty:
                        # Return the whole row info
                        first_row = matches.iloc[0]
                        row_info = ", ".join([f"{c}={first_row[c]}" for c in df.columns[:5]])
                        return JSONResponse({
                            "response": clean_text(f"Found '{clean_query}' - {row_info}"),
                            "source": f"Data in {sheet_name}"
                        })
                except:
                    continue
        
        # Default: show available columns
        return JSONResponse({
            "response": clean_text(f"Could not find '{clean_query}'. Available columns: {', '.join(all_columns[:15])}"),
            "source": "Default"
        })
    
    except Exception as e:
        print(f"[ERROR] {e}")
        return JSONResponse({"response": clean_text(f"Error: {str(e)}"), "source": "error"}, status_code=500)

@app.post("/chat")
async def chat_ai(request: ChatRequest):
    """AI-powered chat with comprehensive data analysis."""
    try:
        path = get_workbook_path(request.workbook)
        if not path.exists():
            return JSONResponse({"response": "Workbook not found", "source": "error"}, status_code=404)
        
        sheets_data = load_excel_file(path)
        
        # ===== BUILD COMPREHENSIVE DATA CONTEXT =====
        data_context = ""
        import re
        
        for sheet_name, df in sheets_data.items():
            all_columns = list(df.columns)
            
            # 1. DATASET OVERVIEW
            data_context += f"\n{'='*50}\n"
            data_context += f"DATASET: {sheet_name}\n"
            data_context += f"{'='*50}\n"
            data_context += f"Total Rows: {len(df)}\n"
            data_context += f"Total Columns: {len(all_columns)}\n"
            data_context += f"Columns: {', '.join(all_columns)}\n\n"
            
            # 2. COLUMN STATISTICS (for analytics questions)
            data_context += "COLUMN ANALYSIS:\n"
            for col in all_columns:
                dtype = str(df[col].dtype)
                non_null = df[col].notna().sum()
                unique_count = df[col].nunique()
                
                if pd.api.types.is_numeric_dtype(df[col]):
                    # Numeric column - show stats
                    stats = df[col].describe()
                    data_context += f"  - {col} (numeric): min={stats.get('min', 'N/A')}, max={stats.get('max', 'N/A')}, mean={stats.get('mean', 'N/A'):.2f}, unique={unique_count}\n"
                else:
                    # Text column - show unique values sample
                    sample_vals = df[col].dropna().unique()[:5]
                    data_context += f"  - {col} (text): {unique_count} unique values. Examples: {', '.join(map(str, sample_vals))}\n"
            
            # 3. FIND RELEVANT DATA BASED ON QUERY
            data_context += "\n"
            
            # Extract search terms from query
            numbers = re.findall(r'\d+', request.message)
            keywords = [w for w in request.message.lower().split() if len(w) > 3 and w not in ['what', 'which', 'where', 'when', 'that', 'this', 'have', 'does', 'about', 'from', 'with']]
            
            relevant_rows = pd.DataFrame()
            
            # Search by numbers (IDs)
            for num in numbers:
                for col in all_columns:
                    try:
                        matches = df[pd.to_numeric(df[col], errors='coerce') == int(num)]
                        if not matches.empty:
                            relevant_rows = pd.concat([relevant_rows, matches]).drop_duplicates()
                        matches = df[df[col].astype(str).str.contains(str(num), case=False, na=False)]
                        if not matches.empty:
                            relevant_rows = pd.concat([relevant_rows, matches]).drop_duplicates()
                    except:
                        continue
            
            # Search by keywords
            for keyword in keywords:
                for col in all_columns:
                    try:
                        if df[col].dtype == 'object':
                            matches = df[df[col].astype(str).str.contains(keyword, case=False, na=False)]
                            if not matches.empty:
                                relevant_rows = pd.concat([relevant_rows, matches]).drop_duplicates()
                    except:
                        continue
            
            # 4. FORMAT RELEVANT DATA
            def format_row(row, columns):
                parts = []
                for col in columns:
                    val = row[col]
                    if pd.notna(val) and str(val).strip():
                        val_str = str(val)
                        if len(val_str) > 300:
                            val_str = val_str[:300] + "..."
                        parts.append(f"{col}: {val_str}")
                return " | ".join(parts)
            
            if not relevant_rows.empty:
                data_context += f"MATCHING DATA ({len(relevant_rows)} rows found):\n"
                for idx, row in relevant_rows.head(5).iterrows():
                    data_context += f"[Row {idx}] {format_row(row, all_columns)}\n\n"
            else:
                data_context += "SAMPLE DATA (first 5 rows):\n"
                for idx, row in df.head(5).iterrows():
                    data_context += f"[Row {idx}] {format_row(row, all_columns)}\n\n"
            
            # 5. RELATIONSHIPS (for relational questions)
            data_context += "POTENTIAL RELATIONSHIPS:\n"
            for col in all_columns:
                if 'id' in col.lower():
                    data_context += f"  - {col} can be used to identify unique records\n"
                if any(x in col.lower() for x in ['sponsor', 'company', 'org']):
                    data_context += f"  - {col} groups data by organization\n"
                if any(x in col.lower() for x in ['date', 'year', 'time']):
                    data_context += f"  - {col} enables time-based analysis\n"
                if any(x in col.lower() for x in ['region', 'country', 'location']):
                    data_context += f"  - {col} enables geographic analysis\n"
        
        # ===== TRY VECTOR SEARCH FOR ADDITIONAL CONTEXT =====
        if vector_store:
            try:
                vector_results = vector_store.hybrid_search(request.workbook, request.message, top_k=3)
                if vector_results:
                    data_context += "\nSEMANTIC SEARCH MATCHES:\n"
                    for i, res in enumerate(vector_results, 1):
                        data_context += f"[Match {i}] {res['text']}\n"
            except Exception as e:
                print(f"Vector search error: {e}")
        
        # ===== BUILD INTELLIGENT SYSTEM PROMPT =====
        system_prompt = f"""You are a concise data analyst. Answer questions about the dataset below.

RULES:
- Always give the most relevant answer based on the question.
- Be clear, structured, and concise.
- Do NOT explain concepts unless the user explicitly asks for an explanation.
- When a question requires multiple facts, cover all relevant parts of the data.
- NEVER guess, assume, or fabricate values.
- If the answer is not in the context, clearly say: "The provided data does not contain this information."
- Use the RELATED ENTITIES section to understand relationships between columns, sheets, or entities.
- Respect filters, conditions, and constraints mentioned in the question.

ANSWER FORMAT RULES:
- Use short paragraphs or bullet points when helpful.
- Prefer direct answers over long explanations.
- Use tables only if the user explicitly asks for them.
- Keep numerical answers precise and consistent with the data.

DATASET:
{data_context}"""
        
        # ===== CALL LLM =====
        if not hf_client:
            return JSONResponse({
                "response": "No LLM available. Please add HF_TOKEN to your .env file.",
                "source": "error"
            }, status_code=503)
        
        try:
            messages = [{"role": "system", "content": system_prompt}]
            
            # Add conversation history
            history = get_conversation_history(request.workbook)
            for msg in history[-6:]:
                messages.append(msg)
            
            messages.append({"role": "user", "content": request.message})
            
            response = hf_client.chat_completion(
                messages=messages,
                model=HF_MODEL,
                max_tokens=400,
                temperature=0.1
            )
            response_text = response.choices[0].message.content.strip()
            
            # Save to history
            add_to_history(request.workbook, "user", request.message)
            add_to_history(request.workbook, "assistant", response_text)
            
        except Exception as e:
            return JSONResponse({
                "response": clean_text(f"Hugging Face Error: {str(e)}"),
                "source": "error"
            }, status_code=500)
        
        return JSONResponse({
            "response": clean_text(response_text),
            "source": f"Vector + Graph RAG + HuggingFace ({HF_MODEL})"
        })
    
    except Exception as e:
        return JSONResponse({"response": clean_text(f"Error: {str(e)}"), "source": "error"}, status_code=500)

# ═══════════════════════════════════════════════════════════════
# GRAPH RAG ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.post("/api/workbooks/{workbook}/graph/build")
async def build_graph_index(workbook: str, force: bool = False):
    """Build or rebuild Graph RAG index for a workbook."""
    try:
        path = get_workbook_path(workbook)
        if not path.exists():
            return JSONResponse({"error": "Workbook not found"}, status_code=404)
        
        sheets_data = load_excel_file(path)
        graph = graph_rag.build_graph(workbook, sheets_data, force_rebuild=force)
        stats = graph_rag.get_graph_stats(workbook)
        
        return JSONResponse({
            "message": "Graph index built successfully",
            "workbook": workbook,
            "stats": stats
        })
    except Exception as e:
        return JSONResponse({"error": clean_text(str(e))}, status_code=500)

@app.get("/api/workbooks/{workbook}/graph/stats")
async def get_graph_stats(workbook: str):
    """Get Graph RAG index statistics."""
    try:
        if workbook not in graph_rag.graphs:
            path = get_workbook_path(workbook)
            if path.exists():
                sheets_data = load_excel_file(path)
                graph_rag.build_graph(workbook, sheets_data)
        
        stats = graph_rag.get_graph_stats(workbook)
        return JSONResponse(stats)
    except Exception as e:
        return JSONResponse({"error": clean_text(str(e))}, status_code=500)

@app.delete("/api/workbooks/{workbook}/graph")
async def delete_graph_index(workbook: str):
    """Delete Graph RAG index for a workbook."""
    try:
        success = graph_rag.delete_index(workbook)
        if success:
            return JSONResponse({"message": "Graph index deleted", "workbook": workbook})
        return JSONResponse({"error": "Graph index not found"}, status_code=404)
    except Exception as e:
        return JSONResponse({"error": clean_text(str(e))}, status_code=500)

@app.post("/api/workbooks/{workbook}/graph/retrieve")
async def test_graph_retrieval(workbook: str, query: str, top_k: int = 5):
    """Test Graph RAG retrieval for a query."""
    try:
        if workbook not in graph_rag.graphs:
            path = get_workbook_path(workbook)
            if path.exists():
                sheets_data = load_excel_file(path)
                graph_rag.build_graph(workbook, sheets_data)
        
        entities = graph_rag.retrieve(workbook, query, top_k=top_k)
        context = format_graph_context(entities)
        
        return JSONResponse({
            "query": query,
            "entities": entities,
            "context": context
        })
    except Exception as e:
        return JSONResponse({"error": clean_text(str(e))}, status_code=500)

@app.get("/api/graph/status")
async def graph_rag_status():
    """Get overall Graph RAG system status."""
    return JSONResponse({
        "enabled": True,
        "loaded_graphs": list(graph_rag.graphs.keys()),
        "index_dir": str(graph_rag.index_dir),
        "embedder_available": graph_rag.embedder is not None
    })

# ═══════════════════════════════════════════════════════════════
# VECTOR STORE ENDPOINTS
# ═══════════════════════════════════════════════════════════════

@app.get("/api/vector/status")
async def vector_store_status():
    """Get Vector Store status."""
    if not vector_store:
        return JSONResponse({"enabled": False, "error": "Vector store not initialized"})
    
    return JSONResponse({
        "enabled": True,
        "indexed_workbooks": vector_store.list_indexed_workbooks(),
        "embedding_model": vector_store.embedding_model_name,
        "store_dir": str(vector_store.store_dir)
    })

@app.post("/api/workbooks/{workbook}/vector/build")
async def build_vector_index(workbook: str, force: bool = False):
    """Build or rebuild Vector index for a workbook."""
    if not vector_store:
        return JSONResponse({"error": "Vector store not available"}, status_code=503)
    
    try:
        path = get_workbook_path(workbook)
        if not path.exists():
            return JSONResponse({"error": "Workbook not found"}, status_code=404)
        
        sheets_data = load_excel_file(path)
        result = vector_store.build_index(workbook, sheets_data, force_rebuild=force)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": clean_text(str(e))}, status_code=500)

@app.get("/api/workbooks/{workbook}/vector/stats")
async def get_vector_stats(workbook: str):
    """Get Vector index statistics."""
    if not vector_store:
        return JSONResponse({"error": "Vector store not available"}, status_code=503)
    
    return JSONResponse(vector_store.get_stats(workbook))

@app.post("/api/workbooks/{workbook}/vector/search")
async def vector_search(workbook: str, query: str, top_k: int = 5):
    """Search using vector similarity."""
    if not vector_store:
        return JSONResponse({"error": "Vector store not available"}, status_code=503)
    
    results = vector_store.hybrid_search(workbook, query, top_k=top_k)
    return JSONResponse({
        "query": query,
        "results": results
    })

@app.delete("/api/workbooks/{workbook}/vector")
async def delete_vector_index(workbook: str):
    """Delete Vector index for a workbook."""
    if not vector_store:
        return JSONResponse({"error": "Vector store not available"}, status_code=503)
    
    vector_store.delete_index(workbook)
    return JSONResponse({"message": f"Vector index deleted for {workbook}"})

@app.get("/")
async def root():
    """Serve frontend."""
    try:
        return FileResponse("index.html")
    except:
        return JSONResponse({"message": "Frontend not found"})

@app.get("/{path:path}")
async def serve_static(path: str):
    """Serve static files."""
    try:
        filepath = Path(path)
        if filepath.exists() and filepath.is_file():
            return FileResponse(filepath)
    except:
        pass
    return FileResponse("index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
