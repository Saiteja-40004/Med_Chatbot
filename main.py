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
HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-2-7b-chat-hf")  # This model supports chat!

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
    """Load workbook into memory."""
    try:
        path = get_workbook_path(workbook)
        if not path.exists():
            return JSONResponse({"error": "Workbook not found"}, status_code=404)
        
        sheets_data = load_excel_file(path)
        loaded_workbooks[workbook] = sheets_data
        
        return JSONResponse({
            "message": "Workbook loaded",
            "workbook": workbook,
            "sheets": list(sheets_data.keys())
        })
    except Exception as e:
        return JSONResponse({"error": clean_text(str(e))}, status_code=400)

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
    """AI-powered chat with Graph RAG retrieval."""
    try:
        path = get_workbook_path(request.workbook)
        if not path.exists():
            return JSONResponse({"response": "Workbook not found", "source": "error"}, status_code=404)
        
        sheets_data = load_excel_file(path)
        
        # Build context with ACTUAL DATA - ALL columns
        data_context = ""
        query_lower = request.message.lower()
        
        for sheet_name, df in sheets_data.items():
            all_columns = list(df.columns)  # Ensure we capture ALL columns
            
            # Add sheet info with ALL columns listed
            data_context += f"\n=== Sheet: {sheet_name} ===\n"
            data_context += f"Total columns ({len(all_columns)}): {', '.join(all_columns)}\n"
            data_context += f"Total rows: {len(df)}\n"
            
            # Try to find relevant rows based on query
            relevant_rows = None
            
            # Extract numbers from query (like study id 1534)
            import re
            numbers = re.findall(r'\d+', request.message)
            
            # Search for matching rows
            for num in numbers:
                for col in all_columns:
                    try:
                        # Try numeric match
                        matches = df[pd.to_numeric(df[col], errors='coerce') == int(num)]
                        if not matches.empty:
                            relevant_rows = matches
                            break
                        # Try string match
                        matches = df[df[col].astype(str).str.contains(num, na=False)]
                        if not matches.empty:
                            relevant_rows = matches
                            break
                    except:
                        continue
                if relevant_rows is not None:
                    break
            
            # Helper function to format row with ALL columns (truncate very long text)
            def format_row_all_columns(row, columns):
                """Format a row including EVERY column, truncating very long values."""
                parts = []
                for col in columns:
                    val = row[col]
                    if pd.notna(val) and str(val).strip() != '':
                        val_str = str(val)
                        # Truncate very long text but keep it meaningful
                        if len(val_str) > 500:
                            val_str = val_str[:500] + "...(truncated)"
                        parts.append(f"{col}: {val_str}")
                    else:
                        parts.append(f"{col}: (empty)")
                return " | ".join(parts)  # Compact format
            
            # If found relevant rows, include ALL columns for each row
            if relevant_rows is not None and not relevant_rows.empty:
                data_context += f"\nRelevant data ({len(relevant_rows)} rows):\n"
                for idx, row in relevant_rows.head(2).iterrows():  # Limit to 2 rows
                    data_context += f"Row: {format_row_all_columns(row, all_columns)}\n"
            else:
                # Include sample data with ALL columns
                data_context += f"\nSample data:\n"
                for idx, row in df.head(1).iterrows():  # Just 1 sample row
                    data_context += f"Row: {format_row_all_columns(row, all_columns)}\n"
        
        # Build prompt for DIRECT answers
        system_prompt = f"""You are a data assistant. Answer questions using the data below.
RULES:
1. Give COMPLETE answers - include ALL data for each field
2. For long text fields (like Regions, Inclusion Criteria, Comments), show the FULL content
3. Only say "not provided" if the field shows '(empty)'
4. Format your answer clearly with each field on its own line

DATA:
{data_context}"""
        
        # Use Hugging Face
        if not hf_client:
            return JSONResponse({
                "response": "No LLM available. Please add HF_TOKEN to your .env file.",
                "source": "error"
            }, status_code=503)
        
        try:
            # Use chat_completion API
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.message}
            ]
            response = hf_client.chat_completion(
                messages=messages,
                model=HF_MODEL,
                max_tokens=800,
                temperature=0.3
            )
            response_text = response.choices[0].message.content.strip()
        except Exception as e:
            return JSONResponse({
                "response": clean_text(f"Hugging Face Error: {str(e)}"),
                "source": "error"
            }, status_code=500)
        
        return JSONResponse({
            "response": clean_text(response_text),
            "source": f"Graph RAG + HuggingFace ({HF_MODEL})",
            "graph_entities": len(entities) if 'entities' in dir() and entities else 0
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
