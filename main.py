from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from typing import Optional, Dict
import pandas as pd
from difflib import SequenceMatcher
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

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

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

llm = ChatOllama(
    model="phi",
    base_url="http://localhost:11434",
    temperature=0.5
)

loaded_workbooks: Dict[str, Dict[str, pd.DataFrame]] = {}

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
    """Get safe workbook file path."""
    safe_name = Path(workbook_name).name
    if not safe_name.lower().endswith(('.xls', '.xlsx')):
        safe_name += '.xlsx'
    return UPLOAD_DIR / safe_name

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
    
    query_lower = query.lower().replace('_', ' ').replace('-', ' ').strip()
    print(f"[FIND_COL] Query: '{query}' -> normalized: '{query_lower}'")
    
    # Exact match
    for col in available_cols:
        if query.lower() == col.lower():
            print(f"[FIND_COL] Exact match found: {col}")
            return col
    
    # Normalized match
    for col in available_cols:
        col_norm = col.lower().replace('_', ' ').replace('-', ' ')
        if query_lower == col_norm:
            print(f"[FIND_COL] Normalized match found: {col}")
            return col
    
    # Substring match
    for col in available_cols:
        if query.lower() in col.lower() or col.lower() in query.lower():
            print(f"[FIND_COL] Substring match found: {col}")
            return col
    
    # Fuzzy similarity
    for col in available_cols:
        ratio = SequenceMatcher(None, query_lower, col.lower().replace('_', ' ')).ratio()
        print(f"[FIND_COL] Fuzzy comparing '{query_lower}' with '{col.lower().replace('_', ' ')}': {ratio:.2f}")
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
    """List available workbooks."""
    files = []
    for ext in ['*.xls', '*.xlsx']:
        files.extend([p.name for p in UPLOAD_DIR.glob(ext)])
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

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload Excel file."""
    try:
        filename = file.filename
        if not filename.lower().endswith(('.xls', '.xlsx')):
            return JSONResponse({"error": "Only .xls and .xlsx files allowed"}, status_code=400)
        
        filepath = UPLOAD_DIR / filename
        content = await file.read()
        
        with open(filepath, 'wb') as f:
            f.write(content)
        
        if filename in loaded_workbooks:
            del loaded_workbooks[filename]
        
        return JSONResponse({"message": "File uploaded", "filename": filename})
    except Exception as e:
        return JSONResponse({"error": clean_text(str(e))}, status_code=400)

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
            
            # Strategy 1: Try to match known columns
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
    """AI-powered chat."""
    try:
        path = get_workbook_path(request.workbook)
        if not path.exists():
            return JSONResponse({"response": "Workbook not found", "source": "error"}, status_code=404)
        
        sheets_data = load_excel_file(path)
        
        # Build context
        context = ""
        for sheet_name, df in sheets_data.items():
            context += f"Sheet '{sheet_name}': {len(df)} rows, columns: {', '.join(df.columns[:10])}\n"
        
        messages = [
            SystemMessage(content=f"You are a data analyst. Context:\n{context}"),
            HumanMessage(content=request.message)
        ]
        
        response = llm.invoke(messages)
        
        return JSONResponse({"response": clean_text(response.content), "source": "AI Analysis"})
    
    except Exception as e:
        return JSONResponse({"response": clean_text(f"LLM Error: {str(e)}"), "source": "error"}, status_code=500)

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
