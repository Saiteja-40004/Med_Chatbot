# Security Policy

## Overview

DataMind is an Excel chatbot that processes sensitive data. This document outlines security considerations and best practices.

## 🔐 Security Features

### Current Implementation

| Feature | Status | Description |
|---------|--------|-------------|
| CORS Protection | ✅ | Configurable allowed origins |
| Input Sanitization | ✅ | Text cleaned before processing |
| No File Upload | ✅ | Files loaded from server-side folder only |
| Environment Variables | ✅ | Secrets stored in `.env` file |
| Local Embeddings | ✅ | Data stays on local machine |

### Not Yet Implemented

| Feature | Status | Recommendation |
|---------|--------|----------------|
| Authentication | ❌ | Add API key or OAuth |
| Rate Limiting | ❌ | Add request throttling |
| HTTPS | ❌ | Use reverse proxy (nginx) |
| Audit Logging | ❌ | Log all queries |
| Data Encryption | ❌ | Encrypt vector store |

## 🛡️ Best Practices

### 1. Environment Variables

**Never commit `.env` to version control!**

```bash
# .gitignore should include:
.env
*.env
.env.*
```

Required secrets:
```env
HF_TOKEN=your_token_here  # Keep private!
```

### 2. CORS Configuration

For production, restrict CORS origins in `main.py`:

```python
# UNSAFE - allows all origins (current)
allow_origins=["*"]

# SAFE - restrict to specific domains
allow_origins=["https://yourdomain.com"]
```

### 3. API Authentication

Add API key authentication for production:

```python
from fastapi import Header, HTTPException

API_KEY = os.getenv("API_KEY")

async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key

# Use as dependency
@app.post("/chat")
async def chat(request: ChatRequest, api_key: str = Depends(verify_api_key)):
    ...
```

### 4. Rate Limiting

Install and configure rate limiting:

```bash
pip install slowapi
```

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

@app.post("/chat")
@limiter.limit("10/minute")  # 10 requests per minute
async def chat(request: Request, chat_request: ChatRequest):
    ...
```

### 5. HTTPS in Production

Use a reverse proxy like nginx:

```nginx
server {
    listen 443 ssl;
    server_name yourdomain.com;
    
    ssl_certificate /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;
    
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

## 🚨 Data Security

### Sensitive Data Handling

1. **Excel Data**: Stored locally in `datasets/` folder
2. **Vector Embeddings**: Stored in `vector_store/` folder
3. **Conversation History**: In-memory only (lost on restart)
4. **LLM Queries**: Sent to Hugging Face API (external)

### Data Flow

```
User Query → FastAPI → Vector Search (local) → LLM (Hugging Face cloud) → Response
                ↓
        Excel Data (local)
```

### Privacy Considerations

⚠️ **Data sent to Hugging Face includes:**
- User's query text
- Retrieved data context (from your Excel)
- Conversation history

**To keep data private:**
- Use local LLM (Ollama) instead of Hugging Face
- Configure `HF_MODEL` to use smaller context
- Truncate sensitive fields before sending

## 🔍 Input Validation

### Current Sanitization

```python
def clean_text(text: str) -> str:
    """Sanitize text for JSON serialization."""
    text = text.replace('\n', ' ').replace('\r', ' ')
    text = text.replace('|', ' ')
    text = text.replace('**', '').replace('*', '')
    text = text.replace('`', '').replace('"', "'")
    return text
```

### Path Traversal Prevention

```python
def get_workbook_path(workbook_name: str) -> Path:
    """Get safe workbook file path."""
    safe_name = Path(workbook_name).name  # Strips directory components
    return DATA_DIR / safe_name
```

## 📋 Security Checklist

### Before Production

- [ ] Change CORS to specific origins
- [ ] Add API authentication
- [ ] Enable HTTPS
- [ ] Set up rate limiting
- [ ] Configure firewall rules
- [ ] Remove debug endpoints
- [ ] Audit logging enabled
- [ ] Regular dependency updates

### Regular Maintenance

- [ ] Update dependencies monthly
- [ ] Rotate API keys quarterly
- [ ] Review access logs weekly
- [ ] Test for vulnerabilities

## 🐛 Vulnerability Reporting

If you discover a security vulnerability:

1. **Do NOT** open a public GitHub issue
2. Email security concerns to the maintainer
3. Include:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

## 📦 Dependencies Security

Check for vulnerabilities:

```bash
# Install safety checker
pip install safety

# Scan dependencies
safety check -r requirements.txt
```

Update dependencies:

```bash
pip install --upgrade -r requirements.txt
```

## 🔒 Recommended Production Setup

```
Internet
    │
    ▼
┌─────────────┐
│   Nginx     │ ← HTTPS termination, rate limiting
│  (Reverse   │
│   Proxy)    │
└─────────────┘
    │
    ▼
┌─────────────┐
│  FastAPI    │ ← API authentication, input validation
│  (DataMind) │
└─────────────┘
    │
    ▼
┌─────────────┐
│  Local      │ ← Vector store, Excel data
│  Storage    │
└─────────────┘
```

## 📄 License

This security policy is part of the DataMind project under MIT License.

---

**Last Updated**: January 2026
