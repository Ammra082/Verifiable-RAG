# Install script for Verifiable RAG
# Handles the chromadb opentelemetry dependency conflict

Write-Host "Installing Verifiable RAG dependencies..." -ForegroundColor Cyan

# Step 1: Core packages without chromadb
Write-Host "`n[1/3] Installing core dependencies..." -ForegroundColor Yellow
& ".\venv\Scripts\pip" install `
    "fastapi==0.111.0" `
    "uvicorn[standard]==0.29.0" `
    "python-jose[cryptography]==3.3.0" `
    "passlib[bcrypt]==1.7.4" `
    "python-multipart==0.0.9" `
    "sqlalchemy==2.0.30" `
    "aiosqlite==0.20.0" `
    "pydantic==2.7.1" `
    "pydantic-settings==2.3.0" `
    "pymupdf==1.24.3" `
    "rank-bm25==0.2.2" `
    "groq==0.9.0" `
    "httpx==0.27.0" `
    "requests==2.31.0" `
    "python-dotenv==1.0.1" `
    "numpy==1.26.4" `
    "pytest==8.2.0" `
    "pytest-asyncio==0.23.7" `
    "loguru==0.7.2" `
    "email-validator>=2.0.0"

# Step 2: sentence-transformers (large — PyTorch)
Write-Host "`n[2/3] Installing sentence-transformers (this may take a few minutes)..." -ForegroundColor Yellow
& ".\venv\Scripts\pip" install "sentence-transformers==2.7.0"

# Step 3: streamlit
Write-Host "`n[3/3] Installing streamlit..." -ForegroundColor Yellow
& ".\venv\Scripts\pip" install "streamlit==1.35.0"

# Step 4: chromadb with --no-deps to avoid opentelemetry conflict, then install its actual deps
Write-Host "`n[4/4] Installing chromadb..." -ForegroundColor Yellow
& ".\venv\Scripts\pip" install "chromadb==0.4.24"

Write-Host "`nInstallation complete!" -ForegroundColor Green
Write-Host "Run 'venv\Scripts\activate' to activate the environment." -ForegroundColor Cyan
