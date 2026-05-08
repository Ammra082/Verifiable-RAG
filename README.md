# 🔍 Verifiable RAG

**Enterprise Document QA with Citations, Confidence Scoring, and User Authentication**

Verifiable RAG is a production-grade Retrieval-Augmented Generation system built to reduce hallucinations and improve answer trustworthiness. Every answer is grounded strictly in your uploaded documents, backed by exact citations and a confidence score.

---

## ✨ Key Features

| Feature | Details |
|---|---|
| 🔐 Authentication | JWT-based login/register, bcrypt passwords, per-user data isolation |
| 📄 Document Ingestion | PDF upload → page extraction → structure-aware chunking with provenance |
| 🔎 Hybrid Retrieval | BM25 + vector similarity merged with Reciprocal Rank Fusion |
| 🤖 Grounded Generation | Strict prompt design — never fabricates facts or citations |
| 📊 Confidence Scoring | Second LLM pass assigns 0–100 score with High/Partial/Low label |
| 🔗 Exact Citations | `[Doc: file.pdf, Page N, Chunk M]` tied to real retrieved chunks |
| 🖥️ Enterprise UI | Streamlit dark-mode UI with citation panel and confidence badges |
| 🐳 Docker Ready | Full docker-compose setup for local or cloud deployment |

---

## 🏗️ Architecture

```
User Request
     │
     ▼
Streamlit Frontend
     │  HTTP/REST
     ▼
FastAPI Backend
     │
     ├── Auth (JWT + bcrypt)
     ├── Document Service
     │     ├── PyMuPDF Extraction
     │     ├── Structure-Aware Chunker
     │     └── SentenceTransformer Embedder
     │
     └── RAG Pipeline
           ├── ChromaDB (vector search, per-user collections)
           ├── BM25 (keyword search)
           ├── RRF Fusion
           ├── Groq LLM (grounded generation)
           └── Groq LLM (confidence evaluation)
```

---

## 📁 Project Structure

```
Verifiable RAG Project/
├── backend/
│   └── app/
│       ├── api/          # Route handlers (auth, documents, chat, retrieval)
│       ├── auth/         # JWT, bcrypt, FastAPI dependencies
│       ├── core/         # Config (Pydantic Settings), logging
│       ├── db/           # Engine, session, init
│       ├── models/       # SQLAlchemy ORM models
│       ├── schemas/      # Pydantic v2 schemas
│       ├── services/     # Business logic (document, chat)
│       └── rag/          # Extractor, chunker, embedder, vector store,
│                         #   BM25, retriever, generator, evaluator
├── frontend/
│   ├── app.py            # Streamlit main app
│   ├── api_client.py     # HTTP client for backend
│   └── app_config.py     # Frontend configuration
├── tests/
│   ├── conftest.py
│   ├── test_auth.py
│   ├── test_documents.py
│   ├── test_chat.py
│   └── test_retrieval.py
├── .env.example
├── requirements.txt
├── docker-compose.yml
├── Dockerfile.backend
└── Dockerfile.frontend
```

---

## 🚀 Quick Start

### 1. Clone & configure

```bash
cd "Verifiable RAG Project"
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### 2. Create virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the backend

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

### 5. Start the frontend (new terminal)

```bash
cd frontend
streamlit run app.py
```

Visit: **http://localhost:8501**

---

## 🐳 Docker Deployment

```bash
# Build and start both services
docker-compose up --build

# Backend: http://localhost:8000
# Frontend: http://localhost:8501
# API docs: http://localhost:8000/docs
```

---

## ⚙️ Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `SECRET_KEY` | ✅ | — | JWT signing secret (use `openssl rand -hex 32`) |
| `GROQ_API_KEY` | ✅ | — | Groq API key for LLM calls |
| `DATABASE_URL` | — | `sqlite:///./verifiable_rag.db` | Database connection string |
| `GROQ_MODEL` | — | `llama-3.3-70b-versatile` | Groq model name |
| `EMBEDDING_MODEL` | — | `all-MiniLM-L6-v2` | SentenceTransformer model |
| `CHUNK_SIZE` | — | `800` | Max characters per chunk |
| `CHUNK_OVERLAP` | — | `150` | Overlap between chunks |
| `TOP_K_RETRIEVAL` | — | `6` | Chunks to retrieve per query |
| `BM25_WEIGHT` | — | `0.4` | BM25 weight in RRF fusion |
| `VECTOR_WEIGHT` | — | `0.6` | Vector weight in RRF fusion |
| `UPLOAD_DIR` | — | `uploads` | PDF storage directory |
| `CHROMA_PERSIST_DIR` | — | `chroma_db` | ChromaDB storage directory |
| `BACKEND_URL` | — | `http://localhost:8000` | Backend URL for frontend |
| `MAX_FILE_SIZE_MB` | — | `50` | Max upload size in MB |

---

## 🧪 Running Tests

```bash
cd "Verifiable RAG Project"
pytest tests/ -v
```

---

## 📡 API Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| POST | `/api/auth/register` | — | Register new account |
| POST | `/api/auth/login` | — | Login, get JWT token |
| GET | `/api/auth/me` | ✅ | Current user profile |
| POST | `/api/documents/upload` | ✅ | Upload and ingest PDF |
| GET | `/api/documents/` | ✅ | List user's documents |
| DELETE | `/api/documents/{id}` | ✅ | Delete document |
| GET | `/api/documents/{id}/chunks` | ✅ | Inspect document chunks |
| POST | `/api/chat/` | ✅ | Main RAG chat endpoint |
| GET | `/api/chat/sessions` | ✅ | List chat sessions |
| GET | `/api/chat/sessions/{id}/messages` | ✅ | Get session history |
| POST | `/api/retrieval/debug` | ✅ | Debug: inspect retrieval |
| GET | `/health` | — | Health check |

Interactive docs: **http://localhost:8000/docs**

---

## 🔒 Security Design

- **Password hashing**: bcrypt via passlib
- **JWT tokens**: signed with HS256, configurable expiry
- **Data isolation**: per-user ChromaDB collections + DB-level user_id filtering
- **File validation**: PDF content-type + extension check + size limit
- **Protected routes**: all document/chat endpoints require valid JWT
- **No hallucinations**: strict system prompt + citation validation

---

## 🔧 Retrieval Pipeline Detail

```
Question
   │
   ├── Embed (all-MiniLM-L6-v2)
   │       └── ChromaDB vector search → top-K by cosine similarity
   │
   └── Tokenize
           └── BM25 Okapi search → top-K by BM25 score
   │
   └── Reciprocal Rank Fusion (RRF)
           └── weight=0.6 (vector) + weight=0.4 (BM25)
   │
   └── Top-K chunks → LLM (Groq) → Answer + Citations
   │
   └── LLM Evaluator → Confidence Score (0–100)
```

---

## 🗺️ Suggested Next Steps

1. **Async ingestion** — Move PDF processing to Celery/ARQ background workers
2. **Reranking** — Add a cross-encoder reranker (e.g., `ms-marco-MiniLM`) after RRF
3. **OCR fallback** — Add Tesseract OCR for image-heavy/scanned PDFs
4. **Multi-modal** — Support DOCX, TXT, Markdown uploads
5. **PostgreSQL** — Swap `DATABASE_URL` to PostgreSQL for production
6. **Streaming** — Stream answer tokens via WebSocket or Server-Sent Events
7. **Role-based access** — Add admin roles for document sharing between users
8. **Evaluation dashboard** — Aggregate confidence scores and citation coverage metrics

---

## 📝 License

MIT — See LICENSE file for details.

---

*Built with FastAPI · ChromaDB · SentenceTransformers · Groq · Streamlit*
