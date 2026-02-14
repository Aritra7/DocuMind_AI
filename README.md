# DocuMind AI

An end-to-end Retrieval-Augmented Generation (RAG) pipeline that automates the ingestion and analysis of complex documents. Upload a PDF, get an instant AI-generated summary with key points, and ask natural-language questions with citation-backed answers.

## Architecture

```
Upload PDF --> S3 (MinIO) --> Background Processing Pipeline:
  |-- Extract text (pdfplumber)
  |-- Chunk text (LangChain RecursiveCharacterTextSplitter)
  |-- Embed chunks (all-MiniLM-L6-v2, 384-dim)
  |-- Store vectors (Pinecone)
  |-- Generate summary + key points (Claude API)
  |-- Save to PostgreSQL, mark READY

Q&A Flow:
  User question --> Embed query --> Retrieve relevant chunks from Pinecone
  --> Pass chunks + question to Claude API --> Return answer with citations
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI, Python 3.11 |
| LLM | Claude API (Anthropic) |
| Vector DB | Pinecone (serverless) |
| Embeddings | all-MiniLM-L6-v2 (sentence-transformers) |
| Text Splitting | LangChain RecursiveCharacterTextSplitter |
| Database | PostgreSQL 15 (async via SQLAlchemy + asyncpg) |
| Object Storage | MinIO (S3-compatible) |
| PDF Processing | pdfplumber |
| Containerization | Docker & Docker Compose |
| Caching | Redis |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Health check |
| `POST` | `/documents` | Upload a PDF and start processing |
| `GET` | `/documents` | List all documents |
| `GET` | `/documents/{id}` | Get document details with summary and key points |
| `GET` | `/documents/{id}/summary` | Get summary and key points |
| `POST` | `/documents/{id}/qa` | Ask a question about the document |
| `DELETE` | `/documents/{id}` | Delete document from all stores |
| `GET` | `/files/{id}` | Stream the original PDF |

## Getting Started

### Prerequisites

- Docker & Docker Compose
- [Anthropic API key](https://console.anthropic.com/)
- [Pinecone API key](https://www.pinecone.io/)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Aritra7/DocuMind_AI.git
   cd DocuMind_AI/documind
   ```

2. **Configure environment variables**

   Edit `backend/.env` and set your API keys:
   ```
   ANTHROPIC_API_KEY=your-anthropic-api-key
   PINECONE_API_KEY=your-pinecone-api-key
   ```

3. **Start the services**
   ```bash
   docker-compose up --build
   ```

   This starts PostgreSQL, MinIO, Redis, and the FastAPI backend.

4. **Verify**

   Visit `http://localhost:8000` — you should see:
   ```json
   {"message": "Welcome to DocuMind AI", "status": "healthy"}
   ```

### Usage

**Upload a document:**
```bash
curl -X POST http://localhost:8000/documents \
  -F "file=@your-document.pdf"
```

**Check processing status:**
```bash
curl http://localhost:8000/documents/1
```

**Get the summary:**
```bash
curl http://localhost:8000/documents/1/summary
```

**Ask a question:**
```bash
curl -X POST http://localhost:8000/documents/1/qa \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key terms of this agreement?"}'
```

## Project Structure

```
documind/
  backend/
    app/
      main.py          # FastAPI app, RAG pipeline, all endpoints
      models.py         # SQLAlchemy models (Document, Chunk)
    requirements.txt
    Dockerfile
    entrypoint.sh
    .env
  frontend/             # Next.js frontend (in progress)
  docker-compose.yml
```
