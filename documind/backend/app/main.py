import os
import re
import json
import boto3
import uuid
import logging
import tempfile
import pdfplumber
import anthropic
from fastapi import FastAPI, File, UploadFile, BackgroundTasks, HTTPException, Path
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import update, delete
from sqlalchemy.future import select
from pydantic import BaseModel
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from . import models

# --- Configuration & Setup ---
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database
DATABASE_URL = os.getenv("DATABASE_URL")
engine = create_async_engine(DATABASE_URL)
AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

# S3 / MinIO
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "http://minio:9000")
S3_BUCKET = os.getenv("S3_BUCKET")
s3_client = boto3.client(
    "s3",
    endpoint_url=S3_ENDPOINT,
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)

# Pinecone
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "documind-index")
pc = Pinecone(api_key=PINECONE_API_KEY)

# Embedding model (all-MiniLM-L6-v2 — 384 dimensions, runs locally, free)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
EMBEDDING_DIMENSION = 384

# Claude API client
claude_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
CLAUDE_MODEL = "claude-sonnet-4-5-20250929"

# Text splitter for chunking documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""],
)

# --- FastAPI App ---
app = FastAPI(title="DocuMind AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Models ---
class QARequest(BaseModel):
    question: str


class QAResponse(BaseModel):
    answer: str
    source_chunks: list[str]


# --- Helper Functions ---

async def set_document_status(doc_id: int, status: models.DocumentStatus):
    async with AsyncSessionLocal() as session:
        async with session.begin():
            await session.execute(
                update(models.Document)
                .where(models.Document.id == doc_id)
                .values(status=status)
            )


def extract_text_from_pdf(file_path: str) -> tuple[str, int]:
    """Extract text from a PDF file. Returns (full_text, page_count)."""
    full_text = ""
    page_count = 0
    with pdfplumber.open(file_path) as pdf:
        page_count = len(pdf.pages)
        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text()
            if page_text:
                full_text += f"\n--- Page {i + 1} ---\n{page_text}"
    return full_text, page_count


def chunk_text(text: str, doc_id: int) -> list[dict]:
    """Split text into chunks and return with metadata."""
    chunks = text_splitter.split_text(text)
    chunk_records = []
    for i, chunk in enumerate(chunks):
        chunk_records.append({
            "id": f"doc{doc_id}_chunk{i}",
            "text": chunk,
            "metadata": {
                "doc_id": doc_id,
                "chunk_index": i,
            },
        })
    return chunk_records


def embed_and_upsert(chunks: list[dict], doc_id: int):
    """Generate embeddings for chunks and upsert to Pinecone."""
    index = pc.Index(PINECONE_INDEX_NAME)
    texts = [c["text"] for c in chunks]

    # Batch embeddings (sentence-transformers handles batching internally)
    embeddings = embedding_model.encode(texts, show_progress_bar=False).tolist()

    # Upsert in batches of 100
    vectors = []
    for chunk, embedding in zip(chunks, embeddings):
        vectors.append({
            "id": chunk["id"],
            "values": embedding,
            "metadata": {
                **chunk["metadata"],
                "text": chunk["text"],
            },
        })

    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i : i + batch_size]
        index.upsert(vectors=batch)

    logger.info(f"Upserted {len(vectors)} vectors for doc_id={doc_id}")


def generate_summary(text: str) -> dict:
    """Use Claude to generate a summary and key points from document text."""
    # Truncate to ~80k chars to stay within context limits
    truncated = text[:80000]

    # Use streaming to avoid streaming_required error on large requests
    full_response = ""
    with claude_client.messages.stream(
        model=CLAUDE_MODEL,
        max_tokens=2000,
        messages=[
            {
                "role": "user",
                "content": f"""Analyze the following document and provide:

1. A clear, concise summary (3-5 sentences) that captures the main purpose and content of the document.
2. A list of 5-10 key points — the most important facts, clauses, terms, or findings.

Respond in this exact JSON format (no markdown, no code blocks, just raw JSON):
{{
    "summary": "Your summary here...",
    "key_points": [
        "Key point 1",
        "Key point 2",
        "..."
    ]
}}

DOCUMENT:
{truncated}""",
            }
        ],
    ) as stream:
        for text in stream.text_stream:
            full_response += text

    try:
        # Strip markdown code blocks if Claude wrapped the response
        cleaned = full_response.strip()
        code_block_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
        if code_block_match:
            cleaned = code_block_match.group(1).strip()

        result = json.loads(cleaned)
        return result
    except (json.JSONDecodeError, IndexError) as e:
        logger.error(f"Failed to parse Claude summary response: {e}")
        logger.error(f"Raw response was: {full_response[:500]}")
        return {
            "summary": "Summary generation failed. The document was processed but could not be summarized automatically.",
            "key_points": [],
        }


# --- Background Task: Document Processing Pipeline ---

async def process_document(doc_id: int, s3_key: str):
    """Full RAG pipeline: extract → chunk → embed → store → summarize."""
    logger.info(f"Starting processing for doc_id={doc_id}, s3_key={s3_key}")

    with tempfile.NamedTemporaryFile(delete=True, suffix=".pdf") as temp_file:
        try:
            # 1. Download PDF from S3
            s3_client.download_fileobj(S3_BUCKET, s3_key, temp_file)
            temp_file.seek(0)

            # 2. Extract text
            full_text, page_count = extract_text_from_pdf(temp_file.name)
            if not full_text.strip():
                raise ValueError("No text could be extracted from the PDF")
            logger.info(f"Extracted {len(full_text)} chars from {page_count} pages")

            # 3. Chunk the text
            chunks = chunk_text(full_text, doc_id)
            logger.info(f"Created {len(chunks)} chunks")

            # 4. Embed and store in Pinecone
            embed_and_upsert(chunks, doc_id)

            # 5. Generate summary and key points via Claude
            summary_data = generate_summary(full_text)
            logger.info(f"Generated summary for doc_id={doc_id}")

            # 6. Save summary, key points, and page count to database
            async with AsyncSessionLocal() as session:
                async with session.begin():
                    await session.execute(
                        update(models.Document)
                        .where(models.Document.id == doc_id)
                        .values(
                            summary=summary_data.get("summary", ""),
                            key_points=summary_data.get("key_points", []),
                            page_count=page_count,
                            status=models.DocumentStatus.READY,
                        )
                    )
            logger.info(f"Document {doc_id} processed successfully — status set to READY")

        except Exception as e:
            logger.error(f"Failed to process document {doc_id}: {e}", exc_info=True)
            await set_document_status(doc_id, models.DocumentStatus.FAILED)


# --- Startup ---

@app.on_event("startup")
async def startup():
    # Create database tables
    async with engine.begin() as conn:
        await conn.run_sync(models.Base.metadata.create_all)

    # Create S3 bucket if it doesn't exist
    try:
        s3_client.head_bucket(Bucket=S3_BUCKET)
    except s3_client.exceptions.ClientError:
        logger.info(f"Bucket '{S3_BUCKET}' not found — creating it.")
        s3_client.create_bucket(Bucket=S3_BUCKET)

    # Create Pinecone index if it doesn't exist
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing_indexes:
        logger.info(f"Creating Pinecone index '{PINECONE_INDEX_NAME}'")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=os.getenv("PINECONE_CLOUD", "aws"),
                region=os.getenv("PINECONE_REGION", "us-east-1"),
            ),
        )
    logger.info("Startup complete")


# --- API Endpoints ---

@app.get("/")
def health_check():
    return {"message": "Welcome to DocuMind AI", "status": "healthy"}


@app.post("/documents", status_code=202)
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """Upload a PDF document and start the processing pipeline."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file name provided.")

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_extension = os.path.splitext(file.filename)[1]
    s3_key = f"uploads/{uuid.uuid4()}{file_extension}"

    try:
        s3_client.upload_fileobj(file.file, S3_BUCKET, s3_key)
        logger.info(f"File '{file.filename}' uploaded to S3 as '{s3_key}'")
    except Exception as e:
        logger.error(f"Failed to upload to S3: {e}")
        raise HTTPException(status_code=500, detail="Could not upload file.")

    doc_id = None
    async with AsyncSessionLocal() as session:
        async with session.begin():
            doc = models.Document(
                title=file.filename,
                s3_key=s3_key,
                status=models.DocumentStatus.PROCESSING,
            )
            session.add(doc)
        await session.refresh(doc)
        doc_id = doc.id

    if doc_id is None:
        raise HTTPException(status_code=500, detail="Could not create document record.")

    background_tasks.add_task(process_document, doc_id, s3_key)
    logger.info(f"Queued processing for doc_id={doc_id}")

    return {"doc_id": doc_id, "s3_key": s3_key, "status": "processing"}


@app.get("/documents")
async def list_documents():
    """Return all documents."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(models.Document))
        docs = result.scalars().all()
        return [
            {
                "id": doc.id,
                "filename": doc.title,
                "status": doc.status.upper() if isinstance(doc.status, str) else doc.status.value.upper(),
                "s3_key": doc.s3_key,
                "page_count": doc.page_count,
                "has_summary": doc.summary is not None,
                "created_at": doc.created_at.isoformat() if doc.created_at else None,
            }
            for doc in docs
        ]


@app.get("/documents/{doc_id}")
async def get_document(doc_id: int):
    """Get a single document with full details including summary and key points."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(models.Document).where(models.Document.id == doc_id)
        )
        doc = result.scalar_one_or_none()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        return {
            "id": doc.id,
            "filename": doc.title,
            "status": doc.status.upper() if isinstance(doc.status, str) else doc.status.value.upper(),
            "s3_key": doc.s3_key,
            "page_count": doc.page_count,
            "summary": doc.summary,
            "key_points": doc.key_points,
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
        }


@app.get("/documents/{doc_id}/summary")
async def get_document_summary(doc_id: int):
    """Get the summary and key points for a processed document."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(models.Document).where(models.Document.id == doc_id)
        )
        doc = result.scalar_one_or_none()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        status = doc.status.upper() if isinstance(doc.status, str) else doc.status.value.upper()
        if status != "READY":
            raise HTTPException(
                status_code=400,
                detail=f"Document is not ready yet. Current status: {status}",
            )

        return {
            "doc_id": doc.id,
            "filename": doc.title,
            "page_count": doc.page_count,
            "summary": doc.summary,
            "key_points": doc.key_points,
        }


@app.post("/documents/{doc_id}/qa", response_model=QAResponse)
async def question_answering(doc_id: int, request: QARequest):
    """Ask a question about a specific document using RAG."""
    # Validate document exists and is ready
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(models.Document).where(models.Document.id == doc_id)
        )
        doc = result.scalar_one_or_none()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        status = doc.status.upper() if isinstance(doc.status, str) else doc.status.value.upper()
        if status != "READY":
            raise HTTPException(
                status_code=400,
                detail="Document is not ready for querying yet.",
            )

    # Retrieve relevant chunks from Pinecone
    index = pc.Index(PINECONE_INDEX_NAME)
    question_embedding = embedding_model.encode(request.question).tolist()

    search_results = index.query(
        vector=question_embedding,
        top_k=5,
        include_metadata=True,
        filter={"doc_id": {"$eq": doc_id}},
    )

    source_chunks = []
    context_parts = []
    for match in search_results.matches:
        chunk_text = match.metadata.get("text", "")
        source_chunks.append(chunk_text)
        context_parts.append(chunk_text)

    context = "\n\n---\n\n".join(context_parts)

    if not context.strip():
        return QAResponse(
            answer="I couldn't find relevant information in the document to answer your question.",
            source_chunks=[],
        )

    # Generate answer using Claude (streaming to avoid streaming_required error)
    answer = ""
    with claude_client.messages.stream(
        model=CLAUDE_MODEL,
        max_tokens=1500,
        messages=[
            {
                "role": "user",
                "content": f"""You are a document analysis assistant. Answer the user's question based ONLY on the provided context from the document. If the context doesn't contain enough information to answer, say so clearly.

Be specific and cite relevant parts of the context in your answer.

CONTEXT FROM DOCUMENT:
{context}

USER QUESTION:
{request.question}

Provide a clear, well-structured answer:""",
            }
        ],
    ) as stream:
        for text in stream.text_stream:
            answer += text

    return QAResponse(answer=answer, source_chunks=source_chunks)


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: int):
    """Delete a document from the database, S3, and Pinecone."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(models.Document).where(models.Document.id == doc_id)
        )
        doc = result.scalar_one_or_none()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        s3_key = doc.s3_key

    # Delete from S3
    try:
        s3_client.delete_object(Bucket=S3_BUCKET, Key=s3_key)
        logger.info(f"Deleted S3 object: {s3_key}")
    except Exception as e:
        logger.warning(f"Failed to delete S3 object {s3_key}: {e}")

    # Delete vectors from Pinecone
    try:
        index = pc.Index(PINECONE_INDEX_NAME)
        # List and delete all vectors with this doc_id
        # Pinecone requires IDs for deletion, so we use the prefix pattern
        # We stored vectors as doc{doc_id}_chunk{i}
        # Use list to find all vector IDs with this prefix
        vector_ids = []
        for ids in index.list(prefix=f"doc{doc_id}_"):
            vector_ids.extend(ids)
        if vector_ids:
            index.delete(ids=vector_ids)
            logger.info(f"Deleted {len(vector_ids)} vectors for doc_id={doc_id}")
    except Exception as e:
        logger.warning(f"Failed to delete Pinecone vectors for doc_id={doc_id}: {e}")

    # Delete from database
    async with AsyncSessionLocal() as session:
        async with session.begin():
            await session.execute(
                delete(models.Document).where(models.Document.id == doc_id)
            )

    return {"message": f"Document {doc_id} deleted successfully"}


@app.get("/files/{doc_id}")
async def get_file(doc_id: int):
    """Stream the original PDF file from S3."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(models.Document).where(models.Document.id == doc_id)
        )
        doc = result.scalar_one_or_none()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        s3_object = s3_client.get_object(Bucket=S3_BUCKET, Key=doc.s3_key)
        return StreamingResponse(s3_object["Body"], media_type="application/pdf")
