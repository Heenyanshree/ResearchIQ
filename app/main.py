from app.services.text_processing import chunk_pages
from app.services.vector_store import VectorStore
from pathlib import Path
from app.services.rag import answer_question

import pymupdf as fitz
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI(
    title="ResearchIQ",
    description="AI-powered Research Assistant",
    version="1.0.0"
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

VECTOR_STORE_DIR = Path("data/vector_store")

vector_store = VectorStore()

index_file = VECTOR_STORE_DIR / "researchiq.index"
chunks_file = VECTOR_STORE_DIR / "chunks.json"

if index_file.exists() and chunks_file.exists():
    vector_store.load(str(VECTOR_STORE_DIR))
    print(f"Loaded {vector_store.index.ntotal} vectors from FAISS.")
else:
    print("Starting with an empty FAISS vector store.")


@app.get("/")
def home():
    return {
        "message": "Welcome to ResearchIQ!",
        "status": "Backend is running successfully"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "ResearchIQ"
    }

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    file_path = UPLOAD_DIR / Path(file.filename).name

    if file_path.exists():
        raise HTTPException(
            status_code=409,
            detail="This PDF is already uploaded."
        )

    content = await file.read()

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file."
        )

    file_path.write_bytes(content)

    try:
        pages = []

        with fitz.open(file_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                pages.append({
                    "page_number": page_number,
                    "text": page.get_text()
                })

        chunks = chunk_pages(
            pages,
            chunk_size=500,
            overlap=50
        )

        for chunk in chunks:
            chunk["filename"] = file_path.name

        if chunks:
            vector_store.add_chunks(chunks)
            vector_store.save(str(VECTOR_STORE_DIR))

    except Exception as e:
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(e)}"
        )

    return {
        "filename": file_path.name,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
        "vectors_in_store": vector_store.index.ntotal,
        "message": "PDF uploaded and indexed successfully!"
    }


@app.post("/search-pdf")
async def search_pdf(
    query: str,
    top_k: int = 3,
    filename: str | None = None
):
    if not query.strip():
        raise HTTPException(
            status_code=400,
            detail="Search query cannot be empty."
        )

    if top_k <= 0:
        raise HTTPException(
            status_code=400,
            detail="top_k must be greater than zero."
        )

    if filename:
        filename = filename.strip()

        if Path(filename).name != filename:
            raise HTTPException(
                status_code=400,
                detail="Invalid filename."
            )

        indexed_files = {
            chunk.get("filename")
            for chunk in vector_store.chunks
        }

        if filename not in indexed_files:
            raise HTTPException(
                status_code=404,
                detail="PDF is not indexed."
            )
    results = vector_store.search(
        query=query,
        top_k=top_k,
        filename=filename
    )

    SIMILARITY_THRESHOLD = 0.05

    results = [
        result for result in results
        if result.get("score", 0) >= SIMILARITY_THRESHOLD
    ]

    return {
        "query": query,
        "filename": filename,
        "results": results,
        "total_results": len(results)
    }


@app.post("/ask")
async def ask_question(
    question: str,
    top_k: int = 3,
    filename: str | None = None
):
    if not question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if top_k <= 0:
        raise HTTPException(
            status_code=400,
            detail="top_k must be greater than zero."
        )

    if filename:
        filename = filename.strip()

        if Path(filename).name != filename:
            raise HTTPException(
                status_code=400,
                detail="Invalid filename."
            )

        indexed_files = {
            chunk.get("filename")
            for chunk in vector_store.chunks
        }

        if filename not in indexed_files:
            raise HTTPException(
                status_code=404,
                detail="PDF is not indexed."
            )

    try:
        result = answer_question(
            question=question,
            vector_store=vector_store,
            top_k=top_k,
            filename=filename
        )

        return {
            "question": question,
            "filename": filename,
            "answer": result["answer"],
            "sources": result["sources"],
            "total_chunks": result["total_chunks"]
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
