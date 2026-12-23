
from fastapi.testclient import TestClient
from unittest.mock import patch

from app.main import app, vector_store


client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "Welcome to ResearchIQ!"
    assert response.json()["status"] == "Backend is running successfully"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["project"] == "ResearchIQ"


def test_search_pdf_rejects_empty_query():
    response = client.post(
        "/search-pdf",
        params={"query": ""}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Search query cannot be empty."


def test_search_pdf_rejects_invalid_top_k():
    response = client.post(
        "/search-pdf",
        params={
            "query": "AI healthcare",
            "top_k": 0
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "top_k must be greater than zero."


def test_search_pdf_rejects_unknown_filename():
    response = client.post(
        "/search-pdf",
        params={
            "query": "AI healthcare",
            "filename": "unknown.pdf"
        }
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "PDF is not indexed."


def test_ask_rejects_empty_question():
    response = client.post(
        "/ask",
        params={"question": ""}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Question cannot be empty."


def test_ask_rejects_invalid_top_k():
    response = client.post(
        "/ask",
        params={
            "question": "AI healthcare",
            "top_k": 0
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "top_k must be greater than zero."


def test_ask_rejects_unknown_filename():
    response = client.post(
        "/ask",
        params={
            "question": "AI healthcare",
            "filename": "unknown.pdf"
        }
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "PDF is not indexed."


@patch("app.main.answer_question")
def test_ask_returns_answer(mock_answer):
    mock_answer.return_value = {
        "answer": "AI helps in disease prediction.",
        "sources": [
            {
                "filename": "sample_research.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "score": 0.85
            }
        ],
        "total_chunks": 1
    }

    original_chunks = vector_store.chunks

    try:
        vector_store.chunks = [
            {"filename": "sample_research.pdf"}
        ]

        response = client.post(
            "/ask",
            params={
                "question": "How is AI used in healthcare?",
                "filename": "sample_research.pdf"
            }
        )

    finally:
        vector_store.chunks = original_chunks

    assert response.status_code == 200
    assert response.json()["answer"] == "AI helps in disease prediction."
    assert response.json()["total_chunks"] == 1
    assert response.json()["filename"] == "sample_research.pdf"

    mock_answer.assert_called_once()


def test_upload_pdf_rejects_non_pdf():
    response = client.post(
        "/upload-pdf",
        files={
            "file": (
                "research.txt",
                b"This is not a PDF",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF files are allowed."


def test_upload_pdf_rejects_invalid_pdf_content():
    response = client.post(
        "/upload-pdf",
        files={
            "file": (
                "research.pdf",
                b"This is not a valid PDF",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid PDF file."


def test_upload_pdf_rejects_duplicate_file(tmp_path):
    from app.main import UPLOAD_DIR
    from unittest.mock import patch

    upload_dir = UPLOAD_DIR
    upload_dir.mkdir(parents=True, exist_ok=True)

    duplicate_file = upload_dir / "duplicate.pdf"
    duplicate_file.write_bytes(b"%PDF-existing")

    try:
        response = client.post(
            "/upload-pdf",
            files={
                "file": (
                    "duplicate.pdf",
                    b"%PDF-new-content",
                    "application/pdf"
                )
            }
        )
    finally:
        duplicate_file.unlink(missing_ok=True)

    assert response.status_code == 409
    assert response.json()["detail"] == "This PDF is already uploaded."


@patch("app.main.vector_store.save")
@patch("app.main.vector_store.add_chunks")
@patch("app.main.chunk_pages")
@patch("app.main.fitz.open")
def test_upload_pdf_success(
    mock_pdf_open,
    mock_chunk_pages,
    mock_add_chunks,
    mock_save
):
    from app.main import UPLOAD_DIR
    from unittest.mock import MagicMock

    filename = "test_research_upload.pdf"
    file_path = UPLOAD_DIR / filename

    file_path.unlink(missing_ok=True)

    mock_page = MagicMock()
    mock_page.get_text.return_value = "AI is transforming healthcare."

    mock_pdf = MagicMock()
    mock_pdf.__enter__.return_value.__iter__.return_value = [mock_page]
    mock_pdf_open.return_value = mock_pdf

    mock_chunk_pages.return_value = [
        {
            "text": "AI is transforming healthcare.",
            "page_number": 1,
            "chunk_index": 0
        }
    ]

    try:
        response = client.post(
            "/upload-pdf",
            files={
                "file": (
                    filename,
                    b"%PDF-valid-test-content",
                    "application/pdf"
                )
            }
        )
    finally:
        file_path.unlink(missing_ok=True)

    assert response.status_code == 200
    assert response.json()["filename"] == filename
    assert response.json()["total_pages"] == 1
    assert response.json()["total_chunks"] == 1
    assert response.json()["message"] == (
        "PDF uploaded and indexed successfully!"
    )

    mock_chunk_pages.assert_called_once()
    mock_add_chunks.assert_called_once()
    mock_save.assert_called_once()



def test_search_pdf_returns_results():
    with patch("app.main.vector_store.search") as mock_search:
        mock_search.return_value = [
            {
                "text": "AI helps predict diseases.",
                "score": 0.85,
                "page_number": 1,
                "chunk_index": 0,
                "filename": "sample_research.pdf"
            }
        ]

        original_chunks = vector_store.chunks

        try:
            vector_store.chunks = [
                {"filename": "sample_research.pdf"}
            ]

            response = client.post(
                "/search-pdf",
                params={
                    "query": "AI healthcare",
                    "filename": "sample_research.pdf"
                }
            )
        finally:
            vector_store.chunks = original_chunks

    assert response.status_code == 200
    assert response.json()["total_results"] == 1
    assert response.json()["results"][0]["text"] == (
        "AI helps predict diseases."
    )

    mock_search.assert_called_once()


def test_search_pdf_rejects_invalid_filename():
    response = client.post(
        "/search-pdf",
        params={
            "query": "AI healthcare",
            "filename": "../secret.pdf"
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid filename."


@patch("app.main.answer_question")
def test_ask_returns_500_when_rag_fails(mock_answer):
    mock_answer.side_effect = RuntimeError("RAG processing failed.")

    original_chunks = vector_store.chunks

    try:
        vector_store.chunks = [
            {"filename": "sample_research.pdf"}
        ]

        response = client.post(
            "/ask",
            params={
                "question": "How is AI used?",
                "filename": "sample_research.pdf"
            }
        )
    finally:
        vector_store.chunks = original_chunks

    assert response.status_code == 500
    assert response.json()["detail"] == "RAG processing failed."

    mock_answer.assert_called_once()






def test_ask_rejects_invalid_filename():
    response = client.post(
        "/ask",
        params={
            "question": "How is AI used?",
            "filename": "../secret.pdf"
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid filename."


@patch("app.main.fitz.open")
def test_upload_pdf_handles_processing_failure(mock_pdf_open):
    from app.main import UPLOAD_DIR

    mock_pdf_open.side_effect = RuntimeError("PDF processing error")

    filename = "test_failed_upload.pdf"
    file_path = UPLOAD_DIR / filename

    file_path.unlink(missing_ok=True)

    response = client.post(
        "/upload-pdf",
        files={
            "file": (
                filename,
                b"%PDF-valid-test-content",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "PDF processing failed: PDF processing error"
    )
    assert not file_path.exists()
