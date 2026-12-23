from app.services.text_processing import clean_text, chunk_text, chunk_pages


def test_clean_text():
    text = "Hello     World\n\n\nPython"

    result = clean_text(text)

    assert result == "Hello World\n\nPython"


def test_chunk_text():
    text = " ".join(["word"] * 1200)

    chunks = chunk_text(
        text,
        chunk_size=500,
        overlap=50
    )

    assert len(chunks) == 3
    assert len(chunks[0].split()) == 500
    assert len(chunks[1].split()) == 500


def test_empty_text():
    result = chunk_text("")

    assert result == []



def test_chunk_pages_preserves_page_numbers():
    pages = [
        {"page_number": 1, "text": "Artificial intelligence helps healthcare."},
        {"page_number": 2, "text": "Machine learning predicts diseases."}
    ]

    result = chunk_pages(pages, chunk_size=100, overlap=10)

    assert len(result) == 2
    assert result[0]["page_number"] == 1
    assert result[1]["page_number"] == 2
    assert result[0]["chunk_index"] == 0
    assert result[1]["chunk_index"] == 0


def test_chunk_pages_handles_empty_pages():
    assert chunk_pages([]) == []


def test_chunk_pages_handles_empty_page_text():
    pages = [{"page_number": 1, "text": ""}]
    assert chunk_pages(pages) == []


def test_chunk_pages_rejects_invalid_chunk_size():
    pages = [{"page_number": 1, "text": "AI healthcare research"}]

    try:
        chunk_pages(pages, chunk_size=0)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert str(error) == "chunk_size must be positive"


def test_chunk_pages_rejects_invalid_overlap():
    pages = [{"page_number": 1, "text": "AI healthcare research"}]

    try:
        chunk_pages(pages, chunk_size=5, overlap=5)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert str(error) == "overlap must be between 0 and chunk_size"
