import json
import faiss
import numpy as np
import pytest
from unittest.mock import patch

from app.services.vector_store import VectorStore


def fake_embeddings(texts):
    """Return deterministic 384-dimensional normalized embeddings."""
    embeddings = []

    for i, _ in enumerate(texts):
        vector = np.zeros(384, dtype="float32")
        vector[i % 384] = 1.0
        embeddings.append(vector)

    return np.array(embeddings, dtype="float32")


def test_add_chunks():
    store = VectorStore()

    chunks = [
        {
            "text": "AI in healthcare",
            "filename": "research.pdf",
            "page_number": 1,
            "chunk_index": 0
        }
    ]

    with patch(
        "app.services.vector_store.generate_embeddings",
        side_effect=fake_embeddings
    ):
        store.add_chunks(chunks)

    assert store.index.ntotal == 1
    assert len(store.chunks) == 1


def test_add_empty_chunks():
    store = VectorStore()

    store.add_chunks([])

    assert store.index.ntotal == 0
    assert store.chunks == []


def test_add_chunks_invalid_dimensions():
    store = VectorStore()

    chunks = [{"text": "AI research"}]

    with patch(
        "app.services.vector_store.generate_embeddings",
        return_value=np.array([1, 2, 3])
    ):
        with pytest.raises(
            ValueError,
            match="Invalid embedding dimensions"
        ):
            store.add_chunks(chunks)


def test_add_chunks_dimension_mismatch():
    store = VectorStore()

    chunks = [{"text": "AI research"}]

    with patch(
        "app.services.vector_store.generate_embeddings",
        return_value=np.ones((1, 128), dtype="float32")
    ):
        with pytest.raises(
            ValueError,
            match="Embedding dimension mismatch"
        ):
            store.add_chunks(chunks)


def test_search_empty_store():
    store = VectorStore()

    assert store.search("AI research") == []


def test_search_empty_query():
    store = VectorStore()

    assert store.search("") == []
    assert store.search("   ") == []


def test_search_invalid_top_k():
    store = VectorStore()

    assert store.search("AI research", top_k=0) == []


def test_search_returns_results():
    store = VectorStore()

    chunks = [
        {
            "text": "AI in healthcare",
            "filename": "research.pdf",
            "page_number": 1,
            "chunk_index": 0
        },
        {
            "text": "Machine learning research",
            "filename": "ml.pdf",
            "page_number": 2,
            "chunk_index": 1
        }
    ]

    with patch(
        "app.services.vector_store.generate_embeddings",
        side_effect=fake_embeddings
    ):
        store.add_chunks(chunks)

        # Same vector as first chunk
        def query_embedding(texts):
            vector = np.zeros(384, dtype="float32")
            vector[0] = 1.0
            return np.array([vector])

        with patch(
            "app.services.vector_store.generate_embeddings",
            side_effect=query_embedding
        ):
            results = store.search("AI healthcare")

    assert len(results) == 2
    assert results[0]["text"] == "AI in healthcare"
    assert results[0]["score"] == 1.0


def test_search_filters_by_filename():
    store = VectorStore()

    chunks = [
        {
            "text": "AI in healthcare",
            "filename": "research.pdf",
            "page_number": 1,
            "chunk_index": 0
        },
        {
            "text": "Machine learning research",
            "filename": "ml.pdf",
            "page_number": 2,
            "chunk_index": 1
        }
    ]

    with patch(
        "app.services.vector_store.generate_embeddings",
        side_effect=fake_embeddings
    ):
        store.add_chunks(chunks)

        results = store.search(
            "AI healthcare",
            filename="ml.pdf"
        )

    assert len(results) == 1
    assert results[0]["filename"] == "ml.pdf"


def test_save_and_load(tmp_path):
    store = VectorStore()

    chunks = [
        {
            "text": "AI in healthcare",
            "filename": "research.pdf",
            "page_number": 1,
            "chunk_index": 0
        }
    ]

    with patch(
        "app.services.vector_store.generate_embeddings",
        side_effect=fake_embeddings
    ):
        store.add_chunks(chunks)

    store.save(str(tmp_path))

    new_store = VectorStore()
    new_store.load(str(tmp_path))

    assert new_store.index.ntotal == 1
    assert new_store.chunks == chunks


def test_load_missing_files(tmp_path):
    store = VectorStore()

    with pytest.raises(
        FileNotFoundError,
        match="Saved vector store not found."
    ):
        store.load(str(tmp_path))


def test_load_dimension_mismatch(tmp_path):
    store = VectorStore(dimension=384)

    wrong_index = __import__("faiss").IndexFlatIP(128)
    __import__("faiss").write_index(
        wrong_index,
        str(tmp_path / "researchiq.index")
    )

    (tmp_path / "chunks.json").write_text(
        "[]",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Saved index dimension mismatch"
    ):
        store.load(str(tmp_path))


def test_load_chunk_count_mismatch(tmp_path):
    store = VectorStore()

    index = __import__("faiss").IndexFlatIP(384)
    vector = np.zeros((1, 384), dtype="float32")
    index.add(vector)

    __import__("faiss").write_index(
        index,
        str(tmp_path / "researchiq.index")
    )

    (tmp_path / "chunks.json").write_text(
        "[]",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="FAISS index and chunk metadata count mismatch"
    ):
        store.load(str(tmp_path))



def test_search_respects_top_k():
    store = VectorStore()

    chunks = [
        {"text": "First document", "filename": "a.pdf"},
        {"text": "Second document", "filename": "b.pdf"},
        {"text": "Third document", "filename": "c.pdf"}
    ]

    with patch(
        "app.services.vector_store.generate_embeddings",
        side_effect=fake_embeddings
    ):
        store.add_chunks(chunks)

        results = store.search(
            "AI research",
            top_k=1
        )

    assert len(results) == 1


def test_search_skips_invalid_faiss_index():
    store = VectorStore()

    chunks = [
        {"text": "AI research", "filename": "a.pdf"}
    ]

    with patch(
        "app.services.vector_store.generate_embeddings",
        side_effect=fake_embeddings
    ):
        store.add_chunks(chunks)

    # Simulate FAISS returning an invalid index.
    with patch.object(
        store.index,
        "search",
        return_value=(
            np.array([[0.0]], dtype="float32"),
            np.array([[-1]], dtype="int64")
        )
    ):
        results = store.search("AI research")

    assert results == []


def test_load_updates_store_only_after_validation(tmp_path):
    store = VectorStore()

    original_chunks = [{"text": "Existing data"}]

    store.chunks = original_chunks

    index = faiss.IndexFlatIP(384)
    index.add(np.zeros((1, 384), dtype="float32"))

    faiss.write_index(
        index,
        str(tmp_path / "researchiq.index")
    )

    (tmp_path / "chunks.json").write_text(
        "[]",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="FAISS index and chunk metadata count mismatch"
    ):
        store.load(str(tmp_path))

    assert store.chunks is original_chunks
