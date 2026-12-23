
from unittest.mock import patch

from app.services.rag import (
    retrieve_context,
    build_rag_prompt,
    answer_question
)


class FakeVectorStore:
    """Mock vector store for RAG retrieval."""

    def search(self, query, top_k=3, filename=None):
        if "japan" in query.lower():
            return [
                {
                    "text": "Unrelated information.",
                    "filename": "sample_research.pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                    "score": -0.003
                }
            ]

        return [
            {
                "text": "AI is used for disease prediction.",
                "filename": "sample_research.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "score": 0.85
            },
            {
                "text": "Unrelated information.",
                "filename": "sample_research.pdf",
                "page_number": 2,
                "chunk_index": 1,
                "score": 0.05
            }
        ]


# RETRIEVE CONTEXT TESTS

def test_retrieve_context_filters_irrelevant_chunks():
    store = FakeVectorStore()

    result = retrieve_context(
        query="How is AI used in healthcare?",
        vector_store=store,
        top_k=3
    )

    assert result["total_chunks"] == 1
    assert len(result["sources"]) == 1
    assert "disease prediction" in result["context"]


def test_retrieve_context_returns_empty_for_irrelevant_chunks():
    store = FakeVectorStore()

    result = retrieve_context(
        query="What is the population of Japan?",
        vector_store=store,
        top_k=3
    )

    assert result["total_chunks"] == 0
    assert result["sources"] == []
    assert result["context"] == ""


def test_retrieve_context_rejects_empty_query():
    store = FakeVectorStore()

    try:
        retrieve_context(query="", vector_store=store)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert str(error) == "Query cannot be empty."


def test_retrieve_context_rejects_invalid_top_k():
    store = FakeVectorStore()

    try:
        retrieve_context(
            query="AI healthcare",
            vector_store=store,
            top_k=0
        )
        assert False, "Expected ValueError"
    except ValueError as error:
        assert str(error) == "top_k must be greater than zero."


# BUILD RAG PROMPT TESTS

def test_build_rag_prompt_rejects_empty_question():
    retrieved_data = {
        "context": "AI is used in healthcare.",
        "sources": []
    }

    try:
        build_rag_prompt("", retrieved_data)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert str(error) == "Question cannot be empty."


def test_build_rag_prompt_returns_none_without_context():
    retrieved_data = {
        "context": "",
        "sources": []
    }

    result = build_rag_prompt(
        question="What is AI?",
        retrieved_data=retrieved_data
    )

    assert result is None


def test_build_rag_prompt_includes_context_and_sources():
    retrieved_data = {
        "context": "AI helps predict diseases.",
        "sources": [
            {
                "filename": "research.pdf",
                "page_number": 5,
                "chunk_index": 0,
                "score": 0.85
            }
        ]
    }

    prompt = build_rag_prompt(
        question="How does AI help healthcare?",
        retrieved_data=retrieved_data
    )

    assert "AI helps predict diseases." in prompt
    assert "research.pdf" in prompt
    assert "Page: 5" in prompt
    assert "How does AI help healthcare?" in prompt
    assert "ONLY the provided PDF context" in prompt


# ANSWER QUESTION TESTS

def test_answer_question_returns_no_information_when_context_empty():
    store = FakeVectorStore()

    with patch("app.services.rag.generate_answer") as mock_llm:
        result = answer_question(
            question="What is the population of Japan?",
            vector_store=store
        )

    assert result["answer"] == (
        "No relevant information found in the uploaded PDFs."
    )
    assert result["sources"] == []
    assert result["total_chunks"] == 0

    mock_llm.assert_not_called()


def test_answer_question_generates_answer():
    store = FakeVectorStore()

    with patch(
        "app.services.rag.generate_answer",
        return_value="AI helps predict diseases."
    ) as mock_llm:

        result = answer_question(
            question="How is AI used in healthcare?",
            vector_store=store,
            top_k=3
        )

    assert result["answer"] == "AI helps predict diseases."
    assert result["total_chunks"] == 1
    assert len(result["sources"]) == 1
    assert result["sources"][0]["filename"] == "sample_research.pdf"

    mock_llm.assert_called_once()
