import pytest
from types import SimpleNamespace
from unittest.mock import patch

from app.services.llm import generate_answer


def test_generate_answer_rejects_empty_prompt():
    with pytest.raises(ValueError, match="Prompt cannot be empty."):
        generate_answer("")


def test_generate_answer_success():
    mock_response = SimpleNamespace(text="  AI is useful.  ")

    with patch(
        "app.services.llm.client.models.generate_content",
        return_value=mock_response
    ) as mock_generate:

        result = generate_answer("Explain AI")

    assert result == "AI is useful."
    mock_generate.assert_called_once_with(
        model="gemini-3.5-flash-lite",
        contents="Explain AI"
    )


def test_generate_answer_rejects_empty_response():
    mock_response = SimpleNamespace(text="")

    with patch(
        "app.services.llm.client.models.generate_content",
        return_value=mock_response
    ):
        with pytest.raises(
            RuntimeError,
            match="Gemini answer generation failed: Gemini returned an empty response."
        ):
            generate_answer("Explain AI")


def test_generate_answer_handles_api_error():
    with patch(
        "app.services.llm.client.models.generate_content",
        side_effect=Exception("API unavailable")
    ):
        with pytest.raises(
            RuntimeError,
            match="Gemini answer generation failed: API unavailable"
        ):
            generate_answer("Explain AI")


def test_generate_answer_rejects_missing_api_key():
    import importlib
    import os
    import app.services.llm as llm_module

    with patch.object(llm_module, "load_dotenv"):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with pytest.raises(
                ValueError,
                match="GEMINI_API_KEY not found"
            ):
                importlib.reload(llm_module)

    # Restore the module using the original environment.
    importlib.reload(llm_module)
