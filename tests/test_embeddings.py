from unittest.mock import patch
import numpy as np

from app.services.embeddings import generate_embedding, generate_embeddings


def test_generate_embedding():
    mock_embedding = np.array([0.1, 0.2, 0.3])

    with patch(
        "app.services.embeddings.model.encode",
        return_value=mock_embedding
    ) as mock_encode:

        result = generate_embedding("Artificial Intelligence")

    np.testing.assert_array_equal(result, mock_embedding)
    mock_encode.assert_called_once_with("Artificial Intelligence")


def test_generate_embeddings():
    mock_embeddings = np.array([
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ])

    with patch(
        "app.services.embeddings.model.encode",
        return_value=mock_embeddings
    ) as mock_encode:

        result = generate_embeddings(["AI", "Machine Learning"])

    np.testing.assert_array_equal(result, mock_embeddings)

    mock_encode.assert_called_once_with(
        ["AI", "Machine Learning"],
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )


def test_generate_embeddings_handles_empty_list():
    with patch("app.services.embeddings.model.encode") as mock_encode:
        result = generate_embeddings([])

    assert result == []
    mock_encode.assert_not_called()
