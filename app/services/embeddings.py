
from sentence_transformers import SentenceTransformer

# Load the embedding model once
model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embedding(text: str):
    """
    Convert a single text into a numerical vector.
    """
    embedding = model.encode(text)
    return embedding


def generate_embeddings(texts: list[str]):
    """
    Convert multiple texts into numerical vectors in batches.
    """
    if not texts:
        return []

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings
