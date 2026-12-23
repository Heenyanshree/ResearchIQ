
import json
from pathlib import Path

import faiss
import numpy as np

from app.services.embeddings import generate_embeddings


class VectorStore:
    """
    FAISS-based vector store for semantic search.
    Supports multiple PDFs and filename-based filtering.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks = []

    def add_chunks(self, chunks: list):
        """
        Generate embeddings and add chunks to FAISS.
        """

        if not chunks:
            return

        texts = [chunk["text"] for chunk in chunks]

        embeddings = generate_embeddings(texts)

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        if embeddings.ndim != 2:
            raise ValueError("Invalid embedding dimensions")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch")

        self.index.add(embeddings)

        self.chunks.extend(chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        filename: str = None
    ):
        """
        Search all PDFs or filter results by filename.
        """

        if not query.strip() or top_k <= 0:
            return []

        if self.index.ntotal == 0:
            return []

        query_embedding = generate_embeddings([query])

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        scores, indices = self.index.search(
            query_embedding,
            self.index.ntotal
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            chunk = self.chunks[index]

            if filename and chunk.get("filename") != filename:
                continue

            results.append({
                "text": chunk["text"],
                "score": round(float(score), 4),
                "page_number": chunk.get("page_number"),
                "chunk_index": chunk.get("chunk_index"),
                "filename": chunk.get("filename")
            })

            if len(results) >= top_k:
                break

        return results

    def save(self, directory: str = "data/vector_store"):
        """
        Save FAISS index and chunk metadata to disk.
        """

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(path / "researchiq.index")
        )

        with open(
            path / "chunks.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.chunks,
                file,
                ensure_ascii=False,
                indent=2
            )

    def load(self, directory: str = "data/vector_store"):
        """
        Load FAISS index and chunk metadata from disk.
        """

        path = Path(directory)

        index_path = path / "researchiq.index"
        chunks_path = path / "chunks.json"

        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                "Saved vector store not found."
            )

        loaded_index = faiss.read_index(str(index_path))

        if loaded_index.d != self.dimension:
            raise ValueError("Saved index dimension mismatch")

        with open(
            chunks_path,
            "r",
            encoding="utf-8"
        ) as file:
            loaded_chunks = json.load(file)

        if loaded_index.ntotal != len(loaded_chunks):
            raise ValueError(
                "FAISS index and chunk metadata count mismatch"
            )

        self.index = loaded_index
        self.chunks = loaded_chunks
