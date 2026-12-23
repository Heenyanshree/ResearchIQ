
import re


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text.
    """

    # Remove extra spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove spaces at line beginnings and endings
    text = "\n".join(
        line.strip() for line in text.splitlines()
    )

    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50
) -> list[str]:
    """
    Split text into chunks with overlap.
    """

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 500,
    overlap: int = 50
) -> list[dict]:
    """
    Create text chunks while preserving PDF page numbers.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")

    all_chunks = []

    for page in pages:

        page_number = page["page_number"]

        cleaned_text = clean_text(page["text"])
        words = cleaned_text.split()

        start = 0
        chunk_index = 0

        while start < len(words):

            end = start + chunk_size

            chunk = " ".join(words[start:end])

            all_chunks.append({
                "page_number": page_number,
                "chunk_index": chunk_index,
                "text": chunk
            })

            chunk_index += 1
            start += chunk_size - overlap

    return all_chunks
