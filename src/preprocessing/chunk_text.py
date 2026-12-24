
def chunk_text(
    text: str,
    chunk_size: int = 180,
    overlap: int = 30
) -> list[str]:
    """
    Divide text into overlapping word-based chunks.

    Short documents remain as a single chunk.
    """

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    words = text.split()

    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        chunk = words[start:start + chunk_size]

        if not chunk:
            break

        chunks.append(" ".join(chunk))

        if start + chunk_size >= len(words):
            break

    return chunks


def chunk_document(
    document: dict,
    chunk_size: int = 180,
    overlap: int = 30
) -> list[dict]:
    """
    Convert a scientific document into chunks
    while retaining its metadata.
    """

    title = document.get("title", "")
    text = document.get("text", "")

    # Include the title as context in each chunk
    full_text = f"{title}. {text}" if title else text

    chunks = chunk_text(
        full_text,
        chunk_size=chunk_size,
        overlap=overlap
    )

    return [
        {
            "chunk_id": f"{document['_id']}_{index}",
            "document_id": document["_id"],
            "title": title,
            "text": chunk
        }
        for index, chunk in enumerate(chunks)
    ]
