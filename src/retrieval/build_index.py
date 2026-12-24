
import json
import faiss
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EMBEDDINGS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "embeddings.npy"
)

METADATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "chunk_metadata.jsonl"
)

INDEX_DIR = PROJECT_ROOT / "data" / "index"
INDEX_PATH = INDEX_DIR / "scifact.index"


def load_metadata():
    metadata = []

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        for line in file:
            metadata.append(json.loads(line))

    return metadata


def build_index():
    print("Loading embeddings...")

    embeddings = np.load(EMBEDDINGS_PATH)

    print("Loading metadata...")

    metadata = load_metadata()

    # Validate that vectors and metadata correspond.
    if len(embeddings) != len(metadata):
        raise ValueError(
            f"Mismatch: {len(embeddings)} embeddings "
            f"but {len(metadata)} metadata records."
        )

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if embeddings.dtype != np.float32:
        raise ValueError("Embeddings must use float32.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numerical values.")

    dimension = embeddings.shape[1]

    print(f"Number of vectors: {len(embeddings)}")
    print(f"Vector dimensions: {dimension}")

    print("\nCreating FAISS index...")

    # Inner product on normalized vectors = cosine similarity.
    index = faiss.IndexFlatIP(dimension)

    # FAISS expects a contiguous float32 matrix.
    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    index.add(embeddings)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print("Saving index...")

    faiss.write_index(index, str(INDEX_PATH))

    # Reload the saved index to verify it can be opened.
    loaded_index = faiss.read_index(str(INDEX_PATH))

    print("\nFAISS INDEX COMPLETED")
    print("---------------------")
    print(f"Vectors added: {index.ntotal}")
    print(f"Index dimensions: {index.d}")
    print(f"Index type: {type(index).__name__}")
    print(f"Reloaded vectors: {loaded_index.ntotal}")
    print(f"Index saved to: {INDEX_PATH}")


if __name__ == "__main__":
    build_index()
