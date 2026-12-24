
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npy"
METADATA_PATH = OUTPUT_DIR / "chunk_metadata.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32


def load_chunks():
    chunks = []

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        for line in file:
            chunks.append(json.loads(line))

    return chunks


def validate_token_lengths(chunks, tokenizer, max_tokens):
    print("Validating chunk token lengths...")

    oversized = []

    for chunk in chunks:
        encoded = tokenizer(
            chunk["text"],
            add_special_tokens=True,
            truncation=False
        )

        token_count = len(encoded["input_ids"])

        if token_count > max_tokens:
            oversized.append({
                "chunk_id": chunk["chunk_id"],
                "token_count": token_count
            })

    if oversized:
        print(f"Found {len(oversized)} oversized chunks.")

        for item in oversized[:10]:
            print(item)

        raise ValueError(
            "Some chunks exceed the model's maximum sequence length. "
            "Fix chunking before generating embeddings."
        )

    print("All chunks are within the model token limit.")


def generate_embeddings():
    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)
    tokenizer = model.tokenizer

    chunks = load_chunks()

    if not chunks:
        raise ValueError("No chunks found. Check chunks.jsonl.")

    print(f"Loaded {len(chunks)} chunks.")

    validate_token_lengths(
        chunks,
        tokenizer,
        model.max_seq_length
    )

    texts = [chunk["text"] for chunk in chunks]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(EMBEDDINGS_PATH, embeddings)

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print("\nEMBEDDING GENERATION COMPLETED")
    print("--------------------------------")

    print(f"Total chunks: {len(chunks)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Data type: {embeddings.dtype}")
    print(f"Normalized: True")

    print(f"\nEmbeddings saved to: {EMBEDDINGS_PATH}")
    print(f"Metadata saved to: {METADATA_PATH}")


if __name__ == "__main__":
    generate_embeddings()
