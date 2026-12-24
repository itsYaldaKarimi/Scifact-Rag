
import json
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_PATH = PROJECT_ROOT / "data" / "index" / "scifact.index"

METADATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "chunk_metadata.jsonl"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5


# --------------------------------------------------
# LOAD METADATA
# --------------------------------------------------

def load_metadata():
    metadata = []

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        for line in file:
            metadata.append(json.loads(line))

    return metadata


# --------------------------------------------------
# LOAD RETRIEVAL COMPONENTS
# --------------------------------------------------

def load_retrieval_components():

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Loading FAISS index...")

    index = faiss.read_index(str(INDEX_PATH))

    print("Loading metadata...")

    metadata = load_metadata()

    if index.ntotal != len(metadata):
        raise ValueError(
            "The number of FAISS vectors does not match "
            "the number of metadata records."
        )

    if index.d != model.get_embedding_dimension():
        raise ValueError(
            "FAISS index dimension does not match "
            "the embedding model dimension."
        )

    return model, index, metadata


# --------------------------------------------------
# RETRIEVE UNIQUE SCIENTIFIC DOCUMENTS
# --------------------------------------------------

def retrieve_documents(question, model, index, metadata, top_k=TOP_K):
    """
    Retrieve the highest-scoring chunks while ensuring
    that each original scientific document appears once.

    The best-scoring chunk represents each document.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if index.ntotal == 0:
        return []

    if index.ntotal != len(metadata):
        raise ValueError(
            "FAISS index and metadata counts do not match."
        )

    # Step 1: Convert the question into a normalized embedding.
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.ascontiguousarray(
        query_embedding,
        dtype=np.float32
    )

    # Step 2: Search all indexed chunks.
    scores, indices = index.search(
        query_embedding,
        index.ntotal
    )

    results = []
    seen_document_ids = set()

    # Step 3: Keep the highest-scoring chunk from each
    # unique original scientific document.
    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        document = metadata[int(idx)]
        document_id = str(document["doc_id"])

        if document_id in seen_document_ids:
            continue

        seen_document_ids.add(document_id)

        results.append({
            "rank": len(results) + 1,
            "chunk_id": document["chunk_id"],
            "doc_id": document_id,
            "title": document["title"],
            "text": document["text"],
            "similarity_score": float(score)
        })

        if len(results) >= top_k:
            break

    return results


# --------------------------------------------------
# INTERACTIVE RETRIEVAL ENGINE
# --------------------------------------------------

def main():

    model, index, metadata = load_retrieval_components()

    print("\nSCIFACT RETRIEVAL ENGINE")
    print("------------------------")

    while True:

        question = input(
            "\nEnter a scientific question (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            print("Exiting retrieval engine.")
            break

        if not question:
            print("Please enter a question.")
            continue

        try:

            results = retrieve_documents(
                question,
                model,
                index,
                metadata
            )

            print("\nTOP RESULTS")
            print("-----------")

            for result in results:

                print(f"\nRank: {result['rank']}")
                print(f"Title: {result['title']}")
                print(f"Document ID: {result['doc_id']}")
                print(f"Chunk ID: {result['chunk_id']}")

                print(
                    f"Similarity: "
                    f"{result['similarity_score']:.4f}"
                )

                print(f"Text: {result['text']}")

        except Exception as error:
            print(f"Retrieval error: {error}")


if __name__ == "__main__":
    main()
