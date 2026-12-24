
import csv
import json
import math
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

QUERY_PATH = PROJECT_ROOT / "data" / "raw" / "queries.jsonl"
QRELS_PATH = PROJECT_ROOT / "data" / "raw" / "qrels" / "test.tsv"

METADATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "chunk_metadata.jsonl"
)

INDEX_PATH = PROJECT_ROOT / "data" / "index" / "scifact.index"

REPORT_PATH = (
    PROJECT_ROOT / "reports" / "retrieval_evaluation.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 32
EVALUATION_K = 10


def load_queries():
    queries = {}

    with open(QUERY_PATH, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            query_id = str(record["_id"])
            query_text = record["text"].strip()

            if query_text:
                queries[query_id] = query_text

    return queries


def load_qrels():
    """
    Load official SciFact relevance judgements.

    Each query maps to the document IDs judged relevant
    for that query.
    """

    qrels = {}

    with open(
        QRELS_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file, delimiter="\t")

        required_columns = {
            "query-id",
            "corpus-id",
            "score"
        }

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError(
                "Unexpected qrels format. "
                f"Found columns: {reader.fieldnames}"
            )

        for row in reader:
            query_id = str(row["query-id"]).strip()
            document_id = str(row["corpus-id"]).strip()
            relevance = float(row["score"])

            if relevance > 0:
                qrels.setdefault(query_id, set()).add(document_id)

    return qrels


def load_metadata():
    metadata = []

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        for line in file:
            metadata.append(json.loads(line))

    return metadata


def recall_at_k(ranked_documents, relevant_documents, k):
    retrieved = set(ranked_documents[:k])
    hits = retrieved.intersection(relevant_documents)

    if not relevant_documents:
        return 0.0

    return len(hits) / len(relevant_documents)


def precision_at_k(ranked_documents, relevant_documents, k):
    retrieved = ranked_documents[:k]
    hits = sum(
        1 for document_id in retrieved
        if document_id in relevant_documents
    )

    return hits / k


def reciprocal_rank_at_k(ranked_documents, relevant_documents, k):
    for rank, document_id in enumerate(ranked_documents[:k], start=1):
        if document_id in relevant_documents:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(ranked_documents, relevant_documents, k):
    dcg = 0.0

    for rank, document_id in enumerate(ranked_documents[:k], start=1):
        if document_id in relevant_documents:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_documents), k)

    if ideal_hits == 0:
        return 0.0

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / ideal_dcg


def get_unique_document_ranking(index, query_embedding, metadata):
    """
    Search all indexed chunks and convert chunk rankings
    into a ranking of unique original documents.

    A document's highest-scoring chunk determines its rank.
    """

    scores, indices = index.search(
        query_embedding,
        index.ntotal
    )

    ranked_documents = []
    seen_documents = set()

    for chunk_index in indices[0]:

        if chunk_index == -1:
            continue

        document_id = str(
            metadata[int(chunk_index)]["doc_id"]
        )

        if document_id in seen_documents:
            continue

        seen_documents.add(document_id)
        ranked_documents.append(document_id)

        if len(ranked_documents) >= EVALUATION_K:
            break

    return ranked_documents


def evaluate():
    print("Loading queries...")
    queries = load_queries()

    print("Loading official qrels...")
    qrels = load_qrels()

    print("Loading metadata...")
    metadata = load_metadata()

    print("Loading FAISS index...")
    index = faiss.read_index(str(INDEX_PATH))

    if index.ntotal != len(metadata):
        raise ValueError(
            "FAISS index and metadata counts do not match."
        )

    metadata_document_ids = {
        str(record["doc_id"]) for record in metadata
    }

    # Only evaluate queries that have both text and relevance judgements.
    evaluation_ids = [
        query_id
        for query_id in qrels
        if query_id in queries
    ]

    missing_queries = set(qrels) - set(queries)

    if missing_queries:
        raise ValueError(
            f"{len(missing_queries)} qrels query IDs "
            "were not found in queries.jsonl. "
            f"Examples: {list(missing_queries)[:5]}"
        )

    missing_documents = {
        document_id
        for relevant_ids in qrels.values()
        for document_id in relevant_ids
        if document_id not in metadata_document_ids
    }

    if missing_documents:
        raise ValueError(
            f"{len(missing_documents)} relevant document IDs "
            "were not found in the indexed metadata. "
            f"Examples: {list(missing_documents)[:5]}"
        )

    query_texts = [queries[qid] for qid in evaluation_ids]

    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("\nGenerating query embeddings...")

    query_embeddings = model.encode(
        query_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embeddings = np.ascontiguousarray(
        query_embeddings,
        dtype=np.float32
    )

    print("\nSearching FAISS index...")

    # Exact search over all chunks allows us to rank unique papers
    # without missing a paper because several of its chunks ranked first.
    all_scores, all_indices = index.search(
        query_embeddings,
        index.ntotal
    )

    metric_totals = {
        "precision@5": 0.0,
        "recall@5": 0.0,
        "precision@10": 0.0,
        "recall@10": 0.0,
        "mrr@10": 0.0,
        "ndcg@10": 0.0
    }

    per_query_results = []

    for position, query_id in enumerate(evaluation_ids):

        # Use the results from the corresponding query search.
        ranked_chunks = all_indices[position]

        ranked_documents = []
        seen_documents = set()

        for chunk_index in ranked_chunks:

            if chunk_index == -1:
                continue

            document_id = str(
                metadata[int(chunk_index)]["doc_id"]
            )

            if document_id in seen_documents:
                continue

            seen_documents.add(document_id)
            ranked_documents.append(document_id)

            if len(ranked_documents) >= EVALUATION_K:
                break

        relevant_documents = qrels[query_id]

        metrics = {
            "precision@5": precision_at_k(
                ranked_documents, relevant_documents, 5
            ),
            "recall@5": recall_at_k(
                ranked_documents, relevant_documents, 5
            ),
            "precision@10": precision_at_k(
                ranked_documents, relevant_documents, 10
            ),
            "recall@10": recall_at_k(
                ranked_documents, relevant_documents, 10
            ),
            "mrr@10": reciprocal_rank_at_k(
                ranked_documents, relevant_documents, 10
            ),
            "ndcg@10": ndcg_at_k(
                ranked_documents, relevant_documents, 10
            )
        }

        for metric_name, value in metrics.items():
            metric_totals[metric_name] += value

        hits_at_10 = len(
            set(ranked_documents[:10]).intersection(relevant_documents)
        )

        per_query_results.append({
            "query_id": query_id,
            "query": queries[query_id],
            "relevant_document_count": len(relevant_documents),
            "relevant_documents_retrieved_at_10": hits_at_10,
            "top_10_document_ids": ranked_documents[:10],
            "metrics": metrics
        })

    query_count = len(evaluation_ids)

    if query_count == 0:
        raise ValueError("No matching evaluation queries were found.")

    average_metrics = {
        name: round(value / query_count, 4)
        for name, value in metric_totals.items()
    }

    report = {
        "dataset": "SciFact",
        "evaluation_split": "test",
        "embedding_model": MODEL_NAME,
        "index_type": type(index).__name__,
        "retrieval_unit": "unique original documents",
        "evaluated_queries": query_count,
        "total_qrels_queries": len(qrels),
        "metrics": average_metrics,
        "per_query_results": per_query_results
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nRETRIEVAL EVALUATION COMPLETED")
    print("--------------------------------")

    print(f"Evaluated queries: {query_count}")

    for metric_name, value in average_metrics.items():
        print(f"{metric_name}: {value:.4f}")

    print(f"\nFull report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    evaluate()
