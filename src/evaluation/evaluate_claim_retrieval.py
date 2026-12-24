
import json
from pathlib import Path
from collections import defaultdict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLAIMS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "scifact_verification"
    / "data"
    / "claims_dev.jsonl"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunk_metadata.jsonl"
)

INDEX_PATH = (
    PROJECT_ROOT
    / "data"
    / "index"
    / "scifact.index"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "claim_retrieval_evaluation.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5
BATCH_SIZE = 16


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    return records


def extract_gold_evidence(claim):
    """
    Extract relevant document IDs and their labels
    from the official SciFact annotations.
    """

    evidence = claim.get("evidence") or {}

    gold_document_ids = set()
    labels = set()

    for doc_id, annotations in evidence.items():

        gold_document_ids.add(str(doc_id))

        if isinstance(annotations, dict):
            annotations = [annotations]

        if not isinstance(annotations, list):
            continue

        for annotation in annotations:

            if not isinstance(annotation, dict):
                continue

            label = annotation.get("label")

            if label:
                labels.add(str(label).upper())

    return gold_document_ids, labels


def determine_category(labels):

    if labels == {"SUPPORT"}:
        return "SUPPORT"

    if labels == {"CONTRADICT"}:
        return "CONTRADICT"

    if "SUPPORT" in labels and "CONTRADICT" in labels:
        return "MIXED"

    return "OTHER"


# --------------------------------------------------
# METADATA
# --------------------------------------------------

def load_metadata():

    metadata = load_jsonl(METADATA_PATH)

    return metadata


# --------------------------------------------------
# RETRIEVAL METRICS
# --------------------------------------------------

def calculate_metrics(ranked_documents, relevant_documents):

    top_results = ranked_documents[:TOP_K]

    hits = set(top_results).intersection(relevant_documents)

    hit_at_1 = (
        1.0
        if ranked_documents and ranked_documents[0] in relevant_documents
        else 0.0
    )

    hit_at_5 = 1.0 if hits else 0.0

    precision = len(hits) / TOP_K

    recall = (
        len(hits) / len(relevant_documents)
        if relevant_documents
        else 0.0
    )

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(top_results, start=1):

        if document_id in relevant_documents:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "hit@1": hit_at_1,
        "hit@5": hit_at_5,
        "precision@5": precision,
        "recall@5": recall,
        "mrr@5": reciprocal_rank
    }


def average_metrics(results):

    if not results:
        return {}

    metric_names = results[0]["metrics"].keys()

    averages = {}

    for name in metric_names:

        values = [
            result["metrics"][name]
            for result in results
        ]

        averages[name] = round(
            sum(values) / len(values),
            4
        )

    return averages


# --------------------------------------------------
# UNIQUE DOCUMENT RANKING
# --------------------------------------------------

def get_unique_documents(ranked_chunk_indices, metadata):

    ranked_documents = []
    seen_document_ids = set()

    for chunk_index in ranked_chunk_indices:

        if chunk_index == -1:
            continue

        document_id = str(
            metadata[int(chunk_index)]["doc_id"]
        )

        if document_id in seen_document_ids:
            continue

        seen_document_ids.add(document_id)
        ranked_documents.append(document_id)

        if len(ranked_documents) >= TOP_K:
            break

    return ranked_documents


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def evaluate():

    print("Loading SciFact development claims...")

    claims = load_jsonl(CLAIMS_PATH)

    print(f"Total claims: {len(claims)}")

    print("\nLoading metadata...")

    metadata = load_metadata()

    print("\nLoading FAISS index...")

    index = faiss.read_index(str(INDEX_PATH))

    if index.ntotal != len(metadata):
        raise ValueError(
            "FAISS index and metadata counts do not match."
        )

    print("\nPreparing evaluation claims...")

    evaluation_records = []
    no_evidence_count = 0
    label_counts = {}

    for claim in claims:

        gold_documents, labels = extract_gold_evidence(claim)

        if not gold_documents:
            no_evidence_count += 1
            continue

        category = determine_category(labels)

        label_counts[category] = (
            label_counts.get(category, 0) + 1
        )

        evaluation_records.append({
            "claim_id": claim["id"],
            "claim": claim["claim"],
            "gold_documents": gold_documents,
            "category": category
        })

    if not evaluation_records:
        raise ValueError(
            "No claims with annotated evidence were found."
        )

    indexed_document_ids = {
        str(record["doc_id"])
        for record in metadata
    }

    missing_gold_documents = sorted({
        document_id
        for record in evaluation_records
        for document_id in record["gold_documents"]
        if document_id not in indexed_document_ids
    })

    if missing_gold_documents:
        raise ValueError(
            "Some gold evidence documents are missing "
            f"from the FAISS index: {missing_gold_documents[:10]}"
        )

    print(f"Claims with evidence: {len(evaluation_records)}")
    print(f"Claims without evidence: {no_evidence_count}")
    print(f"Gold label distribution: {label_counts}")

    # --------------------------------------------------
    # GENERATE CLAIM EMBEDDINGS
    # --------------------------------------------------

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    claim_texts = [
        record["claim"]
        for record in evaluation_records
    ]

    print("\nGenerating claim embeddings...")

    embeddings = model.encode(
        claim_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    # --------------------------------------------------
    # FAISS RETRIEVAL
    # --------------------------------------------------

    print("\nEvaluating retrieval...")

    all_results = []

    for start in range(0, len(evaluation_records), BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            len(evaluation_records)
        )

        batch_embeddings = embeddings[start:end]

        # Search all chunks so that we can identify
        # the best matching chunks from unique papers.
        scores, indices = index.search(
            batch_embeddings,
            index.ntotal
        )

        for position, record in enumerate(
            evaluation_records[start:end]
        ):

            ranked_documents = get_unique_documents(
                indices[position],
                metadata
            )

            metrics = calculate_metrics(
                ranked_documents,
                record["gold_documents"]
            )

            all_results.append({
                "claim_id": record["claim_id"],
                "claim": record["claim"],
                "category": record["category"],
                "gold_document_ids": sorted(
                    record["gold_documents"]
                ),
                "retrieved_document_ids": ranked_documents,
                "metrics": metrics
            })

    # --------------------------------------------------
    # AGGREGATE RESULTS
    # --------------------------------------------------

    category_results = defaultdict(list)

    for result in all_results:
        category_results[result["category"]].append(result)

    overall_metrics = average_metrics(all_results)

    category_metrics = {
        category: {
            "claim_count": len(results),
            "metrics": average_metrics(results)
        }
        for category, results in category_results.items()
    }

    report = {
        "dataset": "SciFact",
        "split": "development",
        "embedding_model": MODEL_NAME,
        "index_type": type(index).__name__,
        "retrieval_unit": "unique original documents",
        "top_k": TOP_K,
        "total_claims": len(claims),
        "claims_with_evidence": len(evaluation_records),
        "claims_without_evidence": no_evidence_count,
        "gold_label_distribution": label_counts,
        "overall_metrics": overall_metrics,
        "category_metrics": category_metrics,
        "per_claim_results": all_results
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\nSCIFACT CLAIM RETRIEVAL EVALUATION")
    print("---------------------------------")

    print(f"Total development claims: {len(claims)}")
    print(f"Claims evaluated: {len(evaluation_records)}")
    print(f"Claims without evidence: {no_evidence_count}")

    print("\nOVERALL METRICS")
    print("---------------")

    for name, value in overall_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nMETRICS BY GOLD LABEL")
    print("---------------------")

    for category, result in category_metrics.items():

        print(f"\n{category}")
        print(f"Claims: {result['claim_count']}")

        for name, value in result["metrics"].items():
            print(f"{name}: {value:.4f}")

    print(f"\nFull report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    evaluate()
