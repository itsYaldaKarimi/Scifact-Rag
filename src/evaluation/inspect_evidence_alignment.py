
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLAIMS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "scifact_verification"
    / "data"
    / "claims_dev.jsonl"
)

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "scifact_verification"
    / "data"
    / "corpus.jsonl"
)

TARGET_CLAIM_ID = 3


def inspect_evidence_alignment():

    # Load the selected claim.
    with open(CLAIMS_PATH, "r", encoding="utf-8") as file:
        claims = [
            json.loads(line)
            for line in file
        ]

    claim = next(
        (
            item for item in claims
            if item["id"] == TARGET_CLAIM_ID
        ),
        None
    )

    if claim is None:
        raise ValueError("Target claim was not found.")

    print("\nSCIFACT CLAIM")
    print("-------------")
    print(f"Claim ID: {claim['id']}")
    print(f"Claim: {claim['claim']}")

    evidence = claim.get("evidence", {})

    if not evidence:
        print("No annotated evidence.")
        return

    # Load the original documents.
    corpus = {}

    with open(CORPUS_PATH, "r", encoding="utf-8") as file:

        for line in file:

            record = json.loads(line)

            corpus[str(record["doc_id"])] = record

    # Inspect each annotated evidence document.
    for doc_id, annotations in evidence.items():

        document = corpus.get(str(doc_id))

        if document is None:
            print(f"\nDocument {doc_id} not found.")
            continue

        abstract = document["abstract"]

        if isinstance(annotations, dict):
            annotations = [annotations]

        annotated_indices = set()

        for annotation in annotations:

            annotated_indices.update(
                annotation.get("sentences", [])
            )

        print("\nANNOTATED DOCUMENT")
        print("------------------")
        print(f"Document ID: {doc_id}")
        print(f"Title: {document['title']}")
        print(f"Number of abstract sentences: {len(abstract)}")
        print(f"Annotated sentence indices: {sorted(annotated_indices)}")

        print("\nORIGINAL ABSTRACT SENTENCES")
        print("---------------------------")

        for index, sentence in enumerate(abstract):

            marker = (
                "  <--- GOLD EVIDENCE"
                if index in annotated_indices
                else ""
            )

            print(f"[{index}] {sentence}{marker}")

        invalid_indices = [
            index
            for index in annotated_indices
            if not isinstance(index, int)
            or index < 0
            or index >= len(abstract)
        ]

        print("\nINDEX VALIDATION")
        print("----------------")

        if invalid_indices:
            print(f"Invalid indices: {invalid_indices}")
        else:
            print("All annotated sentence indices are valid.")

        print(
            "Annotated sentences found:",
            len(annotated_indices.intersection(range(len(abstract))))
        )


if __name__ == "__main__":
    inspect_evidence_alignment()
