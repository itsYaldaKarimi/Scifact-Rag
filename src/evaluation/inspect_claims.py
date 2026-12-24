
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLAIMS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "scifact_verification"
    / "data"
    / "claims_dev.jsonl"
)


def inspect_claims():

    claims = []

    with open(CLAIMS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            claims.append(json.loads(line))

    print("\nSCIFACT DEVELOPMENT CLAIMS")
    print("--------------------------")
    print(f"Total claims: {len(claims)}")

    label_counts = Counter()

    empty_evidence_count = 0
    evidence_document_count = 0
    evidence_sentence_count = 0
    claims_with_multiple_evidence_documents = 0

    examples = {
        "SUPPORT": None,
        "CONTRADICT": None,
        "NOT_ENOUGH_INFO": None,
        "MIXED": None
    }

    for claim in claims:

        evidence = claim.get("evidence", {})

        if not evidence:
            empty_evidence_count += 1
            label_counts["NOT_ENOUGH_INFO"] += 1

            if examples["NOT_ENOUGH_INFO"] is None:
                examples["NOT_ENOUGH_INFO"] = claim

            continue

        labels = set()

        # Each document ID can contain a list of annotations.
        for doc_id, annotations in evidence.items():

            evidence_document_count += 1

            # Handle both list and dictionary formats.
            # The SciFact archive normally uses a list.
            if isinstance(annotations, dict):
                annotations = [annotations]

            if not isinstance(annotations, list):
                print(
                    f"Unexpected annotation format "
                    f"for document {doc_id}"
                )
                continue

            for annotation in annotations:

                if not isinstance(annotation, dict):
                    continue

                label = annotation.get("label")

                if label:
                    labels.add(str(label).upper())

                sentences = annotation.get("sentences", [])

                if isinstance(sentences, list):
                    evidence_sentence_count += len(sentences)

        if len(evidence) > 1:
            claims_with_multiple_evidence_documents += 1

        if labels == {"SUPPORT"}:
            category = "SUPPORT"

        elif labels == {"CONTRADICT"}:
            category = "CONTRADICT"

        elif "SUPPORT" in labels and "CONTRADICT" in labels:
            category = "MIXED"

        else:
            category = "OTHER"

        label_counts[category] += 1

        if category in examples and examples[category] is None:
            examples[category] = claim

    print("\nCLAIM LABEL DISTRIBUTION")
    print("------------------------")

    for label, count in sorted(label_counts.items()):
        print(f"{label}: {count}")

    print("\nEVIDENCE STATISTICS")
    print("-------------------")
    print(f"Claims with empty evidence: {empty_evidence_count}")
    print(f"Annotated evidence documents: {evidence_document_count}")
    print(f"Annotated evidence sentences: {evidence_sentence_count}")

    print(
        "Claims with multiple evidence documents: "
        f"{claims_with_multiple_evidence_documents}"
    )

    print("\nREPRESENTATIVE EXAMPLES")
    print("-----------------------")

    for label, example in examples.items():

        if example is None:
            continue

        print(f"\n{label}")

        print(
            json.dumps(
                example,
                indent=4,
                ensure_ascii=False
            )[:2500]
        )


if __name__ == "__main__":
    inspect_claims()
