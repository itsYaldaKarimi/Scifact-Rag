
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PILOT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "claim_verification_sentence_pilot.json"
)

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


def load_jsonl(path):

    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    return records


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def inspect():

    print("Loading sentence-level pilot...")
    pilot = load_json(PILOT_PATH)

    print("Loading gold annotations...")
    claims = {
        str(record["id"]): record
        for record in load_jsonl(CLAIMS_PATH)
    }

    print("Loading original SciFact corpus...")
    corpus = {
        str(record["doc_id"]): record
        for record in load_jsonl(CORPUS_PATH)
    }

    results = pilot["per_claim_results"]

    # ----------------------------------------------
    # RAW VERDICT VS VERIFIED VERDICT
    # ----------------------------------------------

    print("\nVERDICT VALIDATION DIAGNOSTICS")
    print("------------------------------")

    transitions = Counter(
        (
            record["raw_verdict"],
            record["predicted_label"]
        )
        for record in results
    )

    for (raw, final), count in sorted(transitions.items()):
        print(f"{raw} -> {final}: {count}")

    rejected_by_validator = [
        record
        for record in results
        if (
            record["raw_verdict"] in {"SUPPORT", "CONTRADICT"}
            and record["predicted_label"] == "NOT_ENOUGH_INFO"
        )
    ]

    print(
        "\nPotential evidence-validation rejections: "
        f"{len(rejected_by_validator)}"
    )

    # ----------------------------------------------
    # RETRIEVAL AND CLASSIFICATION ERRORS
    # ----------------------------------------------

    errors = [
        record
        for record in results
        if record["gold_label"] != record["predicted_label"]
    ]

    print("\nCLASSIFICATION ERRORS")
    print("---------------------")
    print(f"Total incorrect predictions: {len(errors)}")

    retrieval_misses = 0

    for result in errors:

        claim_id = str(result["claim_id"])
        original_claim = claims[claim_id]

        gold_evidence = original_claim.get("evidence") or {}

        retrieved_ids = set(
            map(str, result["retrieved_document_ids"])
        )

        gold_ids = set(
            map(str, gold_evidence.keys())
        )

        matching_gold_ids = gold_ids.intersection(retrieved_ids)

        if not matching_gold_ids:
            retrieval_misses += 1

        print("\n" + "=" * 70)
        print(f"CLAIM ID: {claim_id}")
        print(f"CLAIM: {result['claim']}")
        print(f"GOLD VERDICT: {result['gold_label']}")
        print(f"RAW MODEL VERDICT: {result['raw_verdict']}")
        print(f"FINAL VERDICT: {result['predicted_label']}")

        print("\nMODEL EXPLANATION:")
        print(result.get("explanation", ""))

        print("\nGOLD EVIDENCE DOCUMENTS:")
        print(sorted(gold_ids) if gold_ids else "No annotated evidence")

        print("\nRETRIEVED DOCUMENTS:")
        print(sorted(retrieved_ids))

        print(
            "\nGOLD EVIDENCE PAPER RETRIEVED:",
            bool(matching_gold_ids)
        )

        # Print actual gold sentence annotations.
        for doc_id, annotations in gold_evidence.items():

            doc_id = str(doc_id)

            if isinstance(annotations, dict):
                annotations = [annotations]

            document = corpus.get(doc_id)

            print(f"\nGOLD DOCUMENT: {doc_id}")

            if document is None:
                print("Original document missing.")
                continue

            print(f"Title: {document['title']}")

            if doc_id not in retrieved_ids:
                print("This gold paper was not retrieved.")
                continue

            abstract = document["abstract"]

            print("\nANNOTATED GOLD SENTENCES:")

            for annotation in annotations:

                label = annotation.get("label")

                for index in annotation.get("sentences", []):

                    if 0 <= index < len(abstract):

                        print(
                            f"[Sentence {index}] "
                            f"[{label}] "
                            f"{abstract[index]}"
                        )

        print("\nMODEL VERIFIED SUPPORTING SENTENCES:")
        print(
            json.dumps(
                result.get(
                    "verified_supporting_evidence", []
                ),
                indent=2,
                ensure_ascii=False
            )
        )

        print("\nMODEL VERIFIED CONTRADICTING SENTENCES:")
        print(
            json.dumps(
                result.get(
                    "verified_contradicting_evidence", []
                ),
                indent=2,
                ensure_ascii=False
            )
        )

    print("\nSUMMARY")
    print("-------")
    print(f"Incorrect predictions: {len(errors)}")
    print(f"Retrieval misses among errors: {retrieval_misses}")
    print(
        "Errors where gold paper was retrieved: "
        f"{len(errors) - retrieval_misses}"
    )
    print(
        "Potential validator rejections: "
        f"{len(rejected_by_validator)}"
    )


if __name__ == "__main__":
    inspect()
