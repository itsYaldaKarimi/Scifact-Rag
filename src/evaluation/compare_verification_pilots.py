
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OLD_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "claim_verification_pilot.json"
)

NEW_REPORT = (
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

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "verification_pilot_comparison.json"
)


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_claims():

    claims = load_jsonl(CLAIMS_PATH)

    return {
        str(claim["id"]): claim
        for claim in claims
    }


def load_jsonl(path):

    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    return records


def compare():

    print("Loading previous pilot...")
    old_report = load_json(OLD_REPORT)

    print("Loading sentence-level pilot...")
    new_report = load_json(NEW_REPORT)

    print("Loading gold annotations...")
    claims = load_claims()

    old_results = {
        str(item["claim_id"]): item
        for item in old_report["per_claim_results"]
    }

    new_results = {
        str(item["claim_id"]): item
        for item in new_report["per_claim_results"]
    }

    old_ids = set(old_results)
    new_ids = set(new_results)

    if old_ids != new_ids:
        raise ValueError(
            "The two pilots do not contain the same claims. "
            f"Missing from new: {sorted(old_ids - new_ids)}; "
            f"missing from old: {sorted(new_ids - old_ids)}"
        )

    print(f"\nMatching claims: {len(old_ids)}")

    comparison = []

    improved = []
    regressed = []
    still_wrong = []
    retrieval_misses = []

    transitions = Counter()

    for claim_id in sorted(old_ids, key=int):

        old = old_results[claim_id]
        new = new_results[claim_id]

        gold = old["gold_label"]

        old_prediction = old["predicted_label"]
        new_prediction = new["predicted_label"]

        old_correct = old_prediction == gold
        new_correct = new_prediction == gold

        transitions[
            (old_prediction, new_prediction)
        ] += 1

        # Gold evidence documents for SUPPORT / CONTRADICT.
        claim = claims[claim_id]

        gold_documents = {
            str(doc_id)
            for doc_id in (claim.get("evidence") or {}).keys()
        }

        retrieved_old = set(
            map(str, old.get("retrieved_document_ids", []))
        )

        retrieved_new = set(
            map(str, new.get("retrieved_document_ids", []))
        )

        old_hit = bool(gold_documents & retrieved_old)
        new_hit = bool(gold_documents & retrieved_new)

        record = {
            "claim_id": int(claim_id),
            "claim": claim["claim"],
            "gold_label": gold,
            "old_prediction": old_prediction,
            "new_prediction": new_prediction,
            "old_correct": old_correct,
            "new_correct": new_correct,
            "gold_document_ids": sorted(gold_documents),
            "gold_document_retrieved_old": old_hit,
            "gold_document_retrieved_new": new_hit
        }

        comparison.append(record)

        if not old_correct and new_correct:
            improved.append(record)

        elif old_correct and not new_correct:
            regressed.append(record)

        elif not new_correct:
            still_wrong.append(record)

        if gold_documents and not new_hit:
            retrieval_misses.append(record)

    total = len(comparison)

    old_correct_count = sum(
        item["old_correct"] for item in comparison
    )

    new_correct_count = sum(
        item["new_correct"] for item in comparison
    )

    annotated = [
        item for item in comparison
        if item["gold_document_ids"]
    ]

    annotated_with_gold_hit = [
        item for item in annotated
        if item["gold_document_retrieved_new"]
    ]

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\nPAIRED PILOT COMPARISON")
    print("----------------------")

    print(f"Total claims: {total}")

    print(
        f"Old correct: {old_correct_count}/{total} "
        f"({old_correct_count / total:.2%})"
    )

    print(
        f"New correct: {new_correct_count}/{total} "
        f"({new_correct_count / total:.2%})"
    )

    print(f"Improved claims: {len(improved)}")
    print(f"Regressed claims: {len(regressed)}")
    print(f"Still incorrect claims: {len(still_wrong)}")

    print("\nPREDICTION TRANSITIONS")
    print("----------------------")

    for (old_label, new_label), count in sorted(
        transitions.items()
    ):
        print(
            f"{old_label} -> {new_label}: {count}"
        )

    print("\nGOLD EVIDENCE RETRIEVAL")
    print("-----------------------")

    print(f"Claims with annotated evidence: {len(annotated)}")
    print(
        "Claims with at least one gold paper retrieved: "
        f"{len(annotated_with_gold_hit)}"
    )

    if annotated:
        print(
            "Gold-paper hit rate: "
            f"{len(annotated_with_gold_hit) / len(annotated):.2%}"
        )

    print("\nIMPROVED CLAIMS")
    print("---------------")

    for item in improved:

        print(
            f"\nClaim {item['claim_id']}: "
            f"{item['gold_label']}"
        )

        print(f"Claim: {item['claim']}")
        print(f"Old: {item['old_prediction']}")
        print(f"New: {item['new_prediction']}")

    print("\nREGRESSED CLAIMS")
    print("----------------")

    for item in regressed:

        print(
            f"\nClaim {item['claim_id']}: "
            f"{item['gold_label']}"
        )

        print(f"Claim: {item['claim']}")
        print(f"Old: {item['old_prediction']}")
        print(f"New: {item['new_prediction']}")

    print("\nREMAINING ERRORS")
    print("----------------")

    for item in still_wrong:

        print(
            f"\nClaim {item['claim_id']}: "
            f"Gold={item['gold_label']}, "
            f"New={item['new_prediction']}"
        )

        print(f"Claim: {item['claim']}")
        print(
            "Gold paper retrieved: "
            f"{item['gold_document_retrieved_new']}"
        )

    report = {
        "total_claims": total,
        "old_correct": old_correct_count,
        "new_correct": new_correct_count,
        "old_accuracy": round(
            old_correct_count / total, 4
        ),
        "new_accuracy": round(
            new_correct_count / total, 4
        ),
        "improved_count": len(improved),
        "regressed_count": len(regressed),
        "still_wrong_count": len(still_wrong),
        "gold_evidence_claims": len(annotated),
        "gold_evidence_retrieval_hits": len(
            annotated_with_gold_hit
        ),
        "gold_evidence_hit_rate": (
            round(
                len(annotated_with_gold_hit) / len(annotated),
                4
            )
            if annotated else None
        ),
        "prediction_transitions": {
            f"{old} -> {new}": count
            for (old, new), count in transitions.items()
        },
        "per_claim_comparison": comparison
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nComparison saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    compare()
