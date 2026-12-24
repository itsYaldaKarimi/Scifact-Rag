
import json
import random
import re
import sys
import requests

from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.search import (
    load_retrieval_components,
    retrieve_documents
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

CLAIMS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "scifact_verification"
    / "data"
    / "claims_dev.jsonl"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "claim_verification_pilot.json"
)

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2:3b"

TOP_K = 5
SAMPLE_PER_CLASS = 10
RANDOM_SEED = 42
TIMEOUT = 180

LABELS = [
    "SUPPORT",
    "CONTRADICT",
    "NOT_ENOUGH_INFO"
]


# --------------------------------------------------
# LOAD AND LABEL CLAIMS
# --------------------------------------------------

def load_claims():

    claims = []

    with open(CLAIMS_PATH, "r", encoding="utf-8") as file:
        for line in file:
            claims.append(json.loads(line))

    return claims


def get_gold_label(claim):

    evidence = claim.get("evidence") or {}
    labels = set()

    for annotations in evidence.values():

        if isinstance(annotations, dict):
            annotations = [annotations]

        if not isinstance(annotations, list):
            continue

        for annotation in annotations:

            if isinstance(annotation, dict):
                label = annotation.get("label")

                if label:
                    labels.add(str(label).upper())

    if not labels:
        return "NOT_ENOUGH_INFO"

    if labels == {"SUPPORT"}:
        return "SUPPORT"

    if labels == {"CONTRADICT"}:
        return "CONTRADICT"

    # Conflicting annotated evidence requires a separate
    # mixed-evidence policy. Do not silently force a verdict.
    if labels == {"SUPPORT", "CONTRADICT"}:
        return "NOT_ENOUGH_INFO"

    raise ValueError(f"Unexpected gold labels: {labels}")


def select_balanced_sample(claims):

    groups = defaultdict(list)

    for claim in claims:
        label = get_gold_label(claim)
        groups[label].append(claim)

    rng = random.Random(RANDOM_SEED)

    selected = []

    for label in LABELS:

        available = groups[label]

        if len(available) < SAMPLE_PER_CLASS:
            raise ValueError(
                f"Not enough claims for {label}. "
                f"Found {len(available)}."
            )

        selected.extend(
            rng.sample(available, SAMPLE_PER_CLASS)
        )

    rng.shuffle(selected)

    return selected, {
        label: len(groups[label])
        for label in LABELS
    }


# --------------------------------------------------
# BUILD CLASSIFICATION PROMPT
# --------------------------------------------------

def build_verification_prompt(claim, sources):

    context_parts = []

    for source in sources:

        context_parts.append(
            f"[Source {source['rank']}]\n"
            f"Document ID: {source['doc_id']}\n"
            f"Title: {source['title']}\n"
            f"Evidence: {source['text']}\n"
        )

    context = "\n".join(context_parts)

    return f"""
You are a scientific fact-verification system.

Determine whether the scientific claim is supported,
contradicted, or not established by the supplied evidence.

Use ONLY the supplied evidence passages.

VERDICT DEFINITIONS:

SUPPORT:
At least one passage directly supports the complete
scientific claim.

CONTRADICT:
At least one passage directly provides evidence
against the complete scientific claim.

NOT_ENOUGH_INFO:
The passages do not provide enough direct evidence
to establish either verdict.

IMPORTANT RULES:

1. Judge the entire claim, not just its subject.
2. Background statements are not automatically
   evidence for a study finding.
3. A paper's research objective is not its result.
4. Do not infer missing findings.
5. Distinguish correlation from causation.
6. If evidence is insufficient, select NOT_ENOUGH_INFO.
7. If the supplied sources genuinely provide conflicting
   findings, report NOT_ENOUGH_INFO rather than hiding
   the disagreement.
8. Do not use knowledge from outside the context.
9. Every supporting or contradicting quotation must
   be copied exactly from a supplied passage.
10. Do not invent document IDs or quotations.

OUTPUT:

Return valid JSON only, in this exact structure:

{{
    "verdict": "SUPPORT",
    "supporting_evidence": [
        {{
            "doc_id": "12345",
            "quote": "An exact continuous quotation from the passage."
        }}
    ],
    "contradicting_evidence": [],
    "explanation": "A concise explanation of the verdict."
}}

Use only these verdict values:
SUPPORT, CONTRADICT, NOT_ENOUGH_INFO.

For NOT_ENOUGH_INFO, both evidence arrays should be empty.

SCIENTIFIC CLAIM:

{claim}

RETRIEVED EVIDENCE:

{context}

YOUR VERDICT:
""".strip()


# --------------------------------------------------
# OLLAMA CLASSIFICATION
# --------------------------------------------------

def classify_claim(claim, sources):

    if not sources:
        return {
            "raw_verdict": "NOT_ENOUGH_INFO",
            "supporting_evidence": [],
            "contradicting_evidence": [],
            "explanation": "No sources were retrieved."
        }

    prompt = build_verification_prompt(
        claim,
        sources
    )

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.0
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=TIMEOUT
    )

    response.raise_for_status()

    result = response.json()["message"]["content"]

    return json.loads(result)


# --------------------------------------------------
# VERIFY MODEL QUOTATIONS
# --------------------------------------------------

def normalize_text(text):

    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def verify_evidence_quotes(evidence_items, sources):

    if not isinstance(evidence_items, list):
        return []

    source_by_id = {
        str(source["doc_id"]): source
        for source in sources
    }

    verified = []

    for item in evidence_items:

        if not isinstance(item, dict):
            continue

        doc_id = str(item.get("doc_id", ""))
        quote = item.get("quote", "")

        if not isinstance(quote, str):
            continue

        if len(quote.strip()) < 20:
            continue

        source = source_by_id.get(doc_id)

        if source is None:
            continue

        normalized_quote = normalize_text(quote)
        normalized_passage = normalize_text(source["text"])

        if normalized_quote in normalized_passage:

            verified.append({
                "doc_id": doc_id,
                "quote": quote
            })

    return verified


# --------------------------------------------------
# APPLY VERIFICATION RULES
# --------------------------------------------------

def validate_prediction(raw_result, sources):

    raw_verdict = str(
        raw_result.get("verdict", "NOT_ENOUGH_INFO")
    ).upper()

    if raw_verdict not in LABELS:
        raw_verdict = "NOT_ENOUGH_INFO"

    supporting = verify_evidence_quotes(
        raw_result.get("supporting_evidence", []),
        sources
    )

    contradicting = verify_evidence_quotes(
        raw_result.get("contradicting_evidence", []),
        sources
    )

    # A model prediction cannot pass without an exact,
    # verifiable quotation from the retrieved evidence.
    if raw_verdict == "SUPPORT":

        if supporting and not contradicting:
            final_verdict = "SUPPORT"
        else:
            final_verdict = "NOT_ENOUGH_INFO"

    elif raw_verdict == "CONTRADICT":

        if contradicting and not supporting:
            final_verdict = "CONTRADICT"
        else:
            final_verdict = "NOT_ENOUGH_INFO"

    else:
        final_verdict = "NOT_ENOUGH_INFO"

    return {
        "raw_verdict": raw_verdict,
        "final_verdict": final_verdict,
        "verified_supporting_quotes": supporting,
        "verified_contradicting_quotes": contradicting,
        "explanation": str(
            raw_result.get("explanation", "")
        )
    }


# --------------------------------------------------
# CLASSIFICATION METRICS
# --------------------------------------------------

def calculate_metrics(results):

    confusion = {
        gold: {
            predicted: 0
            for predicted in LABELS
        }
        for gold in LABELS
    }

    for result in results:

        gold = result["gold_label"]
        predicted = result["predicted_label"]

        confusion[gold][predicted] += 1

    total = len(results)

    correct = sum(
        confusion[label][label]
        for label in LABELS
    )

    accuracy = correct / total if total else 0.0

    per_class = {}

    f1_values = []

    for label in LABELS:

        true_positive = confusion[label][label]

        false_positive = sum(
            confusion[other][label]
            for other in LABELS
            if other != label
        )

        false_negative = sum(
            confusion[label][other]
            for other in LABELS
            if other != label
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)
        }

        f1_values.append(f1)

    macro_f1 = sum(f1_values) / len(f1_values)

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class_metrics": per_class,
        "confusion_matrix": confusion
    }


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def evaluate():

    print("Loading SciFact development claims...")

    claims = load_claims()

    selected, distribution = select_balanced_sample(claims)

    print(f"Total development claims: {len(claims)}")

    print("\nDevelopment label distribution:")
    for label, count in distribution.items():
        print(f"{label}: {count}")

    print(f"\nSelected pilot claims: {len(selected)}")
    print(f"Claims per class: {SAMPLE_PER_CLASS}")

    print("\nLoading retrieval components...")

    model, index, metadata = load_retrieval_components()

    results = []

    for position, claim in enumerate(selected, start=1):

        gold_label = get_gold_label(claim)
        claim_text = claim["claim"]

        print(
            f"\n[{position}/{len(selected)}] "
            f"Claim ID: {claim['id']}"
        )

        print(f"Gold label: {gold_label}")
        print(f"Claim: {claim_text}")

        try:

            # Retrieve five unique scientific papers.
            sources = retrieve_documents(
                claim_text,
                model,
                index,
                metadata,
                top_k=TOP_K
            )

            print(f"Retrieved sources: {len(sources)}")

            # Ask Ollama to classify the claim.
            raw_result = classify_claim(
                claim_text,
                sources
            )

            # Validate the verdict and its quotations.
            verified_result = validate_prediction(
                raw_result,
                sources
            )

            predicted_label = verified_result["final_verdict"]

            print(f"Model verdict: {verified_result['raw_verdict']}")
            print(f"Verified verdict: {predicted_label}")

            print(
                "Verified supporting quotes: "
                f"{len(verified_result['verified_supporting_quotes'])}"
            )

            print(
                "Verified contradicting quotes: "
                f"{len(verified_result['verified_contradicting_quotes'])}"
            )

            error_message = None

        except Exception as error:

            print(f"Evaluation error: {error}")

            predicted_label = "NOT_ENOUGH_INFO"

            verified_result = {
                "raw_verdict": "ERROR",
                "final_verdict": "NOT_ENOUGH_INFO",
                "verified_supporting_quotes": [],
                "verified_contradicting_quotes": [],
                "explanation": str(error)
            }

            sources = []
            error_message = str(error)

        results.append({
            "claim_id": claim["id"],
            "claim": claim_text,
            "gold_label": gold_label,
            "predicted_label": predicted_label,
            "raw_verdict": verified_result["raw_verdict"],
            "explanation": verified_result["explanation"],
            "verified_supporting_quotes": (
                verified_result["verified_supporting_quotes"]
            ),
            "verified_contradicting_quotes": (
                verified_result["verified_contradicting_quotes"]
            ),
            "retrieved_document_ids": [
                source["doc_id"]
                for source in sources
            ],
            "error": error_message
        })

    # Calculate pilot metrics.
    metrics = calculate_metrics(results)

    correct = sum(
        1 for result in results
        if result["gold_label"] == result["predicted_label"]
    )

    report = {
        "dataset": "SciFact",
        "split": "development",
        "evaluation_type": "balanced classification pilot",
        "model": OLLAMA_MODEL,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "sample_per_class": SAMPLE_PER_CLASS,
        "random_seed": RANDOM_SEED,
        "total_evaluated": len(results),
        "correct_predictions": correct,
        "incorrect_predictions": len(results) - correct,
        "metrics": metrics,
        "per_claim_results": results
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

    print("\nSCIFACT CLAIM VERIFICATION PILOT")
    print("--------------------------------")

    print(f"Evaluated claims: {len(results)}")
    print(f"Correct predictions: {correct}")
    print(
        f"Accuracy: "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Macro F1: "
        f"{metrics['macro_f1']:.4f}"
    )

    print("\nPER-CLASS METRICS")

    for label, values in metrics["per_class_metrics"].items():

        print(f"\n{label}")

        for name, value in values.items():
            print(f"{name}: {value:.4f}")

    print("\nCONFUSION MATRIX")
    print("----------------")

    print("Rows = Gold labels; columns = Predicted labels")

    print("             " + "  ".join(LABELS))

    for gold in LABELS:

        values = [
            str(metrics["confusion_matrix"][gold][predicted])
            for predicted in LABELS
        ]

        print(f"{gold:16}" + "  ".join(values))

    print(f"\nFull report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    evaluate()
