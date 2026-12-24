
import json
import random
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

CORPUS_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "scifact_verification"
    / "data"
    / "corpus.jsonl"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "claim_verification_sentence_pilot.json"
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
# DATA LOADING
# --------------------------------------------------

def load_jsonl(path):

    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            records.append(json.loads(line))

    return records


def load_corpus():

    print("Loading original SciFact corpus...")

    records = load_jsonl(CORPUS_PATH)

    corpus = {
        str(record["doc_id"]): record
        for record in records
    }

    print(f"Original corpus documents: {len(corpus)}")

    return corpus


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

    # Mixed evidence is conservatively treated as
    # NOT_ENOUGH_INFO in this three-class pilot.
    if labels == {"SUPPORT", "CONTRADICT"}:
        return "NOT_ENOUGH_INFO"

    raise ValueError(f"Unexpected labels: {labels}")


def select_balanced_sample(claims):

    groups = defaultdict(list)

    for claim in claims:
        groups[get_gold_label(claim)].append(claim)

    rng = random.Random(RANDOM_SEED)

    selected = []

    for label in LABELS:

        available = groups[label]

        if len(available) < SAMPLE_PER_CLASS:
            raise ValueError(
                f"Not enough claims for {label}."
            )

        selected.extend(
            rng.sample(available, SAMPLE_PER_CLASS)
        )

    rng.shuffle(selected)

    return selected


# --------------------------------------------------
# SENTENCE-LEVEL EVIDENCE EXPANSION
# --------------------------------------------------

def expand_retrieved_documents(retrieved, corpus):
    """
    Replace the selected chunk text with the full original
    abstract, preserving zero-based sentence positions.

    Gold sentence annotations are NOT used here.
    """

    expanded_sources = []

    for result in retrieved:

        doc_id = str(result["doc_id"])

        original_document = corpus.get(doc_id)

        if original_document is None:
            print(
                f"Warning: document {doc_id} "
                "is missing from the original corpus."
            )
            continue

        abstract = original_document.get("abstract", [])

        if isinstance(abstract, str):
            abstract = [abstract]

        if not isinstance(abstract, list):
            continue

        sentences = []

        for index, sentence in enumerate(abstract):

            if not isinstance(sentence, str):
                continue

            sentence = sentence.strip()

            if not sentence:
                continue

            sentences.append({
                "sentence_index": index,
                "text": sentence
            })

        if not sentences:
            continue

        expanded_sources.append({
            "rank": result["rank"],
            "doc_id": doc_id,
            "title": original_document["title"],
            "similarity_score": result["similarity_score"],
            "sentences": sentences
        })

    return expanded_sources


def build_sentence_context(sources):

    context_parts = []

    for source in sources:

        sentence_lines = []

        for sentence in source["sentences"]:

            sentence_lines.append(
                f"[Sentence {sentence['sentence_index']}] "
                f"{sentence['text']}"
            )

        source_text = (
            f"[Source {source['rank']}]\n"
            f"Document ID: {source['doc_id']}\n"
            f"Title: {source['title']}\n"
            f"Abstract sentences:\n"
            + "\n".join(sentence_lines)
        )

        context_parts.append(source_text)

    return "\n\n".join(context_parts)


# --------------------------------------------------
# VERIFICATION PROMPT
# --------------------------------------------------

def build_verification_prompt(claim, sources):

    context = build_sentence_context(sources)

    return f"""
You are a scientific evidence annotation system.

Your task is to evaluate EACH supplied scientific sentence
independently in relation to the complete claim.

Do NOT make a final claim-level verdict.

For every sentence, assign exactly one label:

SUPPORT:
The sentence provides evidence in favor of the complete claim.

CONTRADICT:
The sentence provides evidence against the complete claim.

NEUTRAL:
The sentence is background information, irrelevant,
inconclusive, or does not directly establish either position.

IMPORTANT RULES:

1. Evaluate the complete claim, not isolated keywords.
2. Consider the actual scientific finding expressed.
3. Study objectives and background statements are normally NEUTRAL.
4. Do not infer findings that are not explicitly stated.
5. Distinguish association from causation.
6. A sentence may be relevant without supporting the claim.
7. Do not use knowledge outside the supplied evidence.
8. Preserve the exact document IDs and sentence indices.
9. Every sentence must receive exactly one label.
10. Do not invent sentences or evidence.
11. Explain briefly why each sentence receives its label.

Return valid JSON only, in this format:

{{
    "sentence_assessments": [
        {{
            "doc_id": "12345",
            "sentence_index": 2,
            "label": "SUPPORT",
            "reason": "The reported finding directly supports the claim."
        }}
    ],
    "explanation": "Brief summary of the evidence."
}}

Allowed labels:
SUPPORT, CONTRADICT, NEUTRAL.

SCIENTIFIC CLAIM:

{claim}

SCIENTIFIC EVIDENCE:

{context}

SENTENCE-LEVEL ASSESSMENT:
""".strip()


# --------------------------------------------------
# OLLAMA CLASSIFICATION
# --------------------------------------------------

def classify_claim(claim, sources):

    if not sources:
        return {
            "sentence_assessments": [],
            "explanation": "No original abstracts were available."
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

    content = response.json()["message"]["content"]

    return json.loads(content)


# --------------------------------------------------
# EXACT SENTENCE VERIFICATION
# --------------------------------------------------

def normalize_text(text):

    return " ".join(
        text.lower().split()
    )


def verify_sentence_evidence(items, sources):

    if not isinstance(items, list):
        return []

    source_by_id = {
        str(source["doc_id"]): source
        for source in sources
    }

    verified = []

    seen = set()

    for item in items:

        if not isinstance(item, dict):
            continue

        doc_id = str(item.get("doc_id", ""))
        source = source_by_id.get(doc_id)

        if source is None:
            continue

        try:
            sentence_index = int(item["sentence_index"])
        except (KeyError, TypeError, ValueError):
            continue

        quote = item.get("quote", "")

        if not isinstance(quote, str):
            continue

        sentence_by_index = {
            sentence["sentence_index"]: sentence["text"]
            for sentence in source["sentences"]
        }

        original_sentence = sentence_by_index.get(
            sentence_index
        )

        if original_sentence is None:
            continue

        if (
            normalize_text(quote)
            != normalize_text(original_sentence)
        ):
            continue

        key = (doc_id, sentence_index)

        if key in seen:
            continue

        seen.add(key)

        verified.append({
            "doc_id": doc_id,
            "sentence_index": sentence_index,
            "quote": original_sentence
        })

    return verified


# --------------------------------------------------
# VERDICT VALIDATION
# --------------------------------------------------

def validate_verdict(raw_result, sources):

    raw_verdict = str(
        raw_result.get("verdict", "NOT_ENOUGH_INFO")
    ).upper()

    if raw_verdict not in LABELS:
        raw_verdict = "NOT_ENOUGH_INFO"

    supporting = verify_sentence_evidence(
        raw_result.get("supporting_evidence", []),
        sources
    )

    contradicting = verify_sentence_evidence(
        raw_result.get("contradicting_evidence", []),
        sources
    )

    # Require evidence matching the model's declared verdict.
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
        "verified_supporting_evidence": supporting,
        "verified_contradicting_evidence": contradicting,
        "explanation": str(
            raw_result.get("explanation", "")
        )
    }


# --------------------------------------------------
# METRICS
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

        confusion[
            result["gold_label"]
        ][
            result["predicted_label"]
        ] += 1

    total = len(results)

    correct = sum(
        confusion[label][label]
        for label in LABELS
    )

    accuracy = correct / total if total else 0.0

    per_class = {}
    f1_values = []

    for label in LABELS:

        tp = confusion[label][label]

        fp = sum(
            confusion[other][label]
            for other in LABELS
            if other != label
        )

        fn = sum(
            confusion[label][other]
            for other in LABELS
            if other != label
        )

        precision = (
            tp / (tp + fp)
            if tp + fp else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)
        }

        f1_values.append(f1)

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(
            sum(f1_values) / len(f1_values), 4
        ),
        "per_class_metrics": per_class,
        "confusion_matrix": confusion
    }


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def evaluate():

    print("Loading development claims...")

    claims = load_jsonl(CLAIMS_PATH)

    selected = select_balanced_sample(claims)

    print(f"Total development claims: {len(claims)}")
    print(f"Selected claims: {len(selected)}")
    print(f"Claims per class: {SAMPLE_PER_CLASS}")
    print(f"Random seed: {RANDOM_SEED}")

    corpus = load_corpus()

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

        # Retrieve unique papers using FAISS.
        retrieved = retrieve_documents(
            claim_text,
            model,
            index,
            metadata,
            top_k=TOP_K
        )

        # Expand each retrieved paper into its complete
        # original abstract, preserving sentence positions.
        sources = expand_retrieved_documents(
            retrieved,
            corpus
        )

        print(f"Retrieved papers: {len(retrieved)}")
        print(f"Expanded abstracts: {len(sources)}")

        # Classify using sentence-level evidence.
        raw_result = classify_claim(
            claim_text,
            sources
        )

        verified = validate_verdict(
            raw_result,
            sources
        )

        predicted_label = verified["final_verdict"]

        print(f"Raw verdict: {verified['raw_verdict']}")
        print(f"Verified verdict: {predicted_label}")

        print(
            "Verified supporting sentences: "
            f"{len(verified['verified_supporting_evidence'])}"
        )

        print(
            "Verified contradicting sentences: "
            f"{len(verified['verified_contradicting_evidence'])}"
        )

        results.append({
            "claim_id": claim["id"],
            "claim": claim_text,
            "gold_label": gold_label,
            "raw_verdict": verified["raw_verdict"],
            "predicted_label": predicted_label,
            "explanation": verified["explanation"],
            "retrieved_document_ids": [
                source["doc_id"]
                for source in sources
            ],
            "verified_supporting_evidence": (
                verified["verified_supporting_evidence"]
            ),
            "verified_contradicting_evidence": (
                verified["verified_contradicting_evidence"]
            )
        })

    # Calculate results.
    metrics = calculate_metrics(results)

    correct = sum(
        result["gold_label"] == result["predicted_label"]
        for result in results
    )

    report = {
        "dataset": "SciFact",
        "split": "development",
        "evaluation_type": "sentence-level evidence expansion pilot",
        "model": OLLAMA_MODEL,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "retrieved_documents": TOP_K,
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

    # Display summary.
    print("\nSENTENCE-LEVEL VERIFICATION PILOT")
    print("---------------------------------")

    print(f"Evaluated claims: {len(results)}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")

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

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    evaluate()
