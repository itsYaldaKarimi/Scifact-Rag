import json
import random
import sys
import requests

from pathlib import Path
from collections import defaultdict


# --------------------------------------------------
# PROJECT PATHS AND IMPORTS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.search import (
    load_retrieval_components,
    retrieve_documents,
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

# Keep the V1 report intact. V2 writes to a separate file.
REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "claim_verification_sentence_pilot_v2.json"
)

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2:3b"

TOP_K = 5
SAMPLE_PER_CLASS = 10
RANDOM_SEED = 42
TIMEOUT = 600

LABELS = [
    "SUPPORT",
    "CONTRADICT",
    "NOT_ENOUGH_INFO",
]

SENTENCE_LABELS = [
    "SUPPORT",
    "CONTRADICT",
    "NEUTRAL",
]


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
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

    # This pilot maps claims with both SUPPORT and CONTRADICT
    # annotations to NOT_ENOUGH_INFO for its three-class setup.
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
                f"Not enough claims for {label}: "
                f"found {len(available)}, need {SAMPLE_PER_CLASS}."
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
    Expand each retrieved paper into its full original abstract.
    Sentence indices are the zero-based positions in the original
    SciFact corpus. Gold evidence annotations are not used here.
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
                "text": sentence,
            })

        if not sentences:
            continue

        expanded_sources.append({
            "rank": result["rank"],
            "doc_id": doc_id,
            "title": original_document.get("title", ""),
            "similarity_score": result.get("similarity_score"),
            "sentences": sentences,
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
# EVIDENCE-FIRST VERIFICATION PROMPT
# --------------------------------------------------

def build_verification_prompt(claim, sources):
    context = build_sentence_context(sources)

    return f"""
You are a careful scientific evidence assessment system.

Your task is NOT to give a final verdict on the claim.
Instead, assess EACH supplied scientific sentence independently
and determine how it relates to the complete claim.

For every supplied sentence, assign exactly one label:

SUPPORT:
The sentence reports a finding that directly supports the
complete claim or a meaningful part of it.

CONTRADICT:
The sentence reports a finding that directly conflicts with
the complete claim or a meaningful part of it.

NEUTRAL:
The sentence does not provide direct evidence for or against
the claim. This includes background, methods, study objectives,
unrelated findings, and statements that are too vague.

IMPORTANT RULES:

1. Assess the meaning of the sentence, not merely shared keywords.
2. Consider the complete claim, including its population,
   intervention/exposure, outcome, and direction where relevant.
3. Distinguish study findings from study objectives and background.
4. Distinguish association from causation.
5. Do not infer findings that are not stated in the sentence.
6. Do not use knowledge from outside the supplied context.
7. Do not invent document IDs or sentence indices.
8. Return one assessment for every supplied sentence.
9. Copy each document ID and sentence index exactly as provided.
10. If a sentence is not clearly evidence for or against the claim,
    label it NEUTRAL.
11. Do not provide a claim-level verdict.
12. Do not quote or rewrite the supplied sentences.
13. Return only document IDs, sentence indices and labels. Omit reasons and explanations.

OUTPUT FORMAT:

Return valid JSON only, with this structure:

{{
  "sentence_assessments": [
    {{
      "doc_id": "12345",
      "sentence_index": 2,
      "label": "SUPPORT"
    }}
  ]
}}

Allowed sentence labels: SUPPORT, CONTRADICT, NEUTRAL.

SCIENTIFIC CLAIM:
{claim}

SCIENTIFIC EVIDENCE:
{context}

Return the JSON now.
""".strip()


# --------------------------------------------------
# OLLAMA SENTENCE ASSESSMENT
# --------------------------------------------------

def classify_batch(claim, sources):
    if not sources:
        return {
            "sentence_assessments": [],
            "explanation": "No original abstracts were available.",
        }

    prompt = build_verification_prompt(claim, sources)

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.0,
        },
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=TIMEOUT,
    )

    response.raise_for_status()

    content = response.json()["message"]["content"]
    result = json.loads(content)

    if not isinstance(result, dict):
        raise ValueError("Ollama returned JSON that is not an object.")

    return result



def classify_claim(claim, sources):
    assessments = []

    for source in sources:
        print(f"Assessing document {source['doc_id']}...", flush=True)

        raw = classify_batch(claim, [source])
        validated = validate_sentence_assessments(raw, [source])

        assessments.extend(validated["verified_assessments"])

        print(
            f"Accepted {validated['accepted_assessment_count']}/"
            f"{validated['expected_sentence_count']} sentences",
            flush=True
        )

    return {"sentence_assessments": assessments}


# --------------------------------------------------
# VALIDATE SENTENCE ASSESSMENTS
# --------------------------------------------------

def validate_sentence_assessments(raw_result, sources):
    """
    Accept only assessments that refer to a sentence actually
    present in the retrieved original abstracts.

    The sentence text stored in the result is taken from the
    original corpus, not generated by the model.
    """

    if not isinstance(raw_result, dict):
        raw_result = {}

    items = raw_result.get("sentence_assessments", [])

    if not isinstance(items, list):
        items = []

    source_by_id = {
        str(source["doc_id"]): source
        for source in sources
    }

    verified = []
    seen = set()

    expected_sentence_keys = set()

    for source in sources:
        doc_id = str(source["doc_id"])
        for sentence in source["sentences"]:
            expected_sentence_keys.add(
                (doc_id, sentence["sentence_index"])
            )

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

        label = str(item.get("label", "")).strip().upper()

        if label not in SENTENCE_LABELS:
            continue

        sentence_by_index = {
            sentence["sentence_index"]: sentence["text"]
            for sentence in source["sentences"]
        }

        original_sentence = sentence_by_index.get(sentence_index)

        if original_sentence is None:
            continue

        key = (doc_id, sentence_index)

        if key in seen:
            continue

        seen.add(key)

        verified.append({
            "doc_id": doc_id,
            "sentence_index": sentence_index,
            "label": label,
            "sentence": original_sentence,
            "reason": str(item.get("reason", "")),
        })

    assessed_keys = {
        (item["doc_id"], item["sentence_index"])
        for item in verified
    }

    missing_keys = expected_sentence_keys - assessed_keys

    return {
        "verified_assessments": verified,
        "expected_sentence_count": len(expected_sentence_keys),
        "accepted_assessment_count": len(verified),
        "missing_assessment_count": len(missing_keys),
        "missing_sentence_keys": [
            {
                "doc_id": doc_id,
                "sentence_index": sentence_index,
            }
            for doc_id, sentence_index in sorted(missing_keys)
        ],
    }


# --------------------------------------------------
# DERIVE CLAIM VERDICT FROM VALIDATED ASSESSMENTS
# --------------------------------------------------

def derive_verdict(verified_assessments):
    supporting = [
        item
        for item in verified_assessments
        if item["label"] == "SUPPORT"
    ]

    contradicting = [
        item
        for item in verified_assessments
        if item["label"] == "CONTRADICT"
    ]

    neutral = [
        item
        for item in verified_assessments
        if item["label"] == "NEUTRAL"
    ]

    # Conservative pilot aggregation:
    # - only support evidence -> SUPPORT
    # - only contradict evidence -> CONTRADICT
    # - both, or neither -> NOT_ENOUGH_INFO
    if supporting and not contradicting:
        final_verdict = "SUPPORT"
    elif contradicting and not supporting:
        final_verdict = "CONTRADICT"
    else:
        final_verdict = "NOT_ENOUGH_INFO"

    return {
        "final_verdict": final_verdict,
        "verified_supporting_evidence": supporting,
        "verified_contradicting_evidence": contradicting,
        "verified_neutral_sentence_count": len(neutral),
    }


def validate_verdict(raw_result, sources):
    validation = validate_sentence_assessments(
        raw_result,
        sources,
    )

    derived = derive_verdict(
        validation["verified_assessments"]
    )

    explanation = ""
    if isinstance(raw_result, dict):
        explanation = str(raw_result.get("explanation", ""))

    return {
        "final_verdict": derived["final_verdict"],
        "verified_assessments": validation["verified_assessments"],
        "verified_supporting_evidence": (
            derived["verified_supporting_evidence"]
        ),
        "verified_contradicting_evidence": (
            derived["verified_contradicting_evidence"]
        ),
        "verified_neutral_sentence_count": (
            derived["verified_neutral_sentence_count"]
        ),
        "expected_sentence_count": (
            validation["expected_sentence_count"]
        ),
        "accepted_assessment_count": (
            validation["accepted_assessment_count"]
        ),
        "missing_assessment_count": (
            validation["missing_assessment_count"]
        ),
        "missing_sentence_keys": (
            validation["missing_sentence_keys"]
        ),
        "explanation": explanation,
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
            "f1": round(f1, 4),
        }

        f1_values.append(f1)

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(
            sum(f1_values) / len(f1_values), 4
        ),
        "per_class_metrics": per_class,
        "confusion_matrix": confusion,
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
            top_k=TOP_K,
        )

        # Expand retrieved papers into their complete original
        # abstracts, preserving original sentence positions.
        sources = expand_retrieved_documents(
            retrieved,
            corpus,
        )

        print(f"Retrieved papers: {len(retrieved)}")
        print(f"Expanded abstracts: {len(sources)}")

        # Ask the model to label each sentence independently.
        raw_result = classify_claim(
            claim_text,
            sources,
        )

        # Validate sentence IDs/indices and derive the claim verdict.
        verified = validate_verdict(
            raw_result,
            sources,
        )

        predicted_label = verified["final_verdict"]

        print(f"Derived verdict: {predicted_label}")
        print(
            "Accepted sentence assessments: "
            f"{verified['accepted_assessment_count']}/"
            f"{verified['expected_sentence_count']}"
        )
        print(
            "Missing sentence assessments: "
            f"{verified['missing_assessment_count']}"
        )
        print(
            "Verified supporting sentences: "
            f"{len(verified['verified_supporting_evidence'])}"
        )
        print(
            "Verified contradicting sentences: "
            f"{len(verified['verified_contradicting_evidence'])}"
        )
        print(
            "Verified neutral sentences: "
            f"{verified['verified_neutral_sentence_count']}"
        )

        results.append({
            "claim_id": claim["id"],
            "claim": claim_text,
            "gold_label": gold_label,
            # V2 does not ask the model for a claim-level verdict.
            "model_claim_verdict": None,
            "predicted_label": predicted_label,
            "explanation": verified["explanation"],
            "retrieved_document_ids": [
                source["doc_id"]
                for source in sources
            ],
            "expected_sentence_count": (
                verified["expected_sentence_count"]
            ),
            "accepted_assessment_count": (
                verified["accepted_assessment_count"]
            ),
            "missing_assessment_count": (
                verified["missing_assessment_count"]
            ),
            "verified_assessments": (
                verified["verified_assessments"]
            ),
            "verified_supporting_evidence": (
                verified["verified_supporting_evidence"]
            ),
            "verified_contradicting_evidence": (
                verified["verified_contradicting_evidence"]
            ),
            "verified_neutral_sentence_count": (
                verified["verified_neutral_sentence_count"]
            ),
        })

    # Calculate evaluation metrics.
    metrics = calculate_metrics(results)

    correct = sum(
        result["gold_label"] == result["predicted_label"]
        for result in results
    )

    total_expected = sum(
        result["expected_sentence_count"]
        for result in results
    )

    total_accepted = sum(
        result["accepted_assessment_count"]
        for result in results
    )

    total_missing = sum(
        result["missing_assessment_count"]
        for result in results
    )

    assessment_coverage = (
        total_accepted / total_expected
        if total_expected else 0.0
    )

    report = {
        "dataset": "SciFact",
        "split": "development",
        "evaluation_type": "sentence-level evidence-first pilot V2",
        "verdict_method": (
            "Rule-based aggregation of validated sentence assessments"
        ),
        "aggregation_rule": (
            "SUPPORT if at least one SUPPORT and no CONTRADICT; "
            "CONTRADICT if at least one CONTRADICT and no SUPPORT; "
            "otherwise NOT_ENOUGH_INFO."
        ),
        "model": OLLAMA_MODEL,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "retrieved_documents": TOP_K,
        "sample_per_class": SAMPLE_PER_CLASS,
        "random_seed": RANDOM_SEED,
        "total_evaluated": len(results),
        "correct_predictions": correct,
        "incorrect_predictions": len(results) - correct,
        "sentence_assessment_coverage": {
            "expected": total_expected,
            "accepted": total_accepted,
            "missing": total_missing,
            "coverage": round(assessment_coverage, 4),
        },
        "metrics": metrics,
        "per_claim_results": results,
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Display summary.
    print("\nSENTENCE-LEVEL EVIDENCE-FIRST PILOT V2")
    print("--------------------------------------")

    print(f"Evaluated claims: {len(results)}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")

    print("\nSENTENCE ASSESSMENT COVERAGE")
    print("----------------------------")
    print(f"Expected: {total_expected}")
    print(f"Accepted: {total_accepted}")
    print(f"Missing: {total_missing}")
    print(f"Coverage: {assessment_coverage:.4f}")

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
