import argparse
import json

from src.evaluation import evaluate_claim_verification as baseline
from src.evaluation import evaluate_sentence_verification as v1
from src.evaluation import evaluate_sentence_verification_v2 as v2
from src.evaluation import evaluate_sentence_verification_v2_1 as v2_1


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["baseline", "v1", "v2", "v2_1"], default="v2")
    args = parser.parse_args()

    engine = {"baseline": baseline, "v1": v1, "v2": v2, "v2_1": v2_1}[args.method]
    engine.TIMEOUT = 600

    claims = v2.load_jsonl(v2.CLAIMS_PATH)

    reports = v2.PROJECT_ROOT / "reports"
    output = reports / f"verification_{args.method}_full.json"
    checkpoint = reports / f"verification_{args.method}_checkpoint.json"

    if output.exists():
        print(f"Evaluation already complete: {output}")
        return

    results = []

    if checkpoint.exists():
        results = json.loads(checkpoint.read_text(encoding="utf-8"))
        assert [r["claim_id"] for r in results] == [
            c["id"] for c in claims[:len(results)]
        ]
        print(f"Resuming after {len(results)} claims.")

    corpus = v2.load_corpus() if args.method != "baseline" else None
    model, index, metadata = v2.load_retrieval_components()

    for claim in claims[len(results):]:
        print(f"\n[{len(results)+1}/{len(claims)}] Claim {claim['id']}", flush=True)

        retrieved = v2.retrieve_documents(
            claim["claim"], model, index, metadata, top_k=5
        )

        sources = retrieved

        if args.method != "baseline":
            sources = v2.expand_retrieved_documents(retrieved, corpus)

        raw = engine.classify_claim(claim["claim"], sources)

        if args.method == "baseline":
            verified = engine.validate_prediction(raw, sources)
        else:
            verified = engine.validate_verdict(raw, sources)

        results.append({
            **verified,
            "claim_id": claim["id"],
            "claim": claim["claim"],
            "gold_label": v2.get_gold_label(claim),
            "predicted_label": verified["final_verdict"],
            "retrieved_document_ids": [s["doc_id"] for s in sources]
        })

        save_json(checkpoint, results)

    report = {
        "dataset": "SciFact",
        "split": "development",
        "method": args.method,
        "total_evaluated": len(results),
        "metrics": v2.calculate_metrics(results),
        "per_claim_results": results
    }

    if args.method in {"v2", "v2_1"}:
        expected = sum(r["expected_sentence_count"] for r in results)
        accepted = sum(r["accepted_assessment_count"] for r in results)

        report["sentence_assessment_coverage"] = {
            "expected": expected,
            "accepted": accepted,
            "coverage": accepted / expected if expected else 0
        }

    save_json(output, report)
    print(json.dumps(report["metrics"], indent=2))
    print(f"Report saved: {output}")


if __name__ == "__main__":
    main()
