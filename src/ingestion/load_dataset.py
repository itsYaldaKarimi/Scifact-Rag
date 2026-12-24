
import json
from pathlib import Path
from datasets import load_dataset


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Original dataset storage directory
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def save_jsonl(dataset, output_path):
    """
    Save each dataset record as one JSON line.
    """
    with open(output_path, "w", encoding="utf-8") as file:
        for record in dataset:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def download_scifact():

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Download scientific documents
    print("Downloading SciFact corpus...")

    corpus = load_dataset(
        "BeIR/scifact",
        "corpus",
        split="corpus"
    )

    # Download scientific queries
    print("Downloading SciFact queries...")

    queries = load_dataset(
        "BeIR/scifact",
        "queries",
        split="queries"
    )

    # Save original data locally
    corpus_path = RAW_DATA_DIR / "corpus.jsonl"
    queries_path = RAW_DATA_DIR / "queries.jsonl"

    print("Saving corpus...")
    save_jsonl(corpus, corpus_path)

    print("Saving queries...")
    save_jsonl(queries, queries_path)

    print("\nDownload completed!")
    print(f"Corpus records: {len(corpus)}")
    print(f"Query records: {len(queries)}")

    print(f"\nCorpus saved to: {corpus_path}")
    print(f"Queries saved to: {queries_path}")


if __name__ == "__main__":
    download_scifact()
