
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clean_corpus.jsonl"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def percentile(values, percentage):
    index = round((percentage / 100) * (len(values) - 1))
    return values[index]


def analyze_token_lengths():
    print("Loading embedding model and tokenizer...")

    model = SentenceTransformer(MODEL_NAME)
    tokenizer = model.tokenizer

    max_tokens = model.max_seq_length

    token_lengths = []
    documents_over_limit = 0

    with open(INPUT_PATH, "r", encoding="utf-8") as file:
        for line in file:
            document = json.loads(line)

            combined_text = (
                document["title"] + ". " + document["text"]
            )

            tokens = tokenizer(
                combined_text,
                add_special_tokens=True,
                truncation=False
            )["input_ids"]

            token_count = len(tokens)
            token_lengths.append(token_count)

            if token_count > max_tokens:
                documents_over_limit += 1

    token_lengths.sort()

    print("\nTOKEN LENGTH ANALYSIS")
    print("---------------------")
    print(f"Total documents: {len(token_lengths)}")
    print(f"Model maximum sequence length: {max_tokens}")

    print(f"Minimum tokens: {min(token_lengths)}")
    print(f"Average tokens: {sum(token_lengths) / len(token_lengths):.2f}")
    print(f"Median tokens: {percentile(token_lengths, 50)}")
    print(f"90th percentile: {percentile(token_lengths, 90)}")
    print(f"95th percentile: {percentile(token_lengths, 95)}")
    print(f"99th percentile: {percentile(token_lengths, 99)}")
    print(f"Maximum tokens: {max(token_lengths)}")

    print(
        f"\nDocuments exceeding model limit: "
        f"{documents_over_limit}"
    )

    percentage = (
        documents_over_limit / len(token_lengths)
    ) * 100

    print(f"Percentage exceeding limit: {percentage:.2f}%")


if __name__ == "__main__":
    analyze_token_lengths()
