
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

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "chunks.jsonl"
REPORT_PATH = OUTPUT_DIR / "chunking_report.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 220
CHUNK_OVERLAP = 40


def split_into_chunks(text, tokenizer):
    """
    Split text into token-based chunks with overlapping context.
    Special tokens are added later by the embedding model.
    """

    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    chunks = []

    step = CHUNK_SIZE - CHUNK_OVERLAP

    for start in range(0, len(token_ids), step):
        end = start + CHUNK_SIZE

        chunk_token_ids = token_ids[start:end]

        if not chunk_token_ids:
            continue

        chunk_text = tokenizer.decode(
            chunk_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )

        chunks.append({
            "text": chunk_text,
            "token_count": len(chunk_token_ids)
        })

        if end >= len(token_ids):
            break

    return chunks


def create_chunks():
    print("Loading embedding model and tokenizer...")

    model = SentenceTransformer(MODEL_NAME)
    tokenizer = model.tokenizer

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_documents = 0
    total_chunks = 0
    multi_chunk_documents = 0
    chunk_lengths = []

    with open(INPUT_PATH, "r", encoding="utf-8") as infile, \
         open(OUTPUT_PATH, "w", encoding="utf-8") as outfile:

        for line in infile:
            document = json.loads(line)

            total_documents += 1

            doc_id = str(document["_id"])
            title = document["title"]
            abstract = document["text"]

            combined_text = f"{title}. {abstract}"

            chunks = split_into_chunks(
                combined_text,
                tokenizer
            )

            if len(chunks) > 1:
                multi_chunk_documents += 1

            for index, chunk in enumerate(chunks):

                chunk_record = {
                    "chunk_id": f"{doc_id}_chunk_{index:03d}",
                    "doc_id": doc_id,
                    "title": title,
                    "text": chunk["text"],
                    "chunk_index": index,
                    "total_chunks": len(chunks),
                    "token_count": chunk["token_count"]
                }

                outfile.write(
                    json.dumps(
                        chunk_record,
                        ensure_ascii=False
                    ) + "\n"
                )

                total_chunks += 1
                chunk_lengths.append(chunk["token_count"])

    report = {
        "source_documents": total_documents,
        "total_chunks": total_chunks,
        "documents_with_multiple_chunks": multi_chunk_documents,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "average_chunk_tokens": (
            round(sum(chunk_lengths) / len(chunk_lengths), 2)
            if chunk_lengths else 0
        ),
        "maximum_chunk_tokens": (
            max(chunk_lengths) if chunk_lengths else 0
        )
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=4)

    print("\nCHUNKING COMPLETED")
    print("------------------")

    for key, value in report.items():
        print(f"{key}: {value}")

    print(f"\nChunks saved to: {OUTPUT_PATH}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    create_chunks()
