
import json
import re
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "corpus.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "clean_corpus.jsonl"
REPORT_PATH = OUTPUT_DIR / "cleaning_report.json"


def clean_text(value):
    """
    Normalize whitespace without changing scientific terminology,
    punctuation, or the meaning of the text.
    """
    if not isinstance(value, str):
        return ""

    value = value.strip()
    value = re.sub(r"\s+", " ", value)

    return value


def clean_corpus():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_count = 0
    output_count = 0
    malformed_count = 0
    missing_fields_count = 0
    empty_text_count = 0
    duplicate_id_count = 0

    seen_ids = set()
    text_lengths = []

    with open(INPUT_PATH, "r", encoding="utf-8") as infile, \
         open(OUTPUT_PATH, "w", encoding="utf-8") as outfile:

        for line in infile:
            input_count += 1

            try:
                document = json.loads(line)
            except json.JSONDecodeError:
                malformed_count += 1
                continue

            if not isinstance(document, dict):
                malformed_count += 1
                continue

            doc_id = document.get("_id")
            title = clean_text(document.get("title"))
            text = clean_text(document.get("text"))

            if doc_id is None or not title or not text:
                missing_fields_count += 1
                if not text:
                    empty_text_count += 1
                continue

            doc_id = str(doc_id)

            if doc_id in seen_ids:
                duplicate_id_count += 1
                continue

            seen_ids.add(doc_id)

            cleaned_document = {
                "_id": doc_id,
                "title": title,
                "text": text
            }

            outfile.write(
                json.dumps(cleaned_document, ensure_ascii=False) + "\n"
            )

            output_count += 1
            text_lengths.append(len(text))

    report = {
        "input_documents": input_count,
        "output_documents": output_count,
        "malformed_records": malformed_count,
        "records_with_missing_fields": missing_fields_count,
        "records_with_empty_text": empty_text_count,
        "duplicate_ids_removed": duplicate_id_count,
        "average_text_length": (
            round(sum(text_lengths) / len(text_lengths), 2)
            if text_lengths else 0
        ),
        "shortest_text_length": min(text_lengths) if text_lengths else 0,
        "longest_text_length": max(text_lengths) if text_lengths else 0
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=4, ensure_ascii=False)

    print("\nPREPROCESSING COMPLETED")
    print("-----------------------")

    for key, value in report.items():
        print(f"{key}: {value}")

    print(f"\nClean dataset: {OUTPUT_PATH}")
    print(f"Cleaning report: {REPORT_PATH}")


if __name__ == "__main__":
    clean_corpus()
