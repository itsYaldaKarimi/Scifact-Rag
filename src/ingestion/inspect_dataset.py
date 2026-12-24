
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CORPUS_PATH = PROJECT_ROOT / "data" / "raw" / "corpus.jsonl"


def inspect_first_document():

    with open(CORPUS_PATH, "r", encoding="utf-8") as file:
        first_document = json.loads(file.readline())

    print("DOCUMENT FIELDS")
    print(first_document.keys())

    print("\nDOCUMENT ID")
    print(first_document["_id"])

    print("\nDOCUMENT TITLE")
    print(first_document["title"])

    print("\nDOCUMENT TEXT")
    print(first_document["text"])

    print("\nTEXT LENGTH")
    print(len(first_document["text"]))


if __name__ == "__main__":
    inspect_first_document()
