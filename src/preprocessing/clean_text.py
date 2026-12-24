
import re


def clean_text(text: str) -> str:
    """
    Clean unnecessary whitespace while preserving
    scientific terminology, punctuation, and numbers.
    """

    if not isinstance(text, str):
        return ""

    # Replace line breaks and tabs with spaces
    text = re.sub(r"[\r\n\t]+", " ", text)

    # Collapse repeated whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove whitespace around the text
    text = text.strip()

    return text


def clean_document(document: dict) -> dict:
    """
    Clean a scientific document while preserving
    its original ID and title.
    """

    return {
        "_id": document["_id"],
        "title": clean_text(document.get("title", "")),
        "text": clean_text(document.get("text", ""))
    }
