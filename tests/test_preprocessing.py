
from src.preprocessing.clean_text import clean_text, clean_document
from src.preprocessing.chunk_text import chunk_text, chunk_document


def test_clean_text():
    assert clean_text("  Hello   world \n") == "Hello world"


def test_clean_document():
    document = {
        "_id": 123,
        "title": "  Example   Title ",
        "text": " Example   scientific text "
    }

    result = clean_document(document)

    assert result["_id"] == 123
    assert result["title"] == "Example Title"
    assert result["text"] == "Example scientific text"


def test_short_text_creates_one_chunk():
    chunks = chunk_text("This is a short scientific abstract.")

    assert len(chunks) == 1


def test_long_text_creates_multiple_chunks():
    text = " ".join(["scientific"] * 400)

    chunks = chunk_text(text, chunk_size=180, overlap=30)

    assert len(chunks) == 3


def test_chunk_document_preserves_metadata():
    document = {
        "_id": 4983,
        "title": "Example Paper",
        "text": "A scientific abstract."
    }

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0]["document_id"] == 4983
    assert chunks[0]["title"] == "Example Paper"
