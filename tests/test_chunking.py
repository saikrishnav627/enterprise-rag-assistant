import pytest

from app.ingest import chunk_document, load_text


def test_chunks_respect_size_and_sections():
    text = "# A\n" + ("alpha beta gamma. " * 100) + "\n# B\nshort section"
    chunks = chunk_document(text, "doc.md", chunk_size=200, overlap=20)
    assert all(len(c.text) <= 200 for c in chunks)
    assert {c.section for c in chunks} == {"A", "B"}
    assert len({c.id for c in chunks}) == len(chunks)


def test_unsupported_file_type():
    with pytest.raises(ValueError):
        load_text("image.png", b"...")
