import pytest

from app.ingestion.chunking import split_text


def test_split_text_preserves_content_across_chunks():
    text = "First sentence. Second sentence is longer. Third sentence."

    chunks = split_text(text, chunk_size=35, overlap=0)

    assert len(chunks) >= 2
    assert chunks[0] == "First sentence."
    assert "Third sentence." in chunks[-1]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (100, -1), (100, 100)],
)
def test_split_text_rejects_invalid_settings(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_text("Some content.", chunk_size=chunk_size, overlap=overlap)
