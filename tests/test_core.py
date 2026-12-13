from rag.ingest import Chunk, split_text
from rag.pipeline import build_prompt, extract_citations


def test_split_respects_size_and_overlap():
    text = "This is a sentence. " * 200
    chunks = split_text(text, 200, 40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_chunk_id_is_stable_uuid():
    c = Chunk("hello", "a.pdf", 1)
    assert c.id == Chunk("hello", "a.pdf", 1).id
    assert len(c.id) == 36


def test_citations_filtered_to_valid_range():
    ctx = [{"source": "a.pdf", "page": 1, "text": "x"}, {"source": "b.pdf", "page": 3, "text": "y"}]
    cites = extract_citations("Revenue grew [2][1] and [7].", ctx)
    assert [c["n"] for c in cites] == [1, 2]
    assert "[2] (source: b.pdf, page 3)" in build_prompt("q", ctx)
