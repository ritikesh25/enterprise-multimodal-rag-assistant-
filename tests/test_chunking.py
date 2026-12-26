from rag.chunking import Chunk, split_table, split_text
from rag.fusion import reciprocal_rank_fusion


def test_split_respects_size():
    chunks = split_text("This is a sentence. " * 200, 200, 40)
    assert len(chunks) > 1 and all(len(c) <= 200 for c in chunks)


def test_chunk_id_is_stable_uuid():
    assert Chunk("hello", "a.pdf", 1).id == Chunk("hello", "a.pdf", 1).id
    assert len(Chunk("hello", "a.pdf", 1).id) == 36


def test_split_table_repeats_header():
    md = "| A | B |\n|---|---|\n" + "\n".join(f"| {i} | {i * 2} |" for i in range(100))
    pieces = split_table(md, 200)
    assert len(pieces) > 1
    assert all(p.startswith("| A | B |\n|---|---|") for p in pieces)


def test_rrf_rewards_agreement():
    a = [{"id": "x"}, {"id": "y"}]
    b = [{"id": "y"}, {"id": "z"}]
    assert [r["id"] for r in reciprocal_rank_fusion([a, b])][0] == "y"


def test_grouped_citations_are_parsed():
    from rag.pipeline import extract_citations
    ctx = [{"source": "a.pdf", "page": i, "text": "x"} for i in (1, 2, 3)]
    assert [c["n"] for c in extract_citations("Q4 was highest [1, 2]. Also [3].", ctx)] == [1, 2, 3]
