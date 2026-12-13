from rag.chunking import Chunk
from rag.pipeline import RAGPipeline

DOCS = [
    Chunk("Policy SEC-4471 requires MFA for all remote access.", "policy.pdf", 3),
    Chunk("Our security team values strong authentication practices.", "culture.pdf", 1),
    Chunk("The cafeteria opens at 8am on weekdays.", "facilities.pdf", 2),
]


def test_sparse_finds_exact_identifier(store):
    store.add(DOCS)
    assert store.search_sparse("SEC-4471", 1)[0]["source"] == "policy.pdf"


def test_hybrid_returns_fused_results(store):
    store.add(DOCS)
    hits = store.search_hybrid("SEC-4471 remote access", 3)
    assert hits[0]["source"] == "policy.pdf"
    assert len({h["id"] for h in hits}) == len(hits)


def test_reranker_reorders_candidates(settings, store, llm, reranker):
    store.add(DOCS)
    settings.top_k = 1
    ctx = RAGPipeline(settings, store, llm, reranker).retrieve("when does the cafeteria open")
    assert ctx[0]["source"] == "facilities.pdf" and "rerank_score" in ctx[0]


def test_followup_is_rewritten_with_history(settings, store, llm):
    store.add(DOCS)
    history = [{"role": "user", "content": "What was Q2 revenue?"}, {"role": "assistant", "content": "100 [1]"}]
    answer = RAGPipeline(settings, store, llm).ask("and in Q3?", history=history)
    assert answer.search_query == "What was revenue in Q3?"


def test_no_rewrite_without_history(settings, store, llm):
    store.add(DOCS)
    assert RAGPipeline(settings, store, llm).ask("cafeteria hours").search_query == "cafeteria hours"


def test_dense_only_ablation_switch(settings, store, llm):
    store.add(DOCS)
    settings.use_hybrid = False
    assert RAGPipeline(settings, store, llm).retrieve("cafeteria")
