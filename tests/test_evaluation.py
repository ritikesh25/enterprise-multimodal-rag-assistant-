import json

from rag.evaluation.corpus import build_corpus
from rag.evaluation.judge import judge
from rag.evaluation.metrics import hit_rate_at_k, mrr, ndcg_at_k, recall_at_k
from rag.evaluation.runner import load_golden, run_ablations, save
from rag.indexer import Indexer

T = [{"source": "a.pdf", "page": 2}]
HITS = [{"source": "b.pdf", "page": 1}, {"source": "a.pdf", "page": 2}]


def test_retrieval_metrics():
    assert hit_rate_at_k(HITS, T, 1) == 0.0 and hit_rate_at_k(HITS, T, 2) == 1.0
    assert recall_at_k(HITS, T, 5) == 1.0
    assert mrr(HITS, T) == 0.5
    assert 0.6 < ndcg_at_k(HITS, T, 5) < 0.64  # 1/log2(3)
    assert ndcg_at_k(T + T, T, 5) == 1.0  # duplicate hits on one target never exceed 1


def test_modality_constraint():
    assert mrr([{"source": "a.pdf", "page": 2, "modality": "text"}], [{**T[0], "modality": "image"}]) == 0.0


class JudgeLLM:
    def complete(self, system, user, images=None):
        if "supported" in user:
            return '{"supported": 3, "total": 4}'
        if "REFERENCE" in user:
            return 'Sure: {"score": 0.9}'
        return '{"relevant": 1, "total": 2}'


def test_judge_parses_scores():
    out = judge(JudgeLLM(), "q", "a", [{"text": "c"}], "ref")
    assert out == {"faithfulness": 0.75, "answer_correctness": 0.9, "context_relevance": 0.5}


def test_ablation_run_on_generated_corpus(tmp_path, settings, store, llm, reranker):
    indexer = Indexer(settings.model_copy(update={"image_dir": str(tmp_path / "img")}), store, llm)
    for p in build_corpus(tmp_path / "corpus"):
        indexer.index_file(p)
    golden = load_golden("eval/golden.jsonl")
    assert len(golden) == 15
    results = run_ablations(settings, store, llm, reranker, golden, ["dense", "hybrid_rerank"], generate=True)
    for r in results.values():
        assert 0.0 <= r["summary"]["recall@5"] <= 1.0
        assert r["summary"]["faithfulness"] is not None
    md = save(results, tmp_path / "out")
    assert "| hybrid_rerank |" in md.read_text()
    first = json.loads((tmp_path / "out" / "ragas_dataset.jsonl").read_text().splitlines()[0])
    assert set(first) == {"user_input", "response", "reference", "retrieved_contexts"}
