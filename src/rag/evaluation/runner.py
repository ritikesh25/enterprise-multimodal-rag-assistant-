"""Ablation runner: score each retrieval configuration on the golden set, optionally with LLM-judged answers."""
import json
from pathlib import Path
from statistics import mean

from ..config import Settings
from ..embeddings import Reranker
from ..llm import LLM
from ..pipeline import RAGPipeline
from ..store import VectorStore
from .judge import judge
from .metrics import hit_rate_at_k, mrr, ndcg_at_k, recall_at_k

ABLATIONS = {
    "dense": {"use_hybrid": False, "use_reranker": False},
    "hybrid": {"use_hybrid": True, "use_reranker": False},
    "hybrid_rerank": {"use_hybrid": True, "use_reranker": True},
}
RETRIEVAL_METRICS = ["hit@1", "hit@3", "recall@5", "mrr", "ndcg@5"]
GENERATION_METRICS = ["faithfulness", "answer_correctness", "context_relevance"]


def load_golden(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _avg(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(mean(vals), 3) if vals else None


def evaluate_config(settings: Settings, store: VectorStore, llm: LLM | None, reranker: Reranker | None,
                    golden: list[dict], generate: bool) -> dict:
    pipe = RAGPipeline(settings, store, llm, reranker)
    rows = []
    for item in golden:
        hits = pipe.retrieve(item["question"], k=max(settings.top_k, 5))
        t = item["relevant"]
        row = {"question": item["question"], "hit@1": hit_rate_at_k(hits, t, 1), "hit@3": hit_rate_at_k(hits, t, 3),
               "recall@5": recall_at_k(hits, t, 5), "mrr": mrr(hits, t), "ndcg@5": ndcg_at_k(hits, t, 5),
               "retrieved": [f"{h['source']}#p{h['page']}:{h.get('modality', 'text')}" for h in hits[:5]]}
        if generate and llm:
            ans = pipe.ask(item["question"])
            row.update(judge(llm, item["question"], ans.text, ans.contexts, item["reference"]))
            # RAGAS-compatible record, so the same run can also be scored with the ragas library
            row["ragas"] = {"user_input": item["question"], "response": ans.text, "reference": item["reference"],
                            "retrieved_contexts": [c.get("text", "") for c in ans.contexts]}
        rows.append(row)
    metrics = RETRIEVAL_METRICS + (GENERATION_METRICS if generate else [])
    return {"summary": {m: _avg(rows, m) for m in metrics}, "rows": rows}


def run_ablations(settings: Settings, store: VectorStore, llm: LLM | None, reranker: Reranker | None,
                  golden: list[dict], configs: list[str], generate: bool = False) -> dict:
    return {name: evaluate_config(settings.model_copy(update=ABLATIONS[name]), store, llm,
                                  reranker if ABLATIONS[name]["use_reranker"] else None, golden, generate)
            for name in configs}


def to_markdown(results: dict) -> str:
    metrics = list(next(iter(results.values()))["summary"])
    lines = ["| Config | " + " | ".join(metrics) + " |", "|---|" + "---|" * len(metrics)]
    for name, r in results.items():
        cells = ["–" if r["summary"][m] is None else f"{r['summary'][m]:.3f}" for m in metrics]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save(results: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "results.md").write_text(to_markdown(results) + "\n")
    ragas_rows = [r["ragas"] for res in results.values() for r in res["rows"] if "ragas" in r]
    if ragas_rows:
        (out / "ragas_dataset.jsonl").write_text("\n".join(json.dumps(r) for r in ragas_rows) + "\n")
    return out / "results.md"
