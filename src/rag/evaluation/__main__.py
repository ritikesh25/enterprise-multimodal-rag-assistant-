"""Run the evaluation end to end on the generated corpus.

    python -m rag.evaluation --retrieval-only            # no API key needed; used in CI
    python -m rag.evaluation                             # also LLM-judged answer quality
    python -m rag.evaluation --min-recall 0.8 --configs hybrid_rerank
"""
import argparse
import sys
import tempfile

from qdrant_client import QdrantClient

from ..config import get_settings
from ..embeddings import CrossEncoderReranker, FastEmbedder
from ..indexer import Indexer
from ..llm import get_llm
from ..store import VectorStore
from .corpus import build_corpus
from .runner import ABLATIONS, load_golden, run_ablations, save, to_markdown


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="eval/golden.jsonl")
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--configs", default=",".join(ABLATIONS))
    ap.add_argument("--retrieval-only", action="store_true", help="skip captioning and LLM-judged metrics")
    ap.add_argument("--min-recall", type=float, default=None, help="fail if the last config's recall@5 is below this")
    args = ap.parse_args()

    s = get_settings()
    llm = None if args.retrieval_only else get_llm(s)
    s = s.model_copy(update={"caption_images": not args.retrieval_only})
    emb = FastEmbedder(s.embed_model, s.clip_text_model, s.clip_image_model, s.sparse_model)
    store = VectorStore(QdrantClient(":memory:"), "eval", emb)
    with tempfile.TemporaryDirectory() as tmp:
        s = s.model_copy(update={"image_dir": f"{tmp}/images"})
        indexer = Indexer(s, store, llm)
        for path in build_corpus(f"{tmp}/corpus"):
            print(indexer.index_file(path))
        configs = args.configs.split(",")
        results = run_ablations(s, store, llm, CrossEncoderReranker(s.rerank_model), load_golden(args.golden),
                                configs, generate=not args.retrieval_only)
    print(f"\n{to_markdown(results)}\n\nSaved to {save(results, args.out)}")
    last = results[configs[-1]]["summary"]["recall@5"]
    if args.min_recall is not None and last < args.min_recall:
        print(f"FAIL: recall@5 {last:.3f} < {args.min_recall}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
