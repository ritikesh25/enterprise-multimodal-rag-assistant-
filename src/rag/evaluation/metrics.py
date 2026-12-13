"""Retrieval metrics against labelled relevant (source, page[, modality]) targets."""
import math


def is_relevant(hit: dict, targets: list[dict]) -> bool:
    return any(hit.get("source") == t["source"] and hit.get("page") == t["page"]
               and ("modality" not in t or hit.get("modality") == t["modality"]) for t in targets)


def recall_at_k(hits: list[dict], targets: list[dict], k: int) -> float:
    """Fraction of targets covered by at least one of the top-k hits."""
    top = hits[:k]
    return sum(any(is_relevant(h, [t]) for h in top) for t in targets) / len(targets)


def hit_rate_at_k(hits: list[dict], targets: list[dict], k: int) -> float:
    return float(any(is_relevant(h, targets) for h in hits[:k]))


def mrr(hits: list[dict], targets: list[dict]) -> float:
    for rank, h in enumerate(hits, start=1):
        if is_relevant(h, targets):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(hits: list[dict], targets: list[dict], k: int) -> float:
    # each target counts once (several chunks can come from the same relevant page)
    remaining, gains = list(targets), []
    for h in hits[:k]:
        match = next((t for t in remaining if is_relevant(h, [t])), None)
        gains.append(1.0 if match else 0.0)
        if match:
            remaining.remove(match)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(targets), k)))
    return dcg / ideal if ideal else 0.0
