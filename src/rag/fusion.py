def reciprocal_rank_fusion(result_lists: list[list[dict]], k: int = 60, key: str = "id") -> list[dict]:
    """Merge ranked lists by RRF: score = sum(1 / (k + rank)). Robust to incomparable score scales."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            scores[item[key]] = scores.get(item[key], 0.0) + 1.0 / (k + rank)
            items.setdefault(item[key], item)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [{**items[i], "rrf_score": scores[i]} for i in ordered]
