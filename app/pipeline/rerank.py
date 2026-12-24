def rerank(query: str, results: list[dict], limit: int) -> list[dict]:
    query_terms = set(query.lower().split())
    reranked = []
    for result in results:
        text_terms = set(str(result["text"]).lower().split())
        phrase_bonus = 0.08 if query.lower().strip() in str(result["text"]).lower() else 0.0
        coverage = len(query_terms.intersection(text_terms)) / max(len(query_terms), 1)
        reranked.append({
            **result,
            "score": round(result["score"] + 0.15 * coverage + phrase_bonus, 6),
        })
    reranked.sort(key=lambda item: item["score"], reverse=True)
    return reranked[:limit]