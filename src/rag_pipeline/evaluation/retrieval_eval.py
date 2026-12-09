"""Retrieval evaluation metrics: Recall@K, MRR, NDCG@K, and fact hit rate."""

import math


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute Recall@K for a single query."""
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def mean_reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Compute Reciprocal Rank for a single query."""
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute binary NDCG@K for a single query."""
    if not relevant_ids or k <= 0:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant_ids and doc_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(doc_id)

    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def supporting_fact_hit(retrieved_texts: list[str], supporting_texts: list[str]) -> float:
    """Return fraction of supporting facts whose key tokens appear in retrieved chunks."""
    if not supporting_texts:
        return 0.0
    combined = " ".join(retrieved_texts).lower()
    hits = 0
    for fact in supporting_texts:
        words = [w for w in fact.lower().split() if len(w) > 3]
        if not words:
            continue
        matched = sum(1 for w in words if w in combined)
        if matched / len(words) >= 0.6:
            hits += 1
    return hits / len(supporting_texts)
