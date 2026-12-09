"""Chunk quality metrics over data/chunks/*.jsonl."""

import statistics
from collections import Counter
from typing import Any
from rag_pipeline.utils.schemas import Chunk


def _percentile(sorted_vals: list[int], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(int(round((pct / 100.0) * (len(sorted_vals) - 1))), len(sorted_vals) - 1)
    return float(sorted_vals[idx])


def evaluate_chunks(
    chunks: list[Chunk],
    min_chars_threshold: int = 100,
    max_chars_threshold: int = 1000,
) -> dict[str, Any]:
    """Compute structural, size, enrichment, and deduplication metrics on chunks."""
    if not chunks:
        return {"total_chunks": 0}

    lengths = sorted(len(c.content) for c in chunks)
    domain_counts = Counter(str(c.metadata.get("domain", "unknown")) for c in chunks)

    tiny_count = sum(1 for n in lengths if n < min_chars_threshold)
    oversized_count = sum(1 for n in lengths if n > max_chars_threshold)
    enriched_count = sum(
        1 for c in chunks if c.content.lstrip().startswith("[Domain:")
    )
    sectioned_count = sum(
        1 for c in chunks if bool(c.metadata.get("section_path"))
    )

    normalized_texts = [" ".join(c.content.split()) for c in chunks]
    unique_count = len(set(normalized_texts))
    duplicate_count = len(chunks) - unique_count

    total = len(chunks)
    return {
        "total_chunks": total,
        "chunks_by_domain": dict(sorted(domain_counts.items())),
        "char_length": {
            "min": lengths[0],
            "max": lengths[-1],
            "mean": round(statistics.mean(lengths), 2),
            "median": round(statistics.median(lengths), 2),
            "p95": _percentile(lengths, 95),
        },
        "tiny_chunk_rate": round(tiny_count / total, 4),
        "oversized_chunk_rate": round(oversized_count / total, 4),
        "contextual_enrichment_rate": round(enriched_count / total, 4),
        "section_header_coverage": round(sectioned_count / total, 4),
        "duplicate_chunk_rate": round(duplicate_count / total, 4),
    }
