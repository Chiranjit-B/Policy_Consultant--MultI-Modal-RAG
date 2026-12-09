"""Sparse keyword / BM25 retriever with per-domain partitions."""

import re
from collections import defaultdict
from pathlib import Path
from rank_bm25 import BM25Okapi
from rag_pipeline.ingestion.indexer import load_chunks_from_jsonl
from rag_pipeline.utils.schemas import Chunk, RetrievedContext


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization for BM25 indexing and querying."""
    return re.findall(r"[a-z0-9]+", text.lower())


class SparseRetriever:
    """Retrieves top-k chunks using partitioned per-domain and global BM25Okapi indexes."""

    def __init__(self, chunks_dir: str | Path = "data/chunks") -> None:
        self.chunks: list[Chunk] = load_chunks_from_jsonl(chunks_dir)
        global_tokens = [_tokenize(chunk.content) for chunk in self.chunks]
        self._global_bm25 = BM25Okapi(global_tokens) if global_tokens else None

        grouped: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in self.chunks:
            domain = str(chunk.metadata.get("domain", ""))
            if domain:
                grouped[domain].append(chunk)

        self._domain_indexes: dict[str, tuple[list[Chunk], BM25Okapi]] = {
            domain: (dom_chunks, BM25Okapi([_tokenize(c.content) for c in dom_chunks]))
            for domain, dom_chunks in grouped.items()
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        domain: str | None = None,
    ) -> list[RetrievedContext]:
        """Search the domain BM25 partition (if domain is set) or global BM25 index."""
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        if domain is not None:
            partition = self._domain_indexes.get(domain)
            if partition is None:
                return []
            target_chunks, bm25 = partition
        else:
            if not self.chunks or self._global_bm25 is None:
                return []
            target_chunks, bm25 = self.chunks, self._global_bm25

        scores = bm25.get_scores(query_tokens)
        top_indices = sorted(
            range(len(target_chunks)),
            key=lambda idx: scores[idx],
            reverse=True,
        )[:top_k]

        return [
            RetrievedContext(
                chunk=target_chunks[idx],
                score=float(scores[idx]),
                retriever_type="sparse",
            )
            for idx in top_indices
        ]
