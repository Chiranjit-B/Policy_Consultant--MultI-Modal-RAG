"""Sparse keyword / BM25 retriever with per-domain partitions and Qdrant fallback."""

import os
import re
from collections import defaultdict
from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from rag_pipeline.ingestion.indexer import load_chunks_from_jsonl
from rag_pipeline.utils.logging import get_logger
from rag_pipeline.utils.schemas import Chunk, RetrievedContext

logger = get_logger(__name__)


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization for BM25 indexing and querying."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _load_chunks_from_qdrant(collection_name: str) -> list[Chunk]:
    """Scroll all stored chunks from Qdrant when local JSONL files are absent."""
    load_dotenv()
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_key = os.getenv("QDRANT_API_KEY")
    if not qdrant_url or not qdrant_key:
        raise ValueError(
            "Local data/chunks/*.jsonl not found and QDRANT_URL/QDRANT_API_KEY are missing."
        )

    client = QdrantClient(url=qdrant_url, api_key=qdrant_key, timeout=60)
    chunks: list[Chunk] = []
    next_offset = None

    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=250,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = dict(point.payload or {})
            chunks.append(
                Chunk(
                    chunk_id=str(payload.pop("chunk_id", point.id)),
                    doc_id=str(payload.pop("doc_id", "")),
                    content=str(payload.pop("content", "")),
                    chunk_index=int(payload.pop("chunk_index", 0)),
                    metadata=payload,
                )
            )
        if next_offset is None:
            break

    logger.info("Loaded %d chunks from Qdrant collection '%s'", len(chunks), collection_name)
    return chunks


class SparseRetriever:
    """Retrieves top-k chunks using partitioned per-domain and global BM25Okapi indexes."""

    def __init__(
        self,
        chunks_dir: str | Path = "data/chunks",
        collection_name: str = "rag_multi_corpus",
    ) -> None:
        chunks_path = Path(chunks_dir)
        has_local_jsonl = chunks_path.is_dir() and any(chunks_path.glob("*.jsonl"))
        if has_local_jsonl:
            self.chunks: list[Chunk] = load_chunks_from_jsonl(chunks_path)
        else:
            logger.info(
                "No local JSONL files in %s; loading BM25 corpus from Qdrant...",
                chunks_path,
            )
            self.chunks = _load_chunks_from_qdrant(collection_name)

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
