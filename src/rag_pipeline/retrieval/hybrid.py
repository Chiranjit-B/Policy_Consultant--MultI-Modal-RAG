"""Hybrid retrieval combining dense and sparse search via weighted RRF + reranking."""

from typing import Any
from rag_pipeline.retrieval.dense import DenseRetriever
from rag_pipeline.retrieval.query_transform import detect_domain, rewrite_query
from rag_pipeline.retrieval.reranker import Reranker
from rag_pipeline.retrieval.sparse import SparseRetriever
from rag_pipeline.utils.schemas import RetrievedContext


def reciprocal_rank_fusion(
    result_lists: list[list[RetrievedContext]],
    k: int = 60,
    top_k: int = 10,
    weights: list[float] | None = None,
) -> list[RetrievedContext]:
    """Fuse multiple ranked context lists using weighted Reciprocal Rank Fusion (RRF)."""
    active_weights = weights if weights is not None else [1.0] * len(result_lists)
    if len(active_weights) != len(result_lists):
        raise ValueError("weights length must match result_lists length")

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, RetrievedContext] = {}

    for weight, results in zip(active_weights, result_lists):
        for rank, item in enumerate(results, start=1):
            cid = item.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
            if cid not in chunks_by_id:
                chunks_by_id[cid] = item

    sorted_ids = sorted(scores, key=scores.__getitem__, reverse=True)[:top_k]
    return [
        chunks_by_id[cid].model_copy(
            update={"score": scores[cid], "retriever_type": "hybrid"}
        )
        for cid in sorted_ids
    ]


class HybridRetriever:
    """Orchestrates dense + sparse retrieval, weighted RRF fusion, and reranking."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        reranker: Reranker | None = None,
        dense_weight: float = 0.65,
        sparse_weight: float = 0.35,
        rrf_k: int = 60,
        top_k: int = 10,
        rerank_enabled: bool = True,
        rerank_top_n: int = 5,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.reranker = reranker
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.rrf_k = rrf_k
        self.top_k = top_k
        self.rerank_enabled = rerank_enabled
        self.rerank_top_n = rerank_top_n

    @classmethod
    def from_config(
        cls,
        retrieval_cfg: dict[str, Any],
        models_cfg: dict[str, Any],
        chunks_dir: str = "data/chunks",
    ) -> "HybridRetriever":
        """Build a HybridRetriever from retrieval.yaml and models.yaml dicts."""
        ret = retrieval_cfg.get("retrieval", {})
        rerank_cfg = retrieval_cfg.get("reranker", {})
        emb_cfg = models_cfg.get("embedding", {})
        vs_cfg = models_cfg.get("vector_store", {})

        collection_name = vs_cfg.get("collection_name", "rag_multi_corpus")
        dense = DenseRetriever(
            collection_name=collection_name,
            embedding_model=emb_cfg.get("model", "text-embedding-3-small"),
        )
        sparse = SparseRetriever(
            chunks_dir=chunks_dir,
            collection_name=collection_name,
        )
        rerank_enabled = bool(rerank_cfg.get("enabled", True))
        reranker = (
            Reranker(model_name=rerank_cfg.get("model", "ms-marco-MiniLM-L-12-v2"))
            if rerank_enabled
            else None
        )

        return cls(
            dense_retriever=dense,
            sparse_retriever=sparse,
            reranker=reranker,
            dense_weight=float(ret.get("dense_weight", 0.65)),
            sparse_weight=float(ret.get("sparse_weight", 0.35)),
            rrf_k=int(ret.get("rrf_k", 60)),
            top_k=int(ret.get("top_k", 10)),
            rerank_enabled=rerank_enabled,
            rerank_top_n=int(rerank_cfg.get("top_n", 5)),
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        domain: str | None = None,
    ) -> list[RetrievedContext]:
        """Route domain conservatively, run dense + sparse, fuse via weighted RRF, and rerank."""
        normalized_query = rewrite_query(query)
        active_domain = domain if domain is not None else detect_domain(normalized_query)

        k = top_k if top_k is not None else self.top_k
        dense_results = self.dense_retriever.retrieve(
            normalized_query, top_k=k, domain=active_domain
        )
        sparse_results = self.sparse_retriever.retrieve(
            normalized_query, top_k=k, domain=active_domain
        )

        fused = reciprocal_rank_fusion(
            [dense_results, sparse_results],
            k=self.rrf_k,
            top_k=k,
            weights=[self.dense_weight, self.sparse_weight],
        )

        if self.rerank_enabled and self.reranker is not None:
            return self.reranker.rerank(normalized_query, fused, top_n=self.rerank_top_n)
        return fused
