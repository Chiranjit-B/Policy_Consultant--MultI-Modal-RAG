"""Tests for dense, sparse, weighted RRF, FlashRank reranker, and hybrid orchestration."""

from pathlib import Path
from unittest.mock import MagicMock, patch
from rag_pipeline.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from rag_pipeline.retrieval.query_transform import SemanticDomainRouter, detect_domain
from rag_pipeline.retrieval.reranker import Reranker
from rag_pipeline.retrieval.sparse import SparseRetriever
from rag_pipeline.utils.schemas import Chunk, RetrievedContext


def _make_ctx(chunk_id: str, score: float, domain: str = "ZX Bank") -> RetrievedContext:
    return RetrievedContext(
        chunk=Chunk(
            chunk_id=chunk_id,
            doc_id="d1",
            content=f"[Domain: {domain} | Document: d1] {chunk_id}",
            chunk_index=0,
            metadata={"domain": domain},
        ),
        score=score,
    )


def test_reciprocal_rank_fusion_ranks_overlap_highest() -> None:
    dense = [_make_ctx("c1", 0.9), _make_ctx("c2", 0.8)]
    sparse = [_make_ctx("c2", 5.0), _make_ctx("c3", 4.0)]

    fused = reciprocal_rank_fusion([dense, sparse], top_k=3)
    assert fused[0].chunk.chunk_id == "c2"
    assert fused[0].retriever_type == "hybrid"


def test_weighted_rrf_prioritizes_higher_weighted_retriever() -> None:
    dense = [_make_ctx("dense_top", 0.95)]
    sparse = [_make_ctx("sparse_top", 12.0)]

    fused = reciprocal_rank_fusion(
        [dense, sparse], k=60, top_k=2, weights=[0.65, 0.35]
    )
    assert [item.chunk.chunk_id for item in fused] == ["dense_top", "sparse_top"]
    assert fused[0].score > fused[1].score


def test_sparse_retriever_bm25_and_domain_filter(tmp_path: Path) -> None:
    chunks = [
        Chunk(
            chunk_id="zx::chunk_0",
            doc_id="wire",
            content="[Domain: ZX Bank | Document: wire] Daily wire transfer limit is 50000.",
            chunk_index=0,
            metadata={"domain": "ZX Bank"},
        ),
        Chunk(
            chunk_id="cw::chunk_0",
            doc_id="sla",
            content="[Domain: CloudWay-24 | Document: sla] Cloud uptime SLA is 99.99 percent.",
            chunk_index=0,
            metadata={"domain": "CloudWay-24"},
        ),
    ]
    jsonl_path = tmp_path / "sample.jsonl"
    jsonl_path.write_text(
        "\n".join(c.model_dump_json() for c in chunks), encoding="utf-8"
    )

    retriever = SparseRetriever(chunks_dir=tmp_path)
    results = retriever.retrieve("wire transfer limit", top_k=5)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "zx::chunk_0"
    assert results[0].retriever_type == "sparse"

    filtered = retriever.retrieve("limit uptime", top_k=5, domain="CloudWay-24")
    assert len(filtered) == 1
    assert filtered[0].chunk.chunk_id == "cw::chunk_0"

    assert retriever.retrieve("limit", top_k=5, domain="Unknown Domain") == []


@patch("rag_pipeline.retrieval.sparse.QdrantClient")
def test_sparse_retriever_falls_back_to_qdrant_when_local_missing(
    mock_qdrant_cls: MagicMock, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("QDRANT_URL", "https://example.qdrant.io")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")

    mock_point = MagicMock()
    mock_point.id = "pt-1"
    mock_point.payload = {
        "chunk_id": "wire::pdf::chunk_0",
        "doc_id": "wire",
        "chunk_index": 0,
        "content": "[Domain: ZX Bank] Daily NEFT limit is 10,00,000.",
        "domain": "ZX Bank",
    }
    mock_client = MagicMock()
    mock_client.scroll.return_value = ([mock_point], None)
    mock_qdrant_cls.return_value = mock_client

    retriever = SparseRetriever(chunks_dir=tmp_path / "nonexistent")
    results = retriever.retrieve("NEFT limit", top_k=5, domain="ZX Bank")
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "wire::pdf::chunk_0"


def test_detect_domain_conservative_routing() -> None:
    assert detect_domain("What is ZX Bank's daily wire limit?") == "ZX Bank"
    assert detect_domain("How does CloudWay-24 handle backups?") == "CloudWay-24"
    assert detect_domain("How do I redeem SkyPoints?") == "CloudWay-24"
    assert detect_domain("Does Velvere One support fast charging?") == "Velvera Technologies"
    assert detect_domain("What is the MFA policy?") is None
    assert detect_domain("Compare ZX Bank and Aventro Motors policies") is None


def test_semantic_domain_router() -> None:
    def fake_embed(text: str) -> list[float]:
        t = text.lower()
        if "banking" in t or "wire" in t or "zx bank" in t:
            return [1.0, 0.0]
        if "cloud" in t or "saas" in t:
            return [0.0, 1.0]
        return [0.5, 0.5]

    router = SemanticDomainRouter(embed_fn=fake_embed, threshold=0.8, margin=0.2)
    assert router.route("What is the wire transfer limit?") == "ZX Bank"
    assert router.route("Tell me something general") is None


@patch("rag_pipeline.retrieval.reranker.Ranker")
def test_reranker_empty_input_and_score_ordering(mock_ranker_cls: MagicMock) -> None:
    mock_ranker = MagicMock()
    mock_ranker.rerank.return_value = [
        {"id": 1, "score": 0.92},
        {"id": 0, "score": 0.41},
    ]
    mock_ranker_cls.return_value = mock_ranker

    reranker = Reranker(model_name="ms-marco-MiniLM-L-12-v2")
    assert reranker.rerank("any query", [], top_n=5) == []

    contexts = [_make_ctx("c0", 0.5), _make_ctx("c1", 0.4)]
    reranked = reranker.rerank("wire limit", contexts, top_n=5)
    assert [c.chunk.chunk_id for c in reranked] == ["c1", "c0"]
    assert reranked[0].score == 0.92
    assert reranked[1].score == 0.41


def test_hybrid_retriever_orchestrates_dense_sparse_and_reranker() -> None:
    mock_dense = MagicMock()
    mock_sparse = MagicMock()
    mock_reranker = MagicMock()

    c1 = _make_ctx("c1", 0.9)
    c2 = _make_ctx("c2", 0.8)
    mock_dense.retrieve.return_value = [c1]
    mock_sparse.retrieve.return_value = [c2]
    mock_reranker.rerank.return_value = [c2.model_copy(update={"score": 0.99})]

    hybrid = HybridRetriever(
        dense_retriever=mock_dense,
        sparse_retriever=mock_sparse,
        reranker=mock_reranker,
        dense_weight=0.65,
        sparse_weight=0.35,
        rrf_k=60,
        top_k=10,
        rerank_enabled=True,
        rerank_top_n=5,
    )

    results = hybrid.retrieve("test query", domain="ZX Bank")
    mock_dense.retrieve.assert_called_once_with("test query", top_k=10, domain="ZX Bank")
    mock_sparse.retrieve.assert_called_once_with("test query", top_k=10, domain="ZX Bank")
    mock_reranker.rerank.assert_called_once()
    assert len(results) == 1
    assert results[0].chunk.chunk_id == "c2"


def test_hybrid_retriever_auto_routes_domain_from_query() -> None:
    mock_dense = MagicMock()
    mock_sparse = MagicMock()
    c1 = _make_ctx("c1", 0.9)
    mock_dense.retrieve.return_value = [c1]
    mock_sparse.retrieve.return_value = []

    hybrid = HybridRetriever(
        dense_retriever=mock_dense,
        sparse_retriever=mock_sparse,
        reranker=None,
        rerank_enabled=False,
    )

    hybrid.retrieve("What is ZX Bank's wire limit?")
    mock_dense.retrieve.assert_called_with(
        "What is ZX Bank's wire limit?", top_k=10, domain="ZX Bank"
    )
    mock_sparse.retrieve.assert_called_with(
        "What is ZX Bank's wire limit?", top_k=10, domain="ZX Bank"
    )

    hybrid.retrieve("What is the general MFA policy?")
    mock_dense.retrieve.assert_called_with(
        "What is the general MFA policy?", top_k=10, domain=None
    )
