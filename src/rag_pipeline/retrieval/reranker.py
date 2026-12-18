"""FlashRank ONNX cross-encoder reranker."""

from flashrank import Ranker, RerankRequest
from rag_pipeline.utils.logging import get_logger
from rag_pipeline.utils.schemas import RetrievedContext

logger = get_logger(__name__)


class Reranker:
    """Reranks retrieved contexts using a cached FlashRank ONNX cross-encoder."""

    def __init__(self, model_name: str = "ms-marco-MiniLM-L-12-v2") -> None:
        self.model_name = model_name
        try:
            self._ranker = Ranker(model_name=model_name)
        except Exception as exc:
            logger.warning(
                "FlashRank Ranker init failed (%s); reranking disabled (using RRF order).",
                exc,
            )
            self._ranker = None

    def rerank(
        self, query: str, contexts: list[RetrievedContext], top_n: int = 5
    ) -> list[RetrievedContext]:
        """Rerank contexts against query and return the top_n results."""
        if not contexts:
            return []
        if self._ranker is None:
            return contexts[:top_n]

        passages = [
            {"id": i, "text": ctx.chunk.content} for i, ctx in enumerate(contexts)
        ]
        request = RerankRequest(query=query, passages=passages)
        try:
            ranked = self._ranker.rerank(request)
        except Exception as exc:
            logger.warning(
                "FlashRank rerank failed (%s); falling back to RRF order.", exc
            )
            return contexts[:top_n]

        reranked_contexts: list[RetrievedContext] = []
        for item in ranked[:top_n]:
            idx = int(item["id"])
            reranked_contexts.append(
                contexts[idx].model_copy(update={"score": float(item["score"])})
            )
        return reranked_contexts
