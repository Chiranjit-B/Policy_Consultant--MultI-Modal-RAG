"""FlashRank ONNX cross-encoder reranker."""

from flashrank import Ranker, RerankRequest
from rag_pipeline.utils.schemas import RetrievedContext


class Reranker:
    """Reranks retrieved contexts using a cached FlashRank ONNX cross-encoder."""

    def __init__(self, model_name: str = "ms-marco-MiniLM-L-12-v2") -> None:
        self.model_name = model_name
        self._ranker = Ranker(model_name=model_name)

    def rerank(
        self, query: str, contexts: list[RetrievedContext], top_n: int = 5
    ) -> list[RetrievedContext]:
        """Rerank contexts against query and return the top_n results."""
        if not contexts:
            return []

        passages = [
            {"id": i, "text": ctx.chunk.content} for i, ctx in enumerate(contexts)
        ]
        request = RerankRequest(query=query, passages=passages)
        ranked = self._ranker.rerank(request)

        reranked_contexts: list[RetrievedContext] = []
        for item in ranked[:top_n]:
            idx = int(item["id"])
            reranked_contexts.append(
                contexts[idx].model_copy(update={"score": float(item["score"])})
            )
        return reranked_contexts
