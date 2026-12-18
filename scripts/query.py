"""CLI entrypoint for querying the RAG pipeline."""

import argparse
import time
from rag_pipeline.generation.generator import AnswerGenerator
from rag_pipeline.retrieval.hybrid import HybridRetriever
from rag_pipeline.retrieval.query_transform import detect_domain
from rag_pipeline.retrieval.reranker import Reranker
from rag_pipeline.retrieval.sparse import SparseRetriever
from rag_pipeline.utils.config import load_config
from rag_pipeline.utils.logging import get_logger, log_query_telemetry

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the RAG pipeline.")
    parser.add_argument("--question", required=True, help="Question to ask.")
    parser.add_argument(
        "--domain",
        default=None,
        help="Optional domain override (auto-detected if omitted).",
    )
    parser.add_argument(
        "--retrieval-config",
        default="configs/retrieval.yaml",
        help="Path to retrieval config.",
    )
    parser.add_argument(
        "--models-config",
        default="configs/models.yaml",
        help="Path to models config.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run local BM25 + FlashRank retrieval only (no OpenAI/Qdrant/Gemini API calls).",
    )
    args = parser.parse_args()

    retrieval_cfg = load_config(args.retrieval_config)
    models_cfg = load_config(args.models_config)

    routed_domain = args.domain if args.domain is not None else detect_domain(args.question)
    logger.info("Active domain filter: %s", routed_domain or "GLOBAL (none)")

    if args.offline:
        sparse = SparseRetriever(chunks_dir="data/chunks")
        reranker = Reranker(
            model_name=retrieval_cfg.get("reranker", {}).get("model", "ms-marco-MiniLM-L-12-v2")
        )
        generator = AnswerGenerator.from_config(models_cfg)
        top_k = int(retrieval_cfg.get("retrieval", {}).get("top_k", 20))
        top_n = int(retrieval_cfg.get("reranker", {}).get("top_n", 5))
        candidates = sparse.retrieve(args.question, top_k=top_k, domain=routed_domain)
        contexts = reranker.rerank(args.question, candidates, top_n=top_n)
        result = generator.generate(args.question, contexts)
        print("\n=== Answer ===")
        print(result.answer)
        print("\n=== Sources ===")
        for ctx in result.contexts:
            print(
                f"- [{ctx.chunk.chunk_id}] (score={ctx.score:.4f}, "
                f"domain={ctx.chunk.metadata.get('domain', '')})"
            )
        return

    retriever = HybridRetriever.from_config(retrieval_cfg, models_cfg)
    generator = AnswerGenerator.from_config(models_cfg)

    start = time.perf_counter()
    contexts = retriever.retrieve(args.question, domain=args.domain)
    result = generator.generate(args.question, contexts)
    latency_ms = (time.perf_counter() - start) * 1000.0

    log_query_telemetry(
        query=args.question,
        routed_domain=routed_domain,
        latency_ms=latency_ms,
        contexts=result.contexts,
        answer=result.answer,
        model=result.metadata.get("model", ""),
    )

    print("\n=== Answer ===")
    print(result.answer)
    print("\n=== Sources ===")
    for ctx in result.contexts:
        print(
            f"- [{ctx.chunk.chunk_id}] (score={ctx.score:.4f}, "
            f"domain={ctx.chunk.metadata.get('domain', '')})"
        )


if __name__ == "__main__":
    main()
