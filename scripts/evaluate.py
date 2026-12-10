"""CLI entrypoint for evaluating chunk quality, retrieval, and generated outputs."""

import argparse
import json
from pathlib import Path
from rag_pipeline.evaluation.runner import DEFAULT_BENCHMARK_CSV, EvaluationRunner
from rag_pipeline.generation.generator import AnswerGenerator
from rag_pipeline.retrieval.hybrid import HybridRetriever
from rag_pipeline.utils.config import load_config
from rag_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation harness.")
    parser.add_argument("--chunks-dir", default="data/chunks", help="Chunks directory.")
    parser.add_argument(
        "--benchmark-csv",
        default=str(DEFAULT_BENCHMARK_CSV),
        help="Path to benchmark queries CSV.",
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
    parser.add_argument("--domain", default=None, help="Optional single domain filter.")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Evaluate only the first N benchmark queries.",
    )
    parser.add_argument(
        "--chunks-only",
        action="store_true",
        help="Only evaluate chunk quality metrics (no OpenAI/Qdrant calls).",
    )
    parser.add_argument(
        "--eval-generation",
        action="store_true",
        help="Also generate answers and score citations/fact recall.",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Enable LLM-as-a-judge scoring (requires --eval-generation).",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Sweep RRF weights and reranker top_n using cached dense/sparse results.",
    )
    parser.add_argument(
        "--output",
        default="data/eval_reports/eval_report.json",
        help="Path to save JSON evaluation report.",
    )
    args = parser.parse_args()

    runner = EvaluationRunner(
        chunks_dir=args.chunks_dir,
        benchmark_csv=args.benchmark_csv,
    )

    retriever = None
    generator = None
    k = 5
    judge_model = "gemini-3.5-flash-lite"

    if not args.chunks_only:
        retrieval_cfg = load_config(args.retrieval_config)
        models_cfg = load_config(args.models_config)
        k = int(retrieval_cfg.get("reranker", {}).get("top_n", 5))
        judge_model = str(models_cfg.get("llm", {}).get("model", judge_model))
        retriever = HybridRetriever.from_config(
            retrieval_cfg, models_cfg, chunks_dir=args.chunks_dir
        )
        if args.eval_generation:
            generator = AnswerGenerator.from_config(models_cfg)

    report = runner.run(
        retriever=retriever,
        generator=generator,
        domain_filter=args.domain,
        sample_size=args.sample,
        k=k,
        use_llm_judge=args.judge,
        judge_model=judge_model,
    )
    if args.sweep and retriever is not None:
        report["rrf_sweep"] = runner.run_rrf_sweep(
            retriever=retriever,
            domain_filter=args.domain,
            sample_size=args.sample or 20,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved evaluation report to %s", out_path)
    print(json.dumps({k: v for k, v in report.items() if k != "rag_eval"}, indent=2))
    if "rag_eval" in report:
        summary = {k: v for k, v in report["rag_eval"].items() if k != "samples"}
        print(json.dumps({"rag_eval": summary}, indent=2))


if __name__ == "__main__":
    main()
