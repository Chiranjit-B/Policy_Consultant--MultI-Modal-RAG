"""Compare OpenAI vs Gemini answers & eval scores over the same retrieved chunks."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI
from rag_pipeline.evaluation.generation_eval import evaluate_answer
from rag_pipeline.evaluation.runner import DEFAULT_BENCHMARK_CSV, load_benchmark_queries
from rag_pipeline.generation.context_builder import build_context_text
from rag_pipeline.generation.generator import AnswerGenerator
from rag_pipeline.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from rag_pipeline.retrieval.hybrid import HybridRetriever
from rag_pipeline.utils.config import load_config
from rag_pipeline.utils.logging import get_logger
from rag_pipeline.utils.schemas import GeneratedAnswer, RetrievedContext

logger = get_logger(__name__)


def _generate_openai(
    client: OpenAI,
    model: str,
    question: str,
    contexts: list[RetrievedContext],
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> tuple[GeneratedAnswer, float]:
    context_text = build_context_text(contexts)
    user_prompt = build_user_prompt(question, context_text)
    start = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    ans = GeneratedAnswer(
        question=question,
        answer=resp.choices[0].message.content or "",
        contexts=contexts,
        metadata={"model": model},
    )
    return ans, round(latency_ms, 2)


def _avg_dicts(items: list[dict[str, float]]) -> dict[str, float]:
    if not items:
        return {}
    keys = items[0].keys()
    return {k: round(statistics.mean(d[k] for d in items if k in d), 4) for k in keys}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare OpenAI vs Gemini on the exact same retrieved chunks."
    )
    parser.add_argument("--sample", type=int, default=15, help="Number of benchmark questions.")
    parser.add_argument("--openai-model", default="gpt-4o-mini", help="OpenAI model name.")
    parser.add_argument("--gemini-model", default="gemini-3.5-flash-lite", help="Gemini model name.")
    parser.add_argument("--judge", action="store_true", help="Enable LLM-as-a-judge scoring.")
    parser.add_argument(
        "--output",
        default="data/eval_reports/model_comparison.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()

    load_dotenv()
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        raise ValueError("OPENAI_API_KEY is missing in .env")

    retrieval_cfg = load_config("configs/retrieval.yaml")
    models_cfg = load_config("configs/models.yaml")

    retriever = HybridRetriever.from_config(retrieval_cfg, models_cfg)
    openai_client = OpenAI(api_key=openai_key)
    gemini_gen = AnswerGenerator(model=args.gemini_model)

    queries = load_benchmark_queries(
        DEFAULT_BENCHMARK_CSV, limit=args.sample, stratified=True
    )
    logger.info("Comparing %s vs %s on %d questions", args.openai_model, args.gemini_model, len(queries))

    per_question: list[dict[str, Any]] = []
    openai_metric_rows: list[dict[str, float]] = []
    gemini_metric_rows: list[dict[str, float]] = []

    for idx, item in enumerate(queries, start=1):
        logger.info("[%d/%d] %s | %s", idx, len(queries), item.enterprise, item.query)
        contexts = retriever.retrieve(item.query)

        o_ans, o_ms = _generate_openai(
            openai_client, args.openai_model, item.query, contexts
        )
        o_metrics = evaluate_answer(
            o_ans,
            item.supporting_texts,
            use_llm_judge=args.judge,
            judge_model=args.gemini_model,
        )
        o_metrics["latency_ms"] = o_ms

        g_start = time.perf_counter()
        g_ans = gemini_gen.generate(item.query, contexts)
        g_ms = round((time.perf_counter() - g_start) * 1000.0, 2)
        g_metrics = evaluate_answer(
            g_ans,
            item.supporting_texts,
            use_llm_judge=args.judge,
            judge_model=args.gemini_model,
        )
        g_metrics["latency_ms"] = g_ms

        openai_metric_rows.append(o_metrics)
        gemini_metric_rows.append(g_metrics)

        per_question.append(
            {
                "index": idx,
                "enterprise": item.enterprise,
                "query_type": item.query_type,
                "query": item.query,
                "retrieved_chunks": [
                    {
                        "chunk_id": c.chunk.chunk_id,
                        "score": round(float(c.score), 4),
                    }
                    for c in contexts
                ],
                "openai": {
                    "model": args.openai_model,
                    "answer": o_ans.answer,
                    "metrics": o_metrics,
                },
                "gemini": {
                    "model": args.gemini_model,
                    "answer": g_ans.answer,
                    "metrics": g_metrics,
                },
            }
        )

    report = {
        "num_questions": len(queries),
        "openai_model": args.openai_model,
        "gemini_model": args.gemini_model,
        "averages": {
            "openai": _avg_dicts(openai_metric_rows),
            "gemini": _avg_dicts(gemini_metric_rows),
        },
        "per_question": per_question,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved comparison report to %s", out_path)
    print(json.dumps({"num_questions": len(queries), "averages": report["averages"]}, indent=2))


if __name__ == "__main__":
    main()
