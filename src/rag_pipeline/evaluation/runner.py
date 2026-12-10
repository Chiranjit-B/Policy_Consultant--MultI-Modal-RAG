"""End-to-end evaluation harness for chunk quality, retrieval, and generated outputs."""

import csv
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from rag_pipeline.evaluation.chunk_eval import evaluate_chunks
from rag_pipeline.evaluation.generation_eval import evaluate_answer
from rag_pipeline.evaluation.retrieval_eval import (
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    supporting_fact_hit,
)
from rag_pipeline.ingestion.indexer import load_chunks_from_jsonl
from rag_pipeline.retrieval.hybrid import reciprocal_rank_fusion
from rag_pipeline.utils.logging import get_logger

logger = get_logger(__name__)

_BENCHMARK_REL = Path("bechmark-agentic-references/Dataset categories - queries.csv")
DEFAULT_BENCHMARK_CSV = (
    Path("benchmark") / _BENCHMARK_REL
    if (Path("benchmark") / _BENCHMARK_REL).exists()
    else Path("bechmark") / _BENCHMARK_REL
)


@dataclass
class BenchmarkQuery:
    enterprise: str
    query_type: str
    query: str
    relevant_doc_ids: set[str]
    supporting_texts: list[str]


def load_benchmark_queries(
    csv_path: str | Path = DEFAULT_BENCHMARK_CSV,
    domain_filter: str | None = None,
    limit: int | None = None,
    stratified: bool = True,
) -> list[BenchmarkQuery]:
    """Load benchmark queries and supporting facts from the CSV ground truth."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {path}")

    queries: list[BenchmarkQuery] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            enterprise = (row.get("Enterprise Name") or "").strip()
            if domain_filter and enterprise != domain_filter:
                continue

            raw_facts = row.get("Supporting Facts") or "[]"
            facts = json.loads(raw_facts)
            doc_ids = {Path(item["filename"]).stem for item in facts if item.get("filename")}
            texts = [str(item["text"]) for item in facts if item.get("text")]

            queries.append(
                BenchmarkQuery(
                    enterprise=enterprise,
                    query_type=(row.get("Query Type") or "").strip(),
                    query=(row.get("Query") or "").strip(),
                    relevant_doc_ids=doc_ids,
                    supporting_texts=texts,
                )
            )

    if not limit or limit >= len(queries):
        return queries

    if not stratified or domain_filter is not None:
        return queries[:limit]

    # Round-robin across enterprises so --sample N covers all domains evenly
    by_enterprise: dict[str, list[BenchmarkQuery]] = defaultdict(list)
    for q in queries:
        by_enterprise[q.enterprise].append(q)

    selected: list[BenchmarkQuery] = []
    idx = 0
    while len(selected) < limit:
        added_in_round = False
        for ent in sorted(by_enterprise):
            bucket = by_enterprise[ent]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_in_round = True
                if len(selected) >= limit:
                    break
        if not added_in_round:
            break
        idx += 1
    return selected


def _avg_metric_dicts(records: list[dict[str, float]]) -> dict[str, float]:
    if not records:
        return {}
    keys = records[0].keys()
    return {
        k: round(statistics.mean(r[k] for r in records if k in r), 4)
        for k in keys
    }


class EvaluationRunner:
    """Runs chunk quality, retrieval, and generation benchmarks."""

    def __init__(
        self,
        chunks_dir: str | Path = "data/chunks",
        benchmark_csv: str | Path = DEFAULT_BENCHMARK_CSV,
    ) -> None:
        self.chunks_dir = Path(chunks_dir)
        self.benchmark_csv = Path(benchmark_csv)

    def run_chunk_eval(self, domain_filter: str | None = None) -> dict[str, Any]:
        """Evaluate stored chunks without making any external API calls."""
        chunks = load_chunks_from_jsonl(self.chunks_dir, domain_filter=domain_filter)
        return evaluate_chunks(chunks)

    def run(
        self,
        retriever: Any | None = None,
        generator: Any | None = None,
        domain_filter: str | None = None,
        sample_size: int | None = None,
        k: int = 5,
        use_llm_judge: bool = False,
        judge_model: str = "gemini-3.5-flash-lite",
    ) -> dict[str, Any]:
        """Run chunk evaluation and, if a retriever is provided, retrieval/output eval."""
        report: dict[str, Any] = {
            "chunk_quality": self.run_chunk_eval(domain_filter=domain_filter)
        }
        if retriever is None:
            return report

        queries = load_benchmark_queries(
            self.benchmark_csv,
            domain_filter=domain_filter,
            limit=sample_size,
        )
        logger.info("Evaluating %d benchmark queries (k=%d)", len(queries), k)

        overall_records: list[dict[str, float]] = []
        by_type: dict[str, list[dict[str, float]]] = defaultdict(list)
        by_domain: dict[str, list[dict[str, float]]] = defaultdict(list)
        samples: list[dict[str, Any]] = []

        for item in queries:
            contexts = retriever.retrieve(item.query)
            retrieved_doc_ids = [ctx.chunk.doc_id for ctx in contexts]
            retrieved_texts = [ctx.chunk.content for ctx in contexts[:k]]

            record: dict[str, float] = {
                f"doc_recall@{k}": round(
                    recall_at_k(retrieved_doc_ids, item.relevant_doc_ids, k), 4
                ),
                "mrr": round(
                    mean_reciprocal_rank(retrieved_doc_ids, item.relevant_doc_ids), 4
                ),
                f"ndcg@{k}": round(
                    ndcg_at_k(retrieved_doc_ids, item.relevant_doc_ids, k), 4
                ),
                "fact_hit_rate": round(
                    supporting_fact_hit(retrieved_texts, item.supporting_texts), 4
                ),
            }

            sample_entry: dict[str, Any] = {
                "enterprise": item.enterprise,
                "query_type": item.query_type,
                "query": item.query,
                "retrieved_docs": retrieved_doc_ids[:k],
                "expected_docs": sorted(item.relevant_doc_ids),
            }

            if generator is not None:
                generated = generator.generate(item.query, contexts)
                gen_metrics = evaluate_answer(
                    generated,
                    item.supporting_texts,
                    use_llm_judge=use_llm_judge,
                    judge_model=judge_model,
                )
                record.update(gen_metrics)
                sample_entry["answer"] = generated.answer

            sample_entry["metrics"] = record
            samples.append(sample_entry)
            overall_records.append(record)
            by_type[item.query_type].append(record)
            by_domain[item.enterprise].append(record)

        report["rag_eval"] = {
            "num_queries": len(queries),
            "overall": _avg_metric_dicts(overall_records),
            "by_query_type": {t: _avg_metric_dicts(recs) for t, recs in sorted(by_type.items())},
            "by_domain": {d: _avg_metric_dicts(recs) for d, recs in sorted(by_domain.items())},
            "samples": samples[:10],
        }
        return report

    def run_rrf_sweep(
        self,
        retriever: Any,
        weight_pairs: list[tuple[float, float]] | None = None,
        top_n_values: list[int] | None = None,
        domain_filter: str | None = None,
        sample_size: int | None = 20,
        fetch_k: int = 20,
    ) -> list[dict[str, Any]]:
        """Sweep RRF (dense_weight, sparse_weight) and reranker top_n without re-querying."""
        pairs = weight_pairs or [(1.0, 0.0), (0.8, 0.2), (0.65, 0.35), (0.5, 0.5), (0.0, 1.0)]
        top_ns = top_n_values or [3, 5]
        queries = load_benchmark_queries(
            self.benchmark_csv,
            domain_filter=domain_filter,
            limit=sample_size,
        )

        # Fetch dense and sparse candidates once per query
        cached = []
        for item in queries:
            from rag_pipeline.retrieval.query_transform import detect_domain

            active_domain = detect_domain(item.query)
            dense_res = retriever.dense_retriever.retrieve(
                item.query, top_k=fetch_k, domain=active_domain
            )
            sparse_res = retriever.sparse_retriever.retrieve(
                item.query, top_k=fetch_k, domain=active_domain
            )
            cached.append((item, dense_res, sparse_res))

        sweep_results: list[dict[str, Any]] = []
        for dw, sw in pairs:
            for top_n in top_ns:
                records: list[dict[str, float]] = []
                for item, dense_res, sparse_res in cached:
                    fused = reciprocal_rank_fusion(
                        [dense_res, sparse_res],
                        k=retriever.rrf_k,
                        top_k=fetch_k,
                        weights=[dw, sw],
                    )
                    final = (
                        retriever.reranker.rerank(item.query, fused, top_n=top_n)
                        if retriever.rerank_enabled and retriever.reranker is not None
                        else fused[:top_n]
                    )
                    doc_ids = [c.chunk.doc_id for c in final]
                    texts = [c.chunk.content for c in final]
                    records.append(
                        {
                            f"doc_recall@{top_n}": round(
                                recall_at_k(doc_ids, item.relevant_doc_ids, top_n), 4
                            ),
                            "mrr": round(
                                mean_reciprocal_rank(doc_ids, item.relevant_doc_ids), 4
                            ),
                            f"ndcg@{top_n}": round(
                                ndcg_at_k(doc_ids, item.relevant_doc_ids, top_n), 4
                            ),
                            "fact_hit_rate": round(
                                supporting_fact_hit(texts, item.supporting_texts), 4
                            ),
                        }
                    )
                sweep_results.append(
                    {
                        "dense_weight": dw,
                        "sparse_weight": sw,
                        "top_n": top_n,
                        "metrics": _avg_metric_dicts(records),
                    }
                )
        return sweep_results
