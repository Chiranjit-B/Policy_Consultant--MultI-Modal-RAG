"""Tests for chunk quality, retrieval metrics, answer evaluation, and eval runner."""

import json
from pathlib import Path
from unittest.mock import MagicMock
from rag_pipeline.evaluation.chunk_eval import evaluate_chunks
from rag_pipeline.evaluation.generation_eval import evaluate_answer
from rag_pipeline.evaluation.retrieval_eval import (
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    supporting_fact_hit,
)
from rag_pipeline.evaluation.runner import EvaluationRunner, load_benchmark_queries
from rag_pipeline.utils.schemas import Chunk, GeneratedAnswer, RetrievedContext


def test_evaluate_chunks_computes_quality_metrics() -> None:
    chunks = [
        Chunk(
            chunk_id="d1::pdf::chunk_0",
            doc_id="d1",
            content="[Domain: ZX Bank | Document: d1 | Section: Intro]\n\n" + ("x" * 150),
            chunk_index=0,
            metadata={"domain": "ZX Bank", "section_path": "Intro"},
        ),
        Chunk(
            chunk_id="d1::pdf::chunk_1",
            doc_id="d1",
            content="tiny",
            chunk_index=1,
            metadata={"domain": "ZX Bank", "section_path": ""},
        ),
    ]
    metrics = evaluate_chunks(chunks)
    assert metrics["total_chunks"] == 2
    assert metrics["contextual_enrichment_rate"] == 0.5
    assert metrics["section_header_coverage"] == 0.5
    assert metrics["tiny_chunk_rate"] == 0.5
    assert metrics["duplicate_chunk_rate"] == 0.0


def test_retrieval_metrics() -> None:
    retrieved = ["doc_a", "doc_b", "doc_c"]
    relevant = {"doc_b", "doc_d"}

    assert recall_at_k(retrieved, relevant, k=2) == 0.5
    assert mean_reciprocal_rank(retrieved, relevant) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=3) < 1.0
    assert supporting_fact_hit(["Daily wire limit is $50,000."], ["wire limit $50,000"]) == 1.0


def test_evaluate_answer_citations_and_fact_recall() -> None:
    ctx = RetrievedContext(
        chunk=Chunk(
            chunk_id="wire::pdf::chunk_0",
            doc_id="wire",
            content="Daily wire limit is 50000 USD.",
            chunk_index=0,
        ),
        score=0.9,
    )
    ans = GeneratedAnswer(
        question="What is the wire limit?",
        answer="The daily wire limit is 50000 USD [wire::pdf::chunk_0].",
        contexts=[ctx],
    )
    metrics = evaluate_answer(ans, ["Daily wire limit is 50000 USD"])
    assert metrics["has_citation"] == 1.0
    assert metrics["valid_citation_rate"] == 1.0
    assert metrics["fact_token_recall"] == 1.0


def test_evaluation_runner_with_mock_retriever(tmp_path: Path) -> None:
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    chunk = Chunk(
        chunk_id="awards::md::chunk_0",
        doc_id="awards",
        content="[Domain: ZX Bank | Document: awards | Section: 2023]\n\nWon Digital Bank award.",
        chunk_index=0,
        metadata={"domain": "ZX Bank", "section_path": "2023"},
    )
    (chunks_dir / "ZX Bank.jsonl").write_text(chunk.model_dump_json() + "\n", encoding="utf-8")

    csv_path = tmp_path / "queries.csv"
    facts = json.dumps([{"filename": "awards.md", "text": "Won Digital Bank award."}])
    facts_escaped = facts.replace('"', '""')
    csv_path.write_text(
        "Enterprise Name,Query Type,Query,Supporting Facts\n"
        f'ZX Bank,Descriptive,What award did ZX Bank win?,"{facts_escaped}"\n',
        encoding="utf-8",
    )

    loaded = load_benchmark_queries(csv_path)
    assert len(loaded) == 1
    assert loaded[0].relevant_doc_ids == {"awards"}

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [RetrievedContext(chunk=chunk, score=0.95)]

    runner = EvaluationRunner(chunks_dir=chunks_dir, benchmark_csv=csv_path)
    report = runner.run(retriever=mock_retriever, k=5)
    assert report["chunk_quality"]["total_chunks"] == 1
    assert report["rag_eval"]["overall"]["doc_recall@5"] == 1.0
    assert report["rag_eval"]["overall"]["mrr"] == 1.0


def test_load_benchmark_queries_stratified_across_domains(tmp_path: Path) -> None:
    csv_path = tmp_path / "multi_domain.csv"
    facts = json.dumps([{"filename": "doc.md", "text": "fact"}]).replace('"', '""')
    rows = ["Enterprise Name,Query Type,Query,Supporting Facts"]
    for i in range(4):
        rows.append(f'ZX Bank,Descriptive,Q{i}?,"{facts}"')
    for i in range(4):
        rows.append(f'Aventro Motors,Descriptive,A{i}?,"{facts}"')
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    sampled = load_benchmark_queries(csv_path, limit=4, stratified=True)
    domains = [q.enterprise for q in sampled]
    assert domains.count("ZX Bank") == 2
    assert domains.count("Aventro Motors") == 2


def test_run_rrf_sweep_caches_and_returns_configs(tmp_path: Path) -> None:
    chunks_dir = tmp_path / "chunks"
    chunks_dir.mkdir()
    chunk = Chunk(
        chunk_id="awards::md::chunk_0",
        doc_id="awards",
        content="[Domain: ZX Bank | Document: awards] Won Digital Bank award.",
        chunk_index=0,
        metadata={"domain": "ZX Bank"},
    )
    (chunks_dir / "ZX Bank.jsonl").write_text(chunk.model_dump_json() + "\n", encoding="utf-8")

    csv_path = tmp_path / "queries.csv"
    facts = json.dumps([{"filename": "awards.md", "text": "Won Digital Bank award."}]).replace('"', '""')
    csv_path.write_text(
        "Enterprise Name,Query Type,Query,Supporting Facts\n"
        f'ZX Bank,Descriptive,What award did ZX Bank win?,"{facts}"\n',
        encoding="utf-8",
    )

    mock_retriever = MagicMock()
    mock_retriever.rrf_k = 60
    mock_retriever.rerank_enabled = False
    mock_retriever.reranker = None
    mock_retriever.dense_retriever.retrieve.return_value = [
        RetrievedContext(chunk=chunk, score=0.9)
    ]
    mock_retriever.sparse_retriever.retrieve.return_value = [
        RetrievedContext(chunk=chunk, score=5.0)
    ]

    runner = EvaluationRunner(chunks_dir=chunks_dir, benchmark_csv=csv_path)
    sweep = runner.run_rrf_sweep(
        mock_retriever,
        weight_pairs=[(0.65, 0.35), (0.5, 0.5)],
        top_n_values=[3],
        sample_size=1,
    )
    assert len(sweep) == 2
    assert mock_retriever.dense_retriever.retrieve.call_count == 1
    assert sweep[0]["metrics"]["doc_recall@3"] == 1.0
