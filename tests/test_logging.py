"""Tests for rotating file logging and structured JSONL query telemetry."""

import json
from pathlib import Path
from rag_pipeline.utils.logging import get_logger, log_query_telemetry
from rag_pipeline.utils.schemas import Chunk, RetrievedContext


def test_get_logger_writes_to_rotating_file(tmp_path: Path) -> None:
    log_path = tmp_path / "app.log"
    logger = get_logger("test.rotating.logger", level="INFO", log_file=log_path)
    logger.info("hello rotating log")
    for h in logger.handlers:
        h.flush()

    assert log_path.exists()
    assert "hello rotating log" in log_path.read_text(encoding="utf-8")


def test_log_query_telemetry_writes_valid_jsonl(tmp_path: Path) -> None:
    telemetry_path = tmp_path / "telemetry.jsonl"
    ctx = RetrievedContext(
        chunk=Chunk(
            chunk_id="wire::pdf::chunk_0",
            doc_id="wire",
            content="Limit is 50000.",
            chunk_index=0,
            metadata={"domain": "ZX Bank"},
        ),
        score=0.8765,
    )

    log_query_telemetry(
        query="What is ZX Bank's wire limit?",
        routed_domain="ZX Bank",
        latency_ms=123.456,
        contexts=[ctx],
        answer="The limit is 50000 [wire::pdf::chunk_0].",
        model="gpt-4o-mini",
        telemetry_file=telemetry_path,
    )

    lines = telemetry_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["query"] == "What is ZX Bank's wire limit?"
    assert payload["routed_domain"] == "ZX Bank"
    assert payload["latency_ms"] == 123.46
    assert payload["retrieved_chunks"][0]["chunk_id"] == "wire::pdf::chunk_0"
    assert payload["retrieved_chunks"][0]["score"] == 0.8765
