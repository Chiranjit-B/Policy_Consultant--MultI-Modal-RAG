"""Rotating file logging and structured JSONL query telemetry."""

import json
import logging
import os
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

DEFAULT_LOG_FILE = Path("logs/rag_pipeline.log")
DEFAULT_TELEMETRY_FILE = Path("logs/query_telemetry.jsonl")


def get_logger(
    name: str,
    level: str | None = None,
    log_file: str | Path | None = DEFAULT_LOG_FILE,
) -> logging.Logger:
    """Create or retrieve a logger with console and rotating file handlers."""
    resolved_level = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    logger = logging.getLogger(name)
    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_path,
                maxBytes=5 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.setLevel(getattr(logging, resolved_level, logging.INFO))
    return logger


def get_telemetry_logger(
    telemetry_file: str | Path = DEFAULT_TELEMETRY_FILE,
) -> logging.Logger:
    """Create or retrieve a rotating JSONL logger for query telemetry."""
    path = Path(telemetry_file)
    logger_name = f"rag_pipeline.telemetry.{path.resolve()}"
    logger = logging.getLogger(logger_name)
    if not logger.handlers:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            path,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(logging.INFO)
    return logger


def log_query_telemetry(
    query: str,
    routed_domain: str | None,
    latency_ms: float,
    contexts: list[Any],
    answer: str,
    model: str = "",
    telemetry_file: str | Path = DEFAULT_TELEMETRY_FILE,
) -> dict[str, Any]:
    """Write a structured JSONL telemetry record for a single RAG query."""
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "routed_domain": routed_domain,
        "latency_ms": round(latency_ms, 2),
        "model": model,
        "retrieved_chunks": [
            {
                "chunk_id": ctx.chunk.chunk_id,
                "doc_id": ctx.chunk.doc_id,
                "domain": ctx.chunk.metadata.get("domain", ""),
                "score": round(float(ctx.score), 4),
            }
            for ctx in contexts
        ],
        "answer": answer,
    }
    telemetry_logger = get_telemetry_logger(telemetry_file)
    telemetry_logger.info(json.dumps(record, ensure_ascii=False))
    return record
