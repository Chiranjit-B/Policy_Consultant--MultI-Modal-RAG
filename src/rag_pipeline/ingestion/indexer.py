"""Batch embedding with OpenAI and idempotent upsert into Qdrant."""

import os
import uuid
from pathlib import Path
from typing import Iterable
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams
from rag_pipeline.utils.logging import get_logger
from rag_pipeline.utils.schemas import Chunk

logger = get_logger(__name__)


def _batched(items: list[Chunk], batch_size: int) -> Iterable[list[Chunk]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def load_chunks_from_jsonl(
    chunks_dir: str | Path = "data/chunks",
    domain_filter: str | None = None,
) -> list[Chunk]:
    """Load Chunk objects from domain JSONL files in chunks_dir."""
    chunks_path = Path(chunks_dir)
    if not chunks_path.is_dir():
        raise FileNotFoundError(f"Chunks directory not found: {chunks_path}")

    chunks: list[Chunk] = []
    for jsonl_file in sorted(chunks_path.glob("*.jsonl")):
        if domain_filter and jsonl_file.stem != domain_filter:
            continue
        with jsonl_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    chunks.append(Chunk.model_validate_json(line))
    return chunks


class QdrantIndexer:
    """Embeds chunks with OpenAI and upserts them into a Qdrant collection."""

    def __init__(
        self,
        collection_name: str = "rag_multi_corpus",
        embedding_model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        batch_size: int = 64,
    ) -> None:
        load_dotenv()

        openai_key = os.getenv("OPENAI_API_KEY")
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_key = os.getenv("QDRANT_API_KEY")

        if not openai_key:
            raise ValueError("OPENAI_API_KEY is missing in .env / environment.")
        if not qdrant_url:
            raise ValueError("QDRANT_URL is missing in .env / environment.")
        if not qdrant_key:
            raise ValueError("QDRANT_API_KEY is missing in .env / environment.")

        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.dimensions = dimensions
        self.batch_size = batch_size

        self.openai_client = OpenAI(api_key=openai_key)
        self.qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_key, timeout=60)

    def ensure_collection(self) -> None:
        """Create the Qdrant collection and payload indexes if they do not exist."""
        existing = {c.name for c in self.qdrant_client.get_collections().collections}
        if self.collection_name not in existing:
            self.qdrant_client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.dimensions,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("Created Qdrant collection '%s'", self.collection_name)

        for field in ("domain", "file_format", "doc_id"):
            self.qdrant_client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field,
                field_schema=PayloadSchemaType.KEYWORD,
            )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    @staticmethod
    def _point_id(chunk: Chunk) -> str:
        domain = chunk.metadata.get("domain", "")
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain}:{chunk.chunk_id}"))

    def index_chunks(self, chunks: list[Chunk]) -> int:
        """Embed chunks in batches and upsert them into Qdrant."""
        if not chunks:
            return 0

        self.ensure_collection()
        total_upserted = 0

        for batch_num, batch in enumerate(_batched(chunks, self.batch_size), start=1):
            embeddings = self._embed_texts([c.content for c in batch])
            points = [
                PointStruct(
                    id=self._point_id(chunk),
                    vector=vector,
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "chunk_index": chunk.chunk_index,
                        "content": chunk.content,
                        **chunk.metadata,
                    },
                )
                for chunk, vector in zip(batch, embeddings)
            ]
            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            total_upserted += len(points)
            logger.info(
                "Batch %d: upserted %d/%d chunks",
                batch_num,
                total_upserted,
                len(chunks),
            )

        return total_upserted
