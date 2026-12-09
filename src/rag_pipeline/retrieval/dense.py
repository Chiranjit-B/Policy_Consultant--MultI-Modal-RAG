"""Dense vector similarity retriever backed by OpenAI embeddings and Qdrant."""

import os
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from rag_pipeline.utils.schemas import Chunk, RetrievedContext


class DenseRetriever:
    """Retrieves top-k chunks using OpenAI embeddings and Qdrant vector search."""

    def __init__(
        self,
        collection_name: str = "rag_multi_corpus",
        embedding_model: str = "text-embedding-3-small",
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
        self.openai_client = OpenAI(api_key=openai_key)
        self.qdrant_client = QdrantClient(url=qdrant_url, api_key=qdrant_key, timeout=60)

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        domain: str | None = None,
    ) -> list[RetrievedContext]:
        """Embed query and search Qdrant for semantically similar chunks."""
        emb_resp = self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=query,
        )
        query_vector = emb_resp.data[0].embedding

        query_filter = None
        if domain:
            query_filter = Filter(
                must=[FieldCondition(key="domain", match=MatchValue(value=domain))]
            )

        response = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedContext] = []
        for hit in response.points:
            payload = dict(hit.payload or {})
            chunk_id = str(payload.pop("chunk_id", hit.id))
            doc_id = str(payload.pop("doc_id", ""))
            chunk_index = int(payload.pop("chunk_index", 0))
            content = str(payload.pop("content", ""))

            chunk = Chunk(
                chunk_id=chunk_id,
                doc_id=doc_id,
                content=content,
                chunk_index=chunk_index,
                metadata=payload,
            )
            results.append(
                RetrievedContext(
                    chunk=chunk,
                    score=float(hit.score),
                    retriever_type="dense",
                )
            )
        return results
