"""CLI entrypoint for embedding chunks and upserting into Qdrant."""

import argparse
from rag_pipeline.ingestion.indexer import QdrantIndexer, load_chunks_from_jsonl
from rag_pipeline.utils.config import load_config
from rag_pipeline.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed chunks from data/chunks/*.jsonl and store them in Qdrant."
    )
    parser.add_argument(
        "--models-config", default="configs/models.yaml", help="Path to models config."
    )
    parser.add_argument(
        "--chunks-dir", default="data/chunks", help="Directory containing chunk JSONL files."
    )
    parser.add_argument(
        "--domain", default=None, help="Optional single domain name to index."
    )
    args = parser.parse_args()

    cfg = load_config(args.models_config)
    emb_cfg = cfg.get("embedding", {})
    vs_cfg = cfg.get("vector_store", {})

    chunks = load_chunks_from_jsonl(args.chunks_dir, domain_filter=args.domain)
    logger.info("Loaded %d chunks from %s", len(chunks), args.chunks_dir)

    indexer = QdrantIndexer(
        collection_name=vs_cfg.get("collection_name", "rag_multi_corpus"),
        embedding_model=emb_cfg.get("model", "text-embedding-3-small"),
        dimensions=int(emb_cfg.get("dimensions", 1536)),
        batch_size=int(emb_cfg.get("batch_size", 64)),
    )
    count = indexer.index_chunks(chunks)
    logger.info("Indexing complete. Upserted %d points into Qdrant.", count)


if __name__ == "__main__":
    main()
