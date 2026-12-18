---
title: Policy Consultant Rag
emoji: ⚡
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
pinned: false
---

# Policy Consultant — Multi-Modal Enterprise RAG with integrated EVAL Harness

A production-structured, multi-format **Retrieval-Augmented Generation (RAG)** system built over the **RAG-Multi-Corpus** enterprise dataset (`PDF`, `DOCX`, `PPTX`, `HTML`, `Markdown`). Designed for high retrieval precision, strict inline citations, and reproducible benchmarking across multiple industry domains.

It combines **structure-aware Markdown chunking**, **contextual metadata injection**, **domain-partitioned hybrid retrieval** (`Qdrant Cloud` + `BM25Okapi` via weighted RRF), **local ONNX cross-encoder reranking** (`FlashRank`), **low-latency Gemini 3.5 Flash-Lite generation** with bounded exponential-backoff retries, **rotating JSONL query telemetry**, and a **dedicated evaluation harness** with **LLM-as-a-Judge** scoring and cached RRF hyperparameter sweeps.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Raw Corpus (PDF, DOCX, PPTX, HTML, MD)"] --> B["LangChain Loaders (PyMuPDF4LLM, Docling, BS4+Markdownify)"]
    B --> C["Mirrored Markdown Store (data/parsed/domain/format/*.md)"]
    C --> D["2-Stage Structure Splitter + Contextual Enrichment"]
    D --> E["Qdrant Cloud (1536d Cosine + Payload Indexes)"]
    D --> F["Partitioned BM25Okapi (Per-Domain + Global)"]
    Q["User Query"] --> R["Conservative + Fuzzy Domain Router"]
    R --> E
    R --> F
    E --> G["Weighted RRF (0.65 Dense / 0.35 Sparse, k=60, top_k=20)"]
    F --> G
    G --> H["FlashRank ONNX Reranker (ms-marco-MiniLM-L-12-v2, top_n=5)"]
    H --> I["Gemini 3.5 Flash-Lite (Cited Answer + Bounded Retries)"]
    I --> J["Rotating Logs & JSONL Telemetry (logs/)"]
```

---

## Key Optimization Techniques & Engineering Decisions

1. **Unified Markdown Normalization (`data/parsed/<domain>/<format>/`)**
   - Converts `PDF` (`PyMuPDF4LLMLoader`), `DOCX`/`PPTX` (`DoclingLoader` + `python-docx`), `HTML` (`BSHTMLLoader` + `markdownify` ATX headings), and `MD` into clean Markdown.
   - Mirrors the source domain/format hierarchy to prevent filename collisions across formats and support fast incremental re-chunking (`--skip-existing`).

2. **Two-Stage Structure-Aware Chunking**
   - **Stage 1 (`MarkdownHeaderTextSplitter`)**: Splits along `#`, `##`, and `###` boundaries (`strip_headers: false`) so unrelated sections never bleed together and every chunk carries `h1`, `h2`, `h3`, and `section_path`.
   - **Stage 2 (`RecursiveCharacterTextSplitter`)**: Splits only oversized sections (`chunk_size: 800`, `chunk_overlap: 100`) using Markdown-aware separators (`\n\n`, `\n`, `. `, ` `).

3. **Contextual Enrichment (Metadata Injection)**
   - Every chunk's text is prefixed with `[Domain: <domain> | Document: <doc_id> | Section: <h1 > h2 > h3>]` before embedding and BM25 indexing.
   - Ensures sub-chunks in the middle of long sections retain full organization, document, and section context for both dense and sparse retrieval.

4. **Idempotent Qdrant Cloud Indexing & Payload Partitioning**
   - Uses deterministic `UUID5` point IDs (`domain:chunk_id`) so re-indexing never creates duplicate vectors.
   - Creates `KEYWORD` payload indexes on `domain`, `file_format`, and `doc_id` so filtered searches skip irrelevant tenant shards at the HNSW level.

5. **Conservative + Fuzzy Domain Routing (`query_transform.py`)**
   - **Case 1 (Single domain detected)** — matches explicit org names, product/app aliases (e.g., `ZX Bank Asia`, `Ask Zia`, `SkyPoints`, `VelveraOS`, `Aventro Edge`), and fuzzy typos (e.g., `Velvere` → `Velvera Technologies`, cutoff `0.85`), routing to that domain's Qdrant shard and BM25 partition.
   - **Case 2 (0 or 2+ domains detected)** — falls back to `domain=None` (global search) so general and comparative queries never suffer from false-positive filtering.
   - Also includes an optional `SemanticDomainRouter` (embedding cosine similarity with confidence threshold & margin).

6. **Partitioned BM25 + Weighted RRF + FlashRank ONNX Reranker**
   - **Sparse (`SparseRetriever`)**: Builds per-domain `BM25Okapi` indexes plus a global index over `data/chunks/*.jsonl` for fast lexical matching with domain-isolated IDF statistics.
   - **Hybrid Fusion (`HybridRetriever`)**: Combines Dense (`0.65`) and Sparse (`0.35`) via weighted Reciprocal Rank Fusion (`rrf_k=60`) over a `top_k=20` candidate pool.
   - **Reranking (`Reranker`)**: Runs `flashrank` (`ms-marco-MiniLM-L-12-v2` ONNX cross-encoder, CPU-friendly, no PyTorch required) to select the top `5` passages.

7. **Strict Grounding, Citation & Completeness Prompting**
   - System rules enforce inline `[doc_id::format::chunk_N]` citations for every factual claim and explicit inclusion of dates, numbers, names, and distinct facts from the retrieved context.

8. **Gemini 3.5 Flash-Lite Generation with Bounded Retries (`generator.py`)**
   - Uses `google-genai` (`gemini-3.5-flash-lite`) for ~4.25x lower latency (`0.97s` vs `4.11s`) and `1.0` faithfulness while keeping OpenAI `text-embedding-3-small` embeddings unchanged in Qdrant Cloud.
   - Wraps generation in bounded exponential backoff + jitter (`max_retries: 3`, `base_delay: 1.0`, `max_delay: 16.0`) for `429` / `5xx` / timeouts while failing fast on `4xx` client errors.

9. **Rotating File Logging & Structured JSONL Telemetry (`logging.py`)**
   - Writes application logs to `logs/rag_pipeline.log` (5 MB max, 3 backups) and per-query telemetry to `logs/query_telemetry.jsonl` (5 MB max, 5 backups) capturing `timestamp`, `query`, `routed_domain`, `latency_ms`, `model`, retrieved `chunk_id`s + FlashRank scores, and `answer`.

10. **Dedicated Evaluation Harness & LLM-as-a-Judge (`evaluation/`)**
    - **Chunk Quality (`chunk_eval.py`)**: Audits size distribution (`min`/`median`/`mean`/`p95`/`max`), tiny/oversized rates, contextual enrichment coverage, header coverage, and duplicate rate offline.
    - **Retrieval & Output Eval (`retrieval_eval.py`, `generation_eval.py`)**: Measures `Recall@K`, `MRR`, `NDCG@K`, supporting-fact hit rate, citation validity, `fact_token_recall`, and optional **LLM-as-a-Judge** (`faithfulness` & `correctness`) broken down by query type and enterprise domain.
    - **Stratified Sampling, Cached RRF Sweep & Model Comparison (`runner.py`, `compare_models.py`)**: Round-robin sampling across enterprises, zero-re-query RRF weight / `top_n` sweeps (`--sweep`), and head-to-head OpenAI vs. Gemini comparisons over identical retrieved chunks.

---

## Corpus & Benchmark Composition

### Indexed Corpus (`270` Documents → `2,435` Chunks)
| Enterprise Domain | Source Format(s) | Parsed `.md` Files | Chunks (`data/chunks/*.jsonl`) |
| :--- | :--- | :---: | :---: |
| **Aventro Motors** | `html` | 50 | 467 |
| **Cendara University** | `docx` | 40 | 483 |
| **CloudWay-24** | `pdf` | 37 | 362 |
| **Velvera Technologies** | `pdf` | 38 | 433 |
| **ZX Bank** | `docx` (35) + `pdf` (70) | 105 | 690 |
| **Total** | | **270** | **2,435** |

### Benchmark Dataset (`787` Ground-Truth Queries)
From `bechmark/bechmark-agentic-references/Dataset categories - queries.csv`:
- **By Enterprise**: `ZX Bank` (200), `Aventro Motors` (200), `Velvera Technologies` (200), `Cendara University` (187).
- **By Query Type**: `Procedural` (180), `Descriptive` (139), `Comparative` (139), `Analytical` (122), `Boolean` (108), `Open-Ended` (75), `Temporal` (24).

---

## Evaluation Results

### 1. Chunk Quality Metrics (`python scripts/evaluate.py --chunks-only`)
Evaluated offline across all **2,435** chunks:

| Metric | Value |
| :--- | :---: |
| **Total Chunks** | `2,435` |
| **Char Length (min / median / mean / p95 / max)** | `93` / `480` / `535.84` / `915.0` / `986` |
| **Tiny Chunk Rate (`< 100` chars)** | `0.0008` (0.08%) |
| **Oversized Chunk Rate (`> 1000` chars)** | `0.0` (0%) |
| **Contextual Enrichment Rate** | `1.0` (100%) |
| **Section Header Coverage** | `0.9996` (99.96%) |
| **Duplicate Chunk Rate** | `0.0` (0%) |

---

### 2. Optimization Impact (Before vs. After)
Impact of enforcing exact `[doc_id::format::chunk_N]` citations, completeness rules for non-procedural queries, and widening the FlashRank candidate pool from `top_k=10` to `top_k=20` (20-query eval with `gpt-4o-mini` + LLM-as-a-judge):

| Metric | Baseline (ZX Bank slice, `top_k=10`) | Optimized (Stratified 4-Domain, `top_k=20`) |
| :--- | :---: | :---: |
| **`has_citation`** | `0.15` | **`1.00`** |
| **`valid_citation_rate`** | `0.15` | **`1.00`** |
| **`fact_token_recall` (Overall)** | `0.7107` | **`0.7662`** |
| **`fact_token_recall` (Temporal)** | `0.4737` | **`0.9474`** |
| **`fact_token_recall` (Analytical)** | `0.6090` | **`0.8017`** |
| **`fact_token_recall` (Comparative)** | `0.5416` | **`0.7865`** |
| **`fact_token_recall` (Descriptive)** | `0.6483` | **`0.7616`** |
| **`judge_faithfulness`** | `1.00` | **`1.00`** |
| **`judge_correctness`** | `1.00` | **`1.00`** |

---

### 3. Stratified Multi-Domain Eval Breakdown (`--sample 20 --eval-generation --judge`)

#### Overall (`20` Queries Across 4 Benchmark Enterprises)
| `doc_recall@5` | `mrr` | `ndcg@5` | `fact_hit_rate` | `has_citation` | `valid_citation_rate` | `fact_token_recall` | `judge_faithfulness` | `judge_correctness` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0** | **0.9417** | **0.9565** | **0.7625** | **1.0** | **1.0** | **0.7662** | **1.0** | **1.0** |

#### By Query Type
| Query Type | `doc_recall@5` | `mrr` | `ndcg@5` | `fact_hit_rate` | `has_citation` | `fact_token_recall` | `judge_faithfulness` | `judge_correctness` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Analytical** | 1.0 | 1.0 | 1.0 | 0.75 | 1.0 | 0.8017 | 1.0 | 1.0 |
| **Boolean** | 1.0 | 0.7778 | 0.8333 | 0.6667 | 1.0 | 0.7221 | 1.0 | 1.0 |
| **Comparative** | 1.0 | 0.875 | 0.9077 | 0.875 | 1.0 | 0.7865 | 1.0 | 1.0 |
| **Descriptive** | 1.0 | 1.0 | 1.0 | 0.6875 | 1.0 | 0.7616 | 1.0 | 1.0 |
| **Open-Ended** | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8127 | 1.0 | 1.0 |
| **Procedural** | 1.0 | 1.0 | 1.0 | 0.5 | 1.0 | 0.5931 | 1.0 | 1.0 |
| **Temporal** | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9474 | 1.0 | 1.0 |

#### By Enterprise Domain
| Domain | `doc_recall@5` | `mrr` | `ndcg@5` | `fact_hit_rate` | `has_citation` | `fact_token_recall` | `judge_faithfulness` | `judge_correctness` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Aventro Motors** | 1.0 | 1.0 | 1.0 | 0.4 | 1.0 | 0.6282 | 1.0 | 1.0 |
| **Cendara University** | 1.0 | 1.0 | 1.0 | 0.8 | 1.0 | 0.7955 | 1.0 | 1.0 |
| **Velvera Technologies** | 1.0 | 0.9 | 0.9262 | 0.9 | 1.0 | 0.8248 | 1.0 | 1.0 |
| **ZX Bank** | 1.0 | 0.8667 | 0.9 | 0.95 | 1.0 | 0.8165 | 1.0 | 1.0 |

### 4. Generator Model Comparison (`python scripts/compare_models.py --sample 15 --judge`)
Evaluated `gpt-4o-mini` vs. `gemini-3.5-flash-lite` over the **exact same retrieved & reranked chunks** across 15 stratified benchmark questions:

| Metric | `gpt-4o-mini` | `gemini-3.5-flash-lite` |
| :--- | :---: | :---: |
| **Latency (`latency_ms`)** | `4,112.57 ms` | **`967.05 ms` (~4.25x faster)** |
| **Faithfulness (`judge_faithfulness`)** | `0.9600` | **`1.0000`** |
| **Correctness (`judge_correctness`)** | **`0.9133`** | `0.9067` |
| **Has Citation (`has_citation`)** | `1.0000` | `1.0000` |
| **Valid Citation Rate** | **`1.0000`** | `0.8676` *(comma-joined brackets `[id1, id2]`)* |
| **Fact Token Recall** | **`0.7229`** | `0.6632` |

### 5. Automated Test Suite
- `pytest -v`: unit tests across `tests/test_loaders.py`, `tests/test_chunkers.py`, `tests/test_retrieval.py`, `tests/test_generation.py`, `tests/test_evaluation.py`, and `tests/test_logging.py`.

---

## Project Structure

```text
Policy_Consultant--MultI-Modal-RAG/
├── configs/
│   ├── base.yaml                 # Project paths & logging level
│   ├── ingestion.yaml            # Supported formats, chunk_size (800), overlap (100), enrichment
│   ├── retrieval.yaml            # Hybrid weights (0.65/0.35), rrf_k (60), top_k (20), FlashRank top_n (5)
│   └── models.yaml               # OpenAI embedding/LLM & Qdrant collection settings
├── src/rag_pipeline/
│   ├── ingestion/
│   │   ├── loaders/              # pdf.py, docx.py, pptx.py, html.py, md.py, base.py, __init__.py
│   │   ├── cleaners.py           # Whitespace normalization
│   │   ├── chunkers.py           # 2-stage Markdown splitter + contextual enrichment
│   │   ├── pipeline.py           # Folder-wise ingestion orchestrator
│   │   └── indexer.py            # OpenAI batch embeddings + idempotent Qdrant upsert
│   ├── retrieval/
│   │   ├── query_transform.py    # Conservative + fuzzy domain router & SemanticDomainRouter
│   │   ├── dense.py              # Qdrant dense vector retriever
│   │   ├── sparse.py             # Partitioned per-domain & global BM25Okapi retriever
│   │   ├── hybrid.py             # Weighted RRF + HybridRetriever orchestrator
│   │   └── reranker.py           # FlashRank ONNX cross-encoder reranker
│   ├── generation/
│   │   ├── prompts.py            # Grounded system prompt with strict citation rules
│   │   ├── context_builder.py    # Deduplicated context packer (12k char budget)
│   │   └── generator.py          # Gemini AnswerGenerator with bounded retries
│   ├── evaluation/
│   │   ├── chunk_eval.py         # Chunk size, enrichment, header, and duplicate metrics
│   │   ├── retrieval_eval.py     # Recall@K, MRR, NDCG@K, supporting fact hit rate
│   │   ├── generation_eval.py    # Citation validity, fact token recall, optional Gemini judge
│   │   └── runner.py             # EvaluationRunner & cached RRF weight/top_n sweep
│   └── utils/                    # config.py, logging.py (rotating + JSONL telemetry), schemas.py
├── scripts/
│   ├── ingest.py                 # Parse raw docs -> data/parsed/ & chunk -> data/chunks/
│   ├── index.py                  # Embed chunks & upsert into Qdrant Cloud
│   ├── query.py                  # Interactive/single-question CLI with telemetry logging
│   ├── evaluate.py               # Run chunk, retrieval, generation, and RRF sweep evals
│   └── compare_models.py         # Head-to-head OpenAI vs. Gemini comparison over same chunks
├── api/                          # FastAPI app scaffolding (main.py, schemas.py)
├── logs/                         # Rotating app logs & query_telemetry.jsonl (gitignored)
├── tests/                        # Unit tests (loaders, chunkers, retrieval, generation, eval, logging)
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## Quickstart

### 1. Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your credentials:
```env
OPENAI_API_KEY=...
GEMINI_API_KEY=...
QDRANT_URL=https://<your-cluster>.cloud.qdrant.io
QDRANT_API_KEY=...
```

### 2. Run Ingestion & Indexing
```powershell
# Convert datasets/ to .md and create context-enriched chunks
python scripts/ingest.py

# Embed chunks with text-embedding-3-small and upsert to Qdrant
python scripts/index.py
```

### 3. Query the Pipeline
```powershell
python scripts/query.py --question "What is the policy on multi-factor authentication?"
```

**Sample Output:**
```text
INFO | Active domain filter: GLOBAL (none)

=== Answer ===
The policy on multi-factor authentication (MFA) at ZX Bank includes the following features:

- **Biometric Login:** Secure access via fingerprint or facial recognition on the ZX Bank Asia app.
- **OTP Verification:** Transactions require a One-Time Password (OTP) sent to your registered mobile/email.
- **Device Registration:** New device logins trigger verification steps [Safety Features::pdf::chunk_1].

=== Sources ===
- [Safety Features::pdf::chunk_1] (score=0.2168, domain=ZX Bank)
- [Safety Practices to Protect Yourself::pdf::chunk_2] (score=0.1481, domain=ZX Bank)
- [NetBanking Guide::pdf::chunk_6] (score=0.0020, domain=ZX Bank)
- [Safety Features::pdf::chunk_9] (score=0.0000, domain=ZX Bank)
- [Safety Features::pdf::chunk_5] (score=0.0000, domain=ZX Bank)
```

### 4. Run Tests & Evaluation Harness
```powershell
# Unit tests (offline)
pytest -v

# Chunk quality metrics only (offline, zero API cost)
python scripts/evaluate.py --chunks-only

# Retrieval + Generation + LLM Judge over a stratified sample
python scripts/evaluate.py --sample 20 --eval-generation --judge

# Sweep RRF (dense_weight, sparse_weight) and reranker top_n
python scripts/evaluate.py --sample 20 --sweep

# Compare OpenAI vs. Gemini over the exact same retrieved chunks
python scripts/compare_models.py --sample 15 --judge
```

---

## Dataset Attribution & License

- **Dataset**: Built on the synthetic **RAG-Multi-Corpus** benchmark dataset (`@Allu2025RAGMultiCorpus`).
- **License**: See [LICENSE](LICENSE).
