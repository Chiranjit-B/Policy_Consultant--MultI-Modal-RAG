"""Gradio chatbot UI for Policy Consultant — Multi-Modal Enterprise RAG."""

import re
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path

# Ensure src/ is importable on Hugging Face Spaces even without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import gradio as gr

try:
    import spaces

    _gpu_decorator = spaces.GPU
except ImportError:

    def _gpu_decorator(fn):  # type: ignore[no-untyped-def]
        return fn
from rag_pipeline.generation.generator import AnswerGenerator
from rag_pipeline.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from rag_pipeline.retrieval.query_transform import detect_domain
from rag_pipeline.utils.config import load_config
from rag_pipeline.utils.logging import log_query_telemetry

DOMAINS = [
    "Auto-Detect",
    "All Domains (Global)",
    "Aventro Motors",
    "Cendara University",
    "CloudWay-24",
    "Velvera Technologies",
    "ZX Bank",
]

SAMPLE_QUESTIONS = [
    ["What is ZX Bank's daily wire transfer limit?", "Auto-Detect"],
    ["What is the maximum repayment tenure and loan amount for a house loan?", "Auto-Detect"],
    ["How do scholarships differ from grants at Cendara University?", "Auto-Detect"],
    ["What are the key features of the Aventro Edge Sedan?", "Auto-Detect"],
    ["Will using a non-certified high-wattage charger void my Velvera warranty?", "Auto-Detect"],
    ["What is the maximum repayment tenure for a house loan at CloudWay-24?", "Auto-Detect"],
]


@lru_cache(maxsize=1)
def load_pipeline() -> tuple[HybridRetriever, AnswerGenerator]:
    """Initialize and cache retriever and generator once per Space instance."""
    retrieval_cfg = load_config("configs/retrieval.yaml")
    models_cfg = load_config("configs/models.yaml")
    retriever = HybridRetriever.from_config(retrieval_cfg, models_cfg)
    generator = AnswerGenerator.from_config(models_cfg)
    return retriever, generator


def _strip_inline_citations(answer: str) -> str:
    """Remove bracketed chunk IDs from user-facing chat text while keeping backend intact."""
    cleaned = re.sub(r"\s*\[[^\[\]]*?chunk_\d+[^\[\]]*\]", "", answer)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip()


def _format_sources_markdown(
    contexts: list,
    routed_domain: str | None,
    latency_ms: float,
    raw_cited_answer: str = "",
) -> str:
    domain_label = routed_domain or "GLOBAL (All 5 Enterprises)"
    lines = [
        f"**Domain Filter:** `{domain_label}` &nbsp;|&nbsp; **Latency:** `{latency_ms:.0f} ms`\n"
    ]
    if raw_cited_answer:
        lines.append("**Grounded Answer (with inline chunk citations):**\n")
        lines.append(f"{raw_cited_answer}\n\n---\n")
    for idx, ctx in enumerate(contexts, start=1):
        meta = ctx.chunk.metadata
        snippet = ctx.chunk.content[:400].replace("\n", " ")
        if len(ctx.chunk.content) > 400:
            snippet += "..."
        lines.append(
            f"**{idx}. `{ctx.chunk.chunk_id}`** — "
            f"Score: `{ctx.score:.4f}` | Domain: `{meta.get('domain', '')}` | "
            f"Section: `{meta.get('section_path', 'N/A')}`\n\n> {snippet}\n"
        )
    return "\n".join(lines)


@_gpu_decorator
def _zero_gpu_keepalive() -> str:
    """Satisfy Hugging Face ZeroGPU startup check without wrapping CPU RAG calls."""
    return "ok"


def answer_question(
    message: str,
    history: list[dict[str, str]],
    selected_domain: str,
) -> tuple[str, list[dict[str, str]], str]:
    """Handle a user message and return updated chat history + source details."""
    query = (message or "").strip()
    if not query:
        return "", history, "Ask a question to view retrieved sources."

    try:
        retriever, generator = load_pipeline()

        if selected_domain == "Auto-Detect":
            routed_domain = detect_domain(query)
            domain_override = None
        elif selected_domain == "All Domains (Global)":
            routed_domain = None
            domain_override = None
        else:
            routed_domain = selected_domain
            domain_override = selected_domain

        start = time.perf_counter()
        if selected_domain == "All Domains (Global)":
            dense_res = retriever.dense_retriever.retrieve(
                query, top_k=retriever.top_k, domain=None
            )
            sparse_res = retriever.sparse_retriever.retrieve(
                query, top_k=retriever.top_k, domain=None
            )
            fused = reciprocal_rank_fusion(
                [dense_res, sparse_res],
                k=retriever.rrf_k,
                top_k=retriever.top_k,
                weights=[retriever.dense_weight, retriever.sparse_weight],
            )
            contexts = (
                retriever.reranker.rerank(query, fused, top_n=retriever.rerank_top_n)
                if retriever.rerank_enabled and retriever.reranker is not None
                else fused
            )
        else:
            contexts = retriever.retrieve(query, domain=domain_override)

        result = generator.generate(query, contexts)
        latency_ms = (time.perf_counter() - start) * 1000.0

        log_query_telemetry(
            query=query,
            routed_domain=routed_domain,
            latency_ms=latency_ms,
            contexts=result.contexts,
            answer=result.answer,
            model=result.metadata.get("model", ""),
        )

        user_facing_answer = _strip_inline_citations(result.answer)
        updated_history = list(history) + [
            {"role": "user", "content": query},
            {"role": "assistant", "content": user_facing_answer},
        ]
        sources_md = _format_sources_markdown(
            result.contexts, routed_domain, latency_ms, raw_cited_answer=result.answer
        )
        return "", updated_history, sources_md
    except Exception as exc:
        err_tb = traceback.format_exc()
        updated_history = list(history) + [
            {"role": "user", "content": query},
            {"role": "assistant", "content": f"Error: `{type(exc).__name__}: {exc}`"},
        ]
        return "", updated_history, f"### Error Details\n```text\n{err_tb}\n```"


with gr.Blocks(title="Policy Consultant — Multi-Modal Enterprise RAG") as demo:
    gr.Markdown(
        "# 📘 Policy Consultant — Multi-Modal Enterprise RAG\n"
        "Hybrid Search (**0.65 Dense Qdrant + 0.35 Sparse BM25**) · "
        "**FlashRank ONNX Reranker** · **Gemini 3.5 Flash-Lite** · Grounded Citations\n\n"
        "*Corpus: 270 docs (`PDF`, `DOCX`, `PPTX`, `HTML`, `MD`) → 2,435 chunks across "
        "Aventro Motors, Cendara University, CloudWay-24, Velvera Technologies, and ZX Bank.*"
    )

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(label="Chat", height=460)
            with gr.Row():
                msg_box = gr.Textbox(
                    placeholder="Ask a policy, product, or compliance question...",
                    show_label=False,
                    scale=4,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)
                clear_btn = gr.Button("Clear", scale=1)

        with gr.Column(scale=1):
            domain_dropdown = gr.Dropdown(
                choices=DOMAINS,
                value="Auto-Detect",
                label="Domain Filter",
            )
            with gr.Accordion("Citations & Retrieved Sources (Inspector)", open=False):
                sources_panel = gr.Markdown(
                    "Ask a question to inspect citations, retrieved chunks & FlashRank scores."
                )

    gr.Examples(
        examples=SAMPLE_QUESTIONS,
        inputs=[msg_box, domain_dropdown],
        label="Try Sample Questions",
    )

    send_btn.click(
        fn=answer_question,
        inputs=[msg_box, chatbot, domain_dropdown],
        outputs=[msg_box, chatbot, sources_panel],
    )
    msg_box.submit(
        fn=answer_question,
        inputs=[msg_box, chatbot, domain_dropdown],
        outputs=[msg_box, chatbot, sources_panel],
    )
    clear_btn.click(
        fn=lambda: ("", [], "Ask a question to inspect retrieved chunks & FlashRank scores."),
        outputs=[msg_box, chatbot, sources_panel],
    )


if __name__ == "__main__":
    demo.launch()
