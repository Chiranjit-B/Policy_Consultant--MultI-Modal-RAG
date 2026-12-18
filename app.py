"""Streamlit chatbot UI for Policy Consultant — Multi-Modal Enterprise RAG."""

import time
import streamlit as st
from rag_pipeline.generation.generator import AnswerGenerator
from rag_pipeline.retrieval.hybrid import HybridRetriever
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
    "What is ZX Bank's daily wire transfer limit?",
    "What is the maximum repayment tenure and loan amount for a house loan?",
    "How do scholarships differ from grants at Cendara University?",
    "What are the key features of the Aventro Edge Sedan?",
    "Will using a non-certified high-wattage charger void my Velvera warranty?",
    "What is the maximum repayment tenure for a house loan at CloudWay-24?",
]

st.set_page_config(
    page_title="Policy Consultant — Enterprise RAG",
    page_icon="📘",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Qdrant, BM25, FlashRank & Gemini...")
def load_pipeline() -> tuple[HybridRetriever, AnswerGenerator]:
    """Initialize and cache retriever and generator across sessions."""
    retrieval_cfg = load_config("configs/retrieval.yaml")
    models_cfg = load_config("configs/models.yaml")
    retriever = HybridRetriever.from_config(retrieval_cfg, models_cfg)
    generator = AnswerGenerator.from_config(models_cfg)
    return retriever, generator


def _render_sources(contexts: list, routed_domain: str | None, latency_ms: float) -> None:
    domain_label = routed_domain or "GLOBAL (All 5 Enterprises)"
    st.caption(f"Domain Filter: **{domain_label}** | Latency: **{latency_ms:.0f} ms**")
    with st.expander(f"View Retrieved Sources & FlashRank Scores ({len(contexts)} chunks)"):
        for idx, ctx in enumerate(contexts, start=1):
            meta = ctx.chunk.metadata
            st.markdown(
                f"**{idx}. `{ctx.chunk.chunk_id}`** — "
                f"Score: `{ctx.score:.4f}` | Domain: `{meta.get('domain', '')}` | "
                f"Section: `{meta.get('section_path', 'N/A')}`"
            )
            st.text(ctx.chunk.content[:600] + ("..." if len(ctx.chunk.content) > 600 else ""))
            if idx < len(contexts):
                st.divider()


def main() -> None:
    st.title("📘 Policy Consultant — Multi-Modal Enterprise RAG")
    st.caption(
        "Hybrid Search (0.65 Dense Qdrant + 0.35 Sparse BM25) · "
        "FlashRank ONNX Reranker · Gemini 3.5 Flash-Lite · Grounded Citations"
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    with st.sidebar:
        st.header("Settings")
        selected_domain = st.selectbox("Domain Filter", DOMAINS, index=0)

        st.subheader("Try Sample Questions")
        for sample_q in SAMPLE_QUESTIONS:
            if st.button(sample_q, use_container_width=True):
                st.session_state.pending_question = sample_q

        st.divider()
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.markdown(
            "**Corpus:** 270 docs (`PDF`, `DOCX`, `PPTX`, `HTML`, `MD`) → 2,435 chunks across 5 enterprises."
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("contexts"):
                _render_sources(
                    msg["contexts"],
                    msg.get("routed_domain"),
                    msg.get("latency_ms", 0.0),
                )

    prompt = st.chat_input("Ask a policy, product, or compliance question...")
    if not prompt and st.session_state.pending_question:
        prompt = st.session_state.pending_question
        st.session_state.pending_question = None

    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    domain_override: str | None = None
    if selected_domain == "Auto-Detect":
        domain_override = None
        routed_domain = detect_domain(prompt)
    elif selected_domain == "All Domains (Global)":
        domain_override = None
        routed_domain = None
    else:
        domain_override = selected_domain
        routed_domain = selected_domain

    with st.chat_message("assistant"):
        with st.spinner("Searching & generating grounded answer..."):
            retriever, generator = load_pipeline()
            start = time.perf_counter()
            if selected_domain == "All Domains (Global)":
                # Force global search by bypassing auto-detection
                dense_res = retriever.dense_retriever.retrieve(
                    prompt, top_k=retriever.top_k, domain=None
                )
                sparse_res = retriever.sparse_retriever.retrieve(
                    prompt, top_k=retriever.top_k, domain=None
                )
                from rag_pipeline.retrieval.hybrid import reciprocal_rank_fusion

                fused = reciprocal_rank_fusion(
                    [dense_res, sparse_res],
                    k=retriever.rrf_k,
                    top_k=retriever.top_k,
                    weights=[retriever.dense_weight, retriever.sparse_weight],
                )
                contexts = (
                    retriever.reranker.rerank(prompt, fused, top_n=retriever.rerank_top_n)
                    if retriever.rerank_enabled and retriever.reranker is not None
                    else fused
                )
            else:
                contexts = retriever.retrieve(prompt, domain=domain_override)

            result = generator.generate(prompt, contexts)
            latency_ms = (time.perf_counter() - start) * 1000.0

            log_query_telemetry(
                query=prompt,
                routed_domain=routed_domain,
                latency_ms=latency_ms,
                contexts=result.contexts,
                answer=result.answer,
                model=result.metadata.get("model", ""),
            )

        st.markdown(result.answer)
        _render_sources(result.contexts, routed_domain, latency_ms)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "contexts": result.contexts,
            "routed_domain": routed_domain,
            "latency_ms": latency_ms,
        }
    )


if __name__ == "__main__":
    main()
