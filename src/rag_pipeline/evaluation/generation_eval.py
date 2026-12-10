"""Generation evaluation: citation validity, supporting-fact coverage, and optional Gemini judge."""

import json
import os
import re
from typing import Any
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from rag_pipeline.utils.schemas import GeneratedAnswer

CITATION_PATTERN = re.compile(r"\[([^\[\]]*?chunk_\d+)\]")


def _word_overlap_recall(answer: str, reference_facts: list[str]) -> float:
    if not reference_facts:
        return 0.0
    answer_tokens = set(re.findall(r"[a-z0-9]+", answer.lower()))
    ref_tokens = set(re.findall(r"[a-z0-9]+", " ".join(reference_facts).lower()))
    ref_tokens = {t for t in ref_tokens if len(t) > 2}
    if not ref_tokens:
        return 0.0
    return len(answer_tokens & ref_tokens) / len(ref_tokens)


def _citation_matches_context(cited: str, valid_ids: set[str]) -> bool:
    if cited in valid_ids:
        return True
    return any(vid.endswith(f"::{cited}") or vid.endswith(cited) for vid in valid_ids)


def evaluate_answer(
    generated: GeneratedAnswer,
    supporting_facts: list[str],
    use_llm_judge: bool = False,
    judge_model: str = "gemini-3.5-flash-lite",
) -> dict[str, float]:
    """Evaluate answer grounding, citation validity, and fact coverage."""
    cited_ids = CITATION_PATTERN.findall(generated.answer)
    valid_context_ids = {ctx.chunk.chunk_id for ctx in generated.contexts}
    has_citation = 1.0 if cited_ids else 0.0
    valid_citation_rate = (
        sum(1 for cid in cited_ids if _citation_matches_context(cid, valid_context_ids))
        / len(cited_ids)
        if cited_ids
        else 0.0
    )

    metrics: dict[str, float] = {
        "has_citation": has_citation,
        "valid_citation_rate": round(valid_citation_rate, 4),
        "fact_token_recall": round(
            _word_overlap_recall(generated.answer, supporting_facts), 4
        ),
    }

    if use_llm_judge:
        judge_scores = _llm_judge(generated, supporting_facts, model=judge_model)
        metrics.update(judge_scores)

    return metrics


def _llm_judge(
    generated: GeneratedAnswer,
    supporting_facts: list[str],
    model: str = "gemini-3.5-flash-lite",
) -> dict[str, float]:
    """Score faithfulness and correctness from 0.0 to 1.0 using a Gemini judge."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required when use_llm_judge=True.")

    client = genai.Client(api_key=api_key)
    context_blob = "\n\n".join(c.chunk.content for c in generated.contexts)
    facts_blob = "\n".join(f"- {f}" for f in supporting_facts)
    prompt = (
        "Return strict JSON with keys 'faithfulness' (0.0-1.0, answer supported by context) "
        "and 'correctness' (0.0-1.0, answer covers reference facts).\n\n"
        f"Question: {generated.question}\n\n"
        f"Context:\n{context_blob}\n\n"
        f"Reference Facts:\n{facts_blob}\n\n"
        f"Generated Answer:\n{generated.answer}"
    )
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=genai_types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    raw = resp.text or "{}"
    parsed: dict[str, Any] = json.loads(raw)
    return {
        "judge_faithfulness": float(parsed.get("faithfulness", 0.0)),
        "judge_correctness": float(parsed.get("correctness", 0.0)),
    }
