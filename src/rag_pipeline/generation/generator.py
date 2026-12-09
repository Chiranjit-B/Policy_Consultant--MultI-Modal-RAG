"""LLM answer generator with citation support."""

import os
from typing import Any
from dotenv import load_dotenv
from openai import OpenAI
from rag_pipeline.generation.context_builder import build_context_text
from rag_pipeline.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from rag_pipeline.utils.schemas import GeneratedAnswer, RetrievedContext


class AnswerGenerator:
    """Generates grounded answers from retrieved contexts using OpenAI chat completions."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> None:
        load_dotenv()
        openai_key = os.getenv("OPENAI_API_KEY")
        if not openai_key:
            raise ValueError("OPENAI_API_KEY is missing in .env / environment.")

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=openai_key)

    @classmethod
    def from_config(cls, models_cfg: dict[str, Any]) -> "AnswerGenerator":
        """Build an AnswerGenerator from configs/models.yaml."""
        llm_cfg = models_cfg.get("llm", {})
        return cls(
            model=str(llm_cfg.get("model", "gpt-4o-mini")),
            temperature=float(llm_cfg.get("temperature", 0.1)),
            max_tokens=int(llm_cfg.get("max_tokens", 1024)),
        )

    def generate(
        self, question: str, contexts: list[RetrievedContext]
    ) -> GeneratedAnswer:
        """Build prompt from contexts and call the configured OpenAI model."""
        context_text = build_context_text(contexts)
        user_prompt = build_user_prompt(question, context_text)

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer_text = response.choices[0].message.content or ""
        return GeneratedAnswer(
            question=question,
            answer=answer_text,
            contexts=contexts,
            metadata={"model": self.model},
        )
