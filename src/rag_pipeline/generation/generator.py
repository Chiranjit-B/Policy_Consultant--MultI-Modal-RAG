"""Gemini LLM answer generator with citation support and bounded retries."""

import os
import random
import time
from typing import Any
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from rag_pipeline.generation.context_builder import build_context_text
from rag_pipeline.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from rag_pipeline.utils.logging import get_logger
from rag_pipeline.utils.schemas import GeneratedAnswer, RetrievedContext

logger = get_logger(__name__)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return code == 429 or (isinstance(code, int) and code >= 500)
    return False


class AnswerGenerator:
    """Generates grounded answers from retrieved contexts using Google Gemini."""

    def __init__(
        self,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 16.0,
    ) -> None:
        load_dotenv()
        gemini_key = os.getenv("GEMINI_API_KEY")
        if not gemini_key:
            raise ValueError("GEMINI_API_KEY is missing in .env / environment.")

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max(0, max_retries)
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.client = genai.Client(api_key=gemini_key)

    @classmethod
    def from_config(cls, models_cfg: dict[str, Any]) -> "AnswerGenerator":
        """Build an AnswerGenerator from configs/models.yaml."""
        llm_cfg = models_cfg.get("llm", {})
        return cls(
            model=str(llm_cfg.get("model", "gemini-3.5-flash-lite")),
            temperature=float(llm_cfg.get("temperature", 0.1)),
            max_tokens=int(llm_cfg.get("max_tokens", 1024)),
            max_retries=int(llm_cfg.get("max_retries", 3)),
            base_delay=float(llm_cfg.get("base_delay", 1.0)),
            max_delay=float(llm_cfg.get("max_delay", 16.0)),
        )

    def _call_with_retry(self, user_prompt: str) -> Any:
        """Call Gemini generate_content with bounded exponential backoff + jitter."""
        config = genai_types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
        )
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
            except Exception as exc:
                last_exc = exc
                if not _is_retryable(exc) or attempt >= self.max_retries:
                    raise
                delay = min(self.max_delay, self.base_delay * (2**attempt))
                delay += random.uniform(0.0, 0.25 * self.base_delay)
                logger.warning(
                    "Gemini call failed (%s); retrying attempt %d/%d in %.2fs",
                    type(exc).__name__,
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                time.sleep(delay)

        assert last_exc is not None
        raise last_exc

    def generate(
        self, question: str, contexts: list[RetrievedContext]
    ) -> GeneratedAnswer:
        """Build prompt from contexts and call the configured Gemini model."""
        context_text = build_context_text(contexts)
        user_prompt = build_user_prompt(question, context_text)

        response = self._call_with_retry(user_prompt)
        answer_text = response.text or ""
        return GeneratedAnswer(
            question=question,
            answer=answer_text,
            contexts=contexts,
            metadata={"model": self.model},
        )
