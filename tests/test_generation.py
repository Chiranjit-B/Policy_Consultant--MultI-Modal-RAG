"""Tests for context builder, prompt formatting, and answer generator."""

from unittest.mock import MagicMock, patch
from rag_pipeline.generation.context_builder import build_context_text
from rag_pipeline.generation.generator import AnswerGenerator
from rag_pipeline.utils.schemas import Chunk, RetrievedContext


def test_build_context_text_deduplicates_chunks() -> None:
    chunk = Chunk(
        chunk_id="c1",
        doc_id="d1",
        content="Sample fact.",
        chunk_index=0,
        metadata={"source_path": "datasets/a.md"},
    )
    contexts = [
        RetrievedContext(chunk=chunk, score=0.9),
        RetrievedContext(chunk=chunk, score=0.8),
    ]
    text = build_context_text(contexts)
    assert text.count("[c1]") == 1


@patch("rag_pipeline.generation.generator.OpenAI")
def test_answer_generator_calls_openai_and_returns_citations(
    mock_openai_cls: MagicMock, monkeypatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    mock_client = MagicMock()
    mock_msg = MagicMock()
    mock_msg.content = "The limit is $50,000 [c1]."
    mock_choice = MagicMock()
    mock_choice.message = mock_msg
    mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])
    mock_openai_cls.return_value = mock_client

    ctx = RetrievedContext(
        chunk=Chunk(chunk_id="c1", doc_id="d1", content="Limit is $50,000.", chunk_index=0),
        score=0.95,
    )
    gen = AnswerGenerator(model="gpt-4o-mini", temperature=0.1)
    result = gen.generate("What is the limit?", [ctx])

    assert result.answer == "The limit is $50,000 [c1]."
    assert len(result.contexts) == 1
    mock_client.chat.completions.create.assert_called_once()
