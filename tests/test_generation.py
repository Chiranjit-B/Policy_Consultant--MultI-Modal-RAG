"""Tests for context builder, prompt formatting, and Gemini answer generator retries."""

from unittest.mock import MagicMock, patch
import pytest
from google.genai import errors as genai_errors
from rag_pipeline.generation.context_builder import build_context_text
from rag_pipeline.generation.generator import AnswerGenerator
from rag_pipeline.utils.schemas import Chunk, RetrievedContext


def _mock_response(text: str) -> MagicMock:
    return MagicMock(text=text)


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


@patch("rag_pipeline.generation.generator.genai.Client")
def test_answer_generator_calls_gemini_and_returns_citations(
    mock_client_cls: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _mock_response(
        "The limit is $50,000 [c1]."
    )
    mock_client_cls.return_value = mock_client

    ctx = RetrievedContext(
        chunk=Chunk(chunk_id="c1", doc_id="d1", content="Limit is $50,000.", chunk_index=0),
        score=0.95,
    )
    gen = AnswerGenerator(model="gemini-3.5-flash-lite", temperature=0.1)
    result = gen.generate("What is the limit?", [ctx])

    assert result.answer == "The limit is $50,000 [c1]."
    assert result.metadata["model"] == "gemini-3.5-flash-lite"
    assert len(result.contexts) == 1
    mock_client.models.generate_content.assert_called_once()


@patch("rag_pipeline.generation.generator.time.sleep")
@patch("rag_pipeline.generation.generator.genai.Client")
def test_answer_generator_retries_transient_errors_then_succeeds(
    mock_client_cls: MagicMock,
    mock_sleep: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    rate_err = genai_errors.APIError(429, {"error": {"message": "rate limit"}})
    timeout_err = TimeoutError("timed out")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        rate_err,
        timeout_err,
        _mock_response("Recovered answer [c1]."),
    ]
    mock_client_cls.return_value = mock_client

    ctx = RetrievedContext(
        chunk=Chunk(chunk_id="c1", doc_id="d1", content="Fact.", chunk_index=0),
        score=0.9,
    )
    gen = AnswerGenerator(max_retries=3, base_delay=0.5, max_delay=4.0)
    result = gen.generate("Question?", [ctx])

    assert result.answer == "Recovered answer [c1]."
    assert mock_client.models.generate_content.call_count == 3
    assert mock_sleep.call_count == 2


@patch("rag_pipeline.generation.generator.time.sleep")
@patch("rag_pipeline.generation.generator.genai.Client")
def test_answer_generator_fails_fast_on_non_retryable_error(
    mock_client_cls: MagicMock,
    mock_sleep: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    auth_err = genai_errors.APIError(401, {"error": {"message": "invalid key"}})

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = auth_err
    mock_client_cls.return_value = mock_client

    gen = AnswerGenerator(max_retries=3)
    with pytest.raises(genai_errors.APIError):
        gen.generate("Question?", [])

    assert mock_client.models.generate_content.call_count == 1
    mock_sleep.assert_not_called()


@patch("rag_pipeline.generation.generator.time.sleep")
@patch("rag_pipeline.generation.generator.genai.Client")
def test_answer_generator_raises_after_exhausting_retries(
    mock_client_cls: MagicMock,
    mock_sleep: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    server_err = genai_errors.APIError(503, {"error": {"message": "unavailable"}})

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = server_err
    mock_client_cls.return_value = mock_client

    gen = AnswerGenerator(max_retries=2, base_delay=0.1)
    with pytest.raises(genai_errors.APIError):
        gen.generate("Question?", [])

    assert mock_client.models.generate_content.call_count == 3
    assert mock_sleep.call_count == 2
