"""Verify source filters reach retrieval through both RAG endpoints."""
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.abstractions.interfaces.llm_provider_interface import ILLMProvider
from src.contracts.data import SearchSimilarParagraphsResponseDto, SimilarParagraph
from src.core.base_dtos import ResponseDto
from src.core.security import verify_api_key
from src.modules.rag import register_rag_module
from src.modules.rag.dependencies import get_llm_provider
from src.modules.rag.services import rag_service


@pytest.mark.parametrize("filters", [{}, {"source": None}, {"source": "LinkedInScraper"}])
def test_rag_forwards_source_filter_and_preserves_citations(monkeypatch, filters):
    paragraph = SimilarParagraph(
        paragraph_id=1, article_id=2, article_title="Article title",
        article_url="https://example.org/article", source="LinkedInScraper",
        content="Relevant text", similarity_score=0.9, order_index=0,
    )
    result = SearchSimilarParagraphsResponseDto(query_text="query", similar_paragraphs=[paragraph])
    send = AsyncMock(return_value=ResponseDto.success(result))
    monkeypatch.setattr(rag_service, "bus_send", send)

    provider = Mock(spec=ILLMProvider)
    provider.chat_completion.return_value = {"choices": [{"message": {"content": "Answer"}}]}
    provider.calculate_cost.return_value = 0.0
    app = FastAPI()
    register_rag_module(app)
    app.dependency_overrides[verify_api_key] = lambda: None
    app.dependency_overrides[get_llm_provider] = lambda: provider

    with TestClient(app) as client:
        context = client.post("/api/rag/search-context", json={"text": "query", **filters})
        answer = client.post("/api/rag/ask-with-context", json={"question": "query", **filters})

    assert context.json()["data"]["similar_paragraphs"][0]["source"] == paragraph.source
    assert answer.json()["data"]["sources"] == [paragraph.article_title]
    assert [call.kwargs["request"].source for call in send.await_args_list] == [filters.get("source")] * 2
