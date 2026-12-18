"""Optional end-to-end coverage with TEST_DATABASE_URL pointing to PostgreSQL with pgvector."""
import os
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.abstractions.interfaces.web_scraper_interface import IWebScraper
from src.core.cache_service import cache_service
from src.core.config import get_settings
from src.core.security import verify_api_key
from src.modules.data.dependencies import get_data_service
from src.modules.data.entities import Article, Base
from src.modules.data.routes import router
from src.modules.data.services.article_repository import ArticleRepository
from src.modules.data.services.data_service import DataService
from src.modules.data.services.embedding_service import EmbeddingService
from src.modules.data.services.web_scraper_factory import WebScraperFactory


DEFAULT = "DefaultWebScraper"
LINKEDIN = "LinkedInScraper"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(monkeypatch):
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to run pgvector source tests")

    async def scrape(url):
        title = url.rsplit("/", 1)[-1]
        return {"title": title, "article_text_paragraphs": [title]}

    async def embed(content):
        # The LinkedIn row ranks first globally and must not consume a default-only limit.
        return [1.0, {"old": 2.0, "new": 1.0}.get(content, 0.0)] + [0.0] * 1022

    async def scrape_default(url):
        if "linkedin.com" in url:
            return {"title": "Empty page", "article_text_paragraphs": []}
        return await scrape(url)

    factory = WebScraperFactory()
    default = factory.get_scraper("https://example.org/")
    default.scrape_url = scrape_default
    linkedin = Mock(spec=IWebScraper)
    linkedin.get_scraper_name.return_value = f" {LINKEDIN} "
    linkedin.scrape_url = scrape
    factory.register("www.linkedin.com", linkedin)
    embeddings = EmbeddingService()
    embeddings.generate_embedding = embed
    monkeypatch.setattr(get_settings(), "QUEUE_ENABLED", False)
    engine = create_async_engine(url.replace("postgresql://", "postgresql+asyncpg://"))
    try:
        async with engine.connect() as connection:
            # All DDL and writes roll back when this connection closes.
            schema = "source_test_" + uuid4().hex
            await connection.execute(text(f"CREATE SCHEMA {schema}"))
            await connection.execute(text(f"SET LOCAL search_path TO {schema}, public"))
            await connection.run_sync(Base.metadata.create_all, checkfirst=False)
            sessions = async_sessionmaker(connection, expire_on_commit=False)
            service = DataService(factory, embeddings, ArticleRepository(), sessions)
            app = FastAPI()
            app.include_router(router)
            app.dependency_overrides[verify_api_key] = lambda: None
            app.dependency_overrides[get_data_service] = lambda: service

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
                for path, expected in [
                    ("example.org/old", DEFAULT),
                    ("example.org/new", DEFAULT),
                    ("linkedin.com/post", LINKEDIN),
                ]:
                    response = await api.post("/process", json={"url": f"https://{path}"})
                    assert response.json()["data"]["source"] == expected
                await connection.execute(update(Article).where(Article.title == "old").values(source=None))
                yield api
    finally:
        await engine.dispose()
        await default.close()


@pytest.mark.anyio
async def test_source_filters_rank_before_limit_and_label_legacy_results(client):
    legacy = ("old", DEFAULT)
    recent = ("new", DEFAULT)
    post = ("post", LINKEDIN)
    for filters, expected in [
        ({}, [post, recent, legacy]),
        ({"source": None}, [post, recent, legacy]),
        ({"source": DEFAULT}, [recent, legacy]),
        ({"source": "defaultWebScraper", "limit": 1}, [recent]),
        ({"source": LINKEDIN}, [post]),
        ({"source": "Unknown"}, []),
    ]:
        articles = await client.post("/search-similar", json={"url": "https://example.org/query", **filters})
        paragraphs = await client.post("/search-similar-paragraphs", json={"text": "query", "min_words": 1, **filters})
        assert [(a["title"], a["source"]) for a in articles.json()["data"]["similar_articles"]] == expected
        assert [(p["article_title"], p["source"]) for p in paragraphs.json()["data"]["similar_paragraphs"]] == expected

    sample = await client.get("/random-articles", params={"source": DEFAULT})
    assert {(a["title"], a["source"]) for a in sample.json()["data"]["articles"]} == {legacy, recent}
    bulk = await client.post("/compute-article-embeddings", params={"source": LINKEDIN})
    assert bulk.json()["data"]["total_articles"] == 1


@pytest.mark.anyio
async def test_reclassification_removes_stale_vectors_and_backfills_by_source(client, monkeypatch):
    clear = AsyncMock()
    monkeypatch.setattr(cache_service, "clear_all_similarity_cache", clear)
    response = await client.post("/process", json={"url": "https://linkedin.com/post", "source": DEFAULT})
    assert response.json()["data"]["source"] == DEFAULT
    clear.assert_awaited_once()

    results = await client.post("/search-similar", json={"url": "https://example.org/query"})
    assert [a["title"] for a in results.json()["data"]["similar_articles"]] == ["new", "old"]
    for source, count in [(LINKEDIN, 0), (DEFAULT, 1)]:
        res = await client.post("/process-articles-without-embeddings", params={"source": source})
        assert res.json()["data"]["total_found"] == count
        assert res.json()["data"]["processed"] == count
    sample = await client.get("/random-articles", params={"source": LINKEDIN})
    assert sample.json()["data"]["articles"] == []
