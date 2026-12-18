"""Source selection and filtering, including the legacy NULL representation."""
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from src.abstractions.interfaces.web_scraper_interface import IWebScraper
from src.core.security import verify_api_key
from src.modules.data.dependencies import get_data_service
from src.modules.data.entities import Article
from src.modules.data.routes import router
from src.modules.data.services.article_repository import ArticleRepository
from src.modules.data.services.data_service import DataService
from src.modules.data.services.web_scraper_factory import WebScraperFactory


DEFAULT = "DefaultWebScraper"
LINKEDIN = "LinkedInScraper"


def test_submission_uses_the_selected_scraper_and_rejects_unknown_names():
    factory = WebScraperFactory()
    default = factory.get_scraper("https://example.org/")
    default.scrape_url = AsyncMock(return_value={"title": "Page"})
    linkedin = Mock(spec=IWebScraper)
    linkedin.get_scraper_name.return_value = LINKEDIN
    linkedin.scrape_url.return_value = {"title": "Post"}
    factory.register("linkedin.com", linkedin)
    service = DataService(factory, Mock(), ArticleRepository())

    async def save(url, data, source):
        return Article(url=url, title=data["title"], source=source)

    service._save_to_database = AsyncMock(side_effect=save)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[verify_api_key] = lambda: None
    app.dependency_overrides[get_data_service] = lambda: service
    with TestClient(app) as client:
        url = "https://www.linkedin.com/post"
        auto = client.post("/process", json={"url": url})
        assert auto.json()["data"]["source"] == LINKEDIN
        explicit = client.post("/process", json={"url": url, "source": DEFAULT})
        assert explicit.json()["data"]["source"] == DEFAULT
        invalid = client.post("/process", json={"url": url, "source": "Unregistered"})
        assert invalid.json()["data"] is None
        assert service._save_to_database.await_count == 2
        assert client.get("/random-articles?source=%20").status_code == 422
        client.portal.call(default.close)


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_legacy_rows_match_default_and_all_sources():
    engine = create_engine("sqlite://")
    Article.__table__.create(engine)
    repository = ArticleRepository()
    with Session(engine) as db:
        session = Mock(
            execute=AsyncMock(side_effect=db.execute), add=db.add, flush=AsyncMock(side_effect=db.flush)
        )
        db.add(Article(title="Legacy", url="https://example.org/old"))
        for source in (DEFAULT, LINKEDIN):
            await repository.upsert_article(session, f"https://example.org/{source}", {"title": source}, source)

        for source, expected in [
            (None, {"Legacy", DEFAULT, LINKEDIN}),
            (DEFAULT, {"Legacy", DEFAULT}),
            (LINKEDIN, {LINKEDIN}),
            ("Unknown", set()),
        ]:
            articles = await repository.get_random_articles(session, source=source)
            assert {a.title for a in articles} == expected
            articles = await repository.get_all_articles(session, source=source)
            assert {a.title for a in articles} == expected

        updated = await repository.upsert_article(session, "https://example.org/old", {"title": "Updated"}, LINKEDIN)
        assert updated.source == LINKEDIN
        assert len(await repository.get_all_articles(session)) == 3
