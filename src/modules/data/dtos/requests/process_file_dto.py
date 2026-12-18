from pydantic import BaseModel, Field, HttpUrl

from .....contracts.data.article_source import ArticleSource


class ProcessFileDto(BaseModel):
    url: HttpUrl
    source: ArticleSource | None = Field(
        default=None, description="Select a scraper available for this URL. Defaults to domain-based selection."
    )

    class Config:
        from_attributes = True