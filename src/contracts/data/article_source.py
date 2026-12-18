"""Source identifiers shared by article ingestion and retrieval."""
from typing import Annotated

from pydantic import AfterValidator, StringConstraints, TypeAdapter


DEFAULT_ARTICLE_SOURCE = "DefaultWebScraper"
SOURCE_MAX_LENGTH = 100


def _canonical_name(name: str) -> str:
    # The original default scraper reported its name in lower camel case.
    return DEFAULT_ARTICLE_SOURCE if name == "defaultWebScraper" else name


ArticleSource = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=SOURCE_MAX_LENGTH),
    AfterValidator(_canonical_name),
]
_source_adapter = TypeAdapter(ArticleSource)


def effective_source(name: str | None) -> str:
    """Use the same names for scraper identifiers and API filters. NULL rows predate tracking."""
    if name is None:
        return DEFAULT_ARTICLE_SOURCE
    return _source_adapter.validate_python(name)
