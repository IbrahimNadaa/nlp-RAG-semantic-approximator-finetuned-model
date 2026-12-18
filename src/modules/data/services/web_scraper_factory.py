"""
Factory for resolving the appropriate IWebScraper implementation based on URL domain.
"""
from typing import Optional
from urllib.parse import urlparse

from ....abstractions.interfaces.web_scraper_interface import IWebScraper
from ....contracts.data.article_source import effective_source
from .web_scraper import DefaultWebScraper


class WebScraperFactory:
    """
    Resolves IWebScraper implementations by matching the URL domain
    against a registered domain-to-scraper mapping.
    Falls back to the DefaultWebScraper when no match is found.
    """

    def __init__(self) -> None:
        self._domain_map: dict[str, IWebScraper] = {}
        self._default_scraper: IWebScraper = DefaultWebScraper()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    def register(self, domain: str, scraper: IWebScraper) -> None:
        """
        Register a scraper instance for a specific domain.

        Args:
            domain: The domain to associate (e.g. "example.com").
            scraper: An IWebScraper implementation instance.
        """
        self._domain_map[domain.lower().removeprefix("www.")] = scraper

    def set_default_scraper(self, scraper: IWebScraper) -> None:
        """Override the default fallback scraper."""
        self._default_scraper = scraper

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------
    def get_scraper(self, url: str, source: Optional[str] = None) -> IWebScraper:
        """
        Return the scraper registered for the URL's domain.
        Falls back to the default scraper if the domain is not registered.

        Args:
            url: The target URL.
            source: Optionally select the domain scraper or the default by name.

        Returns:
            An IWebScraper instance appropriate for the URL's domain.
        """
        domain = self._extract_domain(url)
        scraper = self._domain_map.get(domain or "", self._default_scraper)
        if source is None or source == effective_source(scraper.get_scraper_name()):
            return scraper
        if source == effective_source(self._default_scraper.get_scraper_name()):
            return self._default_scraper
        raise ValueError(f"Scraper '{source}' is unavailable for this URL")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_domain(url: str) -> Optional[str]:
        """Extract the hostname (without www.) from the URL."""
        try:
            parsed = urlparse(url)
            hostname = parsed.hostname or ""
            if hostname.startswith("www."):
                hostname = hostname[4:]
            return hostname.lower() if hostname else None
        except Exception:
            return None
