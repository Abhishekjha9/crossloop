"""News ingestion boundary.

Phase 1: interface only. `NewsSource` (ABC) defines how future scrapers/APIs
will hand `NewsArticle` objects to the creator. No scraping is implemented
yet, and no news dates are hardcoded anywhere in this package.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

from crossloop.schemas.news import NewsArticle


class NewsIngestor(ABC):
    """Contract for turning one day's news into NewsArticle objects."""

    @abstractmethod
    def fetch(self, news_date: date) -> list[NewsArticle]:
        """Return all articles ingested for `news_date`."""
        raise NotImplementedError
