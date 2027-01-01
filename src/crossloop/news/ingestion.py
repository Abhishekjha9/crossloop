"""News ingestion boundary.

`NewsIngestor` defines how concrete sources (Wikipedia Current Events +
publisher archives today; others later) hand grounded `NewsArticle` objects
to the creator. No news dates are hardcoded in this package, and no source
may fabricate an article or its metadata — see
`crossloop.news.wikipedia_source` for the reference implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

from crossloop.schemas.news import NewsAcquisitionResult


class NewsIngestor(ABC):
    """Contract for turning one day's news into a NewsAcquisitionResult."""

    @abstractmethod
    def fetch(self, news_date: date) -> NewsAcquisitionResult:
        """Return all articles (and what was skipped/why) for `news_date`."""
        raise NotImplementedError
