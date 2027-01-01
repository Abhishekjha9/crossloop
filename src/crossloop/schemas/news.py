"""News ingestion schemas: raw articles and extracted facts."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

Topic = str
"""One of: sports, entertainment, current_affairs, other."""

TOPICS = ("sports", "entertainment", "current_affairs", "other")


class NewsArticle(BaseModel):
    """A single ingested news article for a given news_date."""

    model_config = ConfigDict(frozen=True)

    article_id: str
    title: str
    url: HttpUrl
    published_date: date
    topic: str = Field(description="One of: sports, entertainment, current_affairs, other")
    headline: str
    body: str = Field(description="Full article text, if available")


class NewsFact(BaseModel):
    """A discrete, clue-able fact extracted from a NewsArticle."""

    model_config = ConfigDict(frozen=True)

    fact_id: str
    article_id: str
    topic: str
    statement: str = Field(description="The factual sentence the clue will be built from")
    entities: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
