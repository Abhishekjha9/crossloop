from datetime import date

from crossloop.news.acquisition import CategoryAcquirer
from crossloop.news.ingestion import NewsIngestor
from crossloop.schemas.news import AcquisitionStats, NewsAcquisitionResult, NewsArticle

NEWS_DATE = date(2024, 1, 1)


_TITLE_POOL = [
    "Parliament debates new spending bill",
    "Scientists discover ancient fossil remains",
    "Popular band announces world tour dates",
    "Stock markets rally after interest rate cut",
    "City council approves new housing project",
    "Researchers publish climate change study",
    "Championship match ends in dramatic fashion",
    "New museum exhibit opens to the public",
    "Technology firm unveils latest device",
    "Local team wins regional tournament",
]


def _article(article_id: str, topic: str, title: str | None = None) -> NewsArticle:
    pool_index = sum(ord(c) for c in article_id) % len(_TITLE_POOL)
    return NewsArticle(
        article_id=article_id,
        title=title or _TITLE_POOL[pool_index],
        url=f"https://example.com/{article_id}",
        source_name="Example",
        published_date=NEWS_DATE,
        topic=topic,
        body="A" * 500,
        full_text_available=True,
    )


class FakeGuardian:
    """Fake with a fetch_section(section, date, limit) interface."""

    def __init__(self, articles_by_section: dict[str, list[NewsArticle]]):
        self.articles_by_section = articles_by_section
        self.calls: list[tuple[str, int | None]] = []

    def fetch_section(self, section_slug, news_date, limit=None):
        self.calls.append((section_slug, limit))
        available = self.articles_by_section.get(section_slug, [])
        if limit is not None:
            available = available[:limit]
        return available, []


class FakeWikipedia(NewsIngestor):
    def __init__(self, articles: list[NewsArticle]):
        self.articles = articles
        self.fetch_calls = 0

    def fetch(self, news_date):
        self.fetch_calls += 1
        return NewsAcquisitionResult(
            news_date=news_date,
            articles=self.articles,
            skipped_articles=[],
            stats=AcquisitionStats(news_date=news_date),
        )


def _full_guardian(count_per_section: int = 10) -> FakeGuardian:
    by_section = {}
    for section, topic in [
        ("sport", "sports"),
        ("football", "sports"),
        ("film", "entertainment"),
        ("music", "entertainment"),
        ("culture", "entertainment"),
        ("tv-and-radio", "entertainment"),
        ("politics", "current_affairs"),
        ("business", "current_affairs"),
        ("technology", "current_affairs"),
        ("world", "current_affairs"),
    ]:
        by_section[section] = [_article(f"{section}-{i}", topic) for i in range(count_per_section)]
    return by_section


def test_stops_once_target_met_without_calling_every_section():
    by_section = _full_guardian()
    guardian = FakeGuardian(by_section)
    wikipedia = FakeWikipedia([])
    acquirer = CategoryAcquirer(guardian, wikipedia, target_per_topic=10)

    result = acquirer.fetch(NEWS_DATE)

    assert result.stats.by_topic == {"sports": 10, "entertainment": 10, "current_affairs": 10}
    assert result.stats.coverage_gaps == {}
    # sports has 2 sections; first section alone meets the target of 10.
    sports_calls = [c for c in guardian.calls if c[0] in ("sport", "football")]
    assert len(sports_calls) == 1
    assert wikipedia.fetch_calls == 0  # never needed, never called


def test_falls_back_to_wikipedia_when_guardian_insufficient():
    by_section = {"sport": [_article("sp-1", "sports")], "football": []}
    for section in [
        "film",
        "music",
        "culture",
        "tv-and-radio",
        "politics",
        "business",
        "technology",
        "world",
    ]:
        by_section[section] = []
    guardian = FakeGuardian(by_section)
    wikipedia_articles = [_article(f"wiki-sports-{i}", "sports") for i in range(20)]
    wikipedia = FakeWikipedia(wikipedia_articles)
    acquirer = CategoryAcquirer(guardian, wikipedia, target_per_topic=5)

    result = acquirer.fetch(NEWS_DATE)

    assert result.stats.by_topic["sports"] == 5
    assert wikipedia.fetch_calls == 1


def test_records_coverage_gap_without_fabricating_articles():
    by_section = {"sport": [_article("sp-1", "sports")], "football": []}
    for section in [
        "film",
        "music",
        "culture",
        "tv-and-radio",
        "politics",
        "business",
        "technology",
        "world",
    ]:
        by_section[section] = []
    guardian = FakeGuardian(by_section)
    wikipedia = FakeWikipedia([])  # nothing to supplement with either
    acquirer = CategoryAcquirer(guardian, wikipedia, target_per_topic=10)

    result = acquirer.fetch(NEWS_DATE)

    assert result.stats.by_topic["sports"] == 1
    assert result.stats.coverage_gaps["sports"] == 9
    assert result.stats.targets_by_topic["sports"] == 10


def test_cross_provider_dedup_drops_near_duplicate_from_supplement():
    by_section = {"sport": [_article("sp-1", "sports", title="Team wins the big final")]}
    for section in [
        "football",
        "film",
        "music",
        "culture",
        "tv-and-radio",
        "politics",
        "business",
        "technology",
        "world",
    ]:
        by_section[section] = []
    guardian = FakeGuardian(by_section)
    wikipedia_articles = [_article("wiki-1", "sports", title="Team wins the big final!")]
    wikipedia = FakeWikipedia(wikipedia_articles)
    acquirer = CategoryAcquirer(guardian, wikipedia, target_per_topic=5)

    result = acquirer.fetch(NEWS_DATE)

    assert result.stats.by_topic["sports"] == 1
    assert any("near-duplicate" in s.reason for s in result.skipped_articles)
