from datetime import date

import httpx
import respx

from crossloop.news.guardian_source import (
    SECTION_TOPIC,
    SECTIONS,
    GuardianArchiveProvider,
    archive_url,
    parse_archive_article_urls,
)

ARCHIVE_HTML = """
<html><body>
<a href="https://www.theguardian.com/football/2024/jan/01/story-one">One</a>
<a href="https://www.theguardian.com/football/2024/jan/01/story-one">One again</a>
<a href="/football/2024/jan/01/story-two">Two (relative)</a>
<a href="https://www.theguardian.com/football/2024/jan/02/story-three">Wrong date</a>
<a href="https://www.theguardian.com/football/2024/jan/01/all">Self link</a>
</body></html>
"""


def test_archive_url_uses_lowercase_month_abbreviation_and_zero_padded_day():
    assert (
        archive_url("football", date(2024, 1, 1))
        == "https://www.theguardian.com/football/2024/jan/01/all"
    )
    assert (
        archive_url("world", date(2024, 12, 5))
        == "https://www.theguardian.com/world/2024/dec/05/all"
    )


def test_section_topic_mapping_covers_all_sections():
    assert set(SECTION_TOPIC) == set(SECTIONS.values())
    assert SECTION_TOPIC["sport"] == "sports"
    assert SECTION_TOPIC["football"] == "sports"
    assert SECTION_TOPIC["film"] == "entertainment"
    assert SECTION_TOPIC["music"] == "entertainment"
    assert SECTION_TOPIC["culture"] == "entertainment"
    assert SECTION_TOPIC["tv-and-radio"] == "entertainment"
    assert SECTION_TOPIC["politics"] == "current_affairs"
    assert SECTION_TOPIC["business"] == "current_affairs"
    assert SECTION_TOPIC["technology"] == "current_affairs"
    assert SECTION_TOPIC["world"] == "current_affairs"


def test_parse_archive_article_urls_dedupes_and_filters_by_date():
    urls = parse_archive_article_urls(ARCHIVE_HTML, "football", date(2024, 1, 1))
    assert urls == [
        "https://www.theguardian.com/football/2024/jan/01/story-one",
        "https://www.theguardian.com/football/2024/jan/01/story-two",
    ]


@respx.mock
def test_fetch_section_returns_empty_on_404():
    respx.get("https://www.theguardian.com/football/2024/jan/01/all").mock(
        return_value=httpx.Response(404)
    )
    provider = GuardianArchiveProvider(user_agent="test-agent")
    articles, skipped = provider.fetch_section("football", date(2024, 1, 1))
    assert articles == []
    assert skipped == []


@respx.mock
def test_fetch_section_retries_on_rate_limit_then_succeeds():
    route = respx.get("https://www.theguardian.com/football/2024/jan/01/all").mock(
        side_effect=[httpx.Response(429), httpx.Response(200, text=ARCHIVE_HTML)]
    )
    article_route = respx.get(
        url__regex=r"https://www\.theguardian\.com/football/2024/jan/01/story-\w+"
    ).mock(return_value=httpx.Response(200, text="<html><body>not real content</body></html>"))
    provider = GuardianArchiveProvider(
        user_agent="test-agent", max_retries=1, retry_base_delay_seconds=0.01
    )
    provider.fetch_section("football", date(2024, 1, 1))
    assert route.call_count == 2
    assert article_route.called


@respx.mock
def test_fetch_section_skips_article_that_is_publisher_blocked():
    respx.get("https://www.theguardian.com/football/2024/jan/01/all").mock(
        return_value=httpx.Response(200, text=ARCHIVE_HTML)
    )
    respx.get("https://www.theguardian.com/football/2024/jan/01/story-one").mock(
        return_value=httpx.Response(403)
    )
    respx.get("https://www.theguardian.com/football/2024/jan/01/story-two").mock(
        return_value=httpx.Response(403)
    )
    provider = GuardianArchiveProvider(user_agent="test-agent", max_retries=0)
    articles, skipped = provider.fetch_section("football", date(2024, 1, 1))
    assert articles == []
    assert len(skipped) == 2
    assert all("fetch error" in s.reason for s in skipped)


@respx.mock
def test_fetch_section_respects_limit():
    respx.get("https://www.theguardian.com/football/2024/jan/01/all").mock(
        return_value=httpx.Response(200, text=ARCHIVE_HTML)
    )
    calls = []

    def article_side_effect(request):
        calls.append(str(request.url))
        return httpx.Response(200, text="<html><body>short</body></html>")

    respx.get(url__regex=r"https://www\.theguardian\.com/football/2024/jan/01/story-\w+").mock(
        side_effect=article_side_effect
    )
    provider = GuardianArchiveProvider(user_agent="test-agent")
    provider.fetch_section("football", date(2024, 1, 1), limit=1)
    assert len(calls) == 1
