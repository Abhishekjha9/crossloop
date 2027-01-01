from datetime import date

from typer.testing import CliRunner

import crossloop.cli as cli_module
from crossloop.schemas.news import (
    AcquisitionStats,
    ExtractionStats,
    FactBank,
    NewsAcquisitionResult,
)

runner = CliRunner()


class FakePipeline:
    def __init__(self):
        self.ingest_calls = []
        self.inspect_calls = []

    def ingest(self, news_date, refresh=False):
        self.ingest_calls.append((news_date, refresh))
        return NewsAcquisitionResult(
            news_date=news_date,
            articles=[],
            skipped_articles=[],
            stats=AcquisitionStats(news_date=news_date, candidates_found=3),
        )

    async def extract_facts(self, news_date, refresh=False):
        return FactBank(
            news_date=news_date,
            facts=[],
            alternates=[],
            rejections=[],
            stats=ExtractionStats(news_date=news_date),
        )

    async def prepare_news(self, news_date, refresh=False):
        return await self.extract_facts(news_date, refresh=refresh)

    def inspect(self, news_date):
        self.inspect_calls.append(news_date)
        return {"acquisition": None, "fact_bank": None}


def test_ingest_command_invokes_pipeline(monkeypatch):
    fake = FakePipeline()
    monkeypatch.setattr(cli_module, "_build_pipeline", lambda **_: fake)
    result = runner.invoke(cli_module.app, ["ingest", "--date", "2024-01-01"])
    assert result.exit_code == 0
    assert fake.ingest_calls == [(date(2024, 1, 1), False)]


def test_ingest_command_rejects_bad_date(monkeypatch):
    monkeypatch.setattr(cli_module, "_build_pipeline", lambda **_: FakePipeline())
    result = runner.invoke(cli_module.app, ["ingest", "--date", "not-a-date"])
    assert result.exit_code != 0


def test_extract_facts_command_runs(monkeypatch):
    monkeypatch.setattr(cli_module, "_build_pipeline", lambda **_: FakePipeline())
    result = runner.invoke(cli_module.app, ["extract-facts", "--date", "2024-01-01"])
    assert result.exit_code == 0


def test_inspect_news_command_reports_empty_cache(monkeypatch):
    fake = FakePipeline()
    monkeypatch.setattr(cli_module, "_build_pipeline", lambda **_: fake)
    result = runner.invoke(cli_module.app, ["inspect-news", "--date", "2024-01-01"])
    assert result.exit_code == 0
    assert "no ingested articles cached" in result.output
