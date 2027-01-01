from datetime import date

from typer.testing import CliRunner

import crossloop.cli as cli_module
from crossloop.schemas.clue import CandidatePool, ClueCandidate, GenerationStats, QualityScore

runner = CliRunner()

NEWS_DATE = date(2024, 1, 1)


def _candidate(answer: str, style: str) -> ClueCandidate:
    return ClueCandidate(
        candidate_id=f"{answer}-{style}",
        fact_id=f"f-{answer}",
        answer=answer,
        clue=f"A clue about some notable events ({style})",
        topic="sports",
        depth="article",
        style=style,
        answer_type="event",
        familiarity=0.5,
        answer_length=len(answer),
        source_article_id="a1",
        evidence=f"{answer} happened",
        quality=QualityScore(
            grounding=0.9, clarity=0.8, specificity=0.7, relevance=0.8, naturalness=0.8, total=0.8
        ),
    )


class FakeCluePipeline:
    def __init__(self):
        self.calls = []

    async def generate_clues(self, news_date, refresh=False):
        self.calls.append((news_date, refresh))
        return CandidatePool(
            news_date=news_date,
            candidates=[_candidate("CRICKET", "direct")],
            rejections=[],
            stats=GenerationStats(news_date=news_date, candidates_accepted=1, unique_answers=1),
        )


def test_generate_clues_command(monkeypatch):
    fake = FakeCluePipeline()
    monkeypatch.setattr(cli_module, "_build_clue_pipeline", lambda: fake)
    result = runner.invoke(cli_module.app, ["generate-clues", "--date", "2024-01-01"])
    assert result.exit_code == 0
    assert fake.calls == [(NEWS_DATE, False)]


def test_generate_clues_command_propagates_refresh(monkeypatch):
    fake = FakeCluePipeline()
    monkeypatch.setattr(cli_module, "_build_clue_pipeline", lambda: fake)
    result = runner.invoke(cli_module.app, ["generate-clues", "--date", "2024-01-01", "--refresh"])
    assert result.exit_code == 0
    assert fake.calls == [(NEWS_DATE, True)]


def test_generate_clues_command_reports_missing_fact_bank(monkeypatch):
    class FailingPipeline:
        async def generate_clues(self, news_date, refresh=False):
            raise RuntimeError("no fact bank cached for 2024-01-01; run extract-facts first")

    monkeypatch.setattr(cli_module, "_build_clue_pipeline", lambda: FailingPipeline())
    result = runner.invoke(cli_module.app, ["generate-clues", "--date", "2024-01-01"])
    assert result.exit_code == 1
    assert "no fact bank cached" in result.output


def test_inspect_clues_command_reports_missing_pool(tmp_path, monkeypatch):
    monkeypatch.setenv("CROSSLOOP_DATA_DIR", str(tmp_path))
    result = runner.invoke(cli_module.app, ["inspect-clues", "--date", "2024-01-01"])
    assert result.exit_code == 1
    assert "no clue pool cached" in result.output


def test_inspect_clues_command_prints_grouped_candidates(tmp_path, monkeypatch):
    from crossloop.storage import NewsStore

    monkeypatch.setenv("CROSSLOOP_DATA_DIR", str(tmp_path))
    store = NewsStore(tmp_path)
    store.save_candidate_pool(
        CandidatePool(
            news_date=NEWS_DATE,
            candidates=[_candidate("CRICKET", "direct"), _candidate("CRICKET", "descriptive")],
            rejections=[],
            stats=GenerationStats(news_date=NEWS_DATE, candidates_accepted=2, unique_answers=1),
        )
    )
    result = runner.invoke(cli_module.app, ["inspect-clues", "--date", "2024-01-01"])
    assert result.exit_code == 0
    assert "CRICKET" in result.output
    assert "2 variant(s)" in result.output
