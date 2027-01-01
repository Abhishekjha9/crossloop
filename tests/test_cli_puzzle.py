from datetime import date

from typer.testing import CliRunner

import crossloop.cli as cli_module
from crossloop.schemas.construction import (
    ConstructionFailure,
    ConstructionResult,
    ConstructionStats,
)
from crossloop.schemas.puzzle import CrosswordPuzzle, CrosswordWord, NewsSource

runner = CliRunner()
NEWS_DATE = date(2024, 1, 1)


def _word(i: int, answer: str) -> CrosswordWord:
    return CrosswordWord(
        id=f"{i}A",
        direction="across",
        row=1,
        col=1,
        answer=answer,
        clue=f"Clue for word {i}",
        topic="sports",
        source=NewsSource(title="T", url="https://example.com", published_date=NEWS_DATE),
    )


def _success_result() -> ConstructionResult:
    words = [_word(i, f"ANSWER{chr(65 + i)}") for i in range(8)]
    puzzle = CrosswordPuzzle(
        puzzle_id="draft-2024-01-01",
        news_date=NEWS_DATE,
        grid=["#" * 9] * 9,
        words=words,
        plays=[],
    )
    return ConstructionResult(
        news_date=NEWS_DATE,
        puzzle=puzzle,
        stats=ConstructionStats(news_date=NEWS_DATE, seed=1, unique_answers_available=8),
    )


def _failure_result() -> ConstructionResult:
    return ConstructionResult(
        news_date=NEWS_DATE,
        failure=ConstructionFailure(
            reason="insufficient_unique_answers",
            message="need at least 8",
            unique_answers_available=3,
            seeds_tried=0,
            iterations=0,
            backtracks=0,
            deepest_progress=0,
        ),
    )


class FakePuzzlePipeline:
    def __init__(self, result):
        self._result = result
        self.calls = []

    def generate_puzzle(self, news_date, refresh=False, seed=None):
        self.calls.append((news_date, refresh, seed))
        return self._result


def test_generate_puzzle_command_reports_stats_on_success(monkeypatch):
    fake = FakePuzzlePipeline(_success_result())
    monkeypatch.setattr(cli_module, "_build_puzzle_pipeline", lambda seed=None: fake)
    result = runner.invoke(cli_module.app, ["generate-puzzle", "--date", "2024-01-01"])
    assert result.exit_code == 0
    assert "puzzle draft" in result.output


def test_generate_puzzle_command_reports_failure(monkeypatch):
    fake = FakePuzzlePipeline(_failure_result())
    monkeypatch.setattr(cli_module, "_build_puzzle_pipeline", lambda seed=None: fake)
    result = runner.invoke(cli_module.app, ["generate-puzzle", "--date", "2024-01-01"])
    assert result.exit_code == 1
    assert "construction failed" in result.output


def test_generate_puzzle_command_passes_seed(monkeypatch):
    fake = FakePuzzlePipeline(_success_result())
    monkeypatch.setattr(cli_module, "_build_puzzle_pipeline", lambda seed=None: fake)
    runner.invoke(cli_module.app, ["generate-puzzle", "--date", "2024-01-01", "--seed", "7"])
    assert fake.calls == [(NEWS_DATE, False, 7)]


def test_inspect_puzzle_command_reports_missing_draft(tmp_path, monkeypatch):
    monkeypatch.setenv("CROSSLOOP_DATA_DIR", str(tmp_path))
    result = runner.invoke(cli_module.app, ["inspect-puzzle", "--date", "2024-01-01"])
    assert result.exit_code == 1
    assert "no puzzle draft cached" in result.output


def test_inspect_puzzle_command_prints_grid_and_words(tmp_path, monkeypatch):
    from crossloop.storage import NewsStore

    monkeypatch.setenv("CROSSLOOP_DATA_DIR", str(tmp_path))
    store = NewsStore(tmp_path)
    store.save_puzzle_draft(_success_result())
    result = runner.invoke(cli_module.app, ["inspect-puzzle", "--date", "2024-01-01"])
    assert result.exit_code == 0
    assert "ANSWERA" in result.output
