import json
from datetime import date

from typer.testing import CliRunner

import crossloop.cli as cli_module
from crossloop.construction.puzzle_constructor import PuzzleConstructor
from crossloop.construction.solver import SearchConfig
from crossloop.player.agent import PlaySession
from crossloop.player.exceptions import PlayerExecutionError
from crossloop.schemas.clue import CandidatePool, ClueCandidate, GenerationStats, QualityScore
from crossloop.schemas.gameplay import PlayTelemetry, SimulationResult
from crossloop.schemas.news import AcquisitionStats, NewsAcquisitionResult, NewsArticle
from crossloop.schemas.play import PlayResult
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
        clue=f"Clue {i}",
        topic="sports",
        source=NewsSource(title="T", url="https://example.com", published_date=NEWS_DATE),
    )


def _puzzle_file(tmp_path):
    words = [_word(i, f"ANSWER{chr(65 + i)}") for i in range(8)]
    puzzle = CrosswordPuzzle(
        puzzle_id="draft-1", news_date=NEWS_DATE, grid=["#" * 9] * 9, words=words, plays=[]
    )
    path = tmp_path / "puzzle.json"
    path.write_text(json.dumps(puzzle.to_official_dict()))
    return path, puzzle


def _telemetry(persona: str) -> PlayTelemetry:
    return PlayTelemetry(
        persona=persona, puzzle_id="draft-1", news_date=NEWS_DATE, model_name="m",
        prompt_version="v1", steps=[], llm_requests=1, total_latency_seconds=0.1, total_tokens=10,
    )  # fmt: skip


class FakePipeline:
    def __init__(self, session=None, simulation=None, raises=None):
        self.session = session
        self.simulation = simulation
        self.raises = raises
        self.play_calls = []
        self.simulate_calls = []

    async def play_persona(self, puzzle, persona_name, articles, refresh=False):
        self.play_calls.append((persona_name, refresh))
        if self.raises:
            raise self.raises
        return self.session

    async def simulate_all(self, puzzle, articles, refresh=False):
        self.simulate_calls.append(refresh)
        if self.raises:
            raise self.raises
        return self.simulation


def _seed_acquisition(monkeypatch, tmp_path):
    monkeypatch.setenv("CROSSLOOP_DATA_DIR", str(tmp_path / "data"))
    from crossloop.storage import NewsStore

    store = NewsStore(tmp_path / "data")
    store.save_acquisition(
        NewsAcquisitionResult(
            news_date=NEWS_DATE,
            articles=[
                NewsArticle(
                    article_id="a1",
                    title="H",
                    url="https://example.com/a1",
                    source_name="E",
                    published_date=NEWS_DATE,
                    topic="sports",
                    body="x" * 200,
                    full_text_available=True,
                )  # fmt: skip
            ],
            skipped_articles=[],
            stats=AcquisitionStats(news_date=NEWS_DATE),
        )
    )


def test_play_command_reports_result(tmp_path, monkeypatch):
    puzzle_path, puzzle = _puzzle_file(tmp_path)
    _seed_acquisition(monkeypatch, tmp_path)
    result = PlayResult(persona="sports_fan", attempts=[], gave_up=False, words_solved=3)
    fake = FakePipeline(session=PlaySession(result=result, telemetry=_telemetry("sports_fan")))
    monkeypatch.setattr(cli_module, "_build_player_pipeline", lambda: fake)

    cli_result = runner.invoke(
        cli_module.app, ["play", "--puzzle", str(puzzle_path), "--persona", "sports_fan"]
    )
    assert cli_result.exit_code == 0
    assert "words_solved" in cli_result.output
    assert fake.play_calls == [("sports_fan", False)]


def test_play_command_rejects_unknown_persona(tmp_path, monkeypatch):
    puzzle_path, _ = _puzzle_file(tmp_path)
    _seed_acquisition(monkeypatch, tmp_path)
    monkeypatch.setattr(cli_module, "_build_player_pipeline", lambda: FakePipeline())
    cli_result = runner.invoke(
        cli_module.app, ["play", "--puzzle", str(puzzle_path), "--persona", "not_a_persona"]
    )
    assert cli_result.exit_code != 0


def test_play_command_reports_execution_failure(tmp_path, monkeypatch):
    puzzle_path, _ = _puzzle_file(tmp_path)
    _seed_acquisition(monkeypatch, tmp_path)
    fake = FakePipeline(raises=PlayerExecutionError("boom"))
    monkeypatch.setattr(cli_module, "_build_player_pipeline", lambda: fake)
    cli_result = runner.invoke(
        cli_module.app, ["play", "--puzzle", str(puzzle_path), "--persona", "sports_fan"]
    )
    assert cli_result.exit_code == 1
    assert "player execution failed" in cli_result.output


def test_play_command_requires_ingested_news(tmp_path, monkeypatch):
    puzzle_path, _ = _puzzle_file(tmp_path)
    monkeypatch.setenv("CROSSLOOP_DATA_DIR", str(tmp_path / "empty_data"))
    monkeypatch.setattr(cli_module, "_build_player_pipeline", lambda: FakePipeline())
    cli_result = runner.invoke(
        cli_module.app, ["play", "--puzzle", str(puzzle_path), "--persona", "sports_fan"]
    )
    assert cli_result.exit_code == 1
    assert "no ingested articles cached" in cli_result.output


def _real_puzzle_file(tmp_path):
    """A structurally real, officially-valid puzzle (built via the actual
    Phase 4 constructor) -- needed here because this test runs the real
    vendored checker against the output.
    """
    answers = ["TRAILER", "WICKET", "ALBUM", "BUDGET", "MEDAL", "MERGER", "ACTOR", "SINGER"]
    topics = ["sports", "entertainment", "current_affairs"]
    articles = [
        NewsArticle(
            article_id=f"a{i}",
            title=f"Headline {i}",
            url=f"https://example.com/a{i}",
            source_name="E",
            published_date=NEWS_DATE,
            topic=topics[i % 3],
            body="x" * 500,
            full_text_available=True,
        )  # fmt: skip
        for i in range(len(answers))
    ]
    candidates = [
        ClueCandidate(
            candidate_id=f"c-{a}",
            fact_id=f"f-{a}",
            answer=a,
            clue=f"A clue about {topics[i % 3]}",
            topic=topics[i % 3],
            depth="article",
            style="direct",
            answer_type="concept",
            familiarity=0.5,
            answer_length=len(a),
            source_article_id=f"a{i}",
            evidence="x",
            quality=QualityScore(
                grounding=0.8,
                clarity=0.8,
                specificity=0.8,
                relevance=0.8,
                naturalness=0.8,
                total=0.8,
            ),
        )  # fmt: skip
        for i, a in enumerate(answers)
    ]
    pool = CandidatePool(
        news_date=NEWS_DATE,
        candidates=candidates,
        rejections=[],
        stats=GenerationStats(news_date=NEWS_DATE),
    )
    acquisition = NewsAcquisitionResult(
        news_date=NEWS_DATE,
        articles=articles,
        skipped_articles=[],
        stats=AcquisitionStats(news_date=NEWS_DATE),
    )
    result = PuzzleConstructor().construct(
        NEWS_DATE, pool, acquisition, "final-1", SearchConfig(seed=1, max_layouts=3)
    )
    assert result.puzzle is not None
    path = tmp_path / "real_puzzle.json"
    path.write_text(json.dumps(result.puzzle.to_official_dict()))
    return path, result.puzzle


def test_simulate_command_writes_official_json_and_reports_pass(tmp_path, monkeypatch):
    puzzle_path, puzzle = _real_puzzle_file(tmp_path)
    _seed_acquisition(monkeypatch, tmp_path)

    persona_names = ("sports_fan", "entertainment_fan", "current_affairs_fan")
    attempts = [{"word": w.id, "guess": w.answer} for w in puzzle.words]
    plays = [
        PlayResult(persona=p, attempts=attempts, gave_up=False, words_solved=8)
        for p in persona_names
    ]
    simulation = SimulationResult(
        news_date=NEWS_DATE,
        puzzle_id="draft-1",
        plays=plays,
        telemetry=[_telemetry(p) for p in persona_names],
    )
    fake = FakePipeline(simulation=simulation)
    monkeypatch.setattr(cli_module, "_build_player_pipeline", lambda: fake)

    output_path = tmp_path / "out.json"
    cli_result = runner.invoke(
        cli_module.app,
        ["simulate", "--puzzle", str(puzzle_path), "--output", str(output_path)],
    )
    assert cli_result.exit_code == 0
    assert "PASS" in cli_result.output
    assert output_path.exists()
    written = json.loads(output_path.read_text())
    assert len(written["plays"]) == 3
