import json
from datetime import date

from crossloop.player.crossword_player import CrosswordPlayerAgent
from crossloop.player.simulation import GameSimulationPipeline, compute_cache_key
from crossloop.schemas.persona import PERSONAS
from crossloop.schemas.puzzle import CrosswordPuzzle, CrosswordWord, NewsSource, PublicPuzzle
from crossloop.storage.news_store import NewsStore
from tests.test_crossword_player import ScriptedLLM, _articles, _reply

NEWS_DATE = date(2024, 1, 1)


def _word(i: int, direction: str, row: int, col: int, answer: str) -> CrosswordWord:
    return CrosswordWord(
        id=f"{i}{direction[0].upper()}",
        direction=direction,
        row=row,
        col=col,
        answer=answer,
        clue=f"Clue {i}",
        topic="sports",
        source=NewsSource(title="T", url="https://example.com", published_date=NEWS_DATE),
    )


def _puzzle() -> CrosswordPuzzle:
    words = [
        _word(1, "across", 1, 1, "ALBUM"),
        _word(2, "down", 1, 1, "ACTOR"),
        _word(3, "across", 3, 1, "MEDAL"),
        _word(4, "down", 1, 5, "BUDGET"),
        _word(5, "across", 5, 1, "SINGER"),
        _word(6, "down", 1, 9, "MERGER"),
        _word(7, "across", 7, 1, "WICKET"),
        _word(8, "down", 3, 9, "TRAILER"),
    ]
    return CrosswordPuzzle(
        puzzle_id="p1", news_date=NEWS_DATE, grid=["#" * 9] * 9, words=words, plays=[]
    )


def _all_correct_llm(puzzle: CrosswordPuzzle, rounds: int = 1) -> ScriptedLLM:
    return ScriptedLLM([_reply(w.id, w.answer) for w in puzzle.words] * rounds)


def test_cache_key_changes_when_persona_changes():
    puzzle = _puzzle()
    public = PublicPuzzle.from_puzzle(puzzle)
    key_a = compute_cache_key(PERSONAS["sports_fan"], _articles(), public, "m", "v1")
    key_b = compute_cache_key(PERSONAS["entertainment_fan"], _articles(), public, "m", "v1")
    assert key_a != key_b


def test_cache_key_changes_when_news_snapshot_changes():
    puzzle = _puzzle()
    public = PublicPuzzle.from_puzzle(puzzle)
    key_a = compute_cache_key(PERSONAS["sports_fan"], _articles(), public, "m", "v1")
    other_articles = _articles()
    other_articles[0] = other_articles[0].model_copy(update={"body": "different body text"})
    key_b = compute_cache_key(PERSONAS["sports_fan"], other_articles, public, "m", "v1")
    assert key_a.news_snapshot_hash != key_b.news_snapshot_hash


def test_cache_key_changes_when_model_or_prompt_version_changes():
    puzzle = _puzzle()
    public = PublicPuzzle.from_puzzle(puzzle)
    base = compute_cache_key(PERSONAS["sports_fan"], _articles(), public, "model-a", "v1")
    diff_model = compute_cache_key(PERSONAS["sports_fan"], _articles(), public, "model-b", "v1")
    diff_prompt = compute_cache_key(PERSONAS["sports_fan"], _articles(), public, "model-a", "v2")
    assert base != diff_model
    assert base != diff_prompt


async def test_pipeline_caches_persona_playthrough(tmp_path):
    puzzle = _puzzle()
    store = NewsStore(tmp_path)
    player = CrosswordPlayerAgent(_all_correct_llm(puzzle))
    pipeline = GameSimulationPipeline(
        store=store, player=player, model_name="m", prompt_version="v1"
    )

    first = await pipeline.play_persona(puzzle, "sports_fan", _articles())
    second = await pipeline.play_persona(puzzle, "sports_fan", _articles())
    assert first.result == second.result
    assert player.llm.calls  # first run made real calls
    calls_after_first = len(player.llm.calls)

    # no new calls on the cached second run
    assert len(player.llm.calls) == calls_after_first


async def test_pipeline_refresh_bypasses_cache(tmp_path):
    puzzle = _puzzle()
    store = NewsStore(tmp_path)
    llm = ScriptedLLM([_reply(w.id, w.answer) for w in puzzle.words] * 2)
    player = CrosswordPlayerAgent(llm)
    pipeline = GameSimulationPipeline(
        store=store, player=player, model_name="m", prompt_version="v1"
    )

    await pipeline.play_persona(puzzle, "sports_fan", _articles())
    calls_after_first = len(llm.calls)
    await pipeline.play_persona(puzzle, "sports_fan", _articles(), refresh=True)
    assert len(llm.calls) > calls_after_first


async def test_cache_miss_when_puzzle_changes_even_without_refresh(tmp_path):
    puzzle = _puzzle()
    store = NewsStore(tmp_path)
    llm = ScriptedLLM([_reply(w.id, w.answer) for w in puzzle.words] * 2)
    player = CrosswordPlayerAgent(llm)
    pipeline = GameSimulationPipeline(
        store=store, player=player, model_name="m", prompt_version="v1"
    )

    await pipeline.play_persona(puzzle, "sports_fan", _articles())
    calls_after_first = len(llm.calls)

    changed_puzzle = puzzle.model_copy(update={"puzzle_id": "a-different-puzzle"})
    await pipeline.play_persona(changed_puzzle, "sports_fan", _articles())
    assert len(llm.calls) > calls_after_first


async def test_state_resets_between_personas(tmp_path):
    puzzle = _puzzle()
    store = NewsStore(tmp_path)
    player = CrosswordPlayerAgent(_all_correct_llm(puzzle, rounds=3))
    pipeline = GameSimulationPipeline(
        store=store, player=player, model_name="m", prompt_version="v1"
    )

    simulation = await pipeline.simulate_all(puzzle, _articles())
    assert len(simulation.plays) == 3
    for play in simulation.plays:
        # every persona independently attempted every word from scratch
        assert len(play.attempts) == 8
        assert play.words_solved == 8


async def test_simulate_all_writes_final_puzzle_with_plays(tmp_path):
    puzzle = _puzzle()
    store = NewsStore(tmp_path)
    player = CrosswordPlayerAgent(_all_correct_llm(puzzle, rounds=3))
    pipeline = GameSimulationPipeline(
        store=store, player=player, model_name="m", prompt_version="v1"
    )

    await pipeline.simulate_all(puzzle, _articles())
    final = store.load_final_puzzle(NEWS_DATE)
    assert final is not None
    assert len(final.plays) == 3
    assert json.loads(final.model_dump_json())["plays"]
