import json
from datetime import date

from crossloop.evaluation.referee import RefereeSession
from crossloop.llm.base import LLMProvider, LLMRequestError, LLMResponse
from crossloop.player.crossword_player import CrosswordPlayerAgent
from crossloop.player.exceptions import PlayerExecutionError
from crossloop.schemas.news import NewsArticle
from crossloop.schemas.persona import PERSONAS
from crossloop.schemas.puzzle import CrosswordPuzzle, CrosswordWord, NewsSource, PublicPuzzle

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


def _articles() -> list[NewsArticle]:
    return [
        NewsArticle(
            article_id="a1",
            title="Headline",
            url="https://example.com/a1",
            source_name="Example",
            published_date=NEWS_DATE,
            topic="sports",
            body="x" * 200,
            full_text_available=True,
        )
    ]


class ScriptedLLM(LLMProvider):
    def __init__(self, replies):
        super().__init__(model_name="scripted", api_key="k")
        self.replies = list(replies)
        self.calls = []

    async def complete(self, messages, *, json_mode=False):
        self.calls.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, model="scripted", latency_seconds=0.05)


def _reply(clue_id: str, answer: str, confidence: float = 0.8) -> str:
    return json.dumps({"clue_id": clue_id, "answer": answer, "confidence": confidence})


async def test_player_commits_one_attempt_per_clue_in_order():
    puzzle = _puzzle()
    replies = [_reply(w.id, w.answer) for w in puzzle.words]
    agent = CrosswordPlayerAgent(ScriptedLLM(replies))
    referee = RefereeSession(puzzle, PERSONAS["current_affairs_fan"])
    session = await agent.play(
        PublicPuzzle.from_puzzle(puzzle), PERSONAS["current_affairs_fan"], _articles(), referee
    )
    assert session.result.words_solved == 8
    assert len(session.result.attempts) == 8
    assert len(session.telemetry.steps) == 8


async def test_structured_response_confidence_is_recorded():
    puzzle = _puzzle()
    replies = [_reply(puzzle.words[0].id, puzzle.words[0].answer, confidence=0.73)]
    replies += [
        _reply(w.id, "") for w in puzzle.words[1:4]
    ]  # enough to trigger give-up for sports_fan
    agent = CrosswordPlayerAgent(ScriptedLLM(replies))
    referee = RefereeSession(puzzle, PERSONAS["sports_fan"])
    session = await agent.play(
        PublicPuzzle.from_puzzle(puzzle), PERSONAS["sports_fan"], _articles(), referee
    )
    assert session.telemetry.steps[0].confidence == 0.73


async def test_empty_answer_is_a_valid_pass_not_an_error():
    puzzle = _puzzle()
    replies = [_reply(w.id, "") for w in puzzle.words[:3]]  # sports_fan gives up after 3
    agent = CrosswordPlayerAgent(ScriptedLLM(replies))
    referee = RefereeSession(puzzle, PERSONAS["sports_fan"])
    session = await agent.play(
        PublicPuzzle.from_puzzle(puzzle), PERSONAS["sports_fan"], _articles(), referee
    )
    assert session.result.gave_up is True
    assert all(a.guess == "" for a in session.result.attempts)


async def test_provider_failure_raises_execution_error_not_a_miss():
    puzzle = _puzzle()
    agent = CrosswordPlayerAgent(
        ScriptedLLM([LLMRequestError("boom"), LLMRequestError("boom"), LLMRequestError("boom")]),
        max_response_retries=2,
    )
    referee = RefereeSession(puzzle, PERSONAS["sports_fan"])
    try:
        await agent.play(
            PublicPuzzle.from_puzzle(puzzle), PERSONAS["sports_fan"], _articles(), referee
        )
        raised = False
    except PlayerExecutionError:
        raised = True
    assert raised is True
    assert referee.attempts == []  # nothing committed


async def test_malformed_response_falls_back_to_empty_guess_deterministically():
    puzzle = _puzzle()
    # sports_fan gives up after 3 misses; every reply is malformed, so every
    # turn exhausts its retries and falls back to an empty guess -- pad
    # generously so the game can run to its natural end either way.
    agent = CrosswordPlayerAgent(ScriptedLLM(["not json"] * 12), max_response_retries=2)
    referee = RefereeSession(puzzle, PERSONAS["sports_fan"])
    session = await agent.play(
        PublicPuzzle.from_puzzle(puzzle), PERSONAS["sports_fan"], _articles(), referee
    )
    assert session.telemetry.steps[0].word_id == puzzle.words[0].id
    assert session.telemetry.steps[0].guess == ""
    assert session.telemetry.steps[0].parse_error is not None
    assert session.result.gave_up is True


async def test_invalid_clue_id_is_rejected_and_retried():
    puzzle = _puzzle()
    # first reply names a clue_id that doesn't exist -- rejected and
    # retried within the same turn; then the rest of the game plays out
    # correctly so nothing is left unaccounted for.
    replies = [_reply("99Z", "ALBUM")]
    replies += [_reply(w.id, w.answer) for w in puzzle.words]
    agent = CrosswordPlayerAgent(ScriptedLLM(replies), max_response_retries=2)
    referee = RefereeSession(puzzle, PERSONAS["current_affairs_fan"])
    await agent.play(
        PublicPuzzle.from_puzzle(puzzle), PERSONAS["current_affairs_fan"], _articles(), referee
    )
    assert referee.attempts[0].word_id == puzzle.words[0].id
    assert referee.attempts[0].guess == puzzle.words[0].answer
    assert referee.result().words_solved == 8


async def test_first_turn_prompt_contains_no_answers_before_any_are_earned():
    puzzle = _puzzle()
    replies = [_reply(w.id, w.answer) for w in puzzle.words]
    llm = ScriptedLLM(replies)
    agent = CrosswordPlayerAgent(llm)
    referee = RefereeSession(puzzle, PERSONAS["current_affairs_fan"])
    await agent.play(
        PublicPuzzle.from_puzzle(puzzle), PERSONAS["current_affairs_fan"], _articles(), referee
    )
    all_answers = {w.answer for w in puzzle.words}
    first_turn_messages = llm.calls[0]
    for message in first_turn_messages:
        for answer in all_answers:
            assert answer not in message.content


async def test_later_turn_only_reveals_the_players_own_prior_guesses():
    """Own gameplay history may show answers the player itself already
    guessed correctly -- that is not a leak, it already knows them. It must
    never see an answer for a word it has not yet attempted itself.
    """
    puzzle = _puzzle()
    replies = [_reply(w.id, w.answer) for w in puzzle.words]
    llm = ScriptedLLM(replies)
    agent = CrosswordPlayerAgent(llm)
    referee = RefereeSession(puzzle, PERSONAS["current_affairs_fan"])
    await agent.play(
        PublicPuzzle.from_puzzle(puzzle), PERSONAS["current_affairs_fan"], _articles(), referee
    )
    solved_so_far: set[str] = set()
    for turn_index, messages in enumerate(llm.calls):
        not_yet_earned = {w.answer for w in puzzle.words} - solved_so_far
        for message in messages:
            for answer in not_yet_earned:
                assert answer not in message.content
        solved_so_far.add(puzzle.words[turn_index].answer)


async def test_confidence_is_clamped_to_unit_interval():
    puzzle = _puzzle()
    replies = [json.dumps({"clue_id": puzzle.words[0].id, "answer": "", "confidence": 5.0})]
    replies += [_reply(w.id, "") for w in puzzle.words[1:3]]
    agent = CrosswordPlayerAgent(ScriptedLLM(replies))
    referee = RefereeSession(puzzle, PERSONAS["sports_fan"])
    session = await agent.play(
        PublicPuzzle.from_puzzle(puzzle), PERSONAS["sports_fan"], _articles(), referee
    )
    assert session.telemetry.steps[0].confidence == 1.0
