import json
from datetime import date

from crossloop.creator.clue_generator import ClueGenerator
from crossloop.llm.base import LLMProvider, LLMResponse
from crossloop.schemas.news import NewsArticle, NewsFact

NEWS_DATE = date(2024, 1, 1)


class ScriptedLLM(LLMProvider):
    def __init__(self, replies: list[str | Exception]):
        super().__init__(model_name="scripted", api_key="k")
        self.replies = list(replies)
        self.calls = 0

    async def complete(self, messages, *, json_mode=False):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, model="scripted", latency_seconds=0.1)


def _fact(**overrides) -> NewsFact:
    base = dict(
        fact_id="f1",
        article_id="a1",
        topic="sports",
        statement="The team won the cricket world cup.",
        answer="CRICKET",
        original_text="cricket",
        answer_type="event",
        depth="article",
        evidence="cricket world cup",
        answer_length=7,
    )
    base.update(overrides)
    return NewsFact.model_validate(base)


def _article(**overrides) -> NewsArticle:
    base = dict(
        article_id="a1",
        title="Team wins the cricket world cup",
        url="https://example.com/a1",
        source_name="Example",
        published_date=NEWS_DATE,
        topic="sports",
        body="The national team wins the cricket world cup after a final.",
        full_text_available=True,
    )
    base.update(overrides)
    return NewsArticle.model_validate(base)


async def test_generate_parses_valid_batch():
    reply = json.dumps(
        [
            {
                "style": "direct",
                "clue": "Sport played with bat and ball",
                "evidence_used": "cricket",
            },
            {
                "style": "descriptive",
                "clue": "A team sport decided in a final",
                "evidence_used": "final",
            },
        ]
    )
    gen = ClueGenerator(ScriptedLLM([reply]))
    outcome = await gen.generate(_fact(), _article())
    assert outcome.error is None
    assert len(outcome.raw_candidates) == 2
    assert outcome.raw_candidates[0].style == "direct"


async def test_generate_retries_on_malformed_json_then_succeeds():
    good = json.dumps([{"style": "direct", "clue": "A sport.", "evidence_used": "cricket"}])
    gen = ClueGenerator(ScriptedLLM(["not json", good]), max_parse_retries=2)
    outcome = await gen.generate(_fact(), _article())
    assert outcome.error is None
    assert len(outcome.raw_candidates) == 1
    assert outcome.attempts == 2


async def test_generate_gives_up_after_exhausting_parse_retries():
    gen = ClueGenerator(ScriptedLLM(["garbage", "still garbage"]), max_parse_retries=1)
    outcome = await gen.generate(_fact(), _article())
    assert outcome.error is not None
    assert outcome.raw_candidates == []


async def test_generate_drops_items_with_unknown_style():
    reply = json.dumps(
        [
            {"style": "cryptic", "clue": "bad style", "evidence_used": "x"},
            {"style": "direct", "clue": "good one", "evidence_used": "cricket"},
        ]
    )
    gen = ClueGenerator(ScriptedLLM([reply]))
    outcome = await gen.generate(_fact(), _article())
    assert len(outcome.raw_candidates) == 1
    assert outcome.raw_candidates[0].style == "direct"


async def test_generate_handles_llm_failure():
    from crossloop.llm.base import LLMRequestError

    gen = ClueGenerator(ScriptedLLM([LLMRequestError("boom")]))
    outcome = await gen.generate(_fact(), _article())
    assert outcome.error is not None
    assert "llm_error" in outcome.error


async def test_generate_caches_within_session():
    reply = json.dumps([{"style": "direct", "clue": "A sport.", "evidence_used": "cricket"}])
    llm = ScriptedLLM([reply])
    gen = ClueGenerator(llm)
    fact = _fact()
    article = _article()
    await gen.generate(fact, article)
    await gen.generate(fact, article)
    assert llm.calls == 1


async def test_generate_many_with_batching_disabled_makes_one_call_per_fact():
    reply = json.dumps([{"style": "direct", "clue": "A sport.", "evidence_used": "cricket"}])
    llm = ScriptedLLM([reply, reply, reply])
    gen = ClueGenerator(llm, batch_max_items=1)
    facts = [_fact(fact_id=f"f{i}") for i in range(3)]
    results = await gen.generate_many([(f, _article()) for f in facts])
    assert llm.calls == 3
    assert all(len(results[f.fact_id].raw_candidates) == 1 for f in facts)


async def test_generate_many_batches_multiple_facts_into_one_call():
    reply = json.dumps(
        [
            {
                "fact_index": 0,
                "candidates": [{"style": "direct", "clue": "c0", "evidence_used": "e"}],
            },
            {
                "fact_index": 1,
                "candidates": [{"style": "indirect", "clue": "c1", "evidence_used": "e"}],
            },
        ]
    )
    llm = ScriptedLLM([reply])
    gen = ClueGenerator(llm, batch_max_items=10, batch_max_chars=100_000)
    facts = [_fact(fact_id="f0"), _fact(fact_id="f1")]
    results = await gen.generate_many([(f, _article()) for f in facts])
    assert llm.calls == 1
    assert results["f0"].raw_candidates[0].clue == "c0"
    assert results["f1"].raw_candidates[0].style == "indirect"


async def test_generate_many_reuses_already_cached_facts_without_a_new_call():
    reply = json.dumps([{"style": "direct", "clue": "c0", "evidence_used": "e"}])
    llm = ScriptedLLM([reply])
    gen = ClueGenerator(llm, batch_max_items=10, batch_max_chars=100_000)
    fact = _fact(fact_id="f0")
    await gen.generate(fact, _article())
    assert llm.calls == 1
    results = await gen.generate_many([(fact, _article())])
    assert llm.calls == 1  # served from cache, no new call
    assert results["f0"].raw_candidates[0].clue == "c0"
