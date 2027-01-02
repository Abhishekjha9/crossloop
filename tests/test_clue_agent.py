import json
from datetime import date

from crossloop.creator.clue_agent import ClueGenerationAgent
from crossloop.creator.clue_generator import ClueGenerator
from crossloop.creator.clue_validator import ClueValidator
from crossloop.creator.semantic_verifier import SemanticVerifier
from crossloop.llm.base import LLMProvider, LLMResponse
from crossloop.schemas.news import ExtractionStats, FactBank, NewsArticle, NewsFact

NEWS_DATE = date(2024, 1, 1)


class ScriptedLLM(LLMProvider):
    """Returns a scripted reply keyed by a marker found in the prompt."""

    def __init__(self, replies: dict[str, list[str]]):
        super().__init__(model_name="scripted", api_key="k")
        self.replies = {k: list(v) for k, v in replies.items()}
        self.calls: list[str] = []

    async def complete(self, messages, *, json_mode=False):
        user = messages[-1].content
        self.calls.append(user[:40])
        for marker, queue in self.replies.items():
            if marker in user and queue:
                reply = queue.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return LLMResponse(text=reply, model="scripted", latency_seconds=0.05)
        return LLMResponse(text="[]", model="scripted", latency_seconds=0.05)


def _fact(fact_id, answer, topic="sports", confidence=1.0) -> NewsFact:
    return NewsFact.model_validate(
        dict(
            fact_id=fact_id,
            article_id="a1",
            topic=topic,
            statement=f"{answer} happened in the match",
            answer=answer,
            original_text=answer.title(),
            answer_type="event",
            depth="article",
            evidence=f"{answer} happened",
            answer_length=len(answer),
            confidence=confidence,
        )
    )


def _article() -> NewsArticle:
    return NewsArticle.model_validate(
        dict(
            article_id="a1",
            title="Big match headline",
            url="https://example.com/a1",
            source_name="Example",
            published_date=NEWS_DATE,
            topic="sports",
            body="CRICKET happened in the match today after a long contest.",
            full_text_available=True,
        )
    )


def _passing_verification_reply(styles: list[str]) -> str:
    return json.dumps(
        [
            {
                "style": s,
                "factually_grounded": True,
                "answer_identifiable": True,
                "clear": True,
                "natural": True,
                "depth_correct": True,
                "notes": "",
            }
            for s in styles
        ]
    )


def _failing_verification_reply(styles: list[str]) -> str:
    return json.dumps(
        [
            {
                "style": s,
                "factually_grounded": False,
                "answer_identifiable": False,
                "clear": False,
                "natural": False,
                "depth_correct": False,
                "notes": "weak",
            }
            for s in styles
        ]
    )


def _gen_reply() -> str:
    return json.dumps(
        [
            {
                "style": "direct",
                "clue": "It happened in the match today",
                "evidence_used": "CRICKET happened",
            }
        ]
    )


async def test_generate_pool_accepts_passing_candidates():
    gen_llm = ScriptedLLM({"CRICKET": [_gen_reply()]})
    verify_llm = ScriptedLLM({"direct": [_passing_verification_reply(["direct"])]})
    agent = ClueGenerationAgent(
        generator=ClueGenerator(gen_llm),
        validator=ClueValidator(),
        verifier=SemanticVerifier(verify_llm),
    )
    bank = FactBank(
        news_date=NEWS_DATE,
        facts=[_fact("f1", "CRICKET")],
        alternates=[],
        rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )
    pool = await agent.generate_pool(bank, {"a1": _article()}, NEWS_DATE)
    assert len(pool.candidates) == 1
    assert pool.candidates[0].answer == "CRICKET"
    assert pool.stats.unique_answers == 1


async def test_generate_pool_regenerates_once_when_verification_fails():
    gen_llm = ScriptedLLM({"CRICKET": [_gen_reply(), _gen_reply()]})
    verify_llm = ScriptedLLM(
        {
            "direct": [
                _failing_verification_reply(["direct"]),
                _passing_verification_reply(["direct"]),
            ]
        }
    )
    agent = ClueGenerationAgent(
        generator=ClueGenerator(gen_llm),
        validator=ClueValidator(),
        verifier=SemanticVerifier(verify_llm),
        max_regenerations_per_fact=1,
    )
    bank = FactBank(
        news_date=NEWS_DATE,
        facts=[_fact("f1", "CRICKET")],
        alternates=[],
        rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )
    pool = await agent.generate_pool(bank, {"a1": _article()}, NEWS_DATE)
    assert len(pool.candidates) == 1
    assert pool.stats.regenerations == 1


async def test_generate_pool_gives_up_after_bounded_regeneration():
    gen_llm = ScriptedLLM({"CRICKET": [_gen_reply(), _gen_reply()]})
    verify_llm = ScriptedLLM(
        {
            "direct": [
                _failing_verification_reply(["direct"]),
                _failing_verification_reply(["direct"]),
            ]
        }
    )
    agent = ClueGenerationAgent(
        generator=ClueGenerator(gen_llm),
        validator=ClueValidator(),
        verifier=SemanticVerifier(verify_llm),
        max_regenerations_per_fact=1,
    )
    bank = FactBank(
        news_date=NEWS_DATE,
        facts=[_fact("f1", "CRICKET")],
        alternates=[],
        rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )
    pool = await agent.generate_pool(bank, {"a1": _article()}, NEWS_DATE)
    assert pool.candidates == []
    assert pool.stats.regenerations == 1
    assert any(r.reason == "verification_failed" for r in pool.rejections)


async def test_generate_pool_records_missing_article():
    agent = ClueGenerationAgent(
        generator=ClueGenerator(ScriptedLLM({})),
        validator=ClueValidator(),
        verifier=SemanticVerifier(ScriptedLLM({})),
    )
    bank = FactBank(
        news_date=NEWS_DATE,
        facts=[_fact("f1", "CRICKET")],
        alternates=[],
        rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )
    pool = await agent.generate_pool(bank, {}, NEWS_DATE)
    assert pool.candidates == []
    assert pool.rejections[0].reason == "missing_article"


async def test_generate_pool_respects_max_facts():
    facts = [_fact(f"f{i}", f"ANS{chr(65 + i)}") for i in range(5)]
    gen_llm = ScriptedLLM({f"ANS{chr(65 + i)}": [] for i in range(5)})
    agent = ClueGenerationAgent(
        generator=ClueGenerator(gen_llm),
        validator=ClueValidator(),
        verifier=SemanticVerifier(ScriptedLLM({})),
        max_facts=2,
    )
    bank = FactBank(
        news_date=NEWS_DATE,
        facts=facts,
        alternates=[],
        rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )
    pool = await agent.generate_pool(bank, {"a1": _article()}, NEWS_DATE)
    assert pool.stats.facts_selected == 2


class FixedReplyLLM(LLMProvider):
    """Returns replies from a queue, ignoring prompt content -- for
    asserting batched call counts/shapes precisely."""

    def __init__(self, replies: list[str]):
        super().__init__(model_name="fixed", api_key="k")
        self.replies = list(replies)
        self.calls = 0

    async def complete(self, messages, *, json_mode=False):
        self.calls += 1
        return LLMResponse(text=self.replies.pop(0), model="fixed", latency_seconds=0.05)


async def test_generate_pool_batches_generation_and_verification_across_facts():
    facts = [_fact(f"f{i}", f"ANS{chr(65 + i)}") for i in range(3)]
    gen_reply = json.dumps(
        [
            {
                "fact_index": i,
                "candidates": [{"style": "direct", "clue": f"c{i}", "evidence_used": "e"}],
            }
            for i in range(3)
        ]
    )
    verify_reply = json.dumps(
        [
            {"fact_index": i, "results": [_passing_verification_reply_obj("direct")]}
            for i in range(3)
        ]
    )
    gen_llm = FixedReplyLLM([gen_reply])
    verify_llm = FixedReplyLLM([verify_reply])
    agent = ClueGenerationAgent(
        generator=ClueGenerator(gen_llm, batch_max_items=10, batch_max_chars=100_000),
        validator=ClueValidator(),
        verifier=SemanticVerifier(verify_llm, batch_max_items=10, batch_max_chars=100_000),
    )
    bank = FactBank(
        news_date=NEWS_DATE, facts=facts, alternates=[], rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )  # fmt: skip
    pool = await agent.generate_pool(bank, {"a1": _article()}, NEWS_DATE)

    assert gen_llm.calls == 1  # all 3 facts generated in one batched call
    assert verify_llm.calls == 1  # all 3 facts verified in one batched call
    assert len(pool.candidates) == 3
    assert pool.stats.llm_requests == 2


def _passing_verification_reply_obj(style: str) -> dict:
    return {
        "style": style,
        "factually_grounded": True,
        "answer_identifiable": True,
        "clear": True,
        "natural": True,
        "depth_correct": True,
    }


async def test_verification_infra_failure_is_never_labeled_as_a_content_rejection():
    """A provider/timeout failure during verification must not look like a
    genuine negative verdict in the rejection-reason breakdown -- otherwise
    a transient outage masquerades as "this clue is weak", corrupting the
    honest diagnosis of why a pool came up short."""
    from crossloop.llm.base import LLMRequestError

    gen_reply = json.dumps(
        [{"style": "direct", "clue": "It happened in the match today", "evidence_used": "e"}]
    )
    gen_llm = ScriptedLLM({"CRICKET": [gen_reply, gen_reply]})
    outage = LLMRequestError("simulated outage")
    verify_llm = ScriptedLLM({"direct": [outage, outage]})
    agent = ClueGenerationAgent(
        generator=ClueGenerator(gen_llm),
        validator=ClueValidator(),
        verifier=SemanticVerifier(verify_llm),
        max_regenerations_per_fact=1,
        max_infra_retries_per_fact=1,
    )
    bank = FactBank(
        news_date=NEWS_DATE, facts=[_fact("f1", "CRICKET")], alternates=[], rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )  # fmt: skip
    pool = await agent.generate_pool(bank, {"a1": _article()}, NEWS_DATE)

    assert pool.candidates == []
    reasons = {r.reason for r in pool.rejections if r.stage == "verification"}
    assert "verification_failed" not in reasons
    assert reasons <= {"verification_unavailable", "verification_unavailable_exhausted"}


async def test_checkpoint_resume_never_repeats_an_already_resolved_fact():
    """A fact already resolved (accepted) in a prior process's checkpoint
    must not be generated or verified again on resume."""
    from crossloop.schemas.clue import ClueCandidate, ClueCheckpoint, QualityScore

    already_accepted = ClueCandidate(
        candidate_id="f1-direct", fact_id="f1", answer="CRICKET", clue="Prior clue",
        topic="sports", depth="article", style="direct", answer_type="event",
        familiarity=0.5, answer_length=7, source_article_id="a1", evidence="x",
        quality=QualityScore(
            grounding=0.8, clarity=0.8, specificity=0.8, relevance=0.8, naturalness=0.8, total=0.8
        ),
    )  # fmt: skip
    checkpoint = ClueCheckpoint(
        news_date=NEWS_DATE, accepted=[already_accepted], resolved_fact_ids=["f1"]
    )

    gen_llm = ScriptedLLM({})  # would raise KeyError/empty if ever called for f1
    verify_llm = ScriptedLLM({})
    agent = ClueGenerationAgent(
        generator=ClueGenerator(gen_llm),
        validator=ClueValidator(),
        verifier=SemanticVerifier(verify_llm),
    )
    bank = FactBank(
        news_date=NEWS_DATE, facts=[_fact("f1", "CRICKET")], alternates=[], rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )  # fmt: skip
    pool = await agent.generate_pool(bank, {"a1": _article()}, NEWS_DATE, checkpoint=checkpoint)

    assert gen_llm.calls == []
    assert verify_llm.calls == []
    assert pool.candidates == [already_accepted]


async def test_checkpoint_resume_reverifies_staged_candidates_without_regenerating():
    """A fact whose generation already succeeded (staged in the checkpoint)
    but whose verification was interrupted must be re-verified using the
    exact same clue text, never regenerated."""
    from crossloop.schemas.clue import ClueCheckpoint

    checkpoint = ClueCheckpoint(
        news_date=NEWS_DATE,
        staged_by_fact={"f1": [{"style": "direct", "clue": "A prior clue", "evidence": "e"}]},
    )
    gen_llm = ScriptedLLM({})  # never called
    verify_llm = ScriptedLLM({"direct": [_passing_verification_reply(["direct"])]})
    agent = ClueGenerationAgent(
        generator=ClueGenerator(gen_llm),
        validator=ClueValidator(),
        verifier=SemanticVerifier(verify_llm),
    )
    bank = FactBank(
        news_date=NEWS_DATE, facts=[_fact("f1", "CRICKET")], alternates=[], rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )  # fmt: skip
    pool = await agent.generate_pool(bank, {"a1": _article()}, NEWS_DATE, checkpoint=checkpoint)

    assert gen_llm.calls == []
    assert len(pool.candidates) == 1
    assert pool.candidates[0].clue == "A prior clue"


async def test_on_checkpoint_callback_is_invoked_with_progress():
    checkpoints = []
    gen_llm = ScriptedLLM({"CRICKET": [_gen_reply()]})
    verify_llm = ScriptedLLM({"direct": [_passing_verification_reply(["direct"])]})
    agent = ClueGenerationAgent(
        generator=ClueGenerator(gen_llm),
        validator=ClueValidator(),
        verifier=SemanticVerifier(verify_llm),
    )
    bank = FactBank(
        news_date=NEWS_DATE, facts=[_fact("f1", "CRICKET")], alternates=[], rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )  # fmt: skip
    pool = await agent.generate_pool(
        bank, {"a1": _article()}, NEWS_DATE, on_checkpoint=checkpoints.append
    )
    assert len(checkpoints) >= 1
    assert checkpoints[-1].resolved_fact_ids == ["f1"]
    assert len(pool.candidates) == 1
