import json
from datetime import date

from crossloop.creator.clue_validator import StagedCandidate
from crossloop.creator.semantic_verifier import SemanticVerifier
from crossloop.llm.base import LLMProvider, LLMResponse
from crossloop.schemas.news import NewsArticle, NewsFact

NEWS_DATE = date(2024, 1, 1)


class ScriptedLLM(LLMProvider):
    def __init__(self, replies: list[str]):
        super().__init__(model_name="scripted", api_key="k")
        self.replies = list(replies)
        self.calls = 0

    async def complete(self, messages, *, json_mode=False):
        self.calls += 1
        return LLMResponse(text=self.replies.pop(0), model="scripted", latency_seconds=0.1)


def _fact(fact_id: str = "f1") -> NewsFact:
    return NewsFact.model_validate(
        dict(
            fact_id=fact_id,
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
    )


def _article() -> NewsArticle:
    return NewsArticle.model_validate(
        dict(
            article_id="a1",
            title="Team wins the cricket world cup",
            url="https://example.com/a1",
            source_name="Example",
            published_date=NEWS_DATE,
            topic="sports",
            body="The national team wins the cricket world cup after a final.",
            full_text_available=True,
        )
    )


def _staged(style: str, clue: str, fact_id: str = "f1") -> StagedCandidate:
    return StagedCandidate(
        fact=_fact(fact_id), article=_article(), style=style, clue=clue, evidence="cricket"
    )


async def test_verify_batch_parses_results_by_style():
    reply = json.dumps(
        [
            {
                "style": "direct",
                "factually_grounded": True,
                "answer_identifiable": True,
                "clear": True,
                "natural": True,
                "depth_correct": True,
                "notes": "good",
            },
            {
                "style": "indirect",
                "factually_grounded": False,
                "answer_identifiable": False,
                "clear": False,
                "natural": False,
                "depth_correct": True,
                "notes": "too vague",
            },
        ]
    )
    verifier = SemanticVerifier(ScriptedLLM([reply]))
    staged = [
        _staged("direct", "A sport decided in a final"),
        _staged("indirect", "Something vague"),
    ]
    outcome = await verifier.verify_batch(staged)
    assert outcome.results_by_style["direct"].passes is True
    assert outcome.results_by_style["indirect"].passes is False


async def test_verify_batch_falls_back_to_positional_style_match():
    reply = json.dumps(
        [
            {
                "factually_grounded": True,
                "answer_identifiable": True,
                "clear": True,
                "natural": True,
                "depth_correct": True,
            }
        ]
    )
    verifier = SemanticVerifier(ScriptedLLM([reply]))
    staged = [_staged("direct", "A sport decided in a final")]
    outcome = await verifier.verify_batch(staged)
    assert "direct" in outcome.results_by_style


async def test_verify_batch_retries_on_malformed_json():
    good = json.dumps(
        [
            {
                "style": "direct",
                "factually_grounded": True,
                "answer_identifiable": True,
                "clear": True,
                "natural": True,
                "depth_correct": True,
            }
        ]
    )
    verifier = SemanticVerifier(ScriptedLLM(["garbage", good]), max_parse_retries=1)
    staged = [_staged("direct", "A sport decided in a final")]
    outcome = await verifier.verify_batch(staged)
    assert outcome.results_by_style["direct"].passes is True


async def test_verify_batch_empty_input_short_circuits():
    verifier = SemanticVerifier(ScriptedLLM([]))
    outcome = await verifier.verify_batch([])
    assert outcome.results_by_style == {}
    assert outcome.error is None


def _passing(style: str) -> dict:
    return {
        "style": style,
        "factually_grounded": True,
        "answer_identifiable": True,
        "clear": True,
        "natural": True,
        "depth_correct": True,
    }


async def test_verify_many_with_batching_disabled_makes_one_call_per_group():
    reply = json.dumps([_passing("direct")])
    verifier = SemanticVerifier(ScriptedLLM([reply, reply]), batch_max_items=1)
    groups = [
        [_staged("direct", "clue a", fact_id="f1")],
        [_staged("direct", "clue b", fact_id="f2")],
    ]
    outcomes = await verifier.verify_many(groups)
    assert len(outcomes) == 2
    assert all(o.results_by_style["direct"].passes for o in outcomes)


async def test_verify_many_batches_multiple_facts_into_one_call():
    reply = json.dumps(
        [
            {"fact_index": 0, "results": [_passing("direct")]},
            {"fact_index": 1, "results": [{**_passing("indirect"), "factually_grounded": False}]},
        ]
    )
    verifier = SemanticVerifier(ScriptedLLM([reply]), batch_max_items=10, batch_max_chars=100_000)
    groups = [
        [_staged("direct", "clue a", fact_id="f1")],
        [_staged("indirect", "clue b", fact_id="f2")],
    ]
    outcomes = await verifier.verify_many(groups)
    assert outcomes[0].results_by_style["direct"].passes is True
    assert outcomes[1].results_by_style["indirect"].passes is False


async def test_verify_many_skips_empty_groups_without_a_call():
    reply = json.dumps([_passing("direct")])
    verifier = SemanticVerifier(ScriptedLLM([reply]), batch_max_items=10, batch_max_chars=100_000)
    groups = [[], [_staged("direct", "clue a", fact_id="f1")]]
    outcomes = await verifier.verify_many(groups)
    assert outcomes[0].results_by_style == {}
    assert outcomes[1].results_by_style["direct"].passes is True
