"""Orchestrates clue generation: select facts, generate, validate, verify,
score, and assemble the daily candidate pool.

Two independent, separately-budgeted retry kinds:
  * content regeneration (`max_regenerations_per_fact`): a fact's staged
    candidates were genuinely, successfully verified as not good enough --
    try writing fresh clue text.
  * infra retry (`max_infra_retries_per_fact`): verification itself never
    produced a verdict (provider error, exhausted retries, or a malformed
    response) -- the existing staged candidates are reused as-is and only
    re-submitted for verification; generation is never repeated for these.

Progress is checkpointable: `generate_pool` accepts a `ClueCheckpoint` to
resume from and an `on_checkpoint` callback invoked after every round, so a
process restart (e.g. to pause for a provider's quota reset) never repeats
an already-accepted candidate, an already-exhausted content rejection, or
an already-successful generation call.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

from crossloop.creator.clue_generator import ClueGenerator, source_text_for
from crossloop.creator.clue_validator import ClueValidator, StagedCandidate
from crossloop.creator.familiarity import estimate_familiarity
from crossloop.creator.quality_scorer import score_candidate
from crossloop.creator.selection import select_facts_for_generation
from crossloop.creator.semantic_verifier import SemanticVerifier
from crossloop.schemas.clue import (
    CandidatePool,
    ClueCandidate,
    ClueCheckpoint,
    ClueRejection,
    GenerationStats,
)
from crossloop.schemas.news import FactBank, NewsArticle, NewsFact

_DEFAULT_MAX_INFRA_RETRIES = 5
_SAFETY_MAX_ROUNDS = 50


def _staged_to_dicts(staged: list[StagedCandidate]) -> list[dict]:
    return [{"style": s.style, "clue": s.clue, "evidence": s.evidence} for s in staged]


def _dicts_to_staged(
    raw: list[dict], fact: NewsFact, article: NewsArticle
) -> list[StagedCandidate]:
    return [
        StagedCandidate(
            fact=fact, article=article, style=d["style"], clue=d["clue"], evidence=d["evidence"]
        )
        for d in raw
    ]


class ClueGenerationAgent:
    """Phase 3's creator: FactBank -> validated, scored CandidatePool."""

    def __init__(
        self,
        generator: ClueGenerator,
        validator: ClueValidator,
        verifier: SemanticVerifier,
        max_facts: int = 50,
        max_regenerations_per_fact: int = 1,
        max_infra_retries_per_fact: int = _DEFAULT_MAX_INFRA_RETRIES,
    ) -> None:
        self.generator = generator
        self.validator = validator
        self.verifier = verifier
        self.max_facts = max_facts
        self.max_regenerations_per_fact = max_regenerations_per_fact
        self.max_infra_retries_per_fact = max_infra_retries_per_fact

    async def generate_pool(
        self,
        fact_bank: FactBank,
        articles_by_id: dict[str, NewsArticle],
        news_date: date,
        checkpoint: ClueCheckpoint | None = None,
        on_checkpoint: Callable[[ClueCheckpoint], None] | None = None,
    ) -> CandidatePool:
        selected = select_facts_for_generation(fact_bank.facts, self.max_facts)
        checkpoint = checkpoint or ClueCheckpoint(news_date=news_date)

        accepted: list[ClueCandidate] = list(checkpoint.accepted)
        rejections: list[ClueRejection] = list(checkpoint.rejections)
        resolved_ids: set[str] = set(checkpoint.resolved_fact_ids)
        content_attempts: dict[str, int] = dict(checkpoint.content_attempts_by_fact)
        infra_attempts: dict[str, int] = dict(checkpoint.infra_attempts_by_fact)
        stats_acc = {
            "llm_requests": checkpoint.llm_requests,
            "regenerations": sum(max(0, n - 1) for n in content_attempts.values()),
            "latency": checkpoint.total_latency_seconds,
            "tokens": checkpoint.total_tokens,
        }
        seen_responses: set[int] = set()

        def _count_response(response) -> None:
            if response is not None and id(response) not in seen_responses:
                seen_responses.add(id(response))
                stats_acc["llm_requests"] += 1
                stats_acc["latency"] += response.latency_seconds
                stats_acc["tokens"] += response.usage.total_tokens or 0

        pending_generate: list[tuple[NewsFact, NewsArticle]] = []
        pending_reverify: dict[str, tuple[NewsFact, NewsArticle, list[StagedCandidate]]] = {}
        for fact in selected:
            if fact.fact_id in resolved_ids:
                continue
            article = articles_by_id.get(fact.article_id)
            if article is None:
                rejections.append(
                    ClueRejection(
                        fact_id=fact.fact_id, stage="generation", reason="missing_article"
                    )
                )
                resolved_ids.add(fact.fact_id)
                continue
            if fact.fact_id in checkpoint.staged_by_fact:
                staged = _dicts_to_staged(checkpoint.staged_by_fact[fact.fact_id], fact, article)
                pending_reverify[fact.fact_id] = (fact, article, staged)
            else:
                pending_generate.append((fact, article))

        for _ in range(_SAFETY_MAX_ROUNDS):
            if not pending_generate and not pending_reverify:
                break
            (
                content_retry,
                infra_retry,
                round_accepted,
                round_rejections,
                resolved_this_round,
            ) = await self._run_round(
                pending_generate, pending_reverify, news_date, _count_response
            )
            accepted.extend(round_accepted)
            rejections.extend(round_rejections)
            resolved_ids.update(resolved_this_round)

            next_generate: list[tuple[NewsFact, NewsArticle]] = []
            for fact, article in content_retry:
                content_attempts[fact.fact_id] = content_attempts.get(fact.fact_id, 0) + 1
                if content_attempts[fact.fact_id] <= self.max_regenerations_per_fact:
                    next_generate.append((fact, article))
                    stats_acc["regenerations"] += 1
                else:
                    resolved_ids.add(fact.fact_id)

            next_reverify: dict[str, tuple[NewsFact, NewsArticle, list[StagedCandidate]]] = {}
            for fid, (fact, article, staged) in infra_retry.items():
                infra_attempts[fid] = infra_attempts.get(fid, 0) + 1
                if infra_attempts[fid] <= self.max_infra_retries_per_fact:
                    next_reverify[fid] = (fact, article, staged)
                else:
                    resolved_ids.add(fid)
                    rejections.append(
                        ClueRejection(
                            fact_id=fid,
                            stage="verification",
                            reason="verification_unavailable_exhausted",
                            detail=f"gave up after {infra_attempts[fid]} infra retries",
                        )
                    )

            pending_generate = next_generate
            pending_reverify = next_reverify

            if on_checkpoint is not None:
                on_checkpoint(
                    ClueCheckpoint(
                        news_date=news_date,
                        accepted=accepted,
                        rejections=rejections,
                        resolved_fact_ids=sorted(resolved_ids),
                        staged_by_fact={
                            fid: _staged_to_dicts(staged)
                            for fid, (_, _, staged) in pending_reverify.items()
                        },
                        content_attempts_by_fact=content_attempts,
                        infra_attempts_by_fact=infra_attempts,
                        llm_requests=stats_acc["llm_requests"],
                        total_latency_seconds=stats_acc["latency"],
                        total_tokens=stats_acc["tokens"],
                    )
                )

        llm_requests = stats_acc["llm_requests"]
        regenerations = stats_acc["regenerations"]
        total_latency = stats_acc["latency"]
        total_tokens = stats_acc["tokens"]

        by_topic: dict[str, int] = {}
        by_style: dict[str, int] = {}
        by_depth: dict[str, int] = {}
        for c in accepted:
            by_topic[c.topic] = by_topic.get(c.topic, 0) + 1
            by_style[c.style] = by_style.get(c.style, 0) + 1
            by_depth[c.depth] = by_depth.get(c.depth, 0) + 1

        rejection_reasons: dict[str, int] = {}
        for r in rejections:
            rejection_reasons[r.reason] = rejection_reasons.get(r.reason, 0) + 1

        stats = GenerationStats(
            news_date=news_date,
            model_name=self.generator.llm.model_name,
            prompt_version=self.generator.prompt_version,
            facts_considered=len(fact_bank.facts),
            facts_selected=len(selected),
            llm_requests=llm_requests,
            regenerations=regenerations,
            candidates_generated=len(accepted) + len(rejections),
            candidates_rejected=len(rejections),
            candidates_accepted=len(accepted),
            unique_answers=len({c.answer for c in accepted}),
            by_topic=by_topic,
            by_style=by_style,
            by_depth=by_depth,
            rejection_reasons=rejection_reasons,
            total_latency_seconds=round(total_latency, 3),
            total_tokens=total_tokens,
        )
        return CandidatePool(
            news_date=news_date, candidates=accepted, rejections=rejections, stats=stats
        )

    async def _run_round(
        self,
        to_generate: list[tuple[NewsFact, NewsArticle]],
        to_reverify: dict[str, tuple[NewsFact, NewsArticle, list[StagedCandidate]]],
        news_date: date,
        count_response,
    ) -> tuple[
        list[tuple[NewsFact, NewsArticle]],
        dict[str, tuple[NewsFact, NewsArticle, list[StagedCandidate]]],
        list[ClueCandidate],
        list[ClueRejection],
        set[str],
    ]:
        """One pass: generate+validate fresh facts, reuse staged candidates
        for re-verify-only facts, then verify everyone together in as few
        batched calls as the configured batch size allows.

        Returns (facts needing content regeneration, facts needing another
        verify-only retry, accepted candidates, rejections, fact ids
        resolved this round (accepted or a non-retryable failure)).
        """
        rejections: list[ClueRejection] = []
        fact_by_id: dict[str, tuple[NewsFact, NewsArticle]] = {}
        staged_by_fact: dict[str, list[StagedCandidate]] = {}
        finished_fact_ids: set[str] = set()

        for fid, (fact, article, staged) in to_reverify.items():
            fact_by_id[fid] = (fact, article)
            staged_by_fact[fid] = staged

        if to_generate:
            gen_results = await self.generator.generate_many(to_generate)
            for fact, article in to_generate:
                fact_by_id[fact.fact_id] = (fact, article)
                outcome = gen_results[fact.fact_id]
                count_response(outcome.llm_response)
                if outcome.error:
                    rejections.append(
                        ClueRejection(
                            fact_id=fact.fact_id,
                            stage="generation",
                            reason="generation_failed",
                            detail=outcome.error,
                        )
                    )
                    finished_fact_ids.add(fact.fact_id)
                    continue

                staged: list[StagedCandidate] = []
                for raw in outcome.raw_candidates:
                    verdict = self.validator.validate(raw, fact, article, news_date)
                    if verdict.staged is None:
                        rejections.append(
                            ClueRejection(
                                fact_id=fact.fact_id,
                                stage="validation",
                                reason=verdict.rejection_reason or "validation_failed",
                                detail=verdict.rejection_detail,
                            )
                        )
                    else:
                        staged.append(verdict.staged)
                staged_by_fact[fact.fact_id] = staged

        verify_keys = [fid for fid, staged in staged_by_fact.items() if staged]
        groups = [staged_by_fact[fid] for fid in verify_keys]
        verify_outcomes = await self.verifier.verify_many(groups) if groups else []

        accepted: list[ClueCandidate] = []
        content_retry: list[tuple[NewsFact, NewsArticle]] = []
        infra_retry: dict[str, tuple[NewsFact, NewsArticle, list[StagedCandidate]]] = {}
        handled_ids: set[str] = set()

        for fid, verify_outcome in zip(verify_keys, verify_outcomes, strict=True):
            count_response(verify_outcome.llm_response)
            handled_ids.add(fid)
            fact, article = fact_by_id[fid]
            source_text = source_text_for(fact, article)
            infra_unavailable = verify_outcome.error is not None
            any_passed = False
            for staged_candidate in staged_by_fact[fid]:
                verification = verify_outcome.results_by_style.get(staged_candidate.style)
                if verification is None or not verification.passes:
                    if infra_unavailable:
                        reason, detail = "verification_unavailable", verify_outcome.error
                    else:
                        reason = "verification_failed"
                        detail = verification.notes if verification else "no result"
                    rejections.append(
                        ClueRejection(
                            fact_id=fid, stage="verification", reason=reason, detail=detail
                        )
                    )
                    continue
                any_passed = True
                quality = score_candidate(staged_candidate, source_text, verification)
                accepted.append(
                    ClueCandidate(
                        candidate_id=f"{fid}-{staged_candidate.style}",
                        fact_id=fid,
                        answer=fact.answer,
                        clue=staged_candidate.clue,
                        topic=fact.topic,
                        depth=fact.depth,
                        style=staged_candidate.style,
                        answer_type=fact.answer_type,
                        familiarity=estimate_familiarity(fact.answer, fact.answer_type),
                        answer_length=len(fact.answer),
                        source_article_id=fact.article_id,
                        evidence=staged_candidate.evidence,
                        quality=quality,
                    )
                )
            if any_passed:
                finished_fact_ids.add(fid)
            elif infra_unavailable:
                infra_retry[fid] = (fact, article, staged_by_fact[fid])
            else:
                content_retry.append((fact, article))

        # Facts whose staged list ended up empty (every raw candidate failed
        # deterministic validation) never reach verification -- eligible
        # for content regeneration, same as a genuine verification failure.
        for fid in staged_by_fact:
            if fid in handled_ids or fid in finished_fact_ids:
                continue
            content_retry.append(fact_by_id[fid])

        return content_retry, infra_retry, accepted, rejections, finished_fact_ids
