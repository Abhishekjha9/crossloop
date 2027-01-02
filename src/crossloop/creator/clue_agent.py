"""Orchestrates clue generation: select facts, generate, validate, verify,
score, and assemble the daily candidate pool. One bounded regeneration pass
per fact when every variant fails verification.

Generation and verification proceed in rounds across *all* pending facts at
once (round 0 = every selected fact's first attempt; round N = only the
facts still needing regeneration after round N-1) so that
`ClueGenerator.generate_many`/`SemanticVerifier.verify_many`'s token-aware
batching can pack many facts into one LLM call. With batching disabled
(`batch_max_items=1`, the default), each round-batched call degrades to
exactly the same one-call-per-fact sequence as before -- the round
restructuring does not change per-fact results or stats, only the order in
which independent facts' calls are issued.
"""

from __future__ import annotations

from datetime import date

from crossloop.creator.clue_generator import ClueGenerator, source_text_for
from crossloop.creator.clue_validator import ClueValidator, StagedCandidate
from crossloop.creator.familiarity import estimate_familiarity
from crossloop.creator.quality_scorer import score_candidate
from crossloop.creator.selection import select_facts_for_generation
from crossloop.creator.semantic_verifier import SemanticVerifier
from crossloop.schemas.clue import CandidatePool, ClueCandidate, ClueRejection, GenerationStats
from crossloop.schemas.news import FactBank, NewsArticle, NewsFact


class ClueGenerationAgent:
    """Phase 3's creator: FactBank -> validated, scored CandidatePool."""

    def __init__(
        self,
        generator: ClueGenerator,
        validator: ClueValidator,
        verifier: SemanticVerifier,
        max_facts: int = 50,
        max_regenerations_per_fact: int = 1,
    ) -> None:
        self.generator = generator
        self.validator = validator
        self.verifier = verifier
        self.max_facts = max_facts
        self.max_regenerations_per_fact = max_regenerations_per_fact

    async def generate_pool(
        self,
        fact_bank: FactBank,
        articles_by_id: dict[str, NewsArticle],
        news_date: date,
    ) -> CandidatePool:
        selected = select_facts_for_generation(fact_bank.facts, self.max_facts)

        accepted: list[ClueCandidate] = []
        rejections: list[ClueRejection] = []
        stats_acc = {"llm_requests": 0, "regenerations": 0, "latency": 0.0, "tokens": 0}
        seen_responses: set[int] = set()

        def _count_response(response) -> None:
            if response is not None and id(response) not in seen_responses:
                seen_responses.add(id(response))
                stats_acc["llm_requests"] += 1
                stats_acc["latency"] += response.latency_seconds
                stats_acc["tokens"] += response.usage.total_tokens or 0

        pending: list[tuple[NewsFact, NewsArticle]] = []
        for fact in selected:
            article = articles_by_id.get(fact.article_id)
            if article is None:
                rejections.append(
                    ClueRejection(
                        fact_id=fact.fact_id, stage="generation", reason="missing_article"
                    )
                )
                continue
            pending.append((fact, article))

        for round_index in range(self.max_regenerations_per_fact + 1):
            if not pending:
                break
            next_pending, round_accepted, round_rejections = await self._run_round(
                pending, news_date, _count_response
            )
            accepted.extend(round_accepted)
            rejections.extend(round_rejections)
            if round_index < self.max_regenerations_per_fact:
                stats_acc["regenerations"] += len(next_pending)
            pending = next_pending if round_index < self.max_regenerations_per_fact else []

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
        pending: list[tuple[NewsFact, NewsArticle]],
        news_date: date,
        count_response,
    ) -> tuple[list[tuple[NewsFact, NewsArticle]], list[ClueCandidate], list[ClueRejection]]:
        """One generate+validate+verify pass over every fact in `pending`.

        Returns (facts still needing another round, accepted candidates
        from this round, rejections from this round).
        """
        rejections: list[ClueRejection] = []
        fact_by_id = {fact.fact_id: (fact, article) for fact, article in pending}

        gen_results = await self.generator.generate_many(pending)
        staged_by_fact: dict[str, list[StagedCandidate]] = {}
        finished_fact_ids: set[str] = set()
        for fact, article in pending:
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
        any_passed_by_fact: dict[str, bool] = {}
        for fid, verify_outcome in zip(verify_keys, verify_outcomes, strict=True):
            count_response(verify_outcome.llm_response)
            fact, article = fact_by_id[fid]
            source_text = source_text_for(fact, article)
            any_passed = False
            # An infra failure (provider error/timeout, or a malformed
            # response that never yields a verdict) is not evidence the
            # clue is weak -- label it distinctly so it's never confused
            # with a genuine negative verification verdict in the pool's
            # rejection-reason breakdown.
            infra_unavailable = verify_outcome.error is not None
            for staged_candidate in staged_by_fact[fid]:
                verification = verify_outcome.results_by_style.get(staged_candidate.style)
                if verification is None or not verification.passes:
                    reason = (
                        "verification_unavailable" if infra_unavailable else "verification_failed"
                    )
                    detail = (
                        verify_outcome.error
                        if infra_unavailable
                        else (verification.notes if verification else "no result")
                    )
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
            any_passed_by_fact[fid] = any_passed

        next_pending = [
            (fact, article)
            for fact, article in pending
            if fact.fact_id not in finished_fact_ids
            and not any_passed_by_fact.get(fact.fact_id, False)
        ]
        return next_pending, accepted, rejections
