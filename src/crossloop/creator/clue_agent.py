"""Orchestrates clue generation: select facts, generate, validate, verify,
score, and assemble the daily candidate pool. One bounded regeneration pass
per fact when every variant fails verification.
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
from crossloop.schemas.news import FactBank, NewsArticle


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
        llm_requests = 0
        regenerations = 0
        total_latency = 0.0
        total_tokens = 0

        for fact in selected:
            article = articles_by_id.get(fact.article_id)
            if article is None:
                rejections.append(
                    ClueRejection(
                        fact_id=fact.fact_id, stage="generation", reason="missing_article"
                    )
                )
                continue

            fact_accepted, fact_rejections, fact_stats = await self._generate_and_verify_one(
                fact, article, news_date
            )
            accepted.extend(fact_accepted)
            rejections.extend(fact_rejections)
            llm_requests += fact_stats["llm_requests"]
            regenerations += fact_stats["regenerations"]
            total_latency += fact_stats["latency"]
            total_tokens += fact_stats["tokens"]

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

    async def _generate_and_verify_one(
        self, fact, article: NewsArticle, news_date: date
    ) -> tuple[list[ClueCandidate], list[ClueRejection], dict]:
        stats = {"llm_requests": 0, "regenerations": 0, "latency": 0.0, "tokens": 0}
        accepted: list[ClueCandidate] = []
        rejections: list[ClueRejection] = []
        source_text = source_text_for(fact, article)

        attempt = 0
        while True:
            gen_outcome = await self.generator.generate(fact, article)
            stats["llm_requests"] += 1
            if gen_outcome.llm_response is not None:
                stats["latency"] += gen_outcome.llm_response.latency_seconds
                stats["tokens"] += gen_outcome.llm_response.usage.total_tokens or 0

            if gen_outcome.error:
                rejections.append(
                    ClueRejection(
                        fact_id=fact.fact_id,
                        stage="generation",
                        reason="generation_failed",
                        detail=gen_outcome.error,
                    )
                )
                break

            staged: list[StagedCandidate] = []
            for raw in gen_outcome.raw_candidates:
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

            any_passed = False
            if staged:
                verify_outcome = await self.verifier.verify_batch(staged)
                stats["llm_requests"] += 1
                if verify_outcome.llm_response is not None:
                    stats["latency"] += verify_outcome.llm_response.latency_seconds
                    stats["tokens"] += verify_outcome.llm_response.usage.total_tokens or 0

                for staged_candidate in staged:
                    verification = verify_outcome.results_by_style.get(staged_candidate.style)
                    if verification is None or not verification.passes:
                        rejections.append(
                            ClueRejection(
                                fact_id=fact.fact_id,
                                stage="verification",
                                reason="verification_failed",
                                detail=verification.notes if verification else "no result",
                            )
                        )
                        continue
                    any_passed = True
                    quality = score_candidate(staged_candidate, source_text, verification)
                    accepted.append(
                        ClueCandidate(
                            candidate_id=f"{fact.fact_id}-{staged_candidate.style}",
                            fact_id=fact.fact_id,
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

            if any_passed or attempt >= self.max_regenerations_per_fact:
                break
            attempt += 1
            stats["regenerations"] += 1

        return accepted, rejections, stats
