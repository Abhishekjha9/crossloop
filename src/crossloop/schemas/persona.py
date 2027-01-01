"""Player persona configurations, exactly as specified by the assignment."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

PERSONA_NAMES = ("sports_fan", "entertainment_fan", "current_affairs_fan")


class PersonaConfig(BaseModel):
    """Fixed behavioral config for one player persona.

    The player has no memory between puzzles and never changes, so these
    configs are immutable constants, not learned state.
    """

    model_config = ConfigDict(frozen=True)

    name: str
    full_article_topics: list[str] = Field(
        description="Topics this persona reads full articles on; everything else is headlines only"
    )
    miss_limit: int = Field(gt=0, description="Consecutive misses before the persona gives up")


PERSONAS: dict[str, PersonaConfig] = {
    "sports_fan": PersonaConfig(name="sports_fan", full_article_topics=["sports"], miss_limit=3),
    "entertainment_fan": PersonaConfig(
        name="entertainment_fan", full_article_topics=["entertainment"], miss_limit=4
    ),
    "current_affairs_fan": PersonaConfig(
        name="current_affairs_fan", full_article_topics=["current_affairs"], miss_limit=6
    ),
}
