"""Persona configurations must match the assignment exactly."""

from crossloop.schemas.persona import PERSONAS


def test_persona_miss_limits():
    assert PERSONAS["sports_fan"].miss_limit == 3
    assert PERSONAS["entertainment_fan"].miss_limit == 4
    assert PERSONAS["current_affairs_fan"].miss_limit == 6


def test_persona_full_article_topics():
    assert PERSONAS["sports_fan"].full_article_topics == ["sports"]
    assert PERSONAS["entertainment_fan"].full_article_topics == ["entertainment"]
    assert PERSONAS["current_affairs_fan"].full_article_topics == ["current_affairs"]


def test_persona_configs_are_frozen():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PERSONAS["sports_fan"].miss_limit = 10
