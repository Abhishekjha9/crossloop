from crossloop.config import Settings
from crossloop.llm.bootstrap import register_default_providers
from crossloop.llm.factory import create_component_provider

register_default_providers()


def _settings(**overrides) -> Settings:
    base = dict(
        llm_provider="gemini",
        model_name="gemini-3.1-flash-lite",
        api_key="gemini-key",
        verification_llm_provider="openai_compatible",
        verification_model_name="llama-3.1-8b-instant",
        verification_api_key="groq-key",
        verification_api_base_url="https://api.groq.com/openai/v1",
        groq_min_request_interval_seconds=2.5,
        llm_min_request_interval_seconds=1.0,
    )
    base.update(overrides)
    return Settings(**base)


def test_extraction_generation_player_default_to_gemini_settings():
    settings = _settings()
    for component in ("extraction", "generation", "player"):
        provider = create_component_provider(component, settings)
        assert provider.model_name == "gemini-3.1-flash-lite"
        assert provider.api_key == "gemini-key"
        assert provider.min_request_interval_seconds == 1.0


def test_verification_defaults_to_groq_with_its_own_pacing():
    settings = _settings()
    provider = create_component_provider("verification", settings)
    assert provider.model_name == "llama-3.1-8b-instant"
    assert provider.api_key == "groq-key"
    assert provider.api_base_url == "https://api.groq.com/openai/v1"
    assert provider.min_request_interval_seconds == 2.5


def test_component_override_takes_precedence_over_generic_settings():
    settings = _settings(generation_model_name="gemini-pro", generation_api_key="override-key")
    provider = create_component_provider("generation", settings)
    assert provider.model_name == "gemini-pro"
    assert provider.api_key == "override-key"


def test_unknown_component_raises():
    import pytest

    with pytest.raises(ValueError, match="unknown pipeline component"):
        create_component_provider("nonsense", _settings())
