"""Environment-based configuration loading."""

from pathlib import Path

from crossloop.config import Settings


def test_defaults_when_no_env(monkeypatch):
    for key in (
        "CROSSLOOP_LLM_PROVIDER",
        "CROSSLOOP_MODEL_NAME",
        "CROSSLOOP_API_KEY",
        "CROSSLOOP_DATA_DIR",
        "CROSSLOOP_OUTPUT_DIR",
        "CROSSLOOP_DB_PATH",
        "CROSSLOOP_RANDOM_SEED",
    ):
        monkeypatch.delenv(key, raising=False)
    settings = Settings(_env_file=None)
    assert settings.llm_provider == "gemini"
    assert settings.random_seed == 42
    assert settings.data_dir == Path("./data")


def test_settings_read_from_env(monkeypatch):
    monkeypatch.setenv("CROSSLOOP_LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("CROSSLOOP_MODEL_NAME", "gpt-4o-mini")
    monkeypatch.setenv("CROSSLOOP_API_KEY", "test-key")
    monkeypatch.setenv("CROSSLOOP_RANDOM_SEED", "7")

    settings = Settings(_env_file=None)
    assert settings.llm_provider == "openai_compatible"
    assert settings.model_name == "gpt-4o-mini"
    assert settings.api_key == "test-key"
    assert settings.random_seed == 7


def test_api_key_not_hardcoded():
    settings = Settings(_env_file=None)
    assert settings.api_key == ""
