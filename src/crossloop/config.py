"""Environment-based configuration. No hardcoded credentials or news dates."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_prefix="CROSSLOOP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = Field(default="gemini", description="'gemini' or 'openai_compatible'")
    model_name: str = Field(default="gemini-2.0-flash")
    api_key: str = Field(default="")
    api_base_url: str = Field(default="")

    data_dir: Path = Field(default=Path("./data"))
    output_dir: Path = Field(default=Path("./output"))
    db_path: Path = Field(default=Path("./data/crossloop.db"))

    random_seed: int = Field(default=42)


def get_settings() -> Settings:
    """Load settings fresh from the current environment / .env file."""
    return Settings()
