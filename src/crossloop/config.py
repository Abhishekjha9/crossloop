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
    model_name: str = Field(default="gemini-3.1-flash-lite")
    api_key: str = Field(default="")
    api_base_url: str = Field(default="")

    data_dir: Path = Field(default=Path("./data"))
    output_dir: Path = Field(default=Path("./output"))
    db_path: Path = Field(default=Path("./data/crossloop.db"))
    training_runs_dir: Path = Field(
        default=Path("./data/runs"), description="Isolated, per-run-id training artifacts"
    )
    evaluation_runs_dir: Path = Field(
        default=Path("./data/evaluations"), description="Isolated, per-run-id evaluation artifacts"
    )

    random_seed: int = Field(default=42)

    # News acquisition
    news_user_agent: str = Field(
        default="CrossLoopBot/0.1 (research project; contact: dev@example.invalid)"
    )
    news_request_timeout_seconds: float = Field(default=15.0)
    news_min_full_text_chars: int = Field(
        default=400, description="Below this, a fetched body counts as headline-only"
    )
    news_topic_acquisition_target: int = Field(
        default=10,
        ge=8,
        le=15,
        description="Target usable articles per primary topic (sports/entertainment/"
        "current_affairs) per day; never fabricated if unreachable",
    )

    # LLM request handling
    llm_timeout_seconds: float = Field(default=30.0)
    llm_max_retries: int = Field(default=3)
    llm_retry_base_delay_seconds: float = Field(default=1.0)
    llm_min_request_interval_seconds: float = Field(
        default=1.0,
        ge=0.0,
        description="Minimum spacing between outgoing LLM requests, to avoid "
        "free-tier rate limits proactively rather than only retrying after a 429",
    )

    # Dates held out for final evaluation: training/Phase-2-3 code must never
    # read or write news/fact data for these dates without explicit override.
    held_out_eval_dates: list[str] = Field(default_factory=list)

    # Clue generation (Phase 3)
    clue_max_facts_per_day: int = Field(
        default=50, ge=1, description="Cost cap: facts expanded into clue variants per day"
    )
    clue_max_regenerations_per_fact: int = Field(
        default=1,
        ge=0,
        description="Bounded retries when every variant for a fact fails verification",
    )
    clue_prompt_max_source_chars: int = Field(
        default=3000,
        ge=0,
        description="Caps article body chars sent in clue generation/verification prompts "
        "(token-cost control); validation/scoring always use the full article text",
    )

    # Grid construction (Phase 4) -- no LLM calls, pure search; reuses
    # `random_seed` as the default seed so runs are reproducible by default.
    puzzle_max_iterations: int = Field(default=5_000, ge=1, description="Per-restart budget")
    puzzle_max_backtracks: int = Field(default=5_000, ge=1, description="Per-restart budget")
    puzzle_max_restarts: int = Field(
        default=10, ge=1, description="Seeded restarts tried before giving up"
    )
    puzzle_max_layouts: int = Field(
        default=5,
        ge=1,
        description="Valid layouts collected per attempt before scoring/picking best",
    )

    # Player / gameplay (Phase 5)
    player_max_response_retries: int = Field(
        default=2,
        ge=0,
        description="Bounded retries per turn for provider errors or malformed JSON",
    )
    player_context_max_chars_per_article: int = Field(
        default=2000,
        ge=0,
        description="Deterministic per-article truncation for full-article topics",
    )
    player_context_max_total_full_chars: int = Field(
        default=12000,
        ge=0,
        description="Cumulative full-article budget; excess degrades to headlines",
    )


def get_settings() -> Settings:
    """Load settings fresh from the current environment / .env file."""
    return Settings()
