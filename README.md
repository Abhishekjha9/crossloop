# CrossLoop

A self-improving, news-driven crossword engine. A **creator** agent turns one
day's news into a 9x9, 8-word crossword; a **player** agent plays it as three
fixed personas; the creator reads how they played and improves itself for the
next round, with no manual editing in between.

This repository currently implements **Phase 1: Project Foundation and
Architecture** only. No news scraping, clue generation, solving, persona
simulation, or adaptive learning is implemented yet — those are later phases.

## Architecture

Three actors, strictly separated by what data they can see:

- **Creator** — owns `NewsFact`, `ClueCandidate`, and the full `CrosswordPuzzle`
  (answers, solution-grid letters, source titles). Builds puzzles and updates
  its own `LearningState` from round history.
- **Player** — only ever receives a `PublicPuzzle` (masked grid shape, clues
  without answers, no answer-bearing source titles) plus the news it is
  permitted to read for its persona. Has no memory between puzzles.
- **Referee** (`evaluation`) — holds the answer key, validates guesses, and
  scores whether a persona's result lands in the 5-6 words-solved target.

`crossloop.schemas.puzzle.CrosswordPuzzle.to_official_dict()` is the only path
from the internal model to the official submission JSON; it emits exactly the
`sample_puzzle.json` / `check_puzzle.py` shape and drops any internal-only
fields (e.g. `internal_notes`). `PublicPuzzle.from_puzzle()` is the only path
from creator-side data to what the player is allowed to see.

### Project structure

```
src/crossloop/
  schemas/       Pydantic v2 models: news, clues, puzzle, persona, play, learning
  news/          News ingestion interface (NewsIngestor)
  creator/       Creator agent interface (CreatorAgent)
  player/        Player agent interface (PlayerAgent)
  construction/  Grid-building interface (GridBuilder)
  learning/      Adaptive-learning interface (LearningAdapter)
  evaluation/    Referee / scoring interface (Evaluator)
  llm/           Provider-agnostic LLM interface + DI factory
  storage/       SQLite-backed LearningState persistence
  vendor/        check_puzzle.py, vendored unmodified
  config.py      Environment-based Settings (pydantic-settings)
  cli.py         Typer CLI
assets/
  sample_puzzle.json   Official sample, used as a test fixture
tests/
```

Every non-schema package above currently exposes only an abstract interface
(`ABC`) describing its contract and the data it is/isn't allowed to touch —
concrete implementations land in later phases.

### Persona configurations

| Persona              | Full articles on              | Gives up after   |
|----------------------|--------------------------------|------------------|
| `sports_fan`          | sports                         | 3 misses in a row |
| `entertainment_fan`   | entertainment                  | 4 misses in a row |
| `current_affairs_fan` | current_affairs                | 6 misses in a row |

Defined once, as frozen constants, in `crossloop.schemas.persona.PERSONAS`.

### LLM providers

`crossloop.llm.LLMProvider` is an abstract contract (`complete(messages) ->
LLMResponse`); `crossloop.llm.create_provider(settings)` resolves a concrete
provider by name via dependency injection. No provider (Gemini,
OpenAI-compatible) is implemented yet — Phase 1 ships the interface only.

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --dev
cp .env.example .env   # fill in provider/model/API key when Phase 2 lands
```

## Commands to run

```bash
uv run crossloop --help
uv run crossloop validate assets/sample_puzzle.json

uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Phase 1 implementation status

Done:

- src-based package layout, `pyproject.toml` (uv-managed), `.env.example`, `.gitignore`
- Strict Pydantic v2 models for every schema the assignment lists
- `CrosswordPuzzle.to_official_dict()` verified byte-for-byte compatible with
  `assets/sample_puzzle.json` via `check_puzzle.py`
- `PublicPuzzle` enforces answer/letter/title isolation from the player
- All three persona configs, exact miss limits
- Environment-based `Settings` (provider, model, API key, data/output dirs, db path, seed)
- `check_puzzle.py` vendored unmodified, wrapped by `crossloop validate`
- Typer CLI: `--help`, `validate`
- Unit tests: schema validation, sample-puzzle compatibility, persona configs,
  public-puzzle isolation, submission serialization, config loading
- `ruff` clean, `pytest` green

Known limitations (by design, out of scope for Phase 1):

- No news ingestion, clue generation, grid construction, player simulation,
  or adaptive-learning logic — only their interfaces exist
- No LLM provider is implemented; `create_provider()` raises until Phase 2
  registers one
- `CrosswordPuzzle`'s pydantic validators check shape/uniqueness/date
  consistency but do not replicate `check_puzzle.py`'s full connectivity
  check — that tool remains the single source of truth for submission
  validity

## Readiness for Phase 2

The schema, config, storage, and LLM-interface layers are stable enough for
Phase 2 (news ingestion + real clue generation) to build on without schema
churn. Phase 2 should implement a concrete `NewsIngestor`, a concrete
`LLMProvider`, and start wiring `CreatorAgent.create_puzzle`.
