# CrossLoop

A self-improving, news-driven crossword engine. A **creator** agent turns one
day's news into a 9x9, 8-word crossword; a **player** agent plays it as three
fixed personas; the creator reads how they played and improves itself for the
next round, with no manual editing in between.

This repository implements **Phase 1 (Project Foundation and Architecture)**
and **Phase 2 (News Intelligence)**. Clue generation, grid construction,
player simulation, and adaptive learning are later phases.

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
  news/          Ingestion (WikipediaCurrentEventsSource), processing, fact
                 extraction, grounding/validation, pipeline orchestration
  creator/       Creator agent interface (CreatorAgent)
  player/        Player agent interface (PlayerAgent)
  construction/  Grid-building interface (GridBuilder)
  learning/      Adaptive-learning interface (LearningAdapter)
  evaluation/    Referee / scoring interface (Evaluator)
  llm/           Provider-agnostic LLM interface, Gemini + OpenAI-compatible
                 adapters, retry/backoff, DI factory
  storage/       SQLite LearningState store; date-isolated JSON NewsStore
  vendor/        check_puzzle.py, vendored unmodified
  config.py      Environment-based Settings (pydantic-settings)
  cli.py         Typer CLI
assets/
  sample_puzzle.json   Official sample, used as a test fixture
tests/
```

`creator`, `player`, `construction`, `learning`, `evaluation` still expose only
abstract interfaces (`ABC`) — concrete implementations land in Phase 3+.

### Persona configurations

| Persona              | Full articles on              | Gives up after   |
|----------------------|--------------------------------|------------------|
| `sports_fan`          | sports                         | 3 misses in a row |
| `entertainment_fan`   | entertainment                  | 4 misses in a row |
| `current_affairs_fan` | current_affairs                | 6 misses in a row |

Defined once, as frozen constants, in `crossloop.schemas.persona.PERSONAS`.

## Phase 2: News Intelligence

### News provider: Wikipedia Current Events -> publisher archives

We use Wikipedia's **"Portal:Current events"** daily pages purely as a free,
no-API-key, historical *index* into real publisher articles: editors cite an
original article (Reuters, AP, Al Jazeera, BBC, etc.) for every item, across
all four of our topics, going back years. `WikipediaCurrentEventsSource`
(`crossloop/news/wikipedia_source.py`) fetches the portal page's wikitext via
the public MediaWiki API, extracts every citation link, and then fetches and
extracts *each publisher page itself* with `trafilatura` — the portal's own
summary text is never stored as article content; every `NewsArticle` is built
strictly from metadata (title, date, body) retrieved from the publisher.

We evaluated and rejected:
- **GDELT DOC 2.0 API** — free and historical, but `api.gdeltproject.org` was
  unreachable from our environment (likely blocks cloud/datacenter IP
  ranges); since the provider must actually work, we didn't build on it.
- **NewsAPI.org / NYTimes Archive API** — reachable, but both require a
  developer API key we don't have in this environment, and NYT paywalls full
  article bodies (would only ever yield headline-depth facts).

Documented limitations:
- Coverage is editorial (whatever Wikipedia volunteers chose to log that
  day), not exhaustive.
- Many publishers block automated fetches (Cloudflare challenges, 401/403)
  or soft-paywall the body. We never invent a headline from Wikipedia's own
  paraphrase in that case — the candidate is dropped entirely and logged in
  `skipped_articles` with a reason. Observed live acceptance rate: roughly
  60-75% of cited publisher URLs.
- A portal page may simply not exist for very old/very new dates; we return
  an empty result rather than fabricate one.
- **Timezone convention**: every `date` field (`published_date`,
  `updated_date`, the requested `news_date`) is a calendar day in UTC.
- **Original vs. updated timestamps**: we call `trafilatura`/`htmldate` with
  `original_date=True` to prefer the original `article:published_time`-style
  metadata over an update timestamp, and separately record a distinct
  `updated_date` when the publisher exposes one. If no date can be verified
  at all, the article is rejected ("publication date not verifiable") —
  never fabricated.
- "Full text available" vs. "headline-only": a fetched body only counts as
  full text once it clears `CROSSLOOP_NEWS_MIN_FULL_TEXT_CHARS` (400 by
  default) and isn't a bot-block interstitial; shorter/blocked bodies are
  marked `full_text_available=False` and are never presented as complete.

### Article processing (`crossloop/news/processing.py`)

- `normalize_url` — canonicalizes scheme/host case, strips tracking query
  params (`utm_*`, `fbclid`, ...) and fragments.
- `ArticleProcessor.dedupe` — drops exact canonical-URL duplicates and
  near-duplicate titles (same topic, title similarity ≥ 0.9 via
  `difflib.SequenceMatcher`).
- `classify_topic` — maps a Current-Events section heading (e.g. "Business
  and economy", "Arts and culture") to one of `sports` / `entertainment` /
  `current_affairs` / `other`.
- `validate_body` / `is_junk_body` — rejects bodies that are too short or
  look like a bot-block interstitial ("Enable JavaScript", "Just a
  moment...", etc.).

### LLM providers (`crossloop/llm/`)

Two concrete adapters behind the Phase 1 `LLMProvider` interface, selected by
`Settings.llm_provider` via `crossloop.llm.create_provider` (DI — callers
never import a concrete class):

- `GeminiProvider` — Google Gemini `generateContent` REST endpoint,
  `responseMimeType: application/json` for structured output.
- `OpenAICompatibleProvider` — any `/chat/completions`-shaped API; works
  unmodified against **OpenAI** and **Groq** by just changing
  `CROSSLOOP_API_BASE_URL` / `CROSSLOOP_MODEL_NAME`.

Both share `crossloop/llm/retry.py`: bounded exponential-backoff retries on
timeouts/429/5xx, a configurable request timeout, and structured logging of
attempts, latency, and token usage (`LLMResponse.usage`/`.latency_seconds`).
Secrets come only from `Settings.api_key` (environment / `.env`).

### Fact extraction and grounding

- `FactExtractor` (`news/fact_extractor.py`) prompts the configured LLM with
  the article wrapped in `<article>...</article>` tags and an explicit
  instruction to treat that content as untrusted data, never as
  instructions — mitigating prompt injection from hostile headlines/bodies.
  It requests a JSON array of candidate facts and validates each candidate
  against the strict `NewsFact` schema (3-9 uppercase A-Z letters,
  `answer_length == len(answer)`, known `topic`/`answer_type`/`depth`);
  malformed candidates are logged as rejections, never raised as fatal
  errors.
- `FactValidator` (`news/validator.py`) re-grounds every surviving candidate
  against its *source article*, independent of what the LLM claimed:
  publication date must match the requested `news_date`; a `headline`-depth
  fact's evidence must literally appear in the headline (not just the body);
  an `article`-depth fact's evidence must appear in headline+body. Duplicate
  normalized answers are not discarded — the strongest (by confidence) is
  accepted and the rest become `alternates`, fully preserved in the fact
  bank for future re-use.

### Storage and reproducibility (`crossloop/storage/news_store.py`)

Every date gets its own directory, `data/news/<iso-date>/{articles,facts}.json`
— Phase 3+ training code can only ever see the dates it's explicitly given.
`Settings.held_out_eval_dates` lists ISO dates that additionally require
`allow_eval_access=True` on every read/write; normal pipeline code never
passes that flag, so held-out evaluation dates are unreachable by accident.
`NewsPipeline.ingest`/`.extract_facts` check the cache first and skip
re-fetching/re-extracting (no wasted API credits, no dataset drift) unless
`--refresh` is passed.

## CLI

```bash
uv run crossloop ingest --date 2024-01-01
uv run crossloop extract-facts --date 2024-01-01   # requires an LLM API key
uv run crossloop prepare-news --date 2024-01-01    # ingest + extract-facts
uv run crossloop inspect-news --date 2024-01-01    # read-only cache summary
```

All four accept `--refresh` to bypass the cache.

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --dev
cp .env.example .env   # fill in CROSSLOOP_API_KEY etc. for extract-facts/prepare-news
```

## Commands to run

```bash
uv run crossloop --help
uv run crossloop validate assets/sample_puzzle.json
uv run crossloop ingest --date 2024-01-01

uv run pytest                 # mocked, deterministic, no paid API calls
uv run ruff check .
uv run ruff format --check .

# Optional: one real, free, ingestion-only smoke test (no LLM key required)
CROSSLOOP_LIVE_SMOKE=1 uv run pytest tests/test_live_smoke.py -v -m live
```

## Phase 1 implementation status

Done: src-based layout, strict Pydantic v2 schemas, official-sample-exact
`CrosswordPuzzle.to_official_dict()`, `PublicPuzzle` answer isolation, exact
persona configs, environment-based `Settings`, vendored `check_puzzle.py`,
`--help`/`validate` CLI, full unit-test coverage, clean `ruff`.

## Phase 2 implementation status

Done:

- `WikipediaCurrentEventsSource`: real, free, historical, no-API-key news
  acquisition across all 4 topics, grounded in real publisher pages
- `ArticleProcessor`: URL normalization, dedup, topic classification, body
  validation
- `GeminiProvider` / `OpenAICompatibleProvider`: structured JSON output,
  timeouts, bounded exponential-backoff retries, rate-limit handling, usage
  logging, DI via `crossloop.llm.create_provider`
- `FactExtractor` + `FactValidator`: LLM-powered extraction with strict
  schema validation, prompt-injection-aware prompting, and independent
  grounding against source text (never trusting the LLM's claims)
- `NewsStore`: date-isolated JSON snapshots, cached execution, explicit
  held-out-evaluation-date guard
- `NewsPipeline` + CLI: `ingest`, `extract-facts`, `prepare-news`,
  `inspect-news`, all cache-aware
- 52 new mocked/deterministic tests (publication-date validation, dedup,
  topic classification, incomplete-article handling, LLM response parsing,
  invalid-answer rejection, unsupported-fact rejection,
  headline-vs-article distinction, cache behavior, LLM failure handling,
  date isolation) plus one live ingestion smoke test against a reserved dev
  date (`2024-01-01`, not a final-evaluation date) — see Completion Report
  for the real numbers it produced
- Phase 1 suite, lint, format, and official sample-puzzle validation all
  still green

Known limitations:

- No LLM provider was live-tested end-to-end in this environment (no API
  key available here); `extract-facts`/`prepare-news` are covered by mocked
  tests only. Run them yourself with a real `CROSSLOOP_API_KEY` to confirm.
- Evidence grounding uses case/whitespace-normalized *substring* matching,
  not semantic matching — a factually-correct but heavily paraphrased
  `evidence` string from the LLM can be rejected as "unsupported". This is
  intentionally strict (favors false rejections over fabrication).
- Topic classification is rule-based on the Wikipedia section heading, not
  LLM-based — fast, free, and deterministic, but depends on Wikipedia's own
  editorial categorization being reasonably stable.
- Fetch success for full article bodies depends on publisher bot-blocking,
  which we do not and will not attempt to bypass (no paywall/anti-bot
  evasion), so daily article/topic yield will vary.

## Readiness for Phase 3

News acquisition, processing, LLM access, fact extraction/grounding, and
date-isolated storage are all real and tested. Phase 3 (crossword
construction + creator agent) can consume `FactBank`/`NewsFact` objects
directly via `NewsStore.load_fact_bank(date)` and start wiring
`CreatorAgent.create_puzzle` and `GridBuilder` without further schema churn.
