# CrossLoop

A self-improving, news-driven crossword engine. A **creator** agent turns one
day's news into a 9x9, 8-word crossword; a **player** agent plays it as three
fixed personas; the creator reads how they played and improves itself for the
next round, with no manual editing in between.

This repository implements **Phase 1 (Project Foundation and Architecture)**,
**Phase 2 (News Intelligence)**, and **Phase 2.1 (News Diversity and Live
Validation)**. Clue generation, grid construction, player simulation, and
adaptive learning are later phases.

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
  news/          Ingestion (GuardianArchiveProvider primary,
                 WikipediaCurrentEventsSource supplementary, CategoryAcquirer
                 for per-topic targets), processing, fact extraction,
                 grounding/validation, live validation, fact-quality
                 reporting, pipeline orchestration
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

## Phase 2.1: News Diversity and Live Validation

Phase 2's only source (Wikipedia Current Events) turned out heavily skewed
toward `current_affairs` (20 current_affairs vs. 1 sports, 1 entertainment
across 3 live dates) because that's what Wikipedia's volunteer editors log
most. Phase 2.1 fixes this with a primary provider built for per-topic
coverage, plus category-aware acquisition on top of it.

### Primary provider: The Guardian's dated category archives

`GuardianArchiveProvider` (`crossloop/news/guardian_source.py`) fetches
`https://www.theguardian.com/{section}/{year}/{month}/{day}/all` for 10
sections (Sport, Football, Film, Music, Culture, TV and Radio, Politics,
Business, Technology, World), parses the archive page for that day's article
links, and runs each through the *same* shared extraction pipeline as
Wikipedia (`crossloop/news/extraction.py`, factored out in this phase so both
providers share one code path instead of duplicating grounding logic).

One empirically-important detail: the Guardian's archive URL needs a
**lowercase 3-letter month abbreviation** (`jan`, `feb`, ...) and a
**zero-padded day** — `.../2024/01/01/all` 404s, `.../2024/jan/01/all` is the
real page. We use a fixed, locale-independent month-abbreviation table
rather than `strftime`, so this never depends on the host's locale.

Why Guardian over Wikipedia as primary: in live testing, Guardian gave a
**98.5% full-text success rate** (67/68 articles) versus ~40-65% through
Wikipedia's mixed-publisher citations, because it doesn't bot-block or
paywall ordinary fetches the way most cited publishers do. Wikipedia remains
supplementary for breadth. Single-publisher bias (one editorial voice) is a
real trade-off, mitigated by keeping Wikipedia as an independent second
source rather than the only one.

### Category-aware acquisition (`crossloop/news/acquisition.py`)

`CategoryAcquirer` targets `Settings.news_topic_acquisition_target`
(8-15, default 10) usable articles per primary topic per day:
1. Pull from Guardian's topic-mapped sections first, stopping as soon as a
   topic's target is met (never over-fetching once coverage is sufficient).
2. If Guardian alone falls short, fetch Wikipedia **once** and pull only the
   additional articles needed for that topic.
3. If still short after both sources, the shortfall is recorded explicitly
   in `AcquisitionStats.coverage_gaps` — never filled by fabricating
   articles.
4. A final cross-provider dedup pass (`ArticleProcessor.dedupe`) catches the
   same story cited by both Guardian and Wikipedia.

Live result for 2024-01-01 at `target_per_topic=10`: exactly 10/10/10
achieved, **zero coverage gaps**, Wikipedia never even needed — see the
Completion Report for the full numbers.

### Filler-word rejection

Fact-quality testing surfaced that without an explicit check, nothing stops
a weak extractor (or a non-compliant LLM) from proposing function words
("FOR", "WHO", "THE") as answers just because they're grammatically
well-formed and present in the text. `FactValidator` now rejects any answer
in a curated `FILLER_WORDS` set (reason `filler_word`) as a structural
safety net, independent of how well the configured LLM follows the "no
filler words" instruction in the prompt.

### Live LLM validation (`crossloop/news/live_validation.py`)

`run_live_validation` executes one real `extract_facts` call (cache
bypassed) against whatever LLM provider is configured, and reports:
structured-response compliance, answer normalization, accepted/rejected
counts, topic/depth diversity, latency, and token usage. **If no API key is
configured it returns `blocked=True` with an explicit reason — it never
claims success it didn't observe.** In this development environment, no
Gemini/Groq/OpenAI API key was available, so `crossloop validate-llm`
genuinely reports the blocker (verified both via a unit test and a live
smoke test against a real pipeline) rather than fabricating results — see
the Completion Report.

### Fact quality report (`crossloop/news/fact_report.py`)

`build_fact_quality_report` turns a cached `FactBank` into: accepted facts
per topic, headline-vs-article depth distribution, duplicate-answer rate
(alternates are preserved, not discarded), rejection rate and reasons,
answer-length distribution, and up to 5 example facts per primary topic.

## CLI

```bash
uv run crossloop ingest --date 2024-01-01                # Guardian + Wikipedia, category-aware
uv run crossloop extract-facts --date 2024-01-01          # requires an LLM API key
uv run crossloop prepare-news --date 2024-01-01           # ingest + extract-facts
uv run crossloop inspect-news --date 2024-01-01           # read-only cache summary
uv run crossloop validate-llm --date 2024-01-01           # one real LLM call + validation report
uv run crossloop fact-report --date 2024-01-01            # fact-quality analysis report
uv run crossloop generate-clues --date 2024-01-01          # requires an LLM API key
uv run crossloop inspect-clues --date 2024-01-01           # read-only cache summary
uv run crossloop generate-puzzle --date 2024-01-01 --seed 42   # no LLM calls
uv run crossloop inspect-puzzle --date 2024-01-01          # read-only cache summary
uv run crossloop play --puzzle <path> --persona sports_fan # single persona
uv run crossloop simulate --puzzle <path> --output <path>  # all 3 personas, exports official JSON
uv run crossloop train --date 2024-01-01                   # Bayesian update from real gameplay
uv run crossloop inspect-learning                           # policy + bucket summary, read-only
uv run crossloop reset-learning                              # back to fresh prior/neutral policy
uv run crossloop freeze-learning [--unfreeze]                 # stop/resume future policy changes
uv run crossloop estimate-training --dates d1,d2,d3,d4,d5       # preflight, no network/LLM calls
uv run crossloop run-training --dates d1,d2,d3,d4,d5 --run-id r # live: 5-round autonomous training
uv run crossloop run-training --dates d1,d2,d3,d4,d5 --run-id r --resume  # continue after a failure
uv run crossloop estimate-evaluation --dates d1,d2,d3                # preflight, no network/LLM calls
uv run crossloop evaluate --training-run r --dates d1,d2,d3 \
    --submission-date d4 --run-id e                  # live: controlled held-out comparison + export
uv run crossloop evaluate --training-run r --dates d1,d2,d3 \
    --submission-date d4 --run-id e --resume                         # continue after a failure
```

`ingest`/`extract-facts`/`prepare-news`/`generate-clues`/`generate-puzzle`/`play`/`simulate`
accept `--refresh` to bypass the cache.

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

# Optional: real, free, ingestion-only smoke tests (no LLM key required);
# also verifies the live LLM-validation blocker path against a real pipeline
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

## Phase 2.1 implementation status

Done:

- `GuardianArchiveProvider`: dated category archives across all 10
  assignment-specified sections, shared extraction pipeline, graceful
  404/rate-limit/publisher-restriction handling
- `CategoryAcquirer`: configurable per-topic targets (8-15/day), Guardian
  primary + Wikipedia supplementary, explicit coverage-gap recording,
  cross-provider dedup, no fabrication
- `FILLER_WORDS` rejection in `FactValidator` — a structural safety net
  independent of LLM prompt compliance
- `run_live_validation` + `crossloop validate-llm`: runs one real
  `extract_facts` call and honestly reports a blocker when no API key is
  configured (true in this environment)
- `build_fact_quality_report` + `crossloop fact-report`
- 19 new mocked/deterministic tests (archive URL generation, archive-page
  article extraction, multi-provider dedup, category-aware acquisition,
  rate-limit recovery, insufficient-coverage handling, live-validation
  blocker/diversity reporting) plus 4 live smoke tests against real Guardian
  + Wikipedia data and a real (key-less) pipeline — see Completion Report
- All 77 Phase 1/2 tests, lint, format, and official sample-puzzle
  validation still green (96 total tests passed, 4 gated live tests)

Known limitations:

- Live LLM fact extraction (Gemini/Groq) was **not** run end-to-end in this
  environment — no API key available. `validate-llm` and the mocked test
  suite cover the code path; run `validate-llm` yourself with a real
  `CROSSLOOP_API_KEY` to get genuine structured-response/grounding/latency
  numbers.
- Guardian is UK-edition news; per-topic coverage reflects its editorial
  choices, not a neutral global sample.
- Coverage-gap accounting happens before the final cross-provider dedup
  pass, so on the rare day Guardian and Wikipedia cite the exact same story,
  a topic could end up 1 article short of its recorded target after dedup.
- `FILLER_WORDS` is a curated list, not exhaustive — it catches common
  English function words, not every possible non-answer an LLM might
  propose.

## Phase 3: Creator Agent & Clue Generation

`FactBank` -> validated, scored `CandidatePool`, via `crossloop/creator/`:

- `ClueGenerator`: one batched LLM call per fact generates up to 3 style
  variants (`direct`/`descriptive`/`indirect`); bounded retries on malformed
  JSON; in-session cache.
- `ClueValidator`: deterministic checks -- answer format (3-9 A-Z), answer
  leakage, source-date validity, evidence grounded in the full article, and
  a depth-label check (a `headline`-depth clue's evidence must actually
  appear in the headline, not just the body) -- the same principle Phase
  2's `FactValidator` applies to facts.
- `SemanticVerifier`: one batched LLM call verifies every variant for a
  fact against factual grounding, answer identifiability, clarity,
  naturalness, and depth-correctness; failing facts get one bounded
  regeneration pass.
- `quality_scorer`: explainable `QualityScore` (grounding/clarity/
  specificity/relevance/naturalness + weighted total) -- editorial quality
  only, deliberately not a persona-specific solve-probability prediction.
- `familiarity`: deterministic, cost-free heuristic (answer-type prior +
  vowel ratio + length), not an LLM call.
- `selection.select_facts_for_generation`: deterministic, cost-capped,
  topic-balanced fact selection (dedup by answer, round-robin by topic).
- `ClueGenerationAgent` + `CluePipeline`: orchestration with the same
  cache-aware, date-isolated pattern as `NewsPipeline`/`NewsStore`
  (`clues.json` per date, held-out-eval-date guard reused).

```bash
uv run crossloop generate-clues --date 2024-01-01   # requires an LLM API key
uv run crossloop inspect-clues --date 2024-01-01    # grouped-by-answer, read-only
```

## Phase 3 implementation status

Done: full generate -> validate -> verify -> score -> persist pipeline;
46 new mocked/deterministic tests (generation retries/caching, validation
rejections, verification parsing/fallback, scoring, bounded regeneration,
fact selection, cache/date isolation, CLI) plus a real, live end-to-end run
against Gemini on the reserved dev date -- see Completion Report for exact
numbers, representative clues, and rejection breakdowns. All prior-phase
tests, lint, format, and the official sample-puzzle validator remain green.

Known limitations: free-tier Gemini rate limits (429s) caused some live
facts to fail generation/verification outright even with retries, so the
observed live pool (67 candidates / 25 unique answers at 30 facts) fell
short of the 80-150/40+ target -- the architecture is sized to hit that
range at the default `max_facts=50` with adequate quota; `quality_scorer`'s
`specificity`/`relevance` heuristics are simple word-overlap/punctuation
signals, not semantic judgments.

## Phase 4: Crossword Construction Engine

`CandidatePool` -> a validated, scored, 9x9 draft `CrosswordPuzzle`, via
`crossloop/construction/`, with zero LLM calls (pure search, reproducible
from cache alone):

- `Grid`/`can_place`: 1-indexed placement legality -- matching letters at
  genuine intersections only; any other adjacency (run-extension before/
  after a word, accidental parallel runs) is rejected so the grid can never
  contain an unintended letter run.
- `numbering.compute_numbering`: standard crossword numbering, implemented
  independently of `check_puzzle.py` but verified byte-identical against
  `assets/sample_puzzle.json`.
- `solver.solve`: incrementally grows one partial layout (pick the
  most-placeable remaining answer first, seeded-shuffle ties), rather than
  pre-selecting which 8-of-N answers to use -- backtracks on dead ends, and
  tries a fresh seed if one gets stuck. Each restart gets its **own**
  iteration/backtrack budget, so one pathological seed can't starve the
  rest. Collects several valid layouts (not just the first) for scoring.
- `validator.validate_layout`: independent structural validation (separate
  code path from the vendored checker) run on every candidate layout before
  it's ever eligible to be returned as successful -- checks shape, answer
  uniqueness/format, exact numbering-vs-placement match (the anti-accidental-
  run check), and BFS connectivity.
- `scoring.PuzzleScorer` (pluggable) + `DefaultPuzzleScorer`: explainable
  `LayoutScore` (topic/source diversity, mean editorial quality,
  intersections, across/down balance, compactness). Deliberately excludes
  any persona-specific solve-probability signal -- Phase 6 can add that as
  a new scorer behind the same interface.
- `NewsCreatorAgent` (concrete `CreatorAgent`): wires `PuzzleConstructor`
  to the rest of the system; `update_from_round` is an explicit no-op
  (adaptive learning is Phase 5+).
- `PuzzlePipeline`: cache-aware orchestration (`puzzle_draft.json`, same
  date-isolation/held-out-eval guard as facts/clues).

Draft puzzles (`plays=[]`) are deliberately **not** submission-ready: they
fail the official checker's "need one play per persona" check until a
later phase attaches real gameplay. Tests prove official-checker
compatibility using explicitly-labelled synthetic plays (test-only, never
generated for real puzzle files).

```bash
uv run crossloop generate-puzzle --date 2024-01-01 --seed 42   # no LLM calls
uv run crossloop inspect-puzzle --date 2024-01-01
```

## Phase 4 implementation status

Done: full select -> search -> validate -> score -> persist pipeline; 73 new
deterministic tests (grid placement legality, numbering, independent
structural validation, solver correctness/determinism/unsatisfiability,
scoring, source/date preservation, duplicate-answer collapsing, official-
checker compatibility via labelled synthetic plays, cache/date isolation,
CLI) plus a 10-seed benchmark against the real, live Phase 3 candidate pool
-- see Completion Report for exact numbers and sample grids. All prior-phase
tests, lint, format, and the official sample-puzzle validator remain green.

Known limitations: backtracking search can be slow in its worst case on
small/adversarial candidate pools (a synthetic 20-word stress test took
several seconds per seed) even though the real 32-answer live pool
constructs in well under a second across 10/10 seeds; `compactness`
scoring can reward sparse, spread-out layouts since it only penalizes
bounding-box area, not empty space within it.

## Phase 5: Player Agent and Game Referee

Fixed, memoryless LLM player + referee, via `crossloop/player/` and
`crossloop/evaluation/referee.py`:

- `context.build_persona_news_view`: exact knowledge isolation -- full
  articles only on a persona's own topics, headlines elsewhere. Documented
  deterministic chunking: full articles are truncated to a fixed per-
  article character budget in ingestion order; once the cumulative
  full-article budget is spent, further same-topic articles degrade to
  headline-only rather than being fabricated or dropped.
- `GameReferee` (stateless `Evaluator`) + `RefereeSession` (stateful,
  one per persona/puzzle playthrough): validates guesses without revealing
  answers, tracks consecutive misses, resets the streak on a correct
  guess, enforces each persona's exact give-up threshold, computes unique
  words solved, and raises `GameOverError`/`DuplicateAttemptError` if the
  player tries to act after termination or re-attempt a word.
- `CrosswordPlayerAgent`: one structured LLM turn per clue (clue ID,
  answer-or-empty, confidence), one committed attempt per word. A provider
  error gets a bounded same-turn retry; if every retry fails it raises
  `PlayerExecutionError` -- never recorded as a miss. A response that keeps
  failing to parse (not a provider error) falls back to an empty guess,
  deterministically. Same model/prompt/rules every call; state resets by
  constructing a fresh `RefereeSession` per persona/puzzle, never by
  mutating the agent.
- `GameSimulationPipeline`: per-persona play caching keyed by persona,
  a hash of the news snapshot, a hash of the `PublicPuzzle`, model name,
  and prompt version -- any change is a cache miss, not just a changed
  filename. Assembles the official `plays` list and writes
  `puzzle_final.json` (date-isolated, same held-out-eval guard).

`AttemptTelemetry`/`PlayTelemetry` (confidence, latency, tokens, known-
letters pattern, miss-streak trace) are a separate schema from
`PlayResult`/`CrosswordPuzzle.to_official_dict()` -- telemetry never
crosses into the submission JSON.

```bash
uv run crossloop play --puzzle path/to/puzzle.json --persona sports_fan
uv run crossloop simulate --puzzle path/to/puzzle.json --output output/final.json
```

`--puzzle` accepts either a `puzzle_draft.json` (Phase 4's `ConstructionResult`
shape) or a plain official-dict-shaped puzzle JSON.

## Phase 5 implementation status

Done: persona-isolated context, referee, LLM player, cache-aware
simulation pipeline, CLI. 42 new deterministic tests (knowledge isolation,
correct/incorrect/empty guesses, crossing-letter propagation, exact
give-up thresholds per persona, miss-streak reset, no-gameplay-after-
termination, answer-leakage prevention, cache-key sensitivity, state reset
between personas, provider-failure handling, official JSON validation)
plus a real, live end-to-end simulation against Gemini on the reserved dev
date (`2024-01-01`) -- see Completion Report for exact scores, a
representative near-miss, token usage, and official-checker output. All
prior-phase tests, lint, format, and the official sample-puzzle validator
remain green.

Known limitations: evidence of "intelligent" clue selection is only as
good as the configured model's own reasoning -- there is no separate
heuristic second-guessing its choice; the malformed-response fallback
(empty guess on the first remaining clue) is a deliberate simplification,
not an attempt to re-prompt with different phrasing; per-turn prompts
re-send the full remaining-clues list and persona news context every turn
(no incremental/delta context), which is simple and cache-friendly per
playthrough but not token-minimal for late-game turns.

## Phase 6: Adaptive Learning Engine

A hierarchical Beta-Bernoulli difficulty model (`crossloop/learning/bayesian_model.py`)
turns real `PlayTelemetry` into persona-specific solve-probability estimates,
with backoff through `global -> persona -> persona+accessibility ->
...+depth -> ...+style` so sparse per-round data never overfits a single
puzzle's worth of gameplay. `LearnedPuzzleScorer` (`learning/learned_scorer.py`)
wraps the existing `PuzzleScorer` interface unchanged, blending in a
`difficulty_fit` term (`sum((expected_solved-5.5)^2)`, minimized) alongside
editorial quality -- using creator-side predictions only, never live replay.
`AdaptivePolicy` (`learning/policy.py`) biases which already-verified clue
variant gets picked (style/depth/familiarity) based on how the last round
actually played, never by changing wording. `LearningEngine.apply_round`
(`learning/engine.py`) is atomic/idempotent per round id, excludes
malformed-LLM-response attempts from training (player behavior itself is
unchanged), and never counts an unattempted clue as incorrect. State
persists via the existing `LearningStore` (SQLite) and supports
export/load/reset/freeze. See `tests/test_bayesian_model.py`,
`tests/test_learning_engine.py` (trained on the real, cached 2024-01-01
Phase 5 gameplay -- not fabricated), and `tests/test_player_integrity.py`.

## Phase 7: Autonomous Training Orchestration

`TrainingOrchestrator` (`crossloop/training/orchestrator.py`) runs the
assignment's five-round self-improvement loop as one command,
`crossloop run-training --dates d1,d2,d3,d4,d5 --run-id <id>`, reusing the
existing per-date pipelines (`NewsPipeline`, `CluePipeline`,
`NewsCreatorAgent`, `GameSimulationPipeline`) unchanged and threading one
evolving, run-scoped `LearningState` through them round by round.

Key properties:

* **Isolated from development telemetry.** Each run starts from a fresh
  `AdaptivePolicy()`/`LearningState()` -- never the global `LearningStore`
  used by `crossloop train` -- and the 2024-01-01 dev date plus any
  configured `held_out_eval_dates` are rejected outright if passed as
  training dates.
* **Immutable baseline.** `policy_initial.json` is written once, before
  round 1, and never touched again; `policy_final.json` (frozen) is written
  only after round 5.
* **One puzzle per round, no outcome-based selection.** Construction
  (`NewsCreatorAgent.create_puzzle`) always runs to completion before
  simulation starts -- there is no "play several, keep the best" path.
* **Policy updates only after full validation.** A round's
  `LearningEngine.apply_round` call (via `update_from_round`) only happens
  after all three persona plays complete and the merged puzzle passes the
  vendored `check_puzzle.py` checker.
* **Resumable checkpoints.** `checkpoint.json` (atomic tmp-file-then-
  rename writes) records completed dates, the evolving learning state, and
  any `RoundFailure`. `--resume` re-enters at the first incomplete date;
  already-completed rounds are skipped (never replayed or re-learned --
  `apply_round` is idempotent per `puzzle_id`), and the existing per-date
  `NewsStore`/play caches mean a retried round doesn't repeat LLM calls it
  already made successfully (e.g. persona 1 of 3 already cached).
* **Player invariance across resume.** `player_config_hash` (model,
  prompt version, retry/context settings) is computed once per process and
  checked against the checkpoint's stored value on `--resume`; a mismatch
  raises rather than silently continuing with a changed player.
* **Honest failure.** Any round-level exception (construction failure,
  checker failure, exhausted LLM retries, etc.) is recorded as a
  `RoundFailure`, the checkpoint is saved as `status="failed"`, and
  `TrainingRunError` propagates to the CLI -- never a silently skipped or
  fabricated round.
* **Run artifacts**, isolated under `CROSSLOOP_TRAINING_RUNS_DIR/<run_id>/`:
  `manifest.json`, `policy_initial.json`, `policy_final.json`,
  `checkpoint.json`, `improvement_log.json` + `.md` (one entry per round:
  predicted/observed scores, give-up status, distance from the 5-6 band,
  topic/depth/style distributions, posterior mean before/after, policy
  before/after and why, source/latency/token/checker status), and
  `puzzles/<date>.json` per round. The underlying per-date news/fact/clue/
  puzzle/gameplay cache remains the existing shared, date-keyed `NewsStore`
  (each training date is expected to be used by exactly one run).
* **Preflight**: `crossloop estimate-training --dates ...` computes an
  LLM-request estimate from configured caps and the one real reference
  point available (8 requests/persona/puzzle, from the genuine Phase 5 dev
  run) -- no network or LLM calls.

See `tests/test_training_orchestrator.py` for mocked-pipeline coverage of
five-round execution, date isolation (duplicate/dev/held-out dates),
policy propagation, checkpoint recovery after a mid-run failure, duplicate-
update prevention on `--resume`, player-config-hash invariance, failure
handling (no fabricated/skipped rounds), and checkpoint/log
serialization round-trips.

Not yet implemented (explicit Phase 7 scope limit): reading from the final
held-out evaluation dates, and Phase 8 evaluation itself.

## Phase 8: Controlled Evaluation and Final Puzzle Export

`EvaluationOrchestrator` (`crossloop/held_out_eval/orchestrator.py`) answers
one question honestly: does the trained creator outperform its initial
policy on unseen dates? `crossloop evaluate --training-run <id> --dates
d1,d2,d3 --submission-date <date> --run-id <id>` runs it end to end.

Key properties:

* **Requires a genuinely completed training run.** Loads
  `<training-run>/checkpoint.json`, rejects it if `status != "completed"`
  or the final policy isn't `frozen`.
* **Three distinct, unseen, designated dates.** Rejected if any date was
  part of the training run's 5 dates, is the 2024-01-01 dev date, or (when
  `CROSSLOOP_HELD_OUT_EVAL_DATES` is configured) isn't one of the
  designated held-out dates. Exactly one date must equal
  `submission_date - 1 day`.
* **Controlled comparison, same snapshot.** For each date, news/facts/clues
  are fetched *once* (via `NewsPipeline`/`CluePipeline` with
  `allow_eval_access=True`, since these are genuinely held-out dates) and
  reused for both variants -- only the `LearningState` differs: baseline
  uses `LearningState(policy=initial_policy)` (no learned model at all),
  trained uses the training run's full final `LearningState` (frozen
  policy + learned difficulty model). Construction always completes before
  either puzzle is played; policy-driven clue-variant selection differences
  between the two are counted and reported (`candidate_selection_differences`),
  never hidden. Neither policy is ever updated.
* **Metrics**, per `EvaluationSummary`/`DateComparison`: persona scores,
  `target_error(solved) = max(5-solved, solved-6, 0)`, % of plays landing in
  the 5-6 band, give-up rate, official-checker pass/fail, topic/depth/style
  distribution, unique source articles, construction latency, and
  simulation LLM usage -- baseline vs. trained, with the improvement
  (or regression) reported as-is. `sample_size_note` flags the 3-date,
  9-play-per-variant sample as too small for strong statistical claims.
* **Final export.** The trained variant's 3 puzzles get puzzle ids
  `final-1`/`final-2`/`final-3` (matching the exact ids the assignment's
  sample data uses) and are written to `final-{1,2,3}.json` under
  `CROSSLOOP_OUTPUT_DIR` (plus an archival copy under the evaluation run's
  own `export/` directory), each re-verified against the unmodified
  `check_puzzle.py` before being returned.
* **Isolated artifacts per run**, under `CROSSLOOP_EVALUATION_RUNS_DIR/<run_id>/`:
  `manifest.json`, `policy_initial.json`, `policy_final.json`,
  `checkpoint.json`, `comparison_report.{json,md}`, `records/<date>-
  {baseline,trained}.json`, `puzzles/<date>-{baseline,trained}.json`,
  `export/final-{1,2,3}.json`. Gameplay/puzzle artifacts are deliberately
  *not* written through `NewsStore`'s per-date puzzle/play slots, since
  those are keyed by date only and each date here needs two independently
  played puzzles -- reusing them would let one variant's save silently
  clobber the other's.
* **Resumable, idempotent, invariant-checked.** `--resume` skips dates
  already present in `checkpoint.comparisons` (each (date, variant)'s
  record/puzzle files on disk also short-circuit replay at a finer grain);
  player-config-hash and the training run's initial/final policies are
  re-verified on every resume and raise if either has drifted.
* **Preflight**: `crossloop estimate-evaluation --dates d1,d2,d3` -- pure
  arithmetic, no network/LLM calls.

See `tests/test_evaluation_orchestrator.py` (mocked pipelines/player, real
construction and official checker) for coverage of date isolation
(training-seen dates, non-designated dates), submission-date validation,
baseline-vs-trained comparison and candidate-selection differences, frozen-
policy integrity, resume behavior (no replayed gameplay), metric
calculations against the exact `target_error` formula, and official export
compatibility.

Not yet implemented / explicit scope limits: reading from dates outside the
designated held-out set, and anything beyond this one controlled
comparison (no further phases are scoped in this assignment).

## Live execution and quota

Run in this order, never skipping ahead:

```bash
uv run crossloop estimate-training --dates d1,d2,d3,d4,d5   # preflight
uv run crossloop run-training --dates d1,d2,d3,d4,d5 --run-id main-run
# confirm: crossloop's own checkpoint.json shows status == "completed"
uv run crossloop estimate-evaluation --dates h1,h2,h3        # preflight
uv run crossloop evaluate --training-run main-run --dates h1,h2,h3 \
    --submission-date <h3 + 1 day> --run-id main-eval
```

Do not launch `evaluate` against genuine submission dates until
`run-training`'s checkpoint for that run id genuinely reports
`"status": "completed"` and the submission date has been confirmed --
`EvaluationOrchestrator` enforces this (it raises rather than proceeding),
but the live run should never be started speculatively regardless.
