// All data below is read directly from the live official-run-1 experiment
// artifacts (data/runs/official-run-1/checkpoint.json, improvement_log.md,
// puzzles/2026-12-16.json, and data/news/2026-12-16/play_*.json). Nothing
// here is fabricated or simulated — it is a snapshot taken while the
// experiment was paused after round 3 of 5.

export type PersonaKey = "sports_fan" | "entertainment_fan" | "current_affairs_fan";

export interface Persona {
  key: PersonaKey;
  label: string;
  color: string;
  soft: string;
  ink: string;
  topic: "sports" | "entertainment" | "current_affairs";
}

export const PERSONAS: Record<PersonaKey, Persona> = {
  sports_fan: {
    key: "sports_fan",
    label: "Sports fan",
    color: "var(--emerald)",
    soft: "var(--emerald-soft)",
    ink: "var(--emerald-ink)",
    topic: "sports",
  },
  entertainment_fan: {
    key: "entertainment_fan",
    label: "Entertainment fan",
    color: "var(--teal)",
    soft: "var(--teal-soft)",
    ink: "var(--teal-ink)",
    topic: "entertainment",
  },
  current_affairs_fan: {
    key: "current_affairs_fan",
    label: "Current-affairs fan",
    color: "var(--gold)",
    soft: "var(--gold-soft)",
    ink: "var(--gold-ink)",
    topic: "current_affairs",
  },
};

export interface PuzzleWord {
  id: string;
  direction: "across" | "down";
  row: number;
  col: number;
  answer: string;
  clue: string;
  topic: "sports" | "entertainment" | "current_affairs";
}

export const PUZZLE = {
  puzzle_id: "draft-2026-12-16",
  news_date: "2026-12-16",
  words: [
    { id: "1A", direction: "across", row: 1, col: 2, answer: "ROMANCE", clue: "Title of the Fontaines DC release that preceded their 2026 work.", topic: "entertainment" },
    { id: "2D", direction: "down", row: 1, col: 4, answer: "MESSIAH", clue: "Choral work noted for its “dancing” and “translucent” interpretation by an ensemble.", topic: "entertainment" },
    { id: "3A", direction: "across", row: 3, col: 4, answer: "STOKES", clue: "The big-name English star added to the Kolkata Knight Riders' roster.", topic: "sports" },
    { id: "4A", direction: "across", row: 5, col: 2, answer: "KNICKS", clue: "Defending NBA champions who faced controversy during their ring ceremony.", topic: "sports" },
    { id: "5D", direction: "down", row: 5, col: 9, answer: "ASLAN", clue: "Literature's pre-eminent Jesus lion, now voiced by a three-time Oscar winner.", topic: "entertainment" },
    { id: "6D", direction: "down", row: 7, col: 2, answer: "GMB", clue: "Group with a national officer speaking out on driver exploitation.", topic: "current_affairs" },
    { id: "7A", direction: "across", row: 7, col: 4, answer: "HANDEL", clue: "Creator of the oratorio showcased by Masaaki Suzuki's troupe.", topic: "entertainment" },
    { id: "8A", direction: "across", row: 9, col: 2, answer: "BEARDMAN", clue: "Western Australian speedster who sparked a bidding war at the Goa auction.", topic: "sports" },
  ] as PuzzleWord[],
};

export interface ReplayStep {
  word_id: string;
  guess: string;
  correct: boolean;
  confidence: number;
  latency: number;
  pattern: string;
}

export const REPLAYS: Record<PersonaKey, { words_solved: number; llm_requests: number; total_tokens: number; steps: ReplayStep[] }> = {
  sports_fan: {
    words_solved: 6, llm_requests: 8, total_tokens: 35573,
    steps: [
      { word_id: "3A", guess: "LAWRENCE", correct: false, confidence: 0.9, latency: 0.81, pattern: "______" },
      { word_id: "8A", guess: "BEARDMAN", correct: true, confidence: 1.0, latency: 0.77, pattern: "________" },
      { word_id: "5D", guess: "ASLAN", correct: true, confidence: 1.0, latency: 0.73, pattern: "____N" },
      { word_id: "2D", guess: "MESSIAH", correct: true, confidence: 1.0, latency: 1.02, pattern: "_______" },
      { word_id: "7A", guess: "HANDEL", correct: true, confidence: 1.0, latency: 0.80, pattern: "H____L" },
      { word_id: "1A", guess: "SKINTIA", correct: false, confidence: 0.3, latency: 0.81, pattern: "__M____" },
      { word_id: "4A", guess: "KNICKS", correct: true, confidence: 0.9, latency: 1.16, pattern: "__I___" },
      { word_id: "6D", guess: "GMB", correct: true, confidence: 0.9, latency: 0.83, pattern: "__B" },
    ],
  },
  entertainment_fan: {
    words_solved: 5, llm_requests: 8, total_tokens: 35895,
    steps: [
      { word_id: "5D", guess: "ASLAN", correct: true, confidence: 1.0, latency: 0.76, pattern: "_____" },
      { word_id: "7A", guess: "HANDEL", correct: true, confidence: 1.0, latency: 0.72, pattern: "_____L" },
      { word_id: "3A", guess: "BAKER", correct: false, confidence: 0.9, latency: 0.77, pattern: "______" },
      { word_id: "8A", guess: "BEARDMAN", correct: true, confidence: 1.0, latency: 0.78, pattern: "_______N" },
      { word_id: "2D", guess: "MESSIAH", correct: true, confidence: 1.0, latency: 0.73, pattern: "______H" },
      { word_id: "1A", guess: "SKINTIA", correct: false, confidence: 0.5, latency: 0.75, pattern: "__M____" },
      { word_id: "6D", guess: "EVR", correct: false, confidence: 0.9, latency: 1.72, pattern: "__B" },
      { word_id: "4A", guess: "KNICKS", correct: true, confidence: 0.9, latency: 0.70, pattern: "__I___" },
    ],
  },
  current_affairs_fan: {
    words_solved: 6, llm_requests: 8, total_tokens: 36210,
    steps: [
      { word_id: "5D", guess: "ASLAN", correct: true, confidence: 1.0, latency: 1.08, pattern: "_____" },
      { word_id: "8A", guess: "BEARDMAN", correct: true, confidence: 1.0, latency: 2.27, pattern: "_______N" },
      { word_id: "6D", guess: "EVR", correct: false, confidence: 0.9, latency: 8.22, pattern: "__B" },
      { word_id: "3A", guess: "BAKER", correct: false, confidence: 0.9, latency: 0.82, pattern: "______" },
      { word_id: "2D", guess: "MESSIAH", correct: true, confidence: 1.0, latency: 1.04, pattern: "_______" },
      { word_id: "7A", guess: "HANDEL", correct: true, confidence: 1.0, latency: 0.98, pattern: "H____L" },
      { word_id: "1A", guess: "ROMANCE", correct: true, confidence: 0.6, latency: 0.80, pattern: "__M____" },
      { word_id: "4A", guess: "KNICKS", correct: true, confidence: 0.85, latency: 0.70, pattern: "__I___" },
    ],
  },
};

export interface Round {
  n: number;
  date: string;
  scores: Record<PersonaKey, number>;
  policy_before: string;
  policy_after: string;
  explanation: string;
}

export const ROUNDS: Round[] = [
  { n: 1, date: "2026-12-14", scores: { sports_fan: 6, entertainment_fan: 5, current_affairs_fan: 4 }, policy_before: "neutral", policy_after: "neutral",
    explanation: "observed average solved = 5.00 vs target band 5-6" },
  { n: 2, date: "2026-12-15", scores: { sports_fan: 5, entertainment_fan: 8, current_affairs_fan: 6 }, policy_before: "neutral", policy_after: "increase_difficulty",
    explanation: "observed average solved = 6.33 vs target band 5-6: reorder clue-style preference toward indirect, prefer article depth" },
  { n: 3, date: "2026-12-16", scores: { sports_fan: 6, entertainment_fan: 5, current_affairs_fan: 6 }, policy_before: "increase_difficulty", policy_after: "neutral",
    explanation: "observed average solved = 5.67 vs target band 5-6: reverted toward neutral style/depth preference" },
];

export const TOTAL_ROUNDS = 5;

export const POSTERIOR = [
  { n: 1, before: 0.6875, after: 0.6339 },
  { n: 2, before: 0.6339, after: 0.7067 },
  { n: 3, before: 0.7067, after: 0.7072 },
];

export const CURRENT_POLICY = {
  version: 3,
  direction: "neutral",
  familiarity_bias: -0.1,
  prefer_styles: ["direct", "descriptive", "indirect"],
};

export const RUN_STATUS = {
  run_id: "official-run-1",
  rounds_complete: ROUNDS.length,
  total_rounds: TOTAL_ROUNDS,
  status_line: "Round 3 of 5 complete. Paused on a provider quota reset — resumes automatically, no data lost.",
};

export const ACTIVITY = [
  { date: "2026-12-14", label: "Round 1 trained", detail: "avg 5.00 / 8 solved · policy stayed neutral" },
  { date: "2026-12-15", label: "Round 2 trained", detail: "avg 6.33 / 8 solved · policy shifted to increase_difficulty" },
  { date: "2026-12-16", label: "Round 3 trained", detail: "avg 5.67 / 8 solved · policy reverted to neutral" },
  { date: "2026-12-17", label: "Round 4 in progress", detail: "paused on provider quota reset — resumes automatically" },
];

export function averageScore(round: Round): number {
  const vals = Object.values(round.scores);
  return vals.reduce((a, b) => a + b, 0) / vals.length;
}
