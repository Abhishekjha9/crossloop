import { useRef, useState } from "react";
import { Eraser, CheckCircle2 } from "lucide-react";
import CrosswordGrid, { getWordCells } from "../components/CrosswordGrid";
import { PERSONAS, PUZZLE } from "../data/genuine";
import type { PuzzleWord } from "../data/genuine";

export default function Play() {
  const words = PUZZLE.words;
  const [activeWordId, setActiveWordId] = useState<string>(words[0].id);
  const [values, setValues] = useState<Record<string, string>>({});
  const [status, setStatus] = useState<Record<string, "right" | "wrong" | undefined>>({});
  const inputRefs = useRef<Record<string, HTMLInputElement | null>>({});

  const activeWord = words.find((w) => w.id === activeWordId)!;
  const wordAt = (r: number, c: number): PuzzleWord | undefined =>
    words.find((w) => getWordCells(w).some((cell) => cell.r === r && cell.c === c));

  const activeCellKeys = new Set(getWordCells(activeWord).map((c) => `${c.r}_${c.c}`));

  function focusCell(r: number, c: number) {
    inputRefs.current[`${r}_${c}`]?.focus();
  }

  function handleInput(r: number, c: number, raw: string) {
    const val = raw.toUpperCase().replace(/[^A-Z]/g, "").slice(-1);
    setValues((prev) => ({ ...prev, [`${r}_${c}`]: val }));
    if (val) {
      const cells = getWordCells(activeWord);
      const idx = cells.findIndex((cell) => cell.r === r && cell.c === c);
      if (idx > -1 && idx < cells.length - 1) focusCell(cells[idx + 1].r, cells[idx + 1].c);
    }
    checkWord(activeWord, { ...values, [`${r}_${c}`]: val });
  }

  function handleKeyDown(r: number, c: number, e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Backspace" && !values[`${r}_${c}`]) {
      const cells = getWordCells(activeWord);
      const idx = cells.findIndex((cell) => cell.r === r && cell.c === c);
      if (idx > 0) focusCell(cells[idx - 1].r, cells[idx - 1].c);
    }
  }

  function checkWord(word: PuzzleWord, vals: Record<string, string>) {
    const cells = getWordCells(word);
    const guess = cells.map((cell) => vals[`${cell.r}_${cell.c}`] || " ").join("");
    if (guess.replace(/ /g, "").length !== word.answer.length) return;
    const correct = guess === word.answer;
    setStatus((prev) => {
      const next = { ...prev };
      cells.forEach((cell) => { next[`${cell.r}_${cell.c}`] = correct ? "right" : "wrong"; });
      return next;
    });
  }

  function clearAll() {
    setValues({});
    setStatus({});
  }

  const solvedCount = words.filter((w) => {
    const cells = getWordCells(w);
    return cells.every((cell) => status[`${cell.r}_${cell.c}`] === "right");
  }).length;

  const groups: Record<"across" | "down", PuzzleWord[]> = { across: [], down: [] };
  words.forEach((w) => groups[w.direction].push(w));

  return (
    <div className="shell page-body">
      <div className="page-head">
        <div className="eyebrow">{PUZZLE.news_date} &middot; {PUZZLE.puzzle_id}</div>
        <h1>Today's puzzle</h1>
        <p>A genuine, unedited puzzle drafted by CrossLoop's creator during round 3 of training. Click a cell or a clue to begin.</p>
      </div>

      <div className="play-layout">
        <div className="play-grid-wrap">
          <div className="play-toolbar panel">
            <span className="progress-pill mono">{solvedCount} / 8 solved</span>
            <button className="tb-btn" onClick={clearAll}>
              <Eraser size={13} /> Clear
            </button>
          </div>
          <div className="grid-card">
            <CrosswordGrid
              words={words}
              cellClassName={(r, c, cell) => {
                if (!cell) return "";
                const key = `${r}_${c}`;
                const classes: string[] = [];
                if (activeCellKeys.has(key)) classes.push(activeWord.row === r && activeWord.col === c ? "active-cell" : "active-word");
                if (status[key]) classes.push(status[key]!);
                return classes.join(" ");
              }}
              cellContent={(r, c, cell) => {
                if (!cell) return null;
                const key = `${r}_${c}`;
                return (
                  <input
                    ref={(el) => { inputRefs.current[key] = el; }}
                    maxLength={1}
                    autoComplete="off"
                    spellCheck={false}
                    value={values[key] || ""}
                    onFocus={() => { const w = wordAt(r, c); if (w) setActiveWordId(w.id); }}
                    onChange={(e) => handleInput(r, c, e.target.value)}
                    onKeyDown={(e) => handleKeyDown(r, c, e)}
                  />
                );
              }}
            />
          </div>
          {solvedCount === 8 && (
            <div className="solved-banner">
              <CheckCircle2 size={15} style={{ marginRight: "0.4rem", verticalAlign: "-2px" }} />
              Solved — matches the creator's own answer key.
            </div>
          )}
        </div>

        <div className="clue-groups">
          {(["across", "down"] as const).map((dir) => (
            <div className="clue-group" key={dir}>
              <h3>{dir}</h3>
              {groups[dir].map((w) => {
                const p = PERSONAS[w.topic === "sports" ? "sports_fan" : w.topic === "entertainment" ? "entertainment_fan" : "current_affairs_fan"];
                return (
                  <div
                    key={w.id}
                    className={`clue-item${w.id === activeWordId ? " active" : ""}`}
                    onClick={() => { setActiveWordId(w.id); focusCell(w.row, w.col); }}
                  >
                    <span className="cnum mono">{w.id.replace(/[AD]/, "")}</span>
                    <div>
                      <div className="ctext">{w.clue}</div>
                      <div className="topic-tag">
                        <span className="chip" style={{ background: p.color }} />
                        {w.topic.replace("_", " ")}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
