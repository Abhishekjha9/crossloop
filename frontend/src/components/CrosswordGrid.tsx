import type { CSSProperties } from "react";
import type { PuzzleWord } from "../data/genuine";

export interface CellData {
  letter: string;
  topics: string[];
}

export interface Layout {
  cells: Record<string, CellData>;
  numbers: Record<string, number>;
}

export function buildLayout(words: PuzzleWord[]): Layout {
  const cells: Record<string, CellData> = {};
  const numbers: Record<string, number> = {};
  words.forEach((w) => {
    const dr = w.direction === "down" ? 1 : 0;
    const dc = w.direction === "across" ? 1 : 0;
    for (let i = 0; i < w.answer.length; i++) {
      const r = w.row + dr * i;
      const c = w.col + dc * i;
      const key = `${r}_${c}`;
      if (!cells[key]) cells[key] = { letter: w.answer[i], topics: [] };
      cells[key].topics.push(w.topic);
    }
    const key0 = `${w.row}_${w.col}`;
    if (!numbers[key0]) numbers[key0] = parseInt(w.id, 10);
  });
  return { cells, numbers };
}

export function getWordCells(w: PuzzleWord) {
  const dr = w.direction === "down" ? 1 : 0;
  const dc = w.direction === "across" ? 1 : 0;
  const out: { r: number; c: number }[] = [];
  for (let i = 0; i < w.answer.length; i++) out.push({ r: w.row + dr * i, c: w.col + dc * i });
  return out;
}

interface CrosswordGridProps {
  words: PuzzleWord[];
  showTopics?: boolean;
  reveal?: boolean;
  size?: "default" | "mini";
  style?: CSSProperties;
  cellContent?: (r: number, c: number, cell: CellData | undefined) => React.ReactNode;
  cellClassName?: (r: number, c: number, cell: CellData | undefined) => string;
  onCellClick?: (r: number, c: number) => void;
}

export default function CrosswordGrid({
  words,
  showTopics,
  reveal,
  size = "default",
  style,
  cellContent,
  cellClassName,
  onCellClick,
}: CrosswordGridProps) {
  const layout = buildLayout(words);
  const cellPx = size === "mini" ? "clamp(20px, 2.8vw, 30px)" : "clamp(26px, 3.4vw, 40px)";

  const rows = [];
  for (let r = 1; r <= 9; r++) {
    for (let c = 1; c <= 9; c++) {
      const key = `${r}_${c}`;
      const cell = layout.cells[key];
      const num = layout.numbers[key];
      const topic = cell?.topics[0];
      rows.push(
        <div
          key={key}
          className={
            "xw-cell" +
            (cell ? "" : " block") +
            (cell && showTopics && topic ? ` topic-${topic}` : "") +
            (cellClassName ? ` ${cellClassName(r, c, cell)}` : "")
          }
          onClick={onCellClick ? () => onCellClick(r, c) : undefined}
        >
          {cell && num ? <span className="num">{num}</span> : null}
          {cellContent ? cellContent(r, c, cell) : cell ? <span>{reveal ? cell.letter : ""}</span> : null}
        </div>
      );
    }
  }

  return (
    <div
      className={`xw-grid${size === "mini" ? " mini" : ""}`}
      style={{ gridTemplateColumns: `repeat(9, ${cellPx})`, gridTemplateRows: `repeat(9, ${cellPx})`, ...style }}
    >
      {rows}
    </div>
  );
}
