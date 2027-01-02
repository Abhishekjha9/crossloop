import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Play, Pause, CheckCircle2, XCircle } from "lucide-react";
import CrosswordGrid, { buildLayout, getWordCells } from "../components/CrosswordGrid";
import { PERSONAS, PUZZLE, REPLAYS } from "../data/genuine";
import type { PersonaKey } from "../data/genuine";

export default function Replay() {
  const [persona, setPersona] = useState<PersonaKey>("sports_fan");
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const timer = useRef<number | null>(null);

  const data = REPLAYS[persona];
  const layout = buildLayout(PUZZLE.words);

  useEffect(() => {
    setStep(0);
    setPlaying(false);
    if (timer.current) window.clearInterval(timer.current);
  }, [persona]);

  useEffect(() => {
    if (playing) {
      timer.current = window.setInterval(() => {
        setStep((s) => {
          if (s >= data.steps.length - 1) {
            setPlaying(false);
            return s;
          }
          return s + 1;
        });
      }, 900);
    } else if (timer.current) {
      window.clearInterval(timer.current);
    }
    return () => { if (timer.current) window.clearInterval(timer.current); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing]);

  const revealed = new Set<string>();
  for (let i = 0; i <= step && i < data.steps.length; i++) {
    const s = data.steps[i];
    if (!s.correct) continue;
    const word = PUZZLE.words.find((w) => w.id === s.word_id);
    if (!word) continue;
    getWordCells(word).forEach((cell) => revealed.add(`${cell.r}_${cell.c}`));
  }

  const avgConf = (data.steps.reduce((s, x) => s + x.confidence, 0) / data.steps.length).toFixed(2);
  const avgLat = (data.steps.reduce((s, x) => s + x.latency, 0) / data.steps.length).toFixed(2);

  return (
    <div className="shell page-body">
      <div className="page-head">
        <div className="eyebrow">genuine telemetry &middot; draft-2026-12-16</div>
        <h1>Agent replay</h1>
        <p>Step-by-step, this is exactly what each persona guessed, how confident it said it was, and how long the model took — recorded live during round 3, never re-run to look better.</p>
      </div>

      <div className="persona-tabs">
        {Object.values(PERSONAS).map((p) => (
          <button key={p.key} className={`persona-tab${p.key === persona ? " active" : ""}`} onClick={() => setPersona(p.key)}>
            <span className="chip" style={{ background: p.color }} />
            {p.label}
          </button>
        ))}
      </div>

      <div className="replay-layout">
        <div>
          <div className="replay-stats">
            <div className="stat-box"><div className="label">Words solved</div><div className="val mono">{data.words_solved} / 8</div></div>
            <div className="stat-box"><div className="label">Give up</div><div className="val mono">No</div></div>
            <div className="stat-box"><div className="label">Avg. confidence</div><div className="val mono">{avgConf}</div></div>
            <div className="stat-box"><div className="label">Avg. latency</div><div className="val mono">{avgLat}s</div></div>
          </div>
          <div className="replay-controls">
            <button className="icon-btn" onClick={() => setStep((s) => Math.max(0, s - 1))}><ChevronLeft size={16} /></button>
            <button className="btn btn-primary" style={{ flex: 1, justifyContent: "center" }} onClick={() => setPlaying((p) => !p)}>
              {playing ? <Pause size={15} /> : <Play size={15} />} {playing ? "Pause" : "Play steps"}
            </button>
            <button className="icon-btn" onClick={() => setStep((s) => Math.min(data.steps.length - 1, s + 1))}><ChevronRight size={16} /></button>
          </div>
          <div className="grid-card">
            <CrosswordGrid
              words={PUZZLE.words}
              cellContent={(r, c, cell) => {
                if (!cell) return null;
                const key = `${r}_${c}`;
                return <span>{revealed.has(key) ? layout.cells[key]?.letter : ""}</span>;
              }}
              cellClassName={(r, c, cell) => (cell && revealed.has(`${r}_${c}`) ? "right" : "")}
            />
          </div>
        </div>

        <div className="step-list">
          {data.steps.map((s, i) => (
            <div key={i} className={`step-row${i <= step ? " revealed" : ""}${i === step ? " current" : ""}`}>
              <div className="s-word mono">{s.word_id}</div>
              <div className="s-main">
                <span className="s-guess">{s.guess}</span>
                <span className="s-pattern">pattern {s.pattern}</span>
              </div>
              <div className="s-conf mono">conf {s.confidence.toFixed(1)}<br />{s.latency.toFixed(2)}s</div>
              <span className={`s-badge ${s.correct ? "correct" : "wrong"}`}>
                {s.correct ? <CheckCircle2 size={12} /> : <XCircle size={12} />} {s.correct ? "correct" : "miss"}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
