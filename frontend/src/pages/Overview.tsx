import { motion } from "framer-motion";
import { Gauge, Target, ListChecks, Sparkles, Puzzle, Users, TrendingUp, History } from "lucide-react";
import HeroScene from "../components/HeroScene";
import CrosswordGrid from "../components/CrosswordGrid";
import { PERSONAS, PUZZLE, ROUNDS, TOTAL_ROUNDS, CURRENT_POLICY, ACTIVITY, averageScore } from "../data/genuine";

export default function Overview() {
  const latest = ROUNDS[ROUNDS.length - 1];
  const allAvg = ROUNDS.reduce((s, r) => s + averageScore(r), 0) / ROUNDS.length;

  return (
    <div className="shell">
      <section className="hero">
        <div className="hero-top">
          <motion.div
            className="hero-copy"
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, ease: "easeOut" }}
          >
            <div className="eyebrow" style={{ marginBottom: "0.75rem" }}>official-run-1 &middot; live training run</div>
            <h1>Every puzzle teaches the next.</h1>
            <p className="lede">
              An AI creator drafts a nine-by-nine crossword from the day's news. Three personas solve it blind.
              A Bayesian learner retunes tomorrow's puzzle toward a five-to-six-word solve.
            </p>
            <div className="hero-ctas">
              <a href="#/play" className="btn btn-primary">
                <Puzzle size={16} /> Play Crossword
              </a>
              <a href="#/learning" className="btn btn-secondary">
                Explore the Experiment
              </a>
            </div>
          </motion.div>

          <motion.div
            className="hero-stage"
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.6, ease: "easeOut", delay: 0.1 }}
          >
            <HeroScene />
          </motion.div>
        </div>

        <div className="stat-strip">
          <div className="panel stat-card">
            <span className="sc-label"><Gauge size={13} /> Training progress</span>
            <span className="sc-value">{ROUNDS.length} / {TOTAL_ROUNDS}</span>
            <span className="sc-sub">rounds complete</span>
          </div>
          <div className="panel stat-card">
            <span className="sc-label"><ListChecks size={13} /> Average words solved</span>
            <span className="sc-value">{allAvg.toFixed(1)} / 8</span>
            <span className="sc-sub">across {ROUNDS.length} completed rounds</span>
          </div>
          <div className="panel stat-card">
            <span className="sc-label"><Target size={13} /> Target difficulty</span>
            <span className="sc-value">5–6</span>
            <span className="sc-sub">words solved of 8</span>
          </div>
          <div className="panel stat-card">
            <span className="sc-label"><Sparkles size={13} /> Current learned policy</span>
            <span className="sc-value" style={{ fontSize: "1.2rem" }}>{CURRENT_POLICY.direction}</span>
            <span className="sc-sub">v{CURRENT_POLICY.version} &middot; familiarity bias {CURRENT_POLICY.familiarity_bias.toFixed(2)}</span>
          </div>
        </div>
      </section>

      <section className="dash">
        <div className="dash-grid">
          <div className="panel dp dp-preview">
            <div className="dp-head">
              <span className="dp-label"><Puzzle size={13} /> Latest crossword</span>
            </div>
            <span className="dp-title">Draft-2026-12-16</span>
            <CrosswordGrid words={PUZZLE.words} showTopics reveal size="mini" />
          </div>

          <div className="panel dp dp-persona">
            <div className="dp-head">
              <span className="dp-label"><Users size={13} /> Persona performance &middot; round {latest.n}</span>
            </div>
            <span className="dp-title">Words solved, out of 8</span>
            <div style={{ display: "flex", flexDirection: "column", gap: "0.7rem", marginTop: "0.3rem" }}>
              {Object.values(PERSONAS).map((p) => (
                <div className="bar-row" key={p.key}>
                  <span className="br-label">{p.label}</span>
                  <div className="bar-track">
                    <div className="bar-fill" style={{ width: `${(latest.scores[p.key] / 8) * 100}%`, background: p.color }} />
                  </div>
                  <span className="br-val mono">{latest.scores[p.key]} / 8</span>
                </div>
              ))}
            </div>
          </div>

          <div className="panel dp dp-progress">
            <div className="dp-head">
              <span className="dp-label"><TrendingUp size={13} /> Training progression</span>
            </div>
            <span className="dp-title">Avg words solved / round</span>
            <div className="progress-chart">
              {Array.from({ length: TOTAL_ROUNDS }, (_, i) => i + 1).map((n) => {
                const round = ROUNDS.find((r) => r.n === n);
                const avg = round ? averageScore(round) : 0;
                return (
                  <div className="pc-bar" key={n}>
                    <div className={`pc-col${round ? "" : " pending"}`} style={{ height: "68px" }}>
                      {round && <div className="fill" style={{ height: `${(avg / 8) * 100}%` }} />}
                    </div>
                    <span className="pc-n">R{n}</span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="panel dp dp-policy">
            <div className="dp-head">
              <span className="dp-label"><Sparkles size={13} /> Latest policy adjustment</span>
            </div>
            <div className="policy-shift">
              {latest.policy_before}<span className="arrow">&rarr;</span>{latest.policy_after}
            </div>
            <p style={{ color: "var(--ink-soft)", fontSize: "0.85rem", margin: 0 }}>
              Round {latest.n} ({latest.date}): {latest.explanation}.
            </p>
          </div>

          <div className="panel dp dp-activity">
            <div className="dp-head">
              <span className="dp-label"><History size={13} /> Experiment activity</span>
            </div>
            <div className="timeline">
              {ACTIVITY.map((a, i) => (
                <div className={`timeline-item${i === ACTIVITY.length - 1 ? " pending" : ""}`} key={a.date}>
                  <span className="tl-dot" />
                  <div>
                    <div className="tl-date">{a.date}</div>
                    <div className="tl-label">{a.label}</div>
                    <div className="tl-detail">{a.detail}</div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
