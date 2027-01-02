import { PERSONAS, ROUNDS, TOTAL_ROUNDS, POSTERIOR, CURRENT_POLICY, RUN_STATUS, averageScore } from "../data/genuine";

export default function Learning() {
  const last = POSTERIOR[POSTERIOR.length - 1];

  return (
    <div className="shell page-body">
      <div className="page-head">
        <div className="eyebrow">{RUN_STATUS.run_id} &middot; live training run</div>
        <h1>Learning dashboard</h1>
        <p>{RUN_STATUS.status_line}</p>
      </div>

      <h2 className="section-h">Persona scores vs. the 5–6 target band</h2>
      <div className="legend">
        {Object.values(PERSONAS).map((p) => (
          <span key={p.key}><i className="chip" style={{ background: p.color }} />{p.key}</span>
        ))}
      </div>
      <div className="round-track">
        {Array.from({ length: TOTAL_ROUNDS }, (_, i) => i + 1).map((n) => {
          const round = ROUNDS.find((r) => r.n === n);
          return (
            <div className={`round-row${round ? "" : " pending"}`} key={n}>
              <div className="r-label">
                Round {n}
                <br />
                <small style={{ color: "var(--ink-faint)" }}>{round ? round.date : "not yet run"}</small>
              </div>
              <div className="band-track">
                <div className="band-target" style={{ left: `${(5 / 8) * 100}%`, width: `${(1 / 8) * 100}%` }} />
                {round &&
                  Object.values(PERSONAS).map((p) => (
                    <div
                      key={p.key}
                      className="band-dot"
                      style={{ left: `${(round.scores[p.key] / 8) * 100}%`, background: p.color }}
                      title={`${p.key}: ${round.scores[p.key]}/8`}
                    />
                  ))}
              </div>
              <div className="r-meta">{round ? `avg ${averageScore(round).toFixed(1)} / 8` : "—"}</div>
            </div>
          );
        })}
      </div>

      <div className="two-col">
        <div>
          <h2 className="section-h">Policy changes, round by round</h2>
          {ROUNDS.map((round) => (
            <div className="policy-card panel" key={round.n}>
              <div className="pc-top">
                <span className="pc-round mono">Round {round.n} &middot; {round.date}</span>
              </div>
              <div className="policy-shift">{round.policy_before}<span className="arrow">&rarr;</span>{round.policy_after}</div>
              <p>{round.explanation}.</p>
            </div>
          ))}
        </div>
        <div>
          <h2 className="section-h">Current policy state</h2>
          <div className="policy-card panel">
            <div className="pc-top"><span className="pc-round mono">version {CURRENT_POLICY.version}</span></div>
            <div className="policy-shift">direction: {CURRENT_POLICY.direction}</div>
            <p>familiarity bias {CURRENT_POLICY.familiarity_bias.toFixed(2)} &middot; prefers {CURRENT_POLICY.prefer_styles.join(" → ")} clue styles</p>
          </div>
          <h2 className="section-h" style={{ marginTop: "2rem" }}>Posterior mean (global)</h2>
          <div className="policy-card panel">
            <div className="pc-top"><span className="pc-round mono">after round {last.n}</span></div>
            <div className="policy-shift">{last.before.toFixed(4)}<span className="arrow">&rarr;</span>{last.after.toFixed(4)}</div>
            <p>Hierarchical Beta-Bernoulli posterior mean across all personas and clue styles — the creator's running estimate of how solvable an average clue is.</p>
          </div>
        </div>
      </div>
    </div>
  );
}
