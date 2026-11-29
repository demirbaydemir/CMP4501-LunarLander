import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import type { Experiment, LeaderboardData, SeedMetrics, TouchdownRun } from "../../types";
import { OUTCOMES, asset, comparablePair, expPath, famInfo, fmtDelta, isRef, outcomeOf, runWithSeeds, val } from "../../lib";
import { FamilyIcon } from "../FamilyIcon";
import { SITE } from "../../site.config";
import { TipBody } from "../../tooltip";
import { Cloud, type CloudPt } from "../charts/Cloud";
import { HBars } from "../charts/HBars";
import { Lines } from "../charts/Lines";
import { Outcomes } from "../charts/Outcomes";
import { Strip, type StripRow } from "../charts/Strip";
import { OutcomeChip, SectionHead, V, VerdictChip } from "../ui";
import { famColor } from "./Leaderboard";

const SHORT: Record<string, string> = {
  H: "Heuristic controller", A9: "Tabular final", A8: "Tuned bins", Q0: "Tabular baseline", R: "Random agent",
  "DQN-0": "DQN baseline", "DQN-H1": "DQN final",
};

/** Light → dark ramps per method family, darker = better final return. */
const RAMPS: Record<string, string[]> = {
  q_learning: ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"],
  dqn: ["#f9b48f", "#f6925f", "#f47230", "#cf5a1d", "#a84612"],
};
const label = (e: Experiment) => SHORT[e.id] ?? (e.title.length > 26 ? e.title.slice(0, 25) + "…" : e.title);
const rampColor = (fam: string, i: number, n: number) => {
  const ramp = RAMPS[fam] ?? ["#8a8f98"];
  return ramp[Math.round((ramp.length - 1) * (n === 1 ? 1 : i / (n - 1)))];
};

export function FinalResults({ data }: { data: LeaderboardData }) {
  const E = data.byId;
  const ret = (e?: Experiment) => e?.metrics?.mean_return?.mean;
  // every 10-seed run, plus the references
  const finals = data.experiments.filter((e) => e.metrics && (isRef(e) || (e.n_seeds ?? 0) >= 10))
    .sort((a, b) => ret(b)! - ret(a)!);
  const refs = [
    ...(ret(E["H"]) !== undefined ? [{ name: "Heuristic (eval)", y: ret(E["H"])!, color: "#3b4049" }] : []),
    ...(ret(E["R"]) !== undefined ? [{ name: "Random (eval)", y: ret(E["R"])!, color: "#8a8f98" }] : []),
  ];
  // one learning-curve panel per method (own x axis in episodes, shared y axis)
  const panels = ["q_learning", "dqn"].map((fam) => {
    const exps = finals.filter((e) => e.family === fam && e.curve).sort((a, b) => ret(a)! - ret(b)!);
    return { fam, series: exps.map((e, i) => ({
      name: `${e.id} · ${label(e)}`, short: e.id, color: rampColor(fam, i, exps.length),
      x: e.curve!.episode, y: e.curve!.mean, std: e.curve!.std })) };
  });
  const ys = panels.flatMap((p) => p.series.flatMap((s) => s.y.flatMap((v, i) => [v - s.std[i], v + s.std[i]])))
    .concat(refs.map((r) => r.y));
  const yDomain: [number, number] | undefined = ys.length ? [Math.min(...ys), Math.max(...ys)] : undefined;
  const famsInBars = Array.from(new Set(finals.map((e) => e.family)));

  // both methods on one axis: environment steps (log scale)
  const learned = finals.filter((e) => !isRef(e) && e.curve_steps);
  const stepSeries = ["q_learning", "dqn"].flatMap((fam) => {
    const exps = learned.filter((e) => e.family === fam).sort((a, b) => ret(a)! - ret(b)!);
    return exps.map((e, i) => ({
      name: `${e.id} · ${label(e)}`, short: e.id, color: rampColor(fam, i, exps.length),
      x: e.curve_steps!.steps, y: e.curve_steps!.mean, std: e.curve_steps!.std }));
  });
  const speed = (id: string) => E[id]?.sample_efficiency?.["100"]?.mean ?? null;
  const ratio = speed("A9") && speed("DQN-H1") ? Math.round(speed("A9")! / speed("DQN-H1")!) : null;

  return (
    <section className="block alt" id="results">
      <div className="wrap">
        <SectionHead kicker="Results" title="Final comparison, 10 seeds" />
        <p className="lead">Every run with 10 seeds. Tabular Q-learning: the uniform-bin baseline, the tuned bins, and
          the tuned bins with reward shaping (final tabular method). DQN: the baseline network and the final DQN
          (slow-touchdown shaping and a smaller learning rate). Next to them the random agent and the hand-written
          controller that ships with Gymnasium, as an upper reference. Error bars: ± one standard deviation over seeds.</p>
        <div className="grid-2">
          <div className="chart-card">
            <h3>Greedy return</h3>
            <div className="sub">Mean over 100 fixed start states, then mean ± std over 10 seeds</div>
            <HBars labelW={160} xTitle="Greedy return"
              legend={famsInBars.map((f) => ({ label: famInfo(f).label, color: famInfo(f).color }))}
              rows={finals.map((e) => {
                const m = e.metrics!.mean_return!;
                return { key: e.id, label: label(e), sub: `${e.id} · ${e.n_seeds} seeds`, mean: m.mean, std: m.std,
                  color: famColor(e), href: expPath(e.id),
                  tip: <TipBody title={e.title} rows={[["Return", `${m.mean.toFixed(1)} ± ${m.std.toFixed(1)}`], ["Seeds", String(e.n_seeds)]]} /> };
              })} />
          </div>
          <div className="chart-card">
            <h3>How the episodes end</h3>
            <div className="sub">Share of the 100 evaluation episodes, mean over 10 seeds</div>
            <Outcomes labelW={160} rows={finals.map((e) => ({
              key: e.id, label: label(e), sub: `${e.id} · ${e.n_seeds} seeds`, href: expPath(e.id),
              rates: Object.fromEntries(OUTCOMES.map((o) => [o.key, e.metrics![o.key]?.mean ?? 0])),
              stds: Object.fromEntries(OUTCOMES.map((o) => [o.key, e.metrics![o.key]?.std ?? 0])) }))} />
          </div>
        </div>

        <h3 className="sub-head">Learning speed: both methods on one axis</h3>
        <p className="small muted" style={{ marginTop: -6 }}>Training return (original reward, while still exploring),
          100-episode moving average, mean ± std over 10 seeds, against <b>environment steps</b> (frames of experience)
          on a log scale. Episodes are not comparable: a DQN run lasts about 500 episodes, a tabular run 20,000.</p>
        <div className="chart-card">
          {stepSeries.length
            ? <Lines height={340} logX xUnit="Step" xTitle="Environment steps (log scale)" yTitle="Return (100-ep. MA)"
                series={stepSeries} refs={refs} />
            : <p className="muted small">Run <code>python scripts/build_leaderboard.py</code> to add step curves.</p>}
          {ratio && <p className="small" style={{ margin: "8px 0 4px" }}>
            Moving average ≥ 100 after <b><V id="DQN-H1" k="eff100" /></b> steps for the final DQN and{" "}
            <b><V id="A9" k="eff100" /></b> for the final tabular agent: about <b>{ratio}× less experience</b>. The tabular
            agent never reaches the 200 “solved” level on average; the DQN runs cross it within their 200k-step budget.</p>}
        </div>

        <h3 className="sub-head">Learning curves, one panel per method</h3>
        <p className="small muted" style={{ marginTop: -6 }}>The same curves against training episodes. Each panel has its
          own x axis; the y axis is the same in both panels. Dashed: agents that do not learn.</p>
        <div className="grid-2">
          {panels.map((p) => (
            <div className="chart-card" key={p.fam}>
              <h3><FamilyIcon family={p.fam} size={16} /> {famInfo(p.fam).label}</h3>
              {p.series.length
                ? <Lines height={320} xTitle="Training episode" yTitle="Return (100-ep. MA)" series={p.series} refs={refs} yDomain={yDomain} />
                : <div className="empty-panel">
                    <FamilyIcon family={p.fam} size={28} />
                    <p>No {famInfo(p.fam).label} runs with 10 seeds yet.</p>
                  </div>}
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

// ---------- effect of each design choice, seed by seed ----------

const EFFECT_ROWS: Record<string, { ids: string[]; gaps: string[]; domain?: [number, number] }> = {
  q_learning: { ids: ["Q0", "A1", "A2", "A3", "A4", "A5", "A6a", "A6b", "A6c", "A7", "A8", "A9", "A10"], gaps: ["A1", "A7"] },
  dqn: { ids: ["DQN-0", "DQN-D1", "DQN-D2", "DQN-D3", "DQN-D4", "DQN-D5", "DQN-D6", "DQN-D6b", "DQN-H1", "DQN-H2", "DQN-H3", "DQN-H4", "DQN-H5"],
    gaps: ["DQN-D1", "DQN-D6b"], domain: [-400, 300] },
};
/** Short names that fit the chart's label column. */
const EFFECT_LABEL: Record<string, string> = {
  Q0: "Tabular baseline", A1: "Pad-aligned bins", A2: "Explore longer", A3: "Finer near ground", A4: "Finer angle bins",
  A5: "Step penalty", A6a: "γ = 0.999", A6b: "γ = 0.95", A6c: "Constant α", A7: "Angle + ground bins",
  A8: "+ Pad-aligned bins", A9: "+ Low & far shaping", A10: "Finer vx bins",
  "DQN-0": "DQN baseline", "DQN-D1": "No target network", "DQN-D2": "No replay", "DQN-D3": "Double DQN",
  "DQN-D4": "Smaller network", "DQN-D5": "Tabular shaping", "DQN-D6": "Slow-touchdown shaping",
  "DQN-D6b": "Half shaping weight", "DQN-H1": "lr 1e-4 (final)", "DQN-H2": "lr 3e-4", "DQN-H3": "Target every 1000",
  "DQN-H4": "Explore longer", "DQN-H5": "γ = 0.999",
};
type SeedKey = keyof SeedMetrics;
const EFFECT_METRICS: { key: SeedKey; label: string; rate: boolean; lower?: boolean }[] = [
  { key: "mean_return", label: "Return", rate: false },
  { key: "rate_landed_on_pad", label: "On pad", rate: true },
  { key: "rate_crash", label: "Crash", rate: true, lower: true },
];

function effectRows(data: LeaderboardData, fam: string, mk: (typeof EFFECT_METRICS)[number]): StripRow[] {
  const E = data.byId, cfg = EFFECT_ROWS[fam];
  const k = mk.key, scaleV = (v: number) => (mk.rate ? v * 100 : v);
  return cfg.ids.filter((id) => E[id]).flatMap((id) => {
    const e = E[id];
    const run = runWithSeeds(e, 5);
    if (!run?.per_seed) return [];
    const seeds = Object.entries(run.per_seed).filter(([, m]) => m[k] !== undefined)
      .map(([sd, m]) => ({ seed: +sd, v: scaleV(m[k]!) }));
    if (!seeds.length) return [];
    const mean = seeds.reduce((a, b) => a + b.v, 0) / seeds.length;
    const p = e.parent ? E[e.parent] : null;
    const prun = p ? runWithSeeds(p, 5) : null;
    const pseeds = prun?.per_seed ? Object.values(prun.per_seed).map((m) => m[k]).filter((v): v is number => v !== undefined) : [];
    const parentMean = pseeds.length ? scaleV(pseeds.reduce((a, b) => a + b, 0) / pseeds.length) : undefined;
    const d = parentMean !== undefined ? mean - parentMean : null;
    const good = d !== null && (mk.lower ? d < 0 : d > 0);
    const unit = mk.rate ? " pp" : "";
    return [{
      key: id, label: EFFECT_LABEL[id] ?? e.title, sub: `${id}${p ? ` ← ${p.id}` : ""}`,
      color: famInfo(fam).color, seeds, mean, parentMean, href: expPath(id), gap: cfg.gaps.includes(id),
      note: d !== null ? `${d > 0 ? "+" : d < 0 ? "−" : "±"}${Math.abs(d).toFixed(mk.rate ? 0 : 0)}${unit}` : "start",
      noteCls: d === null || Math.abs(d) < (mk.rate ? 1 : 3) ? "" : good ? "up" : "down",
    }];
  });
}

export function Effects({ data }: { data: LeaderboardData }) {
  const [mi, setMi] = useState(0);
  const mk = EFFECT_METRICS[mi];
  return (
    <section className="block" id="effects">
      <div className="wrap">
        <SectionHead kicker="Design choices" title="What each change did, seed by seed"
          right={<div className="seg">{EFFECT_METRICS.map((m, i) => (
            <button key={m.key} className={i === mi ? "on" : ""} onClick={() => setMi(i)}>{m.label}</button>))}</div>} />
        <p className="lead">Every 5-seed experiment. Dots: the individual seeds. Black tick: their mean. Hollow diamond:
          the mean of the experiment it was changed from (its parent), so the distance from diamond to tick is the
          effect of that one change. Numbers on the right: the difference to the parent{mk.rate ? " in percentage points" : ""}.
          Wide spreads mean that 5 seeds cannot settle small differences.</p>
        <div className="grid-2">
          {(["q_learning", "dqn"] as const).map((fam) => {
            const rows = effectRows(data, fam, mk);
            const dom = mk.rate ? [0, 100] as [number, number] : EFFECT_ROWS[fam].domain;
            return (
              <div className="chart-card" key={fam}>
                <h3><FamilyIcon family={fam} size={16} /> {famInfo(fam).label}</h3>
                <div className="sub">{mk.label}{mk.rate ? " (%)" : ""} of each seed, 100 greedy evaluation episodes{fam === "dqn" && !mk.rate ? "; arrows: seeds below −400 (diverged)" : ""}</div>
                {rows.length ? <Strip rows={rows} domain={dom} labelW={150}
                  format={(v) => mk.rate ? `${v.toFixed(0)}%` : v.toFixed(1)} xTitle={mk.label + (mk.rate ? " (%)" : "")} />
                  : <p className="muted small">No per-seed data yet. Run <code>python scripts/build_leaderboard.py</code>.</p>}
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}

// ---------- touchdown analysis ----------

const TD_RUNS: [string, string][] = [["A9", "Tabular final"], ["DQN-0", "DQN baseline"], ["DQN-H1", "DQN final"]];
const TD_SHOW = ["crash", "landed_on_pad", "landed_off_pad"];
const DEG = 180 / Math.PI;

export function Touchdown({ data }: { data: LeaderboardData }) {
  const td = data.analyses?.touchdown;
  const runs = TD_RUNS.map(([id, name]) => {
    const e = data.byId[id];
    const t: TouchdownRun | undefined = e?.results ? td?.[e.results] : undefined;
    return { id, name, e, t };
  });
  const have = runs.filter((r) => r.t?.points?.length);
  return (
    <section className="block alt" id="touchdown">
      <div className="wrap">
        <SectionHead kicker="Failure analysis" title="How the lander touches the ground" />
        <p className="lead">The state one step before the first ground contact, one dot per evaluation episode
          (10 seeds × 100 start states). Right is slower (vertical speed near 0), up is more tilted. Crashes and safe
          landings separate clearly, and the two methods crash differently: the final tabular agent's crashes are not
          especially fast but tilted (about 13°, vs 3° for its landings), while DQN's crashes come down more than twice
          as fast as its landings but nearly upright. The slow-touchdown shaping of the final DQN targets exactly that:
          its crashes are slower and less frequent than the baseline's.</p>
        <div className="legend" style={{ marginBottom: 12 }}>
          {TD_SHOW.map((n) => { const o = outcomeOf(n)!; return <span key={n}><span className="sw" style={{ background: o.color }} />{o.label}</span>; })}
          <span><span className="sw" style={{ background: "#fff", border: "1.5px solid var(--ink)", borderRadius: 6 }} />group mean</span>
        </div>
        {have.length ? (
          <div className="grid-3">
            {runs.map(({ id, name, e, t }) => {
              if (!t?.points?.length || !e) return <div className="chart-card" key={id}><h3>{name}</h3><p className="muted small">Not analysed yet.</p></div>;
              const pts: CloudPt[] = t.points.filter((p) => TD_SHOW.includes(p.outcome)).map((p) => ({
                x: p.vy, y: Math.abs(p.angle) * DEG, color: outcomeOf(p.outcome)!.color,
                title: `${id} · seed ${p.seed}`,
                tip: [["Outcome", outcomeOf(p.outcome)!.label], ["Vertical speed", p.vy.toFixed(2)],
                  ["Sideways speed", p.vx.toFixed(2)], ["Tilt", `${(Math.abs(p.angle) * DEG).toFixed(1)}°`], ["x position", p.x.toFixed(2)]],
              }));
              const means = [
                ...(t.crash ? [{ x: t.crash.vy_mean, y: t.crash.abs_angle_mean * DEG, color: "var(--out-crash)", label: "crash" }] : []),
                ...(t.landed ? [{ x: t.landed.vy_mean, y: t.landed.abs_angle_mean * DEG, color: "var(--out-pad)", label: "landed" }] : []),
              ];
              return (
                <div className="chart-card" key={id}>
                  <h3><FamilyIcon family={e.family} size={16} /> {name} <span className="muted small">· {id}</span></h3>
                  <div className="sub">
                    {t.crash && <>crash: speed {t.crash.vy_mean.toFixed(2)}, tilt {(t.crash.abs_angle_mean * DEG).toFixed(0)}° (n = {t.crash.n})</>}
                    {t.landed && <> · landed: {t.landed.vy_mean.toFixed(2)}, {(t.landed.abs_angle_mean * DEG).toFixed(0)}°</>}
                  </div>
                  <Cloud pts={pts} means={means} xDomain={[-1.4, 0]} yDomain={[0, 45]} height={290}
                    xTitle="Vertical speed at contact" yTitle="Tilt (°)" xFmt={(v) => v.toFixed(1)} yFmt={(v) => `${v}°`} />
                </div>
              );
            })}
          </div>
        ) : (
          <div className="card"><p className="small muted" style={{ margin: 0 }}>Touchdown data not generated yet. Run{" "}
            <code>python scripts/touchdown_analysis.py results/q_shaped_10s results/dqn_10s results/dqn_final_10s</code>{" "}
            and then <code>python scripts/build_leaderboard.py</code>.</p></div>
        )}
        <p className="footnote">Points beyond the axes are drawn on the edge. Timeouts and out-of-bounds episodes are not
          shown. Speeds are in the environment's normalized units; tilt is the absolute body angle.</p>
      </div>
    </section>
  );
}

// ---------- the path to each final method ----------

const CHAINS: [string, string, string][] = [
  ["q_learning", "A9", "Tabular Q-learning: from uniform bins to the final table"],
  ["dqn", "DQN-H1", "DQN: from the baseline network to the final DQN"],
];

function Chain({ data, end }: { data: LeaderboardData; end: string }) {
  const E = data.byId;
  const chain: Experiment[] = [];
  for (let cur: Experiment | null = E[end] ?? null; cur; cur = cur.parent ? E[cur.parent] ?? null : null) chain.unshift(cur);
  return (
    <div className="lineage">
      {chain.map((e, i) => {
        const parent = i ? chain[i - 1] : null;
        const pair = parent ? comparablePair(e, parent) : null;
        const a = pair ? val(pair.child, "mean_return") : null, b = pair ? val(pair.parent, "mean_return") : null;
        const d = a && b ? a.mean - b.mean : null;
        const m = e.metrics?.mean_return;
        return (
          <div className="lin-step" key={e.id}>
            <Link className="card" to={expPath(e.id)}>
              <div className="id">{e.id} · {e.n_seeds} seeds</div>
              <div className="t">{e.title}</div>
              <div className="ret">{m ? m.mean.toFixed(1) : "–"} <span className="muted small" style={{ fontWeight: 400 }}>{m && `± ${m.std.toFixed(1)}`}</span></div>
              {d !== null && parent && pair
                ? <div className={`d ${d >= 0 ? "up" : "down"}`}>{fmtDelta("mean_return", d)} vs {parent.id} <span className="muted" style={{ fontWeight: 400 }}>({pair.child.n_seeds} seeds)</span></div>
                : <div className="d muted">starting point</div>}
            </Link>
          </div>
        );
      })}
    </div>
  );
}

export function Story({ data }: { data: LeaderboardData }) {
  const E = data.byId;
  const inChain = new Set<string>();
  for (const [, end] of CHAINS) for (let cur: Experiment | null = E[end] ?? null; cur; cur = cur.parent ? E[cur.parent] ?? null : null) inChain.add(cur.id);
  return (
    <section className="block" id="story">
      <div className="wrap">
        <SectionHead kicker="The path to the final methods" title="What each step changed" />
        <p className="lead">Each experiment changes one thing in its parent. For each method, the chain is the path from
          its baseline to its final version; every other experiment branches off it and is listed underneath.</p>
        {CHAINS.map(([fam, end, title]) => (
          <div key={fam} style={{ marginBottom: 30 }}>
            <h3 className="sub-head" style={{ marginTop: 10 }}><FamilyIcon family={fam} size={18} /> {title}</h3>
            <Chain data={data} end={end} />
            <div className="grid-3" style={{ marginTop: 16 }}>
              {data.experiments.filter((e) => e.family === fam && !inChain.has(e.id) && !isRef(e)).map((e) => (
                <Link key={e.id} className="card" to={expPath(e.id)} style={{ color: "inherit", textDecoration: "none" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 8, alignItems: "center" }}>
                    <span className="mono muted small">{e.id}{e.parent && ` ← ${e.parent}`}</span><VerdictChip v={e.verdict} />
                  </div>
                  <h3 style={{ margin: "6px 0 4px", fontSize: "0.98rem" }}>{e.title}</h3>
                  <p className="small muted" style={{ margin: 0 }}>{e.outcome}</p>
                </Link>
              ))}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

function Refs({ ids, data }: { ids: string[]; data: LeaderboardData }) {
  return (
    <div className="refs">Experiments:{" "}
      {ids.filter((id) => data.byId[id]).map((id) => <Link key={id} to={expPath(id)} title={data.byId[id].title}>{id}</Link>)}
    </div>
  );
}

export function Findings({ data }: { data: LeaderboardData }) {
  return (
    <section className="block alt" id="findings">
      <div className="wrap">
        <SectionHead kicker="Analysis" title="Key findings" />
        <h3 className="sub-head" style={{ marginTop: 0 }}><FamilyIcon family="q_learning" size={18} /> Part 1 · Tabular Q-learning</h3>
        <div className="findings">
          <div className="finding" id="F1"><div className="fid">F1</div><h3>State representation is the main bottleneck</h3>
            <p>With uniform bins the agent visited only <V id="Q0" k="coverage" /> of the 248,832 states. Changing only
              where the bin edges are (same number of bins, same table) raised the return from <V id="Q0" k="mean_return" /> to{" "}
              <V id="A8" k="mean_return" /> over 10 seeds. No other change came close.</p>
            <Refs data={data} ids={["Q0", "A3", "A4", "A7", "A8"]} /></div>
          <div className="finding" id="F2"><div className="fid">F2</div><h3>Crashes came from blindness to tilt at touchdown</h3>
            <p>At first ground contact, crashes come down faster (vertical speed ≈ −0.68 vs −0.2) and more tilted (≈ 23° vs 7°)
              than safe landings (<a href="#touchdown">touchdown analysis</a>). The baseline's 14°-wide angle bins could not see this. Finer angle bins
              around upright (A4) cut crashes from <V id="Q0" k="rate_crash" seeds={5} /> to <V id="A4" k="rate_crash" />: the
              largest single effect.</p>
            <Refs data={data} ids={["CA", "A4"]} /></div>
          <div className="finding" id="F3"><div className="fid">F3</div><h3>Design choices interact</h3>
            <p>Pad-aligned position bins alone (A1) made things worse: the agent tried to reach the pad without being able
              to control its tilt, and missed landings turned into crashes. The same change on top of the angle and
              near-ground bins (A8) helped. Testing changes one at a time from a fixed baseline can miss this.</p>
            <Refs data={data} ids={["A1", "A3", "A7", "A8"]} /></div>
          <div className="finding" id="F4"><div className="fid">F4</div><h3>Finer is not always better</h3>
            <p>Finer horizontal-speed bins (A10) lowered the return from <V id="A9" k="mean_return" seeds={5} /> to{" "}
              <V id="A10" k="mean_return" /> (5 seeds, lower in every seed). The agent saw more distinct states, so each one
              was visited less often and learning slowed down. Finer bins help only where the lander spends time and where
              decisions matter.</p>
            <Refs data={data} ids={["A10"]} /></div>
          <div className="finding" id="F5"><div className="fid">F5</div><h3>Reward shaping from watching the agent worked</h3>
            <p>Once low and far from the pad, the agent rarely recovered. A potential-based term
              Φ(s) = −100·|x|·(1 − min(y, 1)), used in training only, made descending far from the pad cost reward. Over 10
              seeds: pad landings <V id="A8" k="rate_landed_on_pad" /> → <V id="A9" k="rate_landed_on_pad" />, crashes{" "}
              <V id="A8" k="rate_crash" /> → <V id="A9" k="rate_crash" />. A flat per-step penalty (A5) did nothing: it was
              too small next to the main engine's own fuel cost.</p>
            <Refs data={data} ids={["A5", "A9"]} /></div>
          <div className="finding" id="F6"><div className="fid">F6</div><h3>Hyperparameters: the lecture's learning-rate schedule matters</h3>
            <p>The visit-count learning rate α = max(0.01, 10 / (10 + N(s,a))) beats a constant α = 0.1 (greedy return{" "}
              <V id="Q0" k="mean_return" seeds={5} /> vs <V id="A6c" k="mean_return" />). γ = 0.95 is clearly worse
              (<V id="A6b" k="mean_return" />): the landing bonus is too far ahead. γ = 0.999 and slower ε decay stayed
              within noise.</p>
            <Refs data={data} ids={["A2", "A6a", "A6b", "A6c"]} /></div>
          <div className="finding" id="F7"><div className="fid">F7</div><h3>Where the final tabular agent still fails</h3>
            <p>Final tabular method: landed next to the pad <V id="A9" k="rate_landed_off_pad" />, hovering until the time limit{" "}
              <V id="A9" k="rate_timeout" />, crash <V id="A9" k="rate_crash" />. In the videos: sideways drift and
              over-correction. A little action noise at test time helps (D1): with coarse states a deterministic policy can
              get stuck repeating one action.</p>
            <Refs data={data} ids={["A9", "D1"]} /></div>
          <div className="finding" id="F8"><div className="fid">F8</div><h3>The tabular limit, and why DQN came next</h3>
            <p>The hand-written controller reaches <V id="H" k="mean_return" />; our best table reaches{" "}
              <V id="A9" k="mean_return" />. Every finding above points to the same cause: a coarse, hand-designed state.
              DQN, our second method, removes the bins and learns from the continuous state directly (Part 2).</p>
            <Refs data={data} ids={["H", "A9"]} /></div>
        </div>

        <h3 className="sub-head"><FamilyIcon family="dqn" size={18} /> Part 2 · DQN</h3>
        <div className="findings">
          <div className="finding" id="F9"><div className="fid">F9</div><h3>Removing the bins removes the tabular agent's main failure</h3>
            <p>Landings next to the pad, the tabular agent's largest failure (<V id="A9" k="rate_landed_off_pad" />), almost
              disappear with the baseline DQN (<V id="DQN-0" k="rate_landed_off_pad" />). It reaches a training average of
              100 after <V id="DQN-0" k="eff100" /> environment steps instead of <V id="A9" k="eff100" />, and its greedy
              return (<V id="DQN-0" k="mean_return" />) is above the 200 “solved” level. The limit of the tabular method
              was its representation.</p>
            <Refs data={data} ids={["DQN-0", "A9"]} /></div>
          <div className="finding" id="F10"><div className="fid">F10</div><h3>Experience replay and the target network are both essential</h3>
            <p>Without replay (D2) crashes rise to <V id="DQN-D2" k="rate_crash" /> and no seed reaches a training
              average of 100: the network chases its latest situation and forgets the rest. Without a target network (D1)
              3 of 5 seeds diverge to a straight dive after having been good, while 2 end up very good
              (<V id="DQN-D1" k="mean_return" pm />): learning works, but it is unstable.</p>
            <Refs data={data} ids={["DQN-D1", "DQN-D2"]} /></div>
          <div className="finding" id="F11"><div className="fid">F11</div><h3>DQN fails differently: speed, not tilt</h3>
            <p>DQN's crashes touch down more than twice as fast as its safe landings (vertical speed −0.56 vs −0.24),
              mostly over the pad and only slightly tilted (0.17 rad, vs 0.41 for the tabular baseline's crashes; see the{" "}
              <a href="#touchdown">touchdown plots</a>). Double DQN (D3) descends more slowly overall, which explains its
              fewer crashes (<V id="DQN-D3" k="rate_crash" /> vs <V id="DQN-0" k="rate_crash" seeds={5} />).</p>
            <Refs data={data} ids={["DQN-CA", "DQN-D3"]} /></div>
          <div className="finding" id="F12"><div className="fid">F12</div><h3>Shaping works when it targets the failure the agent actually has</h3>
            <p>Slow-touchdown shaping Φ = −100·speed·(1 − min(y, 1)), designed from F11 (D6): crashes{" "}
              <V id="DQN-0" k="rate_crash" seeds={5} /> → <V id="DQN-D6" k="rate_crash" />, pad landings 85–96% in 4 of 5
              seeds; half the weight (D6b) gave about half the effect. The tabular shaping reused on DQN (D5) traded crashes
              for hovering (timeouts <V id="DQN-0" k="rate_timeout" seeds={5} /> → <V id="DQN-D5" k="rate_timeout" />): its
              target, off-pad landings, was already rare.</p>
            <Refs data={data} ids={["DQN-D5", "DQN-D6", "DQN-D6b"]} /></div>
          <div className="finding" id="F13"><div className="fid">F13</div><h3>The learning rate controls DQN's instability</h3>
            <p>On top of D6, a 6× smaller learning rate (H1) removed the divergence and gave the best 5-seed result
              (<V id="DQN-H1" k="mean_return" pm seeds={5} />). Slower target refresh (H3) and longer exploration (H4) were
              worse; γ = 0.999 (H5) diverged in every seed. Over 10 seeds the final DQN (<V id="DQN-H1" k="mean_return" pm />)
              is better than the baseline on every metric and far more reliable (9/10 vs 3/10 seeds reach a training
              average of 200, p = 0.02), but the final-score difference is within DQN's seed-to-seed spread (p ≈ 0.2).</p>
            <Refs data={data} ids={["DQN-H1", "DQN-H2", "DQN-H3", "DQN-H4", "DQN-H5"]} /></div>
          <div className="finding" id="F14"><div className="fid">F14</div><h3>How much capacity is needed</h3>
            <p>A 64×64 network (D4, about 4.9k weights, roughly 200× fewer numbers than the Q-table) still lands well in
              some seeds, but less reliably: <V id="DQN-D4" k="mean_return" /> vs <V id="DQN-0" k="mean_return" seeds={5} />{" "}
              for the 256×256 baseline.</p>
            <Refs data={data} ids={["DQN-D4"]} /></div>
        </div>
      </div>
    </section>
  );
}

export function Method() {
  return (
    <section className="block" id="method">
      <div className="wrap">
        <SectionHead kicker="Setup" title="Task and methods" />
        <div className="grid-3 method-grid">
          <div className="card">
            <h3>The MDP: Gymnasium LunarLander-v3 (discrete)</h3>
            <dl className="mdp">
              <dt>State</dt><dd>8 values: position x, y; velocity vx, vy; angle; angular velocity; left and right leg contact.</dd>
              <dt>Actions</dt><dd>4: do nothing, fire left engine, fire main engine, fire right engine.</dd>
              <dt>Reward</dt><dd>Moving toward the pad and slowing down is rewarded; +100 for coming to rest, −100 for a crash, +10 per leg contact, −0.3 per frame of main engine, −0.03 per frame of side engine.</dd>
              <dt>Episode end</dt><dd>Crash, flying out of the screen, coming to rest, or 1000 steps (timeout).</dd>
              <dt>Success</dt><dd>Episode return ≥ 200 (the environment's “solved” level).</dd>
              <dt>Evaluation</dt><dd>Greedy policy, the same 100 fixed start states for every agent, original reward, mean ± std over 5 or 10 seeds.</dd>
            </dl>
          </div>
          <div className="card">
            <h3><FamilyIcon family="q_learning" size={16} /> Method 1: tabular Q-learning</h3>
            <p className="small muted">Each continuous variable is cut into bins (6, 6, 6, 6, 8, 6 bins plus the two leg contacts: 248,832 discrete states). Update after every step:</p>
            <div className="eq">Q(s,a) ← Q(s,a) + α [ r + γ · max<sub>a'</sub> Q(s',a') − Q(s,a) ]</div>
            <p className="small muted">α = max(0.01, 10 / (10 + N(s,a))), γ = 0.99, ε-greedy exploration with ε decaying to 0.05 per episode, 20,000 episodes. Final method: tuned bin edges plus shaping (training only):</p>
            <div className="eq">r' = r + γ·Φ(s') − Φ(s),   Φ(s) = −100 · |x| · (1 − min(y, 1))</div>
            <p className="small muted" style={{ marginBottom: 0 }}>Potential-based shaping (Ng et al., 1999) does not change which policy is optimal; it only guides learning. All reported returns use the original reward.</p>
          </div>
          <div className="card">
            <h3><FamilyIcon family="dqn" size={16} /> Method 2: Deep Q-Network</h3>
            <p className="small muted">A neural network Q<sub>θ</sub>(s,·) (8 → 256 → 256 → 4, ReLU) replaces the table and reads the exact state, no bins. Trained on mini-batches from a replay buffer of past transitions, against a slowly updated copy θ⁻ (target network):</p>
            <div className="eq">y = r + γ · (1 − done) · max<sub>a'</sub> Q<sub>θ⁻</sub>(s',a')<br />loss = Huber( Q<sub>θ</sub>(s,a) − y )</div>
            <p className="small muted">Replay 50k transitions, batch 128, target copy every 250 steps, Adam, γ = 0.99, ε decays linearly per step from 1 to 0.1 over 24k steps, 200,000 steps per run. Starting values from RL Baselines3 Zoo. Final DQN: learning rate 1e-4 (baseline 6.3e-4) and slow-touchdown shaping:</p>
            <div className="eq">Φ(s) = −100 · √(vx² + vy²) · (1 − min(y, 1))</div>
            <p className="small muted" style={{ marginBottom: 0 }}>Same evaluation as the tabular agent; a time-limit cut-off is not treated as a terminal state.</p>
          </div>
        </div>
      </div>
    </section>
  );
}

export function seedNote(e: LeaderboardData["experiments"][number]) {
  const vs = e.video_seed;
  if (!vs) return "";
  if (isRef(e)) return `seed ${vs.seed} (no learning, so all seeds behave alike)`;
  return vs.closest_to_mean
    ? `seed ${vs.seed} of ${vs.n_seeds}: return ${vs.seed_return.toFixed(1)}, the seed closest to the ${vs.n_seeds}-seed mean (${vs.mean_return.toFixed(1)}), not the best one`
    : `seed ${vs.seed} of ${vs.n_seeds}: return ${vs.seed_return.toFixed(1)} (rank ${vs.rank} of ${vs.n_seeds}; mean ${vs.mean_return.toFixed(1)})`;
}

/** Grid of videos that play only while visible. */
export function VideoGrid({ e }: { e: LeaderboardData["experiments"][number] }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    const vids = ref.current.querySelectorAll("video");
    const io = new IntersectionObserver((ents) => ents.forEach((en) => {
      const v = en.target as HTMLVideoElement;
      if (en.isIntersecting) v.play().catch(() => {}); else v.pause();
    }), { threshold: 0.2 });
    vids.forEach((v) => io.observe(v));
    return () => io.disconnect();
  }, [e.id]);
  return (
    <div className="gallery" ref={ref}>
      {e.videos!.map((v) => (
        <figure key={v.file}>
          <video src={asset(v.file)} muted loop playsInline preload="metadata" />
          <figcaption><OutcomeChip name={v.outcome} /><span>#{v.episode + 1} · {v.return}</span></figcaption>
        </figure>
      ))}
    </div>
  );
}
export function videoSummary(e: LeaderboardData["experiments"][number]) {
  const counts: Record<string, number> = {};
  e.videos!.forEach((v) => (counts[v.outcome] = (counts[v.outcome] || 0) + 1));
  return OUTCOMES.filter((o) => counts[o.name]).map((o) => `${counts[o.name]} ${o.label.toLowerCase()}`).join(" · ");
}

export function Gallery({ data }: { data: LeaderboardData }) {
  const agents = ([["DQN-H1", "DQN final"], ["A9", "Tabular final"], ["DQN-0", "DQN baseline"], ["Q0", "Tabular baseline"], ["R", "Random"]] as const)
    .filter(([id]) => data.byId[id]?.videos?.length);
  const [cur, setCur] = useState<string>(agents[0]?.[0] ?? "");
  const e = data.byId[cur];
  return (
    <section className="block alt" id="videos">
      <div className="wrap">
        <SectionHead kicker="Videos" title="Every recorded episode, as it came"
          right={<div className="seg">{agents.map(([id, label]) => (
            <button key={id} className={cur === id ? "on" : ""} onClick={() => setCur(id)}>{label}</button>))}</div>} />
        {e ? (
          <>
            <p className="lead"><b>{e.title}</b>, {seedNote(e)}. {e.videos!.length} greedy episodes on the first{" "}
              {e.videos!.length} fixed evaluation start states, in order, none removed. In these episodes: {videoSummary(e)}.</p>
            <VideoGrid e={e} />
          </>
        ) : <p className="lead">No videos recorded yet.</p>}
      </div>
    </section>
  );
}

export function Citation() {
  const last = (n: string) => n.split(" ").slice(-1)[0], first = (n: string) => n.split(" ").slice(0, -1).join(" ");
  const bib = `@misc{cmp4501lunarlander2026,
  title  = {${SITE.title}},
  author = {${SITE.authors.map((a) => `${last(a)}, ${first(a)}`).join(" and ")}},
  year   = {2026},
  note   = {CMP4501 course project, Bahçeşehir University}${SITE.links.code ? `,\n  url    = {${SITE.links.code}}` : ""}
}`;
  return (
    <section className="block" id="cite">
      <div className="wrap"><h2>Citation</h2><pre className="bib">{bib}</pre></div>
    </section>
  );
}
