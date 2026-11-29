import { Fragment } from "react";
import { Link } from "react-router-dom";
import type { AnyKey, Experiment, LeaderboardData, Run } from "../../types";
import { INDEXES, LOWER_BETTER, OUTCOMES, RATE_KEYS, expPath, fmt, fmtDelta, isRef, val, valOf } from "../../lib";
import { truncate } from "../charts/util";
import { VerdictChip } from "../ui";

// ---------------------------------------------------------------- lineage

function Node({ x, cur, verdict }: { x: Experiment; cur?: boolean; verdict?: boolean }) {
  const body = (
    <>
      <span className="ln-id">{x.id}</span>
      <span className="ln-t">{truncate(x.title.replace(/^\+\s*/, ""), cur ? 40 : 22)}</span>
      {verdict && <VerdictChip v={x.verdict} />}
    </>
  );
  return cur
    ? <span className="ln-node cur">{body}</span>
    : <Link className="ln-node" to={expPath(x.id)} title={x.title}>{body}</Link>;
}

/** Where the experiment comes from (path from the starting point) and what was tried on top of it. */
export function Lineage({ e, chain, children }: { e: Experiment; chain: Experiment[]; children: Experiment[] }) {
  return (
    <div className="lineage-box">
      <div className="ln-row">
        <div className="ln-label">How we got here
          <span>{chain.length > 1 ? "Each step changes one thing in the step before it." : "A starting point: it does not build on another experiment."}</span>
        </div>
        <div className="ln-path">
          {chain.map((x, i) => (
            <Fragment key={x.id}>{i > 0 && <span className="ln-arrow">→</span>}<Node x={x} cur={x.id === e.id} /></Fragment>
          ))}
        </div>
      </div>
      {!isRef(e) && (
        <div className="ln-row">
          <div className="ln-label">Tried next, on top of {e.id}
            <span>Later experiments that start from this one and change one more thing.</span>
          </div>
          {children.length
            ? <div className="ln-path">{children.map((x) => <Node key={x.id} x={x} verdict />)}</div>
            : <p className="muted small" style={{ margin: 0 }}>None yet: no experiment starts from {e.id}.</p>}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- metrics

const HEADLINE: { key: AnyKey; label: string }[] = [
  { key: "rate_landed_on_pad", label: "Pad Landing Index" },
  { key: "mean_return", label: "Return" },
  { key: "success_rate", label: "Success rate" },
  { key: "rate_crash", label: "Crash rate" },
];

function DeltaPill({ k, d, vs }: { k: AnyKey; d: number | null; vs?: string }) {
  if (d === null || !vs) return null;
  const tiny = Math.abs(d) < (RATE_KEYS.has(k) ? 0.005 : 0.5);
  const good = LOWER_BETTER.has(k) ? d < 0 : d > 0;
  return <span className={`pill ${tiny ? "flat" : good ? "up" : "down"}`}>{fmtDelta(k, d)} vs {vs}</span>;
}

/**
 * Where a value sits between the random agent (left) and the hand-written controller (right).
 * Right is always better, also for metrics where lower is better (crash rate).
 */
function RangeBar({ k, v, std, parentV, parentId, lo, hi }: {
  k: AnyKey; v: number; std: number; parentV?: number; parentId?: string; lo: number; hi: number;
}) {
  const pos = (x: number) => Math.max(0, Math.min(1, (x - lo) / (hi - lo))) * 100;
  const a = pos(v - std), b = pos(v + std);
  return (
    <div className="range">
      <div className="range-track">
        <div className="range-fill" style={{ width: `${pos(v)}%` }} />
        <div className="range-std" style={{ left: `${Math.min(a, b)}%`, width: `${Math.abs(b - a)}%` }} title="± std over seeds" />
        {parentV !== undefined && <i className="mk parent" style={{ left: `${pos(parentV)}%` }} title={`${parentId}: ${fmt(k, parentV)}`} />}
        <i className="mk this" style={{ left: `${pos(v)}%` }} />
      </div>
      <div className="range-ends">
        <span>Random {fmt(k, lo)}</span>
        <span>Heuristic {fmt(k, hi)}</span>
      </div>
    </div>
  );
}

export function Metrics({ data, e, run, pair, parent }: {
  data: LeaderboardData; e: Experiment; run: Run;
  pair: { child: Run; parent: Run; same: boolean } | null; parent: Experiment | null;
}) {
  const R = data.byId["R"], H = data.byId["H"];
  const learned = data.experiments.filter((x) => !isRef(x) && x.metrics);
  const rankOf = (k: AnyKey) => {
    const lower = LOWER_BETTER.has(k);
    const vals = learned.map((x) => ({ id: x.id, v: valOf(x, k)?.mean })).filter((x) => x.v !== undefined)
      .sort((a, b) => (lower ? a.v! - b.v! : b.v! - a.v!));
    const i = vals.findIndex((x) => x.id === e.id);
    return i < 0 ? null : { rank: i + 1, of: vals.length };
  };
  const delta = (k: AnyKey) => {
    const a = pair ? val(pair.child, k) : null, b = pair ? val(pair.parent, k) : null;
    return a && b ? a.mean - b.mean : null;
  };

  return (
    <>
      {!isRef(e) && (
        <div className="rank-strip">
          {INDEXES.map((d) => {
            const r = rankOf(d.key);
            return r && (
              <Link key={d.key} className="rank-item" to={{ pathname: "/", hash: "leaderboard" }}>
                <span className="rk">#{r.rank}<small> of {r.of}</small></span>
                <span className="rl">{d.tab}</span>
              </Link>
            );
          })}
          <span className="rank-note">Rank among all learned agents (5- and 10-seed runs together)</span>
        </div>
      )}

      <p className="range-legend">
        Each bar shows where the value sits between the random agent (left) and the hand-written controller (right); right is
        always better. <i className="mk-key this" /> {e.id}{pair && parent && <> · <i className="mk-key parent" /> {parent.id} (parent)</>} · shaded: ± std over seeds
      </p>
      <div className="headline-grid">
        {HEADLINE.map(({ key, label }) => {
          const v = val(run, key);
          if (!v) return null;
          const rLo = R ? valOf(R, key)?.mean : undefined, rHi = H ? valOf(H, key)?.mean : undefined;
          const pv = pair ? val(pair.parent, key)?.mean : undefined;
          return (
            <div className="hl-tile" key={key}>
              <div className="k">{label}</div>
              <div className="v">{fmt(key, v.mean)}<span className="std"> ± {fmt(key, v.std)}</span></div>
              <DeltaPill k={key} d={delta(key)} vs={parent?.id} />
              {rLo !== undefined && rHi !== undefined && rLo !== rHi && (
                <RangeBar k={key} v={v.mean} std={v.std} parentV={pv} parentId={parent?.id} lo={rLo} hi={rHi} />
              )}
            </div>
          );
        })}
      </div>

      <div className="metrics-lower">
        <div className="card">
          <h3>How the episodes end</h3>
          <p className="small muted" style={{ marginTop: 0 }}>Share of the 100 evaluation episodes, mean ± std over seeds.</p>
          <table className="otable">
            <thead><tr><th className="l">Outcome</th><th>{e.id}</th>{pair && parent && <><th>{parent.id}</th><th>Change</th></>}</tr></thead>
            <tbody>
              {OUTCOMES.map((o) => {
                const k = o.key as AnyKey;
                const v = val(run, k), p = pair ? val(pair.parent, k) : null;
                const d = delta(k);
                return (
                  <tr key={o.key}>
                    <td className="l"><span className="oc"><i style={{ background: o.color }} />{o.label}</span></td>
                    <td>
                      <div className="obar"><span style={{ width: `${(v?.mean ?? 0) * 100}%`, background: o.color }} /></div>
                      {v ? fmt(k, v.mean) : "–"} <span className="pm">± {v ? fmt(k, v.std) : "–"}</span>
                    </td>
                    {pair && parent && <><td className="muted">{p ? fmt(k, p.mean) : "–"}</td><td>{d !== null && <ChangeText k={k} d={d} />}</td></>}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="card">
          <h3>Learning</h3>
          <dl className="kv">
            {(["eff0", "eff100"] as AnyKey[]).map((k) => {
              const v = val(run, k), d = delta(k);
              return (
                <Fragment key={k}>
                  <dt>{k === "eff0" ? "Steps until MA ≥ 0" : "Steps until MA ≥ 100"}</dt>
                  <dd>{v ? <>{fmt(k, v.mean)} <span className="muted">± {fmt(k, v.std)}</span>
                    {v.reached !== undefined && v.n !== undefined && v.reached < v.n && <span className="muted"> · {v.reached}/{v.n} seeds</span>}
                    {d !== null && parent && <> <ChangeText k={k} d={d} vs={parent.id} /></>}</>
                    : <span className="muted">not reached</span>}</dd>
                </Fragment>
              );
            })}
            {e.coverage && <><dt>States visited</dt><dd>{(e.coverage.mean * 100).toFixed(1)}% <span className="muted">of {e.n_states?.toLocaleString("en-US")}</span></dd></>}
            {e.wall_time_s?.mean ? <><dt>Training time</dt><dd>{(e.wall_time_s.mean / 60).toFixed(1)} min per seed</dd></> : null}
          </dl>
          <p className="small muted" style={{ marginBottom: 0 }}>MA = 100-episode moving average of the training return. Counted in environment steps (frames of experience); fewer means faster learning.</p>
        </div>
      </div>
    </>
  );
}

function ChangeText({ k, d, vs }: { k: AnyKey; d: number; vs?: string }) {
  const tiny = Math.abs(d) < (RATE_KEYS.has(k) ? 0.005 : 0.5);
  const good = LOWER_BETTER.has(k) ? d < 0 : d > 0;
  return <span className={`chg ${tiny ? "" : good ? "up" : "down"}`}>{fmtDelta(k, d)}{vs && ` vs ${vs}`}</span>;
}

