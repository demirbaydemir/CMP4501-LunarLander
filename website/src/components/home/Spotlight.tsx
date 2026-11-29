import { useState } from "react";
import { Link } from "react-router-dom";
import type { AnyKey, Experiment, LeaderboardData } from "../../types";
import { INDEXES, LOWER_BETTER, asset, expPath, famInfo, fmt, fmtDelta, isRef, valOf } from "../../lib";
import { FamilyIcon } from "../FamilyIcon";
import { OutcomeChip, SeedsChip, VerdictChip } from "../ui";

/** The experiment ranked #1 on the headline index, introduced with its videos. */
export function Spotlight({ data }: { data: LeaderboardData }) {
  const idx = INDEXES[0];
  const lower = LOWER_BETTER.has(idx.key);
  const ranked = data.experiments.filter((e) => !isRef(e) && valOf(e, idx.key))
    .sort((a, b) => (lower ? 1 : -1) * (valOf(a, idx.key)!.mean - valOf(b, idx.key)!.mean));
  const top = ranked[0];
  // compare with the baseline of the same method family; show the other method's best as well
  const base = top?.family === "dqn" ? data.byId["DQN-0"] : data.byId["Q0"], rnd = data.byId["R"];
  const other = top?.family === "dqn" ? data.byId["A9"] : data.byId["DQN-H1"];
  const [ep, setEp] = useState(0);
  if (!top) return null;

  const tiles: AnyKey[] = ["rate_landed_on_pad", "mean_return", "success_rate", "rate_crash"];
  const agents = [
    { e: top, name: `#1 · ${top.id}` },
    ...(base && base.id !== top.id ? [{ e: base, name: `Baseline · ${base.id}` }] : []),
    ...(other && other.id !== top.id ? [{ e: other, name: `${famInfo(other.family).label} best · ${other.id}` }] : []),
    ...(rnd ? [{ e: rnd, name: "Random agent" }] : []),
  ].filter((a) => a.e.videos && a.e.videos.length);
  const nEp = agents.length ? Math.min(...agents.map((a) => a.e.videos!.length)) : 0;
  const vs = top.video_seed;

  return (
    <section className="spotlight" id="top-model">
      <div className="wrap">
        <div className="spot-badge">#1 on the {idx.title}</div>
        <div className="spot-head">
          <div>
            <h2><span className="spot-id">{top.id}</span> {top.title}</h2>
            <div className="spot-meta">
              <span className="fam"><FamilyIcon family={top.family} size={14} />{famInfo(top.family).label}</span>
              <SeedsChip n={top.n_seeds} />
              <VerdictChip v={top.verdict} />
              {ranked[1] && <span>next: <Link to={expPath(ranked[1].id)}>{ranked[1].id}</Link> ({fmt(idx.key, valOf(ranked[1], idx.key)!.mean)})</span>}
            </div>
          </div>
          <Link className="btn" to={expPath(top.id)}>Open experiment page →</Link>
        </div>

        <div className="spot-grid">
          <div className="spot-text">
            <p><b>What changed.</b> {top.changed}</p>
            <p><b>What happened.</b> {top.outcome}</p>
          </div>
          <div className="spot-tiles">
            {tiles.map((k) => {
              const v = valOf(top, k), b = base ? valOf(base, k) : null;
              const d = v && b ? v.mean - b.mean : null;
              const good = d !== null && (LOWER_BETTER.has(k) ? d < 0 : d > 0);
              return (
                <div className="spot-tile" key={k}>
                  <div className="k">{k === idx.key ? idx.title : ({ mean_return: "Return", success_rate: "Success", rate_crash: "Crash rate" } as Record<string, string>)[k]}</div>
                  <div className="v">{v ? fmt(k, v.mean) : "–"}</div>
                  <div className="s">± {v ? fmt(k, v.std) : "–"}{d !== null && <> · <span className={good ? "up" : "down"}>{fmtDelta(k, d)}</span> vs {base?.id}</>}</div>
                </div>
              );
            })}
          </div>
        </div>

        {agents.length > 0 ? (
          <>
            <div className="teaser-grid" style={{ gridTemplateColumns: `repeat(${agents.length}, 1fr)` }}>
              {agents.map((a) => <AgentVideo key={a.e.id} e={a.e} name={a.name} ep={ep} />)}
            </div>
            <div className="controls">
              <span>Start state</span>
              <div className="ep-pick">
                {Array.from({ length: nEp }, (_, i) => (
                  <button key={i} className={i === ep ? "on" : ""} onClick={() => setEp(i)}>{i + 1}</button>
                ))}
              </div>
            </div>
            <p className="note">
              All agents start from the same fixed evaluation start state. Episodes are shown in recording order, none removed.
              {vs && ` ${top.id}: seed ${vs.seed} (return ${vs.seed_return.toFixed(1)}), ${vs.closest_to_mean ? `the seed closest to the ${vs.n_seeds}-seed mean (${vs.mean_return.toFixed(1)}), not the best one` : `rank ${vs.rank} of ${vs.n_seeds}`}.`}
            </p>
          </>
        ) : (
          <p className="note">No videos recorded for {top.id} yet.</p>
        )}
      </div>
    </section>
  );
}

function AgentVideo({ e, name, ep }: { e: Experiment; name: string; ep: number }) {
  const v = e.videos!.find((x) => x.episode === ep) || e.videos![0];
  return (
    <figure>
      <video key={v.file} src={asset(v.file)} autoPlay muted loop playsInline />
      <figcaption><b>{name}</b><span><OutcomeChip name={v.outcome} /> · {v.return}</span></figcaption>
    </figure>
  );
}
