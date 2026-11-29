import { useId, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import type { Experiment, LeaderboardData } from "../types";
import { FAMILY_ORDER, INDEXES, LOWER_BETTER, RATE_KEYS, compact, expPath, famInfo, fmt, isRef, valOf } from "../lib";
import { TipBody, useTooltip } from "../tooltip";
import { useWidth } from "../useWidth";
import { FamilyGlyph, FamilyIcon } from "./FamilyIcon";
import { Hatch, scale, ticks, truncate, vBarPath } from "./charts/util";

/**
 * The big ranked bar chart, modelled on the Artificial Analysis Intelligence Index:
 * one vertical bar per experiment ("model"), coloured by method family ("provider"),
 * family logo and name under each bar, sorted best first. Click a bar -> experiment page.
 */
export function IndexChart({ data }: { data: LeaderboardData }) {
  const nav = useNavigate();
  const { show, hide } = useTooltip();
  const hid = "ix" + useId().replace(/:/g, "");
  const [ref, W0] = useWidth<HTMLDivElement>(900);
  const [tab, setTab] = useState(0);
  const [fam, setFam] = useState<string>("all");
  const [five, setFive] = useState(true);
  const [refs, setRefs] = useState(true);
  const [errs, setErrs] = useState(false);
  const def = INDEXES[tab];
  const lower = LOWER_BETTER.has(def.key);
  const rate = RATE_KEYS.has(def.key);

  const all = data.experiments.filter((e) => e.metrics);
  const families = FAMILY_ORDER.filter((f) => f !== "baseline");
  const present = new Set(all.map((e) => e.family));

  const rows = useMemo(() => {
    const keep = (e: Experiment) =>
      isRef(e) ? refs : (fam === "all" || e.family === fam) && (five || (e.n_seeds ?? 0) >= 10);
    return all.filter(keep)
      .map((e) => ({ e, v: valOf(e, def.key) }))
      .filter((r): r is { e: Experiment; v: NonNullable<typeof r.v> } => !!r.v)
      .sort((a, b) => (lower ? a.v.mean - b.v.mean : b.v.mean - a.v.mean));
  }, [all, def.key, fam, five, refs, lower]);

  // rank among learned agents only (references are context, not competitors)
  let rank = 0;
  const ranks = rows.map((r) => (isRef(r.e) ? null : ++rank));
  const nLearned = all.filter((e) => !isRef(e)).length;
  const nShown = rows.filter((r) => !isRef(r.e)).length;

  // ---------- geometry ----------
  const n = Math.max(rows.length, 1);
  const m = { l: 100, r: 10, t: 22, b: 140 };
  const W = Math.max(W0, m.l + m.r + n * 30);
  const H = 460;
  const plotW = W - m.l - m.r, slot = plotW / n, bw = Math.min(54, slot * 0.72);
  const lo = rate ? 0 : Math.min(0, ...rows.map((r) => r.v.mean - (errs ? r.v.std : 0)));
  const hi = rate ? Math.min(1, Math.max(...rows.map((r) => r.v.mean + (errs ? r.v.std : 0)), 0.05)) * 1.04
    : Math.max(0, ...rows.map((r) => r.v.mean + (errs ? r.v.std : 0))) * 1.04;
  const t = ticks(lo, hi || 1, 5);
  const y = scale(t.lo, t.hi, H - m.b, m.t);
  const tick = (v: number) => (rate ? `${Math.round(v * 100)}%` : def.key === "eff100" ? compact(v) : `${v}`);
  const short = (v: number) => (rate ? `${Math.round(v * 100)}` : def.key === "eff100" ? compact(v) : `${Math.round(v)}`);

  return (
    <div className="index-card">
      <div className="index-tabs" role="tablist">
        {INDEXES.map((d, i) => (
          <button key={d.key} role="tab" aria-selected={i === tab} className={i === tab ? "on" : ""} onClick={() => setTab(i)}>
            {d.tab}{i === 0 && <span className="tag">Headline</span>}
          </button>
        ))}
      </div>

      <div className="index-head">
        <div>
          <h3 className="index-title">{def.title}</h3>
          <p className="index-sub">{def.subtitle}</p>
        </div>
        <div className="index-controls">
          <div className="seg">
            <button className={fam === "all" ? "on" : ""} onClick={() => setFam("all")}>All methods</button>
            {families.map((f) => (
              <button key={f} className={fam === f ? "on" : ""} disabled={!present.has(f)}
                title={present.has(f) ? undefined : "No experiments yet"} onClick={() => setFam(f)}>
                <FamilyIcon family={f} size={14} />{famInfo(f).label}{!present.has(f) && " · soon"}
              </button>
            ))}
          </div>
          <div className="index-checks">
            <label className="check"><input type="checkbox" checked={five} onChange={(e) => setFive(e.target.checked)} /> 5-seed ablations</label>
            <label className="check"><input type="checkbox" checked={refs} onChange={(e) => setRefs(e.target.checked)} /> References</label>
            <label className="check"><input type="checkbox" checked={errs} onChange={(e) => setErrs(e.target.checked)} /> ± std</label>
            <span className="muted small">{nShown} of {nLearned} experiments</span>
          </div>
        </div>
      </div>

      <div className="index-legend">
        {[...families, "baseline"].map((f) => (
          <span key={f} className={present.has(f) ? "" : "muted"}><FamilyIcon family={f} size={14} /> {famInfo(f).label}{!present.has(f) && " (soon)"}</span>
        ))}
        <span><span className="sw-hatch" /> 5 seeds (ablation, less reliable)</span>
        <span className="muted">Solid: 10 seeds</span>
      </div>

      <div className="index-scroll" ref={ref}>
        <svg width={W} height={H} className="index-svg">
          <defs><Hatch id={hid} /></defs>
          <text x={W - m.r} y={12} textAnchor="end" className="watermark">CMP4501 · LunarLander-v3</text>
          <g className="grid">
            {t.ticks.map((v) => (
              <g key={v}>
                <line x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} strokeDasharray="3 4" />
                <text x={m.l - 10} y={y(v) + 4} textAnchor="end">{tick(v)}</text>
              </g>
            ))}
          </g>
          <line x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} stroke="#c9cdd3" />
          {rows.map(({ e, v }, i) => {
            const cx = m.l + slot * i + slot / 2, x0 = cx - bw / 2;
            const fi = famInfo(e.family);
            const d = vBarPath(x0, bw, y(0), y(v.mean), 4);
            const hatched = !isRef(e) && (e.n_seeds ?? 0) < 10;
            const barH = Math.abs(y(v.mean) - y(0));
            const inside = barH > 24 && bw >= 22 && !errs;
            const labelY = v.mean >= 0
              ? (inside ? y(v.mean) + 15 : y(v.mean + (errs ? v.std : 0)) - 6)
              : (inside ? y(v.mean) - 7 : y(v.mean - (errs ? v.std : 0)) + 14);
            const yb = H - m.b + 10; // icons + names under the plot
            const reached = def.key === "eff100" && v.reached !== undefined && v.n !== undefined && v.reached < v.n;
            return (
              <g key={e.id} className="ix-bar" style={{ cursor: "pointer" }}
                onMouseMove={(ev) => show(<TipBody title={`${e.id} · ${e.title}`} rows={[
                  ["Method", fi.label, fi.color],
                  [def.title, `${fmt(def.key, v.mean)} ± ${fmt(def.key, v.std)}`],
                  ["Seeds", `${e.n_seeds}${hatched ? " (ablation)" : ""}`],
                  ...(reached ? [["Reached in", `${v.reached}/${v.n} seeds`] as [string, string]] : []),
                  ["Rank", ranks[i] ? `#${ranks[i]} of ${nShown}` : "reference"],
                ]} />, ev)}
                onMouseLeave={hide}
                onClick={() => { hide(); nav(expPath(e.id)); }}>
                <rect x={m.l + slot * i} y={m.t} width={slot} height={H - m.t} fill="transparent" />
                <path d={d} style={{ fill: fi.color }} className="ix-fill" />
                {hatched && <path d={d} fill={`url(#${hid})`} />}
                {errs && (
                  <g stroke="var(--ink)" strokeWidth={1.2} opacity={0.55}>
                    <line x1={cx} x2={cx} y1={y(v.mean - v.std)} y2={y(v.mean + v.std)} />
                    <line x1={cx - 4} x2={cx + 4} y1={y(v.mean - v.std)} y2={y(v.mean - v.std)} />
                    <line x1={cx - 4} x2={cx + 4} y1={y(v.mean + v.std)} y2={y(v.mean + v.std)} />
                  </g>
                )}
                <text x={cx} y={labelY} textAnchor="middle" className={inside ? "ix-val in" : "ix-val"}>
                  {short(v.mean)}{reached ? "*" : ""}
                </text>
                <FamilyGlyph family={e.family} size={16} x={cx - 8} y={yb} />
                <text transform={`translate(${cx + 3} ${yb + 26}) rotate(-45)`} textAnchor="end" className="ix-name">
                  <tspan className="ix-id">{e.id}</tspan>
                  <tspan dx={5}>{truncate(e.title.replace(/^\+\s*/, ""), 17)}</tspan>
                </text>
              </g>
            );
          })}
        </svg>
      </div>
      <p className="footnote">
        Every bar is one experiment, evaluated the same way: greedy policy, the same 100 fixed start states,
        original reward, mean over seeds. Rank counts learned agents only; grey bars are reference agents that do not learn.
        {def.key === "eff100" && " One environment step = one frame of experience; a tabular agent needs ~20× more of them than DQN. * not every seed reached a moving average of 100; the mean is over the seeds that did."}
        {" "}Click a bar to open the experiment.
      </p>
    </div>
  );
}
