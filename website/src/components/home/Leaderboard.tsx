import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import type { AnyKey, Experiment, LeaderboardData } from "../../types";
import { FAMILY_ORDER, LOWER_BETTER, METRIC_LABELS, RATE_KEYS, expPath, famInfo, fmt, isRef, tickFmt, valOf } from "../../lib";
import { TipBody } from "../../tooltip";
import { HBars } from "../charts/HBars";
import { Scatter } from "../charts/Scatter";
import { FamilyIcon } from "../FamilyIcon";
import { IndexChart } from "../IndexChart";
import { FamChip, SectionHead, SeedsChip, VerdictChip } from "../ui";

const COLS: { key: string; label: string; left?: boolean; nosort?: boolean }[] = [
  { key: "rank", label: "#", nosort: true },
  { key: "title", label: "Experiment", left: true },
  { key: "family", label: "Method", left: true },
  { key: "n_seeds", label: "Seeds" },
  { key: "rate_landed_on_pad", label: "On pad" },
  { key: "mean_return", label: "Return" },
  { key: "success_rate", label: "Success" },
  { key: "rate_crash", label: "Crash" },
  { key: "rate_timeout", label: "Timeout" },
  { key: "eff100", label: "Steps to MA 100" },
  { key: "verdict", label: "Verdict", left: true },
];
const NUM_COLS: AnyKey[] = ["rate_landed_on_pad", "mean_return", "success_rate", "rate_crash", "rate_timeout", "eff100"];
const CHART_METRICS: AnyKey[] = ["rate_landed_on_pad", "mean_return", "success_rate", "rate_crash", "rate_timeout", "rate_landed_off_pad", "eff0", "eff100"];

export function tipFor(e: Experiment) {
  const line = (k: AnyKey): [string, string] | null => {
    const v = valOf(e, k);
    return v ? [METRIC_LABELS[k], `${fmt(k, v.mean)} ± ${fmt(k, v.std)}`] : null;
  };
  const rows = (["rate_landed_on_pad", "mean_return", "success_rate", "rate_crash"] as AnyKey[]).map(line).filter(Boolean) as [string, string][];
  return <TipBody title={`${e.id} · ${e.title}`} rows={[...rows, ["Seeds", String(e.n_seeds)]]} />;
}
export const famColor = (e: Experiment) => famInfo(e.family).color;

export function Leaderboard({ data }: { data: LeaderboardData }) {
  const nav = useNavigate();
  const all = data.experiments.filter((e) => e.metrics);
  const hasDqn = all.some((e) => e.family === "dqn");
  const [fam, setFam] = useState("all");
  const [five, setFive] = useState(true);
  const [sort, setSort] = useState<{ k: string; d: number }>({ k: "rate_landed_on_pad", d: -1 });
  const [barKey, setBarKey] = useState<AnyKey>("rate_landed_on_pad");
  const [sx, setSx] = useState<AnyKey>("rate_crash");
  const [sy, setSy] = useState<AnyKey>("rate_landed_on_pad");

  const rows = all.filter((e) => isRef(e) || ((fam === "all" || e.family === fam) && (five || (e.n_seeds ?? 0) >= 10)));
  const get = (e: Experiment): string | number | null =>
    sort.k === "title" ? e.id : sort.k === "family" ? e.family : sort.k === "verdict" ? e.verdict
      : sort.k === "n_seeds" ? e.n_seeds ?? null : valOf(e, sort.k as AnyKey)?.mean ?? null;
  const sorted = [...rows].sort((a, b) => {
    const va = get(a), vb = get(b);
    if (va === null) return 1;
    if (vb === null) return -1;
    if (typeof va === "string") return sort.d * va.localeCompare(String(vb), "en", { numeric: true });
    return sort.d * (va - (vb as number));
  });
  const clickSort = (k: string) => setSort((s) => s.k === k ? { k, d: -s.d }
    : { k, d: LOWER_BETTER.has(k as AnyKey) || ["title", "family", "verdict"].includes(k) ? 1 : -1 });
  let rank = 0;

  const legend = [...FAMILY_ORDER.filter((f) => f !== "dqn" || hasDqn)].map((f) => ({ label: famInfo(f).label, color: famInfo(f).color }));
  const lowBar = LOWER_BETTER.has(barKey);
  const barRows = rows.map((e) => ({ e, v: valOf(e, barKey) })).filter((r) => r.v)
    .sort((a, b) => (lowBar ? a.v!.mean - b.v!.mean : b.v!.mean - a.v!.mean));
  const opt = (k: AnyKey) => <option key={k} value={k}>{METRIC_LABELS[k]}</option>;

  return (
    <section className="block" id="leaderboard">
      <div className="wrap">
        <SectionHead kicker="Leaderboard" title="Every experiment, one ranking" />
        <p className="lead">Method families are the “providers”, experiments are the “models”. Each bar is one
          experiment evaluated the same way; click it to open the experiment. Tabular Q-learning and DQN share one
          ranking because they are evaluated identically; hatched bars are 5-seed ablations.</p>

        <IndexChart data={data} />

        <h3 className="sub-head">Full table</h3>
        <div className="toolbar">
          <div><span className="lbl">Method</span>
            <div className="seg">
              <button className={fam === "all" ? "on" : ""} onClick={() => setFam("all")}>All</button>
              {["q_learning", "dqn"].map((f) => (
                <button key={f} className={fam === f ? "on" : ""} disabled={f === "dqn" && !hasDqn} onClick={() => setFam(f)}>
                  <FamilyIcon family={f} size={14} />{famInfo(f).label}{f === "dqn" && !hasDqn && " · soon"}
                </button>
              ))}
            </div>
          </div>
          <label className="check"><input type="checkbox" checked={five} onChange={(e) => setFive(e.target.checked)} /> Show 5-seed ablations</label>
        </div>
        <div className="table-wrap">
          <table className="lb">
            <thead><tr>{COLS.map((c) => (
              <th key={c.key} className={`${c.left ? "l" : ""} ${sort.k === c.key ? "sorted" : ""}`} onClick={() => !c.nosort && clickSort(c.key)}>
                {c.label}{sort.k === c.key && <span className="arr">{sort.d > 0 ? "▲" : "▼"}</span>}
              </th>))}</tr></thead>
            <tbody>
              {sorted.map((e) => {
                const ref = isRef(e);
                if (!ref) rank++;
                return (
                  <tr key={e.id} className={ref ? "ref" : ""} style={{ cursor: "pointer" }} onClick={() => nav(expPath(e.id))}>
                    <td className="rank">{ref ? "ref" : rank}</td>
                    <td className="l name"><span className="id">{e.id}</span><Link to={expPath(e.id)} onClick={(ev) => ev.stopPropagation()}>{e.title}</Link></td>
                    <td className="l"><FamChip family={e.family} /></td>
                    <td><SeedsChip n={e.n_seeds} /></td>
                    {NUM_COLS.map((k) => {
                      const v = valOf(e, k);
                      if (!v) return <td key={k} className="muted">–</td>;
                      return (
                        <td key={k}>{fmt(k, v.mean)}
                          {k === "mean_return" && <span className="pm"> ± {v.std.toFixed(1)}</span>}
                          {k === "eff100" && v.reached !== undefined && v.n !== undefined && v.reached < v.n && <span className="pm"> ({v.reached}/{v.n})</span>}
                        </td>
                      );
                    })}
                    <td className="l"><VerdictChip v={e.verdict} /></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="footnote">
          <span className="seeds">10 seeds</span> final comparison · <span className="seeds five">5 seeds</span> ablation:
          less reliable; small differences between 5-seed rows are often within noise. “Steps to MA ≥ 100”: environment
          steps (frames of experience) until the 100-episode moving average of the training return first reaches 100,
          averaged over the seeds that got there (reached / seeds when not all did). Steps, not episodes, so the tabular
          agent and DQN can be compared.
        </p>

        <div className="grid-2" style={{ marginTop: 22 }}>
          <div className="chart-card">
            <div className="toolbar" style={{ marginBottom: 6 }}>
              <h3 style={{ margin: 0 }}>Compare by</h3>
              <select value={barKey} onChange={(e) => setBarKey(e.target.value as AnyKey)}>{CHART_METRICS.map(opt)}</select>
            </div>
            <div className="sub">Mean ± std over seeds. Hatched bars: 5 seeds.</div>
            <HBars labelW={170} rate={RATE_KEYS.has(barKey)} format={(v) => fmt(barKey, v)} tick={tickFmt(barKey)}
              xTitle={METRIC_LABELS[barKey] + (lowBar ? " (lower is better)" : "")}
              rows={barRows.map(({ e, v }) => ({ key: e.id, label: e.title, sub: `${e.id} · ${e.n_seeds} seeds`,
                mean: v!.mean, std: v!.std, color: famColor(e), hatched: (e.n_seeds ?? 0) < 10 && !isRef(e),
                href: expPath(e.id), tip: tipFor(e) }))} />
          </div>
          <div className="chart-card">
            <div className="toolbar" style={{ marginBottom: 6 }}>
              <h3 style={{ margin: 0 }}>Trade-off</h3>
              <select value={sy} onChange={(e) => setSy(e.target.value as AnyKey)}>{CHART_METRICS.map(opt)}</select>
              <span className="muted small">vs</span>
              <select value={sx} onChange={(e) => setSx(e.target.value as AnyKey)}>{CHART_METRICS.map(opt)}</select>
            </div>
            <div className="sub">One point per experiment, thin lines = ± std. Hollow: 5 seeds.</div>
            <Scatter legend={legend} xTitle={METRIC_LABELS[sx]} yTitle={METRIC_LABELS[sy]}
              xRate={RATE_KEYS.has(sx)} yRate={RATE_KEYS.has(sy)} xFmt={tickFmt(sx)} yFmt={tickFmt(sy)}
              better={{ top: !LOWER_BETTER.has(sy), right: !LOWER_BETTER.has(sx) }}
              pts={rows.flatMap((e) => {
                const xv = valOf(e, sx), yv = valOf(e, sy);
                return xv && yv ? [{ id: e.id, x: xv.mean, y: yv.mean, xs: xv.std, ys: yv.std, color: famColor(e),
                  hollow: (e.n_seeds ?? 0) < 10, href: expPath(e.id), tip: tipFor(e) }] : [];
              })} />
          </div>
        </div>
      </div>
    </section>
  );
}
