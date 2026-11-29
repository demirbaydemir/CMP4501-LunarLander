import { useState } from "react";
import { useTooltip, TipBody } from "../../tooltip";
import { useWidth } from "../../useWidth";
import { compact } from "../../lib";
import { Legend, scale, ticks } from "./util";

export interface LineSeries {
  name: string;
  short?: string;
  color: string;
  x: number[];
  y: number[];
  std?: number[];
  dash?: boolean;
}
export interface RefLine { name: string; y: number; color: string }

/** Line chart with ± std bands, dashed reference lines, crosshair tooltip. */
export function Lines({ series, refs = [], xTitle, yTitle, height = 300, yDomain, logX = false, xUnit = "Episode" }: {
  series: LineSeries[]; refs?: RefLine[]; xTitle?: string; yTitle?: string; height?: number;
  /** fixed y range, so several panels share the same scale */
  yDomain?: [number, number];
  /** logarithmic x axis (for environment steps, where methods differ by 20×) */
  logX?: boolean;
  /** word used in the tooltip title, e.g. "Episode" or "Step" */
  xUnit?: string;
}) {
  const [ref, W0] = useWidth<HTMLDivElement>();
  const { show, hide } = useTooltip();
  const [hx, setHx] = useState<number | null>(null);
  const W = Math.max(W0, 300), H = height;
  const m = { l: 52, r: W < 560 ? 70 : 120, t: 12, b: 42 };
  series = series.filter((s) => s.x.length);
  if (!series.length) return <p className="muted small">No curve available.</p>;
  const xs = series.flatMap((s) => s.x);
  const ys = series.flatMap((s) => s.y.flatMap((v, i) => [v - (s.std?.[i] ?? 0), v + (s.std?.[i] ?? 0)]))
    .concat(refs.map((r) => r.y));
  const tx = logX ? logTicks(Math.min(...xs), Math.max(...xs)) : ticks(Math.min(...xs), Math.max(...xs), W < 560 ? 4 : 6);
  const ty = yDomain ? ticks(yDomain[0], yDomain[1], 5) : ticks(Math.min(...ys), Math.max(...ys), 5);
  const xl = logX ? scale(Math.log10(tx.lo), Math.log10(tx.hi), m.l, W - m.r) : scale(tx.lo, tx.hi, m.l, W - m.r);
  const x = logX ? (v: number) => xl(Math.log10(Math.max(v, tx.lo))) : xl;
  const y = scale(ty.lo, ty.hi, H - m.b, m.t);
  const fx = (v: number) => (v >= 1000 ? compact(v) : `${v}`);

  // direct labels at the right edge, pushed apart so they do not overlap
  const ends = [
    ...refs.map((r) => ({ py: y(r.y), text: r.name })),
    ...series.map((s) => ({ py: y(s.y[s.y.length - 1]), text: s.short || s.name })),
  ].sort((a, b) => a.py - b.py);
  for (let i = 1; i < ends.length; i++) if (ends[i].py - ends[i - 1].py < 13) ends[i].py = ends[i - 1].py + 13;

  const nearest = (s: LineSeries, dx: number) => {
    let best = 0;
    for (let k = 1; k < s.x.length; k++) if (Math.abs(x(s.x[k]) - x(dx)) < Math.abs(x(s.x[best]) - x(dx))) best = k;
    return best;
  };
  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const rect = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
    const f = (e.clientX - rect.left - m.l) / (W - m.l - m.r);
    const dx = logX ? Math.pow(10, Math.log10(tx.lo) + f * (Math.log10(tx.hi) - Math.log10(tx.lo)))
      : tx.lo + f * (tx.hi - tx.lo);
    const idx = series.map((s) => nearest(s, dx));
    setHx(dx);
    const inRange = (s: LineSeries) => !logX || (dx >= s.x[0] * 0.97 && dx <= s.x[s.x.length - 1] * 1.03);
    show(<TipBody title={logX ? `${xUnit} ≈ ${compact(dx)}` : `${xUnit} ${series[0].x[idx[0]].toLocaleString("en-US")}`} rows={[
      ...series.map((s, i) => [s.short || s.name, inRange(s) ? `${s.y[idx[i]].toFixed(1)}${s.std ? " ± " + s.std[idx[i]].toFixed(1) : ""}` : "–", s.color] as [string, string, string]),
      ...refs.map((r) => [r.name, r.y.toFixed(1)] as [string, string]),
    ]} />, e);
  };

  return (
    <div ref={ref}>
      <Legend items={[
        ...series.map((s) => ({ label: s.name, color: s.color, kind: (s.dash ? "dash" : "line") as "dash" | "line" })),
        ...refs.map((r) => ({ label: r.name, color: r.color, kind: "dash" as const })),
      ]} />
      <div className="chart">
        <svg width={W} height={H}>
          <g className="grid">
            {ty.ticks.map((v) => (
              <g key={v}><line x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} /><text x={m.l - 8} y={y(v) + 4} textAnchor="end">{v}</text></g>
            ))}
            {tx.ticks.map((v) => <text key={v} x={x(v)} y={H - m.b + 17} textAnchor="middle">{fx(v)}</text>)}
          </g>
          {ty.lo < 0 && ty.hi > 0 && <line className="zero" x1={m.l} x2={W - m.r} y1={y(0)} y2={y(0)} />}
          <line className="zero" x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} />
          {xTitle && <text className="axis-title" x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle">{xTitle}</text>}
          {yTitle && <text className="axis-title" transform={`translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle">{yTitle}</text>}
          {refs.map((r) => (
            <line key={r.name} x1={m.l} x2={W - m.r} y1={y(r.y)} y2={y(r.y)} style={{ stroke: r.color }} strokeWidth={1.6} strokeDasharray="5 4" />
          ))}
          {series.map((s) => s.std && (
            <polygon key={s.name + "band"} opacity={0.13} style={{ fill: s.color }} points={
              s.x.map((v, i) => `${x(v)},${y(s.y[i] + s.std![i])}`).concat(
                s.x.map((v, i) => `${x(v)},${y(s.y[i] - s.std![i])}`).reverse()).join(" ")} />
          ))}
          {series.map((s) => (
            <path key={s.name} fill="none" strokeWidth={2} strokeLinejoin="round" style={{ stroke: s.color }}
              strokeDasharray={s.dash ? "6 4" : undefined}
              d={s.x.map((v, i) => `${i ? "L" : "M"}${x(v).toFixed(1)},${y(s.y[i]).toFixed(1)}`).join("")} />
          ))}
          {ends.map((e) => <text key={e.text} className="ref-label" x={W - m.r + 6} y={e.py + 4}>{e.text}</text>)}
          {hx !== null && (() => {
            const idx = series.map((s) => nearest(s, hx));
            return (
              <g pointerEvents="none">
                <line x1={logX ? x(hx) : x(series[0].x[idx[0]])} x2={logX ? x(hx) : x(series[0].x[idx[0]])} y1={m.t} y2={H - m.b} stroke="var(--ink-2)" opacity={0.5} />
                {series.filter((s) => !logX || (hx >= s.x[0] * 0.97 && hx <= s.x[s.x.length - 1] * 1.03)).map((s) => ({ s, i: series.indexOf(s) })).map(({ s, i }) => <circle key={s.name} cx={x(s.x[idx[i]])} cy={y(s.y[idx[i]])} r={4.5} style={{ fill: s.color }} stroke="#fff" strokeWidth={2} />)}
              </g>
            );
          })()}
          <rect x={m.l} y={m.t} width={W - m.l - m.r} height={H - m.t - m.b} fill="transparent"
            onMouseMove={onMove} onMouseLeave={() => { setHx(null); hide(); }} />
        </svg>
      </div>
    </div>
  );
}

/** Ticks at 1, 2, 5 × powers of ten; the domain snaps to the nearest such values around [min, max]. */
function logTicks(min: number, max: number) {
  min = Math.max(min, 1);
  const all: number[] = [];
  for (let d = Math.pow(10, Math.floor(Math.log10(min))); d <= max * 10; d *= 10) for (const k of [1, 2, 5]) all.push(d * k);
  const lo = [...all].reverse().find((v) => v <= min) ?? all[0];
  const hi = all.find((v) => v >= max) ?? all[all.length - 1];
  let t = all.filter((v) => v >= lo && v <= hi);
  if (t.length > 9) t = t.filter((v) => /^1/.test(String(v)) || v === lo || v === hi);
  return { ticks: t, lo, hi };
}
