import type { ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { useTooltip } from "../../tooltip";
import { useWidth } from "../../useWidth";
import { Legend, scale, ticks, truncate, type LegendItem } from "./util";

export interface StripRow {
  key: string;
  label: string;
  sub?: string;
  color: string;
  /** one value per seed */
  seeds: { seed: number; v: number }[];
  mean: number;
  /** mean of the parent experiment with the same number of seeds */
  parentMean?: number;
  /** text at the right edge, e.g. "+33 vs A8" */
  note?: string;
  noteCls?: "up" | "down" | "";
  href?: string;
  tip?: ReactNode;
  /** draw a separator line above this row */
  gap?: boolean;
}

/**
 * One row per experiment: every seed as a dot, the mean as a bar tick, and the parent's mean as a
 * hollow diamond, so both the size of an effect and its seed-to-seed spread are visible.
 * Values outside `domain` are drawn as arrows at the edge (their value is in the tooltip).
 */
export function Strip({ rows, domain, xTitle, format, labelW, legend }: {
  rows: StripRow[]; domain?: [number, number]; xTitle?: string; format?: (v: number) => string;
  labelW?: number; legend?: LegendItem[];
}) {
  const [ref, W0] = useWidth<HTMLDivElement>();
  const nav = useNavigate();
  const { show, hide } = useTooltip();
  const W = Math.max(W0, 320);
  const narrow = W < 560;
  const LW = labelW ?? (narrow ? 120 : 190);
  const right = narrow ? 70 : 96;
  const rowH = 30, top = 8, bottom = 40;
  const H = top + rows.length * rowH + bottom;
  const all = rows.flatMap((r) => [...r.seeds.map((s) => s.v), r.mean, ...(r.parentMean !== undefined ? [r.parentMean] : [])]);
  const lo = domain ? domain[0] : Math.min(...all), hi = domain ? domain[1] : Math.max(...all);
  const t = ticks(lo, hi, narrow ? 4 : 6);
  const x = scale(t.lo, t.hi, LW, W - right);
  const f = format || ((v: number) => v.toFixed(1));
  const clampX = (v: number) => Math.max(LW, Math.min(W - right, x(v)));
  const off = (v: number) => v < t.lo ? -1 : v > t.hi ? 1 : 0;

  return (
    <div ref={ref}>
      {legend && <Legend items={legend} />}
      <div className="chart">
        <svg width={W} height={H}>
          <g className="grid">
            {t.ticks.map((v) => (
              <g key={v}>
                <line x1={x(v)} x2={x(v)} y1={top} y2={H - bottom} />
                <text x={x(v)} y={H - bottom + 16} textAnchor="middle">{v}</text>
              </g>
            ))}
          </g>
          {t.lo < 0 && t.hi > 0 && <line className="zero" x1={x(0)} x2={x(0)} y1={top} y2={H - bottom} />}
          {xTitle && <text className="axis-title" x={(LW + W - right) / 2} y={H - 4} textAnchor="middle">{xTitle}</text>}
          {rows.map((r, i) => {
            const y0 = top + i * rowH, cy = y0 + rowH / 2;
            const n = r.seeds.length;
            return (
              <g key={r.key}>
                {r.gap && <line x1={8} x2={W - 8} y1={y0} y2={y0} stroke="#d5d9df" strokeDasharray="2 3" />}
                <text className="row-label" x={LW - 10} y={cy - 1} textAnchor="end">{truncate(r.label, Math.floor(LW / 7.2))}</text>
                {r.sub && <text className="row-sub" x={LW - 10} y={cy + 11} textAnchor="end">{r.sub}</text>}
                <line x1={LW} x2={W - right} y1={cy} y2={cy} stroke="#eceef1" />
                {r.parentMean !== undefined && (() => {
                  const px = clampX(r.parentMean);
                  return <path d={`M${px},${cy - 6}L${px + 6},${cy}L${px},${cy + 6}L${px - 6},${cy}Z`}
                    fill="#fff" stroke="var(--ink-2)" strokeWidth={1.6} />;
                })()}
                {r.seeds.map((s, k) => {
                  const o = off(s.v), sx = clampX(s.v), sy = cy + (n > 1 ? (k - (n - 1) / 2) * 2.2 : 0);
                  return o
                    ? <path key={s.seed} d={o < 0 ? `M${sx},${sy}l8,-5v10Z` : `M${sx},${sy}l-8,-5v10Z`}
                        style={{ fill: r.color }} opacity={0.9} />
                    : <circle key={s.seed} cx={sx} cy={sy} r={4.5} style={{ fill: r.color }} stroke="#fff" strokeWidth={1.6} opacity={0.85} />;
                })}
                {!off(r.mean) && <rect x={x(r.mean) - 1.5} y={cy - 10} width={3} height={20} rx={1.5} fill="var(--ink)" />}
                {r.note && <text className={`val strip-note ${r.noteCls ?? ""}`} x={W - right + 8} y={cy + 4}>{r.note}</text>}
                <rect x={0} y={y0} width={W} height={rowH} fill="transparent" style={{ cursor: r.href ? "pointer" : undefined }}
                  onMouseMove={(e) => show(r.tip ?? <>
                    <div className="t">{r.label}</div>
                    <div className="r"><span>Mean</span><span>{f(r.mean)}</span></div>
                    {r.parentMean !== undefined && <div className="r"><span>Parent mean</span><span>{f(r.parentMean)}</span></div>}
                    {r.seeds.map((s) => <div className="r" key={s.seed}><span>Seed {s.seed}</span><span>{f(s.v)}</span></div>)}
                  </>, e)}
                  onMouseLeave={hide}
                  onClick={() => { if (r.href) { hide(); nav(r.href); } }} />
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
