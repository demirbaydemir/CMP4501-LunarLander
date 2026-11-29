import { useId, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { useTooltip } from "../../tooltip";
import { useWidth } from "../../useWidth";
import { Hatch, Legend, hBarPath, scale, ticks, truncate, type LegendItem } from "./util";

export interface HBarRow {
  key: string;
  label: string;
  sub?: string;
  mean: number;
  std?: number;
  color: string;
  hatched?: boolean;
  href?: string;
  tip?: ReactNode;
}

/** Horizontal bars with ± std error bars. */
export function HBars({ rows, rate, xTitle, format, tick, labelW, legend }: {
  rows: HBarRow[]; rate?: boolean; xTitle?: string; format?: (v: number) => string;
  tick?: (v: number) => string; labelW?: number; legend?: LegendItem[];
}) {
  const [ref, W0] = useWidth<HTMLDivElement>();
  const nav = useNavigate();
  const { show, hide } = useTooltip();
  const hid = "h" + useId().replace(/:/g, "");
  const W = Math.max(W0, 300);
  const narrow = W < 560;
  const LW = labelW ?? (narrow ? 130 : 230);
  const rowH = 34, top = 6, bottom = 38, right = 64;
  const H = top + rows.length * rowH + bottom;
  let lo = Math.min(0, ...rows.map((r) => r.mean - (r.std || 0)));
  let hi = Math.max(0, ...rows.map((r) => r.mean + (r.std || 0)));
  if (rate) { lo = 0; hi = Math.min(1, Math.max(hi, 0.05)); }
  const t = ticks(lo, hi, narrow ? 4 : 6);
  const x = scale(t.lo, t.hi, LW, W - right);
  const f = format || ((v: number) => v.toFixed(1));
  const tk = tick || ((v: number) => (Number.isInteger(v) ? String(v) : f(v)));
  const maxChars = Math.floor(LW / 7.2);

  return (
    <div ref={ref}>
      {legend && <Legend items={legend} />}
      <div className="chart">
        <svg width={W} height={H}>
          <defs><Hatch id={hid} /></defs>
          <g className="grid">
            {t.ticks.map((v) => (
              <g key={v}>
                <line x1={x(v)} x2={x(v)} y1={top} y2={H - bottom} />
                <text x={x(v)} y={H - bottom + 16} textAnchor="middle">{tk(v)}</text>
              </g>
            ))}
          </g>
          <line className="zero" x1={x(0)} x2={x(0)} y1={top} y2={H - bottom} />
          {xTitle && <text className="axis-title" x={(LW + W - right) / 2} y={H - 4} textAnchor="middle">{xTitle}</text>}
          {rows.map((r, i) => {
            const y = top + i * rowH, cy = y + rowH / 2, bh = 16;
            const d = hBarPath(x(0), x(r.mean), cy - bh / 2, bh, 4);
            const vx = r.mean >= 0 ? Math.max(x(r.mean), r.std ? x(r.mean + r.std) : 0) + 7 : x(0) + 7;
            return (
              <g key={r.key}>
                <text className="row-label" x={LW - 10} y={cy - 2} textAnchor="end">{truncate(r.label, maxChars)}</text>
                <text className="row-sub" x={LW - 10} y={cy + 11} textAnchor="end">{r.sub}</text>
                <path d={d} style={{ fill: r.color }} />
                {r.hatched && <path d={d} fill={`url(#${hid})`} />}
                {!!r.std && (
                  <g stroke="var(--ink-2)" strokeWidth={1.3}>
                    <line x1={x(r.mean - r.std)} x2={x(r.mean + r.std)} y1={cy} y2={cy} />
                    <line x1={x(r.mean - r.std)} x2={x(r.mean - r.std)} y1={cy - 5} y2={cy + 5} />
                    <line x1={x(r.mean + r.std)} x2={x(r.mean + r.std)} y1={cy - 5} y2={cy + 5} />
                  </g>
                )}
                <text className="val" x={vx} y={cy + 4}>{f(r.mean)}</text>
                <rect x={0} y={y} width={W} height={rowH} fill="transparent"
                  style={{ cursor: r.href ? "pointer" : undefined }}
                  onMouseMove={(e) => show(r.tip ?? <div className="t">{r.label}</div>, e)}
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
