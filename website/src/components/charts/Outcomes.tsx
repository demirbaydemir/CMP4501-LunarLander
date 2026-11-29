import { useNavigate } from "react-router-dom";
import { OUTCOMES } from "../../lib";
import { TipBody, useTooltip } from "../../tooltip";
import { useWidth } from "../../useWidth";
import { Legend, truncate } from "./util";

export interface OutcomeRow {
  key: string;
  label: string;
  sub?: string;
  href?: string;
  rates: Record<string, number>;
  stds?: Record<string, number>;
}

/** 100% stacked bars: how the evaluation episodes end. */
export function Outcomes({ rows, labelW }: { rows: OutcomeRow[]; labelW?: number }) {
  const [ref, W0] = useWidth<HTMLDivElement>();
  const nav = useNavigate();
  const { show, hide } = useTooltip();
  const W = Math.max(W0, 300);
  const LW = labelW ?? (W < 560 ? 120 : 230);
  const rowH = 36, top = 4, H = top + rows.length * rowH + 22;
  const x0 = LW, pw = W - 8 - x0;
  const maxChars = Math.floor(LW / 7.2);
  return (
    <div ref={ref}>
      <Legend items={OUTCOMES.map((o) => ({ label: o.label, color: o.color }))} />
      <div className="chart">
        <svg width={W} height={H}>
          {rows.map((r, i) => {
            const cy = top + i * rowH + rowH / 2, bh = 22;
            let cx = x0;
            return (
              <g key={r.key}>
                <g style={{ cursor: r.href ? "pointer" : undefined }} onClick={() => r.href && nav(r.href)}>
                  <text className="row-label" x={LW - 10} y={cy - 2} textAnchor="end">{truncate(r.label, maxChars)}</text>
                  <text className="row-sub" x={LW - 10} y={cy + 11} textAnchor="end">{r.sub}</text>
                </g>
                {OUTCOMES.map((o) => {
                  const v = r.rates[o.key] || 0, w = v * pw;
                  if (w <= 0) return null;
                  const gap = w > 3 ? 2 : 0, sx = cx;
                  cx += w;
                  return (
                    <g key={o.key}>
                      <rect x={sx} y={cy - bh / 2} width={Math.max(w - gap, 0.5)} height={bh} rx={3} style={{ fill: o.color }}
                        onMouseMove={(e) => show(<TipBody title={r.label} rows={[[o.label,
                          `${(v * 100).toFixed(1)}%${r.stds?.[o.key] !== undefined ? " ± " + (r.stds[o.key] * 100).toFixed(1) : ""}`, o.color]]} />, e)}
                        onMouseLeave={hide} />
                      {w > 36 && (
                        <text x={sx + (w - gap) / 2} y={cy + 4} textAnchor="middle" pointerEvents="none"
                          style={{ fill: o.dark ? "#15171b" : "#fff", fontSize: 11, fontWeight: 600 }}>{Math.round(v * 100)}%</text>
                      )}
                    </g>
                  );
                })}
              </g>
            );
          })}
          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <text key={v} x={x0 + v * pw} y={H - 6} textAnchor={v === 0 ? "start" : v === 1 ? "end" : "middle"}>{v * 100}%</text>
          ))}
        </svg>
      </div>
    </div>
  );
}
