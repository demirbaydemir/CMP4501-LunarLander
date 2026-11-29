import type { ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import { useTooltip } from "../../tooltip";
import { useWidth } from "../../useWidth";
import { Legend, scale, ticks, type LegendItem } from "./util";

export interface Pt {
  id: string;
  x: number;
  y: number;
  xs?: number;
  ys?: number;
  color: string;
  hollow?: boolean;
  href?: string;
  tip?: ReactNode;
}

export function Scatter({ pts, xTitle, yTitle, xRate, yRate, xFmt, yFmt, better, legend, height = 380 }: {
  pts: Pt[]; xTitle?: string; yTitle?: string; xRate?: boolean; yRate?: boolean;
  xFmt?: (v: number) => string; yFmt?: (v: number) => string;
  better?: { top: boolean; right: boolean }; legend?: LegendItem[]; height?: number;
}) {
  const [ref, W0] = useWidth<HTMLDivElement>();
  const nav = useNavigate();
  const { show, hide } = useTooltip();
  const W = Math.max(W0, 300), H = height;
  const m = { l: 56, r: 24, t: 14, b: 46 };
  if (!pts.length) return <div ref={ref}><p className="muted small">No points for this combination.</p></div>;
  const pad = (a: number, b: number) => [a - (b - a) * 0.04, b + (b - a) * 0.04];
  let [x0, x1] = pad(Math.min(...pts.map((p) => p.x - (p.xs || 0))), Math.max(...pts.map((p) => p.x + (p.xs || 0))));
  let [y0, y1] = pad(Math.min(...pts.map((p) => p.y - (p.ys || 0))), Math.max(...pts.map((p) => p.y + (p.ys || 0))));
  if (xRate) { x0 = Math.max(0, x0); x1 = Math.min(1, x1); }
  if (yRate) { y0 = Math.max(0, y0); y1 = Math.min(1, y1); }
  const tx = ticks(x0, x1, W < 560 ? 4 : 6), ty = ticks(y0, y1, 5);
  const x = scale(tx.lo, tx.hi, m.l, W - m.r), y = scale(ty.lo, ty.hi, H - m.b, m.t);
  const fx = xFmt || String, fy = yFmt || String;

  // labels: right of the point unless that overlaps an earlier label
  const placed: { x: number; y: number; w: number }[] = [];
  const labels = [...pts].sort((a, b) => y(a.y) - y(b.y)).map((p) => {
    const px = x(p.x), py = y(p.y), w = p.id.length * 7 + 4;
    const cands: [number, number, "start" | "end"][] = [[px + 9, py + 4, "start"], [px - 9, py + 4, "end"], [px + 9, py - 8, "start"], [px + 9, py + 15, "start"]];
    let pick = cands[0];
    for (const c of cands) {
      const bx = c[2] === "start" ? c[0] : c[0] - w;
      const ok = placed.every((b) => bx + w < b.x || bx > b.x + b.w || c[1] < b.y - 11 || c[1] - 11 > b.y);
      if (ok && bx > m.l && bx + w < W - 2) { pick = c; break; }
    }
    placed.push({ x: pick[2] === "start" ? pick[0] : pick[0] - w, y: pick[1], w });
    return <text key={p.id} className="pt-label" x={pick[0]} y={pick[1]} textAnchor={pick[2]}>{p.id}</text>;
  });
  const arrow = better ? (better.top ? (better.right ? "↗" : "↖") : (better.right ? "↘" : "↙")) : "";

  return (
    <div ref={ref}>
      {legend && <Legend items={legend} />}
      <div className="chart">
        <svg width={W} height={H}>
          <g className="grid">
            {ty.ticks.map((v) => <g key={"y" + v}><line x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} /><text x={m.l - 8} y={y(v) + 4} textAnchor="end">{fy(v)}</text></g>)}
            {tx.ticks.map((v) => <g key={"x" + v}><line x1={x(v)} x2={x(v)} y1={m.t} y2={H - m.b} /><text x={x(v)} y={H - m.b + 17} textAnchor="middle">{fx(v)}</text></g>)}
          </g>
          <line className="zero" x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} />
          {xTitle && <text className="axis-title" x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle">{xTitle}</text>}
          {yTitle && <text className="axis-title" transform={`translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle">{yTitle}</text>}
          {better && (
            <text x={better.right ? W - m.r - 4 : m.l + 6} y={better.top ? m.t + 12 : H - m.b - 8}
              textAnchor={better.right ? "end" : "start"} style={{ fontWeight: 600, fill: "var(--muted)" }}>
              {better.right ? `better ${arrow}` : `${arrow} better`}
            </text>
          )}
          {pts.map((p) => (
            <g key={p.id + "e"} style={{ stroke: p.color }} strokeWidth={1.2} opacity={0.45}>
              {!!p.xs && <line x1={x(p.x - p.xs)} x2={x(p.x + p.xs)} y1={y(p.y)} y2={y(p.y)} />}
              {!!p.ys && <line x1={x(p.x)} x2={x(p.x)} y1={y(p.y - p.ys)} y2={y(p.y + p.ys)} />}
            </g>
          ))}
          {pts.map((p) => p.hollow
            ? <circle key={p.id} cx={x(p.x)} cy={y(p.y)} r={6} fill="#fff" style={{ stroke: p.color }} strokeWidth={2.4} />
            : <circle key={p.id} cx={x(p.x)} cy={y(p.y)} r={6.5} style={{ fill: p.color }} stroke="#fff" strokeWidth={2} />)}
          {labels}
          {pts.map((p) => (
            <circle key={p.id + "h"} cx={x(p.x)} cy={y(p.y)} r={13} fill="transparent" style={{ cursor: p.href ? "pointer" : undefined }}
              onMouseMove={(e) => show(p.tip ?? p.id, e)} onMouseLeave={hide}
              onClick={() => { if (p.href) { hide(); nav(p.href); } }} />
          ))}
        </svg>
      </div>
    </div>
  );
}
