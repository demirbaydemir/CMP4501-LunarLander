import { useState } from "react";
import { useTooltip, TipBody } from "../../tooltip";
import { useWidth } from "../../useWidth";
import { scale, ticks } from "./util";

export interface CloudPt { x: number; y: number; color: string; tip: [string, string][]; title: string }
export interface CloudMean { x: number; y: number; color: string; label: string }

/** Dense point cloud (hundreds of episodes) with nearest-point hover and labelled group means. */
export function Cloud({ pts, means = [], xDomain, yDomain, xTitle, yTitle, height = 300, xFmt, yFmt }: {
  pts: CloudPt[]; means?: CloudMean[]; xDomain: [number, number]; yDomain: [number, number];
  xTitle?: string; yTitle?: string; height?: number; xFmt?: (v: number) => string; yFmt?: (v: number) => string;
}) {
  const [ref, W0] = useWidth<HTMLDivElement>();
  const { show, hide } = useTooltip();
  const [hi, setHi] = useState<number | null>(null);
  const W = Math.max(W0, 260), H = height;
  const m = { l: 46, r: 12, t: 10, b: 42 };
  const tx = ticks(xDomain[0], xDomain[1], W < 420 ? 4 : 6), ty = ticks(yDomain[0], yDomain[1], 5);
  const x = scale(tx.lo, tx.hi, m.l, W - m.r), y = scale(ty.lo, ty.hi, H - m.b, m.t);
  const cx = (v: number) => Math.max(m.l, Math.min(W - m.r, x(v))), cy = (v: number) => Math.max(m.t, Math.min(H - m.b, y(v)));
  const fx = xFmt || String, fy = yFmt || String;

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const r = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    let best = -1, bd = 64;
    pts.forEach((p, i) => { const d = (cx(p.x) - px) ** 2 + (cy(p.y) - py) ** 2; if (d < bd) { bd = d; best = i; } });
    if (best < 0) { setHi(null); hide(); return; }
    setHi(best);
    show(<TipBody title={pts[best].title} rows={pts[best].tip} />, e);
  };

  return (
    <div ref={ref}>
      <div className="chart">
        <svg width={W} height={H}>
          <g className="grid">
            {ty.ticks.map((v) => <g key={"y" + v}><line x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} /><text x={m.l - 7} y={y(v) + 4} textAnchor="end">{fy(v)}</text></g>)}
            {tx.ticks.map((v) => <g key={"x" + v}><line x1={x(v)} x2={x(v)} y1={m.t} y2={H - m.b} /><text x={x(v)} y={H - m.b + 16} textAnchor="middle">{fx(v)}</text></g>)}
          </g>
          <line className="zero" x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} />
          {xTitle && <text className="axis-title" x={(m.l + W - m.r) / 2} y={H - 5} textAnchor="middle">{xTitle}</text>}
          {yTitle && <text className="axis-title" transform={`translate(12 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle">{yTitle}</text>}
          {pts.map((p, i) => <circle key={i} cx={cx(p.x)} cy={cy(p.y)} r={2.6} style={{ fill: p.color }} opacity={0.42} />)}
          {hi !== null && <circle cx={cx(pts[hi].x)} cy={cy(pts[hi].y)} r={5} style={{ fill: pts[hi].color }} stroke="#fff" strokeWidth={2} />}
          {means.map((mn) => (
            <g key={mn.label} pointerEvents="none">
              <circle cx={cx(mn.x)} cy={cy(mn.y)} r={7.5} style={{ fill: mn.color }} stroke="#fff" strokeWidth={2.5} />
              <circle cx={cx(mn.x)} cy={cy(mn.y)} r={9.5} fill="none" stroke="var(--ink)" strokeWidth={1.2} />
              <text className="pt-label" x={cx(mn.x) + 13} y={cy(mn.y) + 4}>{mn.label}</text>
            </g>
          ))}
          <rect x={m.l} y={m.t} width={W - m.l - m.r} height={H - m.t - m.b} fill="transparent"
            onMouseMove={onMove} onMouseLeave={() => { setHi(null); hide(); }} />
        </svg>
      </div>
    </div>
  );
}
