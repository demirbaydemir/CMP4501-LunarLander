// Small helpers shared by the SVG charts.

export function ticks(min: number, max: number, count = 5) {
  if (min === max) { min -= 1; max += 1; }
  const raw = (max - min) / count;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
  const lo = Math.floor(min / step + 1e-9) * step, hi = Math.ceil(max / step - 1e-9) * step;
  const out: number[] = [];
  for (let v = lo; v <= hi + step / 2; v += step) out.push(+v.toFixed(10));
  return { ticks: out, lo, hi };
}

export const scale = (d0: number, d1: number, r0: number, r1: number) => (v: number) =>
  r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

/** Bar with a rounded far end and a square end on the baseline. */
export function hBarPath(x0: number, x1: number, y: number, h: number, r: number) {
  const len = Math.abs(x1 - x0);
  if (len < 0.5) return "";
  r = Math.min(r, len / 2, h / 2);
  const s = x1 >= x0 ? 1 : -1;
  return `M${x0},${y}H${x1 - s * r}Q${x1},${y} ${x1},${y + r}V${y + h - r}Q${x1},${y + h} ${x1 - s * r},${y + h}H${x0}Z`;
}
export function vBarPath(x: number, w: number, y0: number, y1: number, r: number) {
  const len = Math.abs(y1 - y0);
  if (len < 0.5) return "";
  r = Math.min(r, len / 2, w / 2);
  const s = y1 <= y0 ? 1 : -1; // bar grows up (s=1) or down (s=-1)
  return `M${x},${y0}V${y1 + s * r}Q${x},${y1} ${x + r},${y1}H${x + w - r}Q${x + w},${y1} ${x + w},${y1 + s * r}V${y0}Z`;
}

export const truncate = (s: string, max: number) => (s.length > max ? s.slice(0, max - 1) + "…" : s);

export function Hatch({ id, color = "#fff", opacity = 0.55 }: { id: string; color?: string; opacity?: number }) {
  return (
    <pattern id={id} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="2.2" height="6" fill={color} opacity={opacity} />
    </pattern>
  );
}

export interface LegendItem { label: string; color: string; kind?: "line" | "dash" | "hatch" | "" }
export function Legend({ items }: { items: LegendItem[] }) {
  return (
    <div className="legend">
      {items.map((it) => (
        <span key={it.label}>
          <span className={`sw ${it.kind || ""}`} style={{ background: it.color, borderColor: it.color }} />
          {it.label}
        </span>
      ))}
    </div>
  );
}
