import { createContext, useCallback, useContext, useLayoutEffect, useRef, useState, type ReactNode, type MouseEvent } from "react";

type Show = (content: ReactNode, e: MouseEvent | globalThis.MouseEvent) => void;
const Ctx = createContext<{ show: Show; hide: () => void }>({ show: () => {}, hide: () => {} });

export function TooltipProvider({ children }: { children: ReactNode }) {
  const [tip, setTip] = useState<{ content: ReactNode; x: number; y: number } | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ left: 0, top: 0 });
  const show = useCallback<Show>((content, e) => setTip({ content, x: e.clientX, y: e.clientY }), []);
  const hide = useCallback(() => setTip(null), []);
  useLayoutEffect(() => {
    if (!tip || !ref.current) return;
    const pad = 14, w = ref.current.offsetWidth, h = ref.current.offsetHeight;
    let left = tip.x + pad, top = tip.y + pad;
    if (left + w > window.innerWidth - 8) left = tip.x - w - pad;
    if (top + h > window.innerHeight - 8) top = tip.y - h - pad;
    setPos({ left, top });
  }, [tip]);
  return (
    <Ctx.Provider value={{ show, hide }}>
      {children}
      <div id="tooltip" ref={ref} className={tip ? "on" : ""} style={pos}>{tip?.content}</div>
    </Ctx.Provider>
  );
}
export const useTooltip = () => useContext(Ctx);

/** Tooltip rows: a title and label/value pairs. */
export function TipBody({ title, rows }: { title: ReactNode; rows: [ReactNode, ReactNode, string?][] }) {
  return (
    <>
      <div className="t">{title}</div>
      {rows.map(([k, v, color], i) => (
        <div className="r" key={i}>
          <span>{color && <i className="sw" style={{ background: color }} />}{k}</span>
          <span>{v}</span>
        </div>
      ))}
    </>
  );
}
