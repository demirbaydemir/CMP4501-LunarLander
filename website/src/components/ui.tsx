import type { ReactNode } from "react";
import { useData } from "../data";
import type { AnyKey } from "../types";
import { VERDICTS, famInfo, fmt, mainRun, outcomeOf, runWithSeeds, val } from "../lib";
import { SITE } from "../site.config";
import { FamilyIcon } from "./FamilyIcon";

/**
 * A number from the data, e.g. <V id="A9" k="mean_return" pm /> -> "147.5 ± 25.1".
 * seeds={5} picks the 5-seed run of an experiment that also has a 10-seed run.
 */
export function V({ id, k, pm, std, seeds }: { id: string; k: AnyKey; pm?: boolean; std?: boolean; seeds?: number }) {
  const { data } = useData();
  const e = data?.byId[id];
  if (!e) return <span>?</span>;
  const run = seeds ? runWithSeeds(e, seeds) : mainRun(e);
  const v = val(run, k);
  if (!v) return <span>–</span>;
  const text = std ? fmt(k, v.std) : fmt(k, v.mean) + (pm ? ` ± ${fmt(k, v.std)}` : "");
  return <span title={`${id}${seeds ? ` (${seeds} seeds)` : ""}, from summary.json`}>{text}</span>;
}

export function FamChip({ family }: { family: string }) {
  return <span className="fam"><FamilyIcon family={family} size={14} />{famInfo(family).label}</span>;
}
export function VerdictChip({ v }: { v: string }) {
  const d = VERDICTS[v] || { label: v, icon: "", cls: "" };
  return <span className={`verdict ${d.cls}`}>{d.icon} {d.label}</span>;
}
export function SeedsChip({ n }: { n?: number }) {
  if (!n) return <span className="muted">–</span>;
  return <span className={`seeds ${n < 10 ? "five" : ""}`} title={`${n} seeds`}>{n} seeds</span>;
}
export function OutcomeChip({ name }: { name: string }) {
  const o = outcomeOf(name);
  return <span className="oc"><i style={{ background: o?.color ?? "var(--muted)" }} />{o?.label ?? name}</span>;
}

const ICONS: Record<string, ReactNode> = {
  report: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><path d="M14 2v6h6" /></svg>,
  code: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="m16 18 6-6-6-6M8 6l-6 6 6 6" /></svg>,
  board: <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M3 3v18h18" /><path d="M7 15v3M12 10v8M17 6v12" /></svg>,
};
export function LinkButtons() {
  const items: [keyof typeof SITE.links, string][] = [["report", "Report (PDF)"], ["code", "Code"]];
  return (
    <div className="btns">
      {items.map(([k, label]) => SITE.links[k]
        ? <a key={k} className="btn" href={SITE.links[k]!}>{ICONS[k]}{label}</a>
        : <span key={k} className="btn disabled" title="coming soon">{ICONS[k]}{label} · soon</span>)}
      <a className="btn" href="#leaderboard">{ICONS.board}Leaderboard</a>
    </div>
  );
}

export function SectionHead({ kicker, title, right }: { kicker: string; title: string; right?: ReactNode }) {
  return (
    <div className="section-head">
      <div><span className="kicker">{kicker}</span><h2>{title}</h2></div>
      {right}
    </div>
  );
}

export const repoLink = (path?: string) => (SITE.repoBlob && path ? SITE.repoBlob.replace(/\/?$/, "/") + path : null);
