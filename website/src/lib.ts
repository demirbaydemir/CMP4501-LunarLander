import type { AnyKey, Experiment, Run, Stat } from "./types";

/** Prefix a path inside public/ with the site's base URL (needed on GitHub Pages). */
export const asset = (p: string) => import.meta.env.BASE_URL + p.replace(/^\//, "");

export const FAMILIES: Record<string, { label: string; color: string; short: string }> = {
  q_learning: { label: "Q-learning", color: "var(--fam-q)", short: "Tabular" },
  dqn: { label: "DQN", color: "var(--fam-dqn)", short: "Deep" },
  baseline: { label: "Reference", color: "var(--fam-ref)", short: "Ref" },
};
/** Order of the method families in legends and filters. DQN is listed before it exists. */
export const FAMILY_ORDER = ["q_learning", "dqn", "baseline"];
export const famInfo = (f: string) => FAMILIES[f] || { label: f, color: "var(--muted)", short: f };

export const OUTCOMES = [
  { key: "rate_landed_on_pad", name: "landed_on_pad", label: "Landed on pad", color: "var(--out-pad)", dark: false },
  { key: "rate_landed_off_pad", name: "landed_off_pad", label: "Landed off pad", color: "var(--out-offpad)", dark: true },
  { key: "rate_timeout", name: "timeout", label: "Timeout (hovering)", color: "var(--out-timeout)", dark: true },
  { key: "rate_out_of_bounds", name: "out_of_bounds", label: "Out of bounds", color: "var(--out-oob)", dark: false },
  { key: "rate_crash", name: "crash", label: "Crash", color: "var(--out-crash)", dark: false },
] as const;
export const outcomeOf = (name: string) => OUTCOMES.find((o) => o.name === name);

export const VERDICTS: Record<string, { label: string; icon: string; cls: string }> = {
  better: { label: "Better", icon: "▲", cls: "better" },
  worse: { label: "Worse", icon: "▼", cls: "worse" },
  "no effect": { label: "No effect", icon: "●", cls: "noeffect" },
  mixed: { label: "Mixed", icon: "≈", cls: "mixed" },
  reference: { label: "Reference", icon: "◆", cls: "reference" },
};

export const METRIC_LABELS: Record<AnyKey, string> = {
  mean_return: "Return",
  success_rate: "Success",
  rate_landed_on_pad: "On pad",
  rate_landed_off_pad: "Off pad",
  rate_crash: "Crash",
  rate_out_of_bounds: "Out of bounds",
  rate_timeout: "Timeout",
  mean_length: "Ep. length",
  eff0: "Steps to MA ≥ 0",
  eff100: "Steps to MA ≥ 100",
  coverage: "States visited",
};
export const RATE_KEYS = new Set<AnyKey>(["success_rate", "rate_landed_on_pad", "rate_landed_off_pad",
  "rate_crash", "rate_out_of_bounds", "rate_timeout", "coverage"]);
export const LOWER_BETTER = new Set<AnyKey>(["rate_landed_off_pad", "rate_crash", "rate_out_of_bounds",
  "rate_timeout", "eff0", "eff100"]);

/** 1234 -> "1.2k", 2011770 -> "2.0M" (environment-step counts). */
export function compact(v: number): string {
  const a = Math.abs(v);
  if (a >= 1e6) return `${(v / 1e6).toFixed(a >= 1e7 ? 0 : 1)}M`;
  if (a >= 1e3) return `${(v / 1e3).toFixed(a >= 1e5 ? 0 : 1).replace(/\.0$/, "")}k`;
  return `${Math.round(v)}`;
}

export function fmt(key: AnyKey, v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (RATE_KEYS.has(key)) return (v * 100).toFixed(digits) + "%";
  if (key === "eff0" || key === "eff100") return compact(v);
  if (key === "mean_length") return Math.round(v).toString();
  return v.toFixed(digits);
}
/** Signed difference in the metric's own unit (percentage points for rates). */
export function fmtDelta(key: AnyKey, d: number): string {
  const sign = d > 0 ? "+" : d < 0 ? "−" : "±";
  const a = Math.abs(d);
  if (RATE_KEYS.has(key)) return `${sign}${(a * 100).toFixed(1)} pp`;
  if (key === "eff0" || key === "eff100") return `${sign}${compact(a)}`;
  return `${sign}${a.toFixed(1)}`;
}
/** Axis tick label for a metric. */
export const tickFmt = (key: AnyKey) => (v: number) =>
  RATE_KEYS.has(key) ? `${Math.round(v * 100)}%` : key.startsWith("eff") ? compact(v) : `${v}`;

// ---------- runs ----------
// A "run" is one results folder. Some experiments have two (5-seed ablation + 10-seed final).

export function mainRun(e: Experiment): Run | null {
  if (!e.metrics || !e.results) return null;
  return { results: e.results, n_seeds: e.n_seeds ?? 0, metrics: e.metrics,
    sample_efficiency: e.sample_efficiency, coverage: e.coverage, per_seed: e.per_seed };
}
export function runs(e: Experiment): Run[] {
  const out: Run[] = [];
  const m = mainRun(e);
  if (m) out.push(m);
  if (e.five_seed_run && e.five_seed_run.results !== e.results) out.push(e.five_seed_run);
  return out;
}
export const runWithSeeds = (e: Experiment, n: number) => runs(e).find((r) => r.n_seeds === n) || null;

export interface Val extends Stat { reached?: number }
export function val(run: Run | null, key: AnyKey): Val | null {
  if (!run) return null;
  if (key === "eff0" || key === "eff100") {
    const t = run.sample_efficiency?.[key.slice(3)];
    if (!t || t.mean === null || t.std === null) return null;
    return { mean: t.mean, std: t.std, reached: t.reached, n: t.n_seeds };
  }
  if (key === "coverage") return run.coverage ? { ...run.coverage } : null;
  const m = run.metrics[key];
  return m ? { ...m } : null;
}
export const valOf = (e: Experiment, key: AnyKey) => val(mainRun(e), key);

/** Child and parent runs with the same number of seeds (preferring the main runs). */
export function comparablePair(child: Experiment, parent: Experiment) {
  const cr = runs(child), pr = runs(parent);
  for (const c of cr) for (const p of pr) if (c.n_seeds === p.n_seeds) return { child: c, parent: p, same: true };
  if (cr.length && pr.length) return { child: cr[0], parent: pr[0], same: false };
  return null;
}

export const isRef = (e: Experiment) => e.family === "baseline";
export const expPath = (id: string) => `/experiments/${encodeURIComponent(id)}`;

// ---------- leaderboard indexes (the tabs of the big bar chart) ----------
export interface IndexDef {
  key: AnyKey;
  tab: string;
  title: string;
  subtitle: string;
}
export const INDEXES: IndexDef[] = [
  { key: "rate_landed_on_pad", tab: "Pad Landing Index", title: "Pad Landing Index",
    subtitle: "Share of the 100 fixed evaluation episodes in which the lander comes to rest on the pad (greedy policy, mean over seeds) · Higher is better" },
  { key: "mean_return", tab: "Return", title: "Return",
    subtitle: "Mean episode return with the original environment reward over the 100 evaluation episodes, mean over seeds · Higher is better" },
  { key: "success_rate", tab: "Success", title: "Success rate",
    subtitle: "Share of evaluation episodes with return ≥ 200, the environment's “solved” level · Higher is better" },
  { key: "rate_crash", tab: "Crash rate", title: "Crash rate",
    subtitle: "Share of evaluation episodes that end in a crash · Lower is better" },
  { key: "eff100", tab: "Learning speed", title: "Steps to learn",
    subtitle: "Environment steps (frames of experience) until the 100-episode moving average of the training return reaches 100 · Counted in steps, not episodes, so tabular and DQN are comparable · Lower is better" },
];
