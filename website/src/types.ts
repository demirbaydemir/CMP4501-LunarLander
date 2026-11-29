// Shape of public/data/leaderboard.json (written by scripts/build_leaderboard.py).

export type Family = "baseline" | "q_learning" | "dqn" | string;
export type Verdict = "better" | "worse" | "no effect" | "mixed" | "reference" | string;

export interface Stat {
  mean: number;
  std: number;
  n?: number;
}

export interface Threshold {
  mean: number | null;
  std: number | null;
  reached: number;
  n_seeds: number;
}

export type MetricKey =
  | "mean_return"
  | "success_rate"
  | "rate_landed_on_pad"
  | "rate_landed_off_pad"
  | "rate_crash"
  | "rate_out_of_bounds"
  | "rate_timeout"
  | "mean_length";

/** Metric keys plus derived ones (sample efficiency, coverage). */
export type AnyKey = MetricKey | "eff0" | "eff100" | "coverage";

/** Final greedy metrics of one seed. */
export type SeedMetrics = Partial<Record<"mean_return" | "success_rate" | "rate_landed_on_pad" | "rate_crash" | "rate_timeout", number>>;

export interface Run {
  results: string;
  n_seeds: number;
  metrics: Partial<Record<MetricKey, Stat>>;
  /** learning speed in environment steps, keyed by threshold ("0", "100", "200") */
  sample_efficiency?: Record<string, Threshold>;
  coverage?: Stat;
  per_seed?: Record<string, SeedMetrics>;
}

/** Moving-average training return against cumulative environment steps (log-spaced grid). */
export interface StepCurve {
  steps: number[];
  mean: number[];
  std: number[];
  n_seeds: number;
  window: number;
}

/** State one step before the first ground contact, one point per evaluation episode. */
export interface TouchdownPoint { seed: number; outcome: string; vy: number; vx: number; angle: number; x: number }
export interface TouchdownGroup {
  n: number; vy_mean: number; vy_p10: number; vy_p90: number; abs_vx_mean: number;
  abs_angle_mean: number; abs_angle_p90: number; abs_x_mean: number; share_over_pad: number;
}
export interface TouchdownRun {
  crash: TouchdownGroup | null;
  landed: TouchdownGroup | null;
  n_episodes: number;
  points?: TouchdownPoint[];
}

export interface Curve {
  episode: number[];
  mean: number[];
  std: number[];
  n_seeds: number;
  window: number;
}

export interface EvalCurve {
  episode: number[];
  n_seeds: number;
  mean_return: { mean: number[]; std: number[] };
  rate_landed_on_pad: { mean: number[]; std: number[] };
  rate_crash: { mean: number[]; std: number[] };
}

export interface Video {
  file: string;
  seed: number;
  checkpoint: string;
  episode: number;
  outcome: string;
  return: number;
}

export interface VideoSeed {
  seed: number;
  seed_return: number;
  mean_return: number;
  closest_to_mean: boolean;
  closest_seed: number;
  rank: number;
  n_seeds: number;
}

export interface Experiment {
  id: string;
  title: string;
  family: Family;
  results: string | null;
  seeds: number;
  parent: string | null;
  changed: string;
  why: string;
  outcome: string;
  verdict: Verdict;
  finding: string | null;
  // present only when the experiment has its own results folder
  n_seeds?: number;
  metrics?: Partial<Record<MetricKey, Stat>>;
  sample_efficiency?: Record<string, Threshold>;
  /** the same thresholds counted in training episodes (older numbers) */
  episode_efficiency?: Record<string, Threshold>;
  train_episodes?: number;
  coverage?: Stat;
  n_states?: number;
  wall_time_s?: Stat;
  curve?: Curve | null;
  curve_steps?: StepCurve | null;
  per_seed?: Record<string, SeedMetrics>;
  eval_curve?: EvalCurve | null;
  config?: string;
  videos?: Video[];
  per_seed_return?: Record<string, number>;
  video_seed?: VideoSeed | null;
  five_seed_run?: Run;
}

export interface LeaderboardData {
  generated: string;
  evaluation: string;
  experiments: Experiment[];
  /** keyed by results folder, e.g. analyses.touchdown["dqn_final_10s"] */
  analyses?: { touchdown?: Record<string, TouchdownRun> };
  byId: Record<string, Experiment>;
}
