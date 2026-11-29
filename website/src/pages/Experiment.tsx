import { useEffect } from "react";
import { Link, useParams } from "react-router-dom";
import { useData } from "../data";
import type { Experiment } from "../types";
import { comparablePair, famInfo, isRef, mainRun } from "../lib";
import { HBars } from "../components/charts/HBars";
import { Lines } from "../components/charts/Lines";
import { FamilyIcon } from "../components/FamilyIcon";
import { SeedsChip, VerdictChip, repoLink } from "../components/ui";
import { VideoGrid, videoSummary } from "../components/home/Sections";
import { Lineage, Metrics } from "../components/experiment/Parts";

const THIS = "#1b64be", PARENT = "#84b9f3";

export default function ExperimentPage() {
  const { id = "" } = useParams();
  const { data, error } = useData();
  const e = data?.byId[id];
  useEffect(() => { document.title = e ? `${e.id}: ${e.title} · CMP4501 LunarLander` : "Experiment · CMP4501 LunarLander"; }, [e]);

  if (error) return <Hero title={error} />;
  if (!data) return <Hero title="Loading…" />;
  if (!e) return <Hero title={`Unknown experiment “${id}”`} />;

  const E = data.byId;
  const parent = e.parent ? E[e.parent] : null;
  const chain: Experiment[] = [];
  for (let cur: Experiment | null = e; cur; cur = cur.parent ? E[cur.parent] ?? null : null) chain.unshift(cur);
  const children = data.experiments.filter((x) => x.parent === e.id);
  const run = mainRun(e);
  const pair = parent ? comparablePair(e, parent) : null;
  const fam = famInfo(e.family);
  const R = E["R"], H = E["H"];
  const retOf = (x?: Experiment) => x?.metrics?.mean_return?.mean;
  const refs = [
    ...(retOf(H) !== undefined ? [{ name: "Heuristic", y: retOf(H)!, color: "#3b4049" }] : []),
    ...(retOf(R) !== undefined ? [{ name: "Random", y: retOf(R)!, color: "#8a8f98" }] : []),
  ];

  let notice = "";
  if (parent && pair) {
    if (pair.same && pair.child.results !== run?.results)
      notice = `The change vs. ${parent.id} compares the ${pair.child.n_seeds}-seed run of ${e.id} (${pair.child.results}) with ${parent.id} (${pair.parent.results}), so both sides have the same number of seeds. The big numbers show the ${run?.n_seeds}-seed run.`;
    else if (pair.same && pair.parent.results !== parent.results)
      notice = `The change vs. ${parent.id} uses the ${pair.parent.n_seeds}-seed run of ${parent.id} (${pair.parent.results}), so both sides have ${pair.parent.n_seeds} seeds.`;
    else if (!pair.same)
      notice = `${e.id} has ${pair.child.n_seeds} seeds and ${parent.id} has ${pair.parent.n_seeds}: the change vs. parent is only indicative.`;
  }

  const ps = e.per_seed_return || {};
  const seeds = Object.keys(ps).map(Number).sort((a, b) => a - b);
  const closest = run ? Object.keys(ps).sort((a, b) => Math.abs(ps[a] - run.metrics.mean_return!.mean) - Math.abs(ps[b] - run.metrics.mean_return!.mean))[0] : undefined;
  const cfg = repoLink(e.config);

  return (
    <>
      <header className="exp-hero">
        <div className="wrap">
          <div className="crumbs"><Link to={{ pathname: "/", hash: "leaderboard" }}>Leaderboard</Link> / {fam.label} / {e.id}</div>
          <h1><span className="h1-id">{e.id}</span> – {e.title}</h1>
          <div className="meta">
            <span className="fam"><FamilyIcon family={e.family} size={14} />{fam.label}</span>
            <SeedsChip n={e.n_seeds ?? e.seeds} />
            <VerdictChip v={e.verdict} />
            {e.finding && <span>supports <Link to={{ pathname: "/", hash: e.finding }} style={{ color: "#fff" }}>{e.finding}</Link></span>}
          </div>
        </div>
      </header>

      <section className="block">
        <div className="wrap">
          <div className="story">
            {([["What changed", e.changed], ["Why we tried it", e.why], ["What happened", e.outcome]] as const).map(([h, t]) => (
              <div className="card" key={h}><h4>{h}</h4><p>{t || "–"}</p></div>
            ))}
          </div>
          <Lineage e={e} chain={chain} children={children} />
        </div>
      </section>

      {!run ? (
        <section className="block alt"><div className="wrap">
          <div className="notice">This is an analysis of already-trained agents{parent && ` (${parent.id})`}, not a separate training run, so it has no row in the leaderboard. The full numbers are in the report and in EXPERIMENTS.md.</div>
        </div></section>
      ) : (
        <>
          <section className="block alt">
            <div className="wrap">
              <div className="section-head"><div><span className="kicker">Final evaluation</span><h2>Metrics</h2></div></div>
              <p className="lead small">{data.evaluation}</p>
              {notice && <div className="notice">{notice}</div>}
              <Metrics data={data} e={e} run={run} pair={pair} parent={parent} />
            </div>
          </section>

          <section className="block">
            <div className="wrap">
              <div className="section-head"><div><span className="kicker">Training</span><h2>Learning curves</h2></div></div>
              <div className="grid-2">
                <div className="chart-card">
                  <h3>Training return</h3>
                  <div className="sub">Original reward with ε-greedy exploration, 100-episode moving average, mean ± std over seeds</div>
                  {e.curve ? (
                    <Lines xTitle="Training episode" yTitle="Return (100-ep. MA)" refs={refs} series={[
                      ...(parent?.curve ? [{ name: `${parent.id} (parent, ${parent.curve.n_seeds} seeds)`, short: parent.id, color: PARENT, dash: true,
                        x: parent.curve.episode, y: parent.curve.mean, std: parent.curve.std }] : []),
                      { name: `${e.id} (${e.curve.n_seeds} seeds)`, short: e.id, color: THIS, x: e.curve.episode, y: e.curve.mean, std: e.curve.std },
                    ]} />
                  ) : <p className="muted small">This agent does not learn, so there is no training curve. Its evaluation return is {retOf(e)?.toFixed(1)}.</p>}
                </div>
                <div className="chart-card">
                  <h3>Greedy evaluation during training</h3>
                  <div className="sub">Every 500 episodes, no exploration, mean ± std over seeds</div>
                  {e.eval_curve ? (
                    <Lines xTitle="Training episode" yTitle="Greedy return" refs={refs} series={[
                      ...(parent?.eval_curve ? [{ name: `${parent.id} (parent)`, short: parent.id, color: PARENT, dash: true,
                        x: parent.eval_curve.episode, y: parent.eval_curve.mean_return.mean, std: parent.eval_curve.mean_return.std }] : []),
                      { name: e.id, short: e.id, color: THIS, x: e.eval_curve.episode, y: e.eval_curve.mean_return.mean, std: e.eval_curve.mean_return.std },
                    ]} />
                  ) : <p className="muted small">No periodic evaluation for this agent.</p>}
                </div>
              </div>
            </div>
          </section>

          <section className="block alt">
            <div className="wrap">
              <div className="section-head"><div><span className="kicker">Videos</span><h2>Recorded episodes</h2></div></div>
              {e.videos && e.videos.length ? (
                <>
                  <p className="lead small">
                    {e.video_seed && (isRef(e) ? `Seed ${e.video_seed.seed}. ` : e.video_seed.closest_to_mean
                      ? `Seed ${e.video_seed.seed} (return ${e.video_seed.seed_return.toFixed(1)}): the seed closest to the mean (${e.video_seed.mean_return.toFixed(1)}), not the best one. `
                      : `Seed ${e.video_seed.seed} (return ${e.video_seed.seed_return.toFixed(1)}, rank ${e.video_seed.rank} of ${e.video_seed.n_seeds}). `)}
                    Greedy policy on the first {e.videos.length} fixed evaluation start states, in order, none removed. In these episodes: {videoSummary(e)}.
                  </p>
                  <VideoGrid e={e} />
                </>
              ) : (
                <p className="lead small">No videos recorded for this experiment yet.
                  {closest !== undefined && <> To record the seed closest to the mean (seed {closest}):<br />
                    <code>python scripts/record_videos.py results/{e.results}/seed_{closest} --episodes 15</code><br />
                    then re-run <code>python scripts/build_leaderboard.py</code>.</>}
                </p>
              )}
            </div>
          </section>

          <section className="block">
            <div className="wrap">
              <div className="section-head"><div><span className="kicker">Reproduce</span><h2>Details</h2></div></div>
              <div className="grid-2">
                <div className="card">
                  <dl className="kv">
                    <dt>Results folder</dt><dd><code>results/{e.results}/</code></dd>
                    <dt>Config</dt><dd>{cfg ? <a href={cfg}><code>{e.config}</code></a> : <code>{e.config}</code>}</dd>
                    <dt>Seeds</dt><dd>{run.n_seeds}{e.five_seed_run && e.five_seed_run.results !== e.results && <> (also a {e.five_seed_run.n_seeds}-seed run: <code>{e.five_seed_run.results}</code>)</>}</dd>
                    {e.train_episodes ? <><dt>Training episodes</dt><dd>{e.train_episodes.toLocaleString("en-US")} per seed</dd></> : null}
                    {e.finding && <><dt>Finding</dt><dd><Link to={{ pathname: "/", hash: e.finding }}>{e.finding}</Link></dd></>}
                  </dl>
                </div>
                <div className="chart-card">
                  <h3>Return per seed</h3>
                  <div className="sub">Final greedy return of each seed (the spread behind the ± std)</div>
                  {seeds.length ? (
                    <HBars labelW={130} xTitle="Greedy return (100 episodes)" rows={seeds.map((s) => ({
                      key: String(s), label: `seed ${s}`, sub: s === e.video_seed?.seed ? "videos from this seed" : "",
                      mean: ps[s], color: fam.color,
                    }))} />
                  ) : <p className="muted small">No per-seed summaries.</p>}
                </div>
              </div>
            </div>
          </section>
        </>
      )}
    </>
  );
}

function Hero({ title }: { title: string }) {
  return (
    <header className="exp-hero">
      <div className="wrap">
        <div className="crumbs"><Link to={{ pathname: "/", hash: "leaderboard" }}>Leaderboard</Link></div>
        <h1>{title}</h1>
      </div>
    </header>
  );
}
