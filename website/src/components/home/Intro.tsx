import type { LeaderboardData } from "../../types";
import { SITE } from "../../site.config";
import { LinkButtons, V } from "../ui";

export function Hero() {
  return (
    <header className="hero">
      <div className="wrap">
        <div className="course">{SITE.course}</div>
        <h1>{SITE.title}</h1>
        <p className="tagline">{SITE.tagline}</p>
        <div className="authors">{SITE.authors.map((a) => <span key={a}>{a}</span>)}</div>
        <div className="affil">{SITE.affiliation}</div>
        <LinkButtons />
      </div>
    </header>
  );
}

export function Abstract({ data }: { data: LeaderboardData }) {
  const E = data.byId;
  const ret = (id: string) => E[id]?.metrics?.mean_return?.mean;
  const [dq, a9, r, h] = [ret("DQN-H1"), ret("A9"), ret("R"), ret("H")];
  const gap = (v?: number) => v !== undefined && r !== undefined && h !== undefined ? Math.round(((v - r) / (h - r)) * 100) + "%" : "–";
  const s100 = (id: string) => E[id]?.sample_efficiency?.["100"]?.mean;
  const ratio = s100("A9") && s100("DQN-H1") ? Math.round(s100("A9")! / s100("DQN-H1")!) + "×" : "–";
  return (
    <section className="block" id="abstract">
      <div className="wrap">
        <div className="abstract">
          <h2>Abstract</h2>
          <p>
            In LunarLander-v3 an agent has to land a small spacecraft on a pad by firing one of four engines at every
            step, from a continuous 8-dimensional state. We compare two value-based methods and ask what limits each of
            them. Every agent is evaluated the same way: the greedy policy on the same 100 fixed start states, original
            reward, mean ± std over 5 or 10 seeds.
          </p>
          <p>
            <b>Tabular Q-learning</b> needs the state cut into bins. From a uniform discretization
            (return <V id="Q0" k="mean_return" pm />), moving only the bin edges raised the return to{" "}
            <V id="A8" k="mean_return" pm />, and a potential-based shaping term designed after watching the agent fly
            raised it to <b><V id="A9" k="mean_return" pm /></b>. Its remaining failures, landing next to the pad and
            hovering, trace back to the coarse hand-made state.
          </p>
          <p>
            A <b>Deep Q-Network</b> removes the bins. The baseline network already reaches{" "}
            <V id="DQN-0" k="mean_return" pm /> and almost never lands next to the pad. A touchdown analysis showed that it
            crashes by touching down too fast while nearly upright, unlike the tabular agent's tilted crashes; a slow-touchdown shaping term and a
            smaller learning rate give the final DQN <b><V id="DQN-H1" k="mean_return" pm /></b>, with{" "}
            <b><V id="DQN-H1" k="rate_landed_on_pad" /></b> of episodes landing on the pad and{" "}
            <b><V id="DQN-H1" k="rate_crash" /></b> crashes, from about {ratio} less experience than the tabular agent
            (random agent: <V id="R" k="mean_return" />; hand-written controller: <V id="H" k="mean_return" />).
          </p>
        </div>
        <div className="tiles">
          <div className="tile"><div className="k">Final return, DQN</div><div className="v"><V id="DQN-H1" k="mean_return" /></div>
            <div className="s">± <V id="DQN-H1" k="mean_return" std /> · tabular <V id="A9" k="mean_return" /></div></div>
          <div className="tile"><div className="k">Landed on pad</div><div className="v"><V id="DQN-H1" k="rate_landed_on_pad" /></div>
            <div className="s">tabular <V id="A9" k="rate_landed_on_pad" /></div></div>
          <div className="tile"><div className="k">Less experience to learn</div><div className="v">{ratio}</div>
            <div className="s"><V id="DQN-H1" k="eff100" /> vs <V id="A9" k="eff100" /> steps to MA ≥ 100</div></div>
          <div className="tile"><div className="k">Gap closed, random → heuristic</div><div className="v">{gap(dq)}</div>
            <div className="s">tabular {gap(a9)}</div></div>
        </div>
        <p className="footnote">Evaluation: {data.evaluation}</p>
      </div>
    </section>
  );
}
