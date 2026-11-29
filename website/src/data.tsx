import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import type { LeaderboardData } from "./types";
import { asset } from "./lib";

type State = { data: LeaderboardData | null; error: string | null };
const Ctx = createContext<State>({ data: null, error: null });

export function DataProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<State>({ data: null, error: null });
  useEffect(() => {
    fetch(asset("data/leaderboard.json"), { cache: "no-cache" })
      .then((r) => {
        if (!r.ok) throw new Error("data/leaderboard.json not found. Run: python scripts/build_leaderboard.py");
        return r.json();
      })
      .then((d) => {
        d.byId = Object.fromEntries(d.experiments.map((e: { id: string }) => [e.id, e]));
        setState({ data: d, error: null });
      })
      .catch((e) => setState({ data: null, error: String(e.message || e) }));
  }, []);
  return <Ctx.Provider value={state}>{children}</Ctx.Provider>;
}
export const useData = () => useContext(Ctx);
