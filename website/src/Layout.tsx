import { useEffect } from "react";
import { Link, Outlet, useLocation } from "react-router-dom";
import { useData } from "./data";

const NAV: [string, string][] = [
  ["abstract", "Abstract"], ["leaderboard", "Leaderboard"], ["top-model", "#1 model"], ["results", "Results"],
  ["effects", "Effects"], ["touchdown", "Touchdown"], ["story", "Experiments"], ["findings", "Findings"], ["method", "Method"], ["videos", "Videos"],
];

export default function Layout() {
  const { pathname, hash } = useLocation();
  const { data } = useData();
  // scroll to #section after navigation (and once the data has rendered), or to the top
  useEffect(() => {
    if (hash) {
      const el = document.getElementById(decodeURIComponent(hash.slice(1)));
      if (el) { el.scrollIntoView(); return; }
    }
    window.scrollTo(0, 0);
  }, [pathname, hash, !!data]);

  return (
    <>
      <nav className="nav">
        <div className="wrap">
          <Link className="brand" to="/">LunarLander <span>· CMP4501</span></Link>
          <div className="links">
            {NAV.map(([id, label]) => <Link key={id} to={{ pathname: "/", hash: id }}>{label}</Link>)}
          </div>
        </div>
      </nav>
      <Outlet />
      <footer>
        <div className="wrap">
          <p>CMP4501 Introduction to AI and Expert Systems · Fall 2026 · Bahçeşehir University.</p>
        </div>
      </footer>
    </>
  );
}
