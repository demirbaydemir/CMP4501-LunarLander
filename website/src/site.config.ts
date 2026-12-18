// Site settings you edit by hand. No results here: every number comes from
// public/data/leaderboard.json (built by scripts/build_leaderboard.py).
export const SITE = {
  title: "Teaching a Lunar Lander to Land",
  tagline:
    "Tabular Q-learning and DQN on Gymnasium LunarLander-v3: what made the difference, measured over many seeds.",
  course: "CMP4501 Introduction to AI and Expert Systems · Fall 2026",
  authors: ["Demir Baydemir", "Efe Can Samsa", "Mehmet Pektaş"],
  affiliation: "Bahçeşehir University, Computer Engineering",
  // Links: set a URL when ready; null shows a greyed-out "soon" button.
  links: {
    report: "https://github.com/demirbaydemir/CMP4501-LunarLander#readme" as string | null, // the report is the repository README
    code: "https://github.com/demirbaydemir/CMP4501-LunarLander" as string | null,
  },
  // Base URL for links to files in the repository (configs), e.g.
  // "https://github.com/<user>/<repo>/blob/main/"
  repoBlob: "https://github.com/demirbaydemir/CMP4501-LunarLander/blob/main/" as string | null,
};
