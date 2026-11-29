# Project website (React + TypeScript + Vite)

```
website/
  src/                  the app (pages/, components/, charts in components/charts/)
  src/site.config.ts    title, team names, links to report and repo (edit by hand)
  public/data/          generated: leaderboard.json (do not edit by hand)
  public/media/         generated: copies of videos/ (videos/ itself is git-ignored)
```

Every number on the site comes from `public/data/leaderboard.json`, which
`scripts/build_leaderboard.py` builds from `experiments.yaml` and `results/*/summary.json`.

## Update the data (from the project root)

```bash
python scripts/build_leaderboard.py
```

Run it after any new experiment or new videos. New `experiments.yaml` entries with
`family: dqn` appear in the leaderboard and the index chart automatically.

## Run locally (from website/)

Needs Node.js 20.19+ (or 22.12+).

```bash
npm install        # first time only
npm run dev        # http://localhost:5173, reloads on every change
npm run build      # production build into dist/ (what GitHub Pages serves)
```

## Publish on GitHub Pages

The workflow `.github/workflows/deploy-site.yml` builds and publishes the site on every push to
`main` that changes `website/`. One-time setup: repository Settings → Pages → Source:
**GitHub Actions**. The site appears at `https://<user>.github.io/<repo>/`.
Commit `website/public/data/` and `website/public/media/` (they are generated locally).
