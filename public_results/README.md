# Public / Shared Results

This folder is the **tracked, shareable** copy of selected results.

## How it works

- The scripts (`src/run_experiments.py`, `src/plot_results.py`) write to the
  gitignored local folders:
  - `results/`  → run metrics (`.json`), trained models (`.pt`), and summaries
  - `figures/`  → generated figures (`.pdf` / `.png`)
- Those local folders are **not** committed to git (see `.gitignore`).

When you want to share something, **copy it here** and commit it:

```bash
cp -r results/* public_results/results/
cp -r figures/* public_results/figures/
```

Everything under `public_results/` is re-included in `.gitignore`, so it will
be tracked by git and can be pushed/shared. You control exactly what gets
shared by choosing what to copy into this folder.
