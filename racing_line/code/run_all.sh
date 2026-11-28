#!/usr/bin/env bash
# Reproduce every number, table and figure in the report.
# Run from anywhere:  bash code/run_all.sh
set -e
cd "$(dirname "$0")"
python3 run_mc.py        # Monte Carlo on the development run: nominal (100 seeds) + 10 ablations -> ../results/
python3 make_figs.py     # figures -> ../figs/
python3 make_tables.py   # LaTeX tables + numbers.tex -> ../report/, summary -> ../results/RESULTS_SUMMARY.md
python3 run_full.py      # every run of the full PURL dataset (20 runs x 3 configs, ~15 min) -> ../results_full/
python3 sonoma.py        # Sonoma phone log, no ground truth (~5 min) -> ../results_sonoma/, ../figs/fig_sonoma_*.png
python3 make_figs_full.py  # figs/fig_full_*.png, report/tab_full.tex, tab_sonoma.tex, numbers_full.tex, summaries
cp ../figs/*.png ../report/figures/ 2>/dev/null || true
echo "Done. Results in results/, results_full/, results_sonoma/, figures in figs/, report sources in report/."
