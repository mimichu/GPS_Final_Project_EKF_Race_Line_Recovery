#!/usr/bin/env bash
# Reproduce every number, table and figure in the report.
# Run from anywhere:  bash code/run_all.sh
set -e
cd "$(dirname "$0")"
python3 run_mc.py        # Monte Carlo: nominal (100 seeds) + 10 ablations -> ../results/
python3 make_figs.py     # figures -> ../figs/
python3 make_tables.py   # LaTeX tables + numbers.tex -> ../report/, summary -> ../results/RESULTS_SUMMARY.md
cp ../figs/*.png ../report/figures/ 2>/dev/null || true
echo "Done. Results in results/, figures in figs/, report sources in report/."
