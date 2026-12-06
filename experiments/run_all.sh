#!/usr/bin/env bash
# Reproduce all benchmark results, figures, and tables across Thunderhill, Sonoma, and Laguna Seca.
# Run from anywhere:  bash experiments/run_all.sh
set -e
cd "$(dirname "$0")/.."

python3 experiments/run_mc.py          # Thunderhill dev run: nominal (100 seeds) + 10 ablations -> results/thunderhill_dev/
python3 experiments/make_figs.py       # Thunderhill dev figures -> figs/
python3 experiments/make_tables.py     # LaTeX tables + macros -> results/tables/, summary -> results/thunderhill_dev/
python3 experiments/run_full.py        # Full 20-run Thunderhill benchmark (~15 min) -> results/thunderhill_full/
python3 experiments/sonoma.py          # Sonoma GPS-only evaluation (~5 min) -> results/sonoma/, figs/fig_sonoma_*.png
python3 experiments/make_figs_full.py  # Full Thunderhill + Sonoma figures, tables & summaries
python3 experiments/laguna_seca.py     # Laguna Seca GNSS+IMU & two-phone evaluation -> results/laguna_seca/, figs/fig_laguna_*.png

echo "Done. Results in results/, figures in figs/."
