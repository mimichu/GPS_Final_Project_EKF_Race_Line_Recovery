# EKF Trajectory Denoising for Racing Line Recovery

AA272 (Stanford, Fall 2026) final project by William Zhang and Chuer Pan.

We degrade a 200 Hz RTK/INS trajectory of an automated VW Golf at Thunderhill Raceway to
consumer-grade GNSS (5 Hz, Gauss-Markov drift, 2-4 s outages in every corner above 0.8 g) and
compare three estimators written from scratch: (A) an 8-state GNSS/INS EKF, (B) a 15-state
dynamic bicycle-model EKF, and (C) B plus an extended RTS smoother. Results are scored in the
track-relative (s, e) frame: outage RMSE, apex offset and speed error, sector time error.
The study is repeated on all 20 runs of the dataset (tuned on one, tested on the other 19), and a
GNSS-only filter (K, with its smoother K+RTS) is applied to our own phone log from Sonoma Raceway,
which has no ground truth and is evaluated by withholding real fixes.

| Folder | Contents |
|---|---|
| `code/` | All source code, `run_all.sh`, and a README with details |
| `results/` | Development-run Monte Carlo summaries (`RESULTS_SUMMARY.md`, `summary_*.json`) |
| `results_full/` | Full-dataset results (`RESULTS_FULL_SUMMARY.md`, `summary_*.json`, `meta.json`) |
| `results_sonoma/` | Sonoma phone-log results (`RESULTS_SONOMA_SUMMARY.md`, `summary_sonoma.json`) |
| `figs/` | Result figures |
| `report/` | ION-format LaTeX report (`main.tex`, generated `numbers.tex` and tables) and compiled PDF |

## Reproduce

The datasets are not included. Download the Oct 2023 and Nov 2023 runs from the Stanford Digital
Repository (https://purl.stanford.edu/hh613qz0317) into `../purl_dataset/purl_Oct2023/` and
`../purl_dataset/purl_Nov2023/` relative to this folder (or set `PURL_DIR`; the development run
`VehicleDynamicsDataset_Nov2023_2023-11.csv` can also be pointed to with `THUNDERHILL_CSV`).
The Sonoma RaceChrono export goes in `../custom_sonoma_race_data/` (or set `SONOMA_DIR`).

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
bash code/run_all.sh        # about 30 minutes on 4 cores
```

This regenerates `results/`, `results_full/`, `results_sonoma/`, `figs/`, and the tables and
numbers used by `report/main.tex`.
See `code/README.md` for what each script does.
