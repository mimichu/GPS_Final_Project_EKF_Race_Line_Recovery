# EKF Trajectory Denoising for Racing Line Recovery

AA272 (Stanford, Fall 2026) final project by William Zhang and Chuer Pan.

We degrade a 200 Hz RTK/INS trajectory of an automated VW Golf at Thunderhill Raceway to
consumer-grade GNSS (5 Hz, Gauss-Markov drift, 2-4 s outages in every corner above 0.8 g) and
compare three estimators written from scratch: (A) an 8-state GNSS/INS EKF, (B) a 15-state
dynamic bicycle-model EKF, and (C) B plus an extended RTS smoother. Results are scored in the
track-relative (s, e) frame: outage RMSE, apex offset and speed error, sector time error.

| Folder | Contents |
|---|---|
| `code/` | All source code, `run_all.sh`, and a README with details |
| `results/` | Monte Carlo summaries (`RESULTS_SUMMARY.md`, `summary_*.json`) |
| `figs/` | Result figures |
| `report/` | ION-format LaTeX report (`main.tex`, generated `numbers.tex` and tables) and compiled PDF |

## Reproduce

The dataset is not included. Download `VehicleDynamicsDataset_Nov2023_2023-11.csv` from the
Stanford Digital Repository (https://purl.stanford.edu/hh613qz0317) and either place it at
`../purl_dataset/` relative to this folder or set `THUNDERHILL_CSV` to its path.

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
bash code/run_all.sh        # about 7 minutes on 4 cores
```

This regenerates `results/`, `figs/`, and the tables and numbers used by `report/main.tex`.
See `code/README.md` for what each script does.
