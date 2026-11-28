# Full Thunderhill dataset: 20 runs

Vehicle parameters and all tuning come from the development run `Nov-00` (the run used by `run_mc.py`). The other 19 runs are held out. Statistics below are over the 19 held-out runs (mean ± std of per-run means; paired differences with a t-based 95% CI across runs). 25 seeds per run for nominal, 10 for the two variants. Total data: 54.7 km, 42 min, 238 corner windows.



## Held-out runs, pooled

| estimator | 5 Hz corner: RMSE_out [m] | apex e MAE [m] | apex v MAE [m/s] | RMSE_all [m] | 5 Hz random: RMSE_out | 1 Hz corner: RMSE_out | apex e |
|---|---|---|---|---|---|---|---|
| G | 11.61 ± 2.90 | 11.71 | 1.39 | 6.76 | 6.84 | 18.56 | 17.19 |
| K | 21.09 ± 5.89 | 6.65 | 4.21 | 12.72 | 11.98 | 31.31 | 12.14 |
| K+RTS | 2.12 ± 0.74 | 1.20 | 0.48 | 1.74 | 1.54 | 3.55 | 1.87 |
| A | 1.92 ± 0.12 | 1.05 | 0.30 | 1.69 | 1.81 | 2.17 | 1.17 |
| A+RTS | 1.44 ± 0.04 | 0.83 | 0.13 | 1.45 | 1.44 | 1.34 | 0.78 |
| B | 1.73 ± 0.28 | 1.04 | 0.11 | 1.62 | 1.65 | 1.81 | 1.06 |
| C | 1.30 ± 0.26 | 0.72 | 0.07 | 1.34 | 1.33 | 1.26 | 0.69 |

## Paired differences in outage RMSE (nominal, held-out runs)

| pair | mean [m] | 95% CI | runs improved |
|---|---|---|---|
| B-A | -0.19 | ± 0.15 | 17/19 |
| C-B | -0.43 | ± 0.05 | 19/19 |
| C-A | -0.62 | ± 0.15 | 18/19 |
| A-G | -9.69 | ± 1.36 | 19/19 |
| K-G | +9.49 | ± 1.74 | 0/19 |
| K+RTS-K | -18.97 | ± 2.55 | 19/19 |
| A-K | -19.18 | ± 2.80 | 19/19 |
| C-K+RTS | -0.82 | ± 0.40 | 18/19 |
| C-A+RTS | -0.14 | ± 0.13 | 18/19 |

## Per run (nominal): outage RMSE [m]

| run | dur [s] | corners | G | K+RTS | A | A+RTS | B | C | B NEES_out |
|---|---|---|---|---|---|---|---|---|---|
| Nov-00 (dev) | 112 | 12 | 15.73 | 2.47 | 2.07 | 1.43 | 1.73 | 1.15 | 2.4 |
| Nov-01 | 107 | 13 | 19.11 | 3.88 | 2.22 | 1.42 | 1.77 | 1.32 | 2.8 |
| Nov-02 | 106 | 12 | 9.90 | 2.02 | 1.86 | 1.41 | 1.63 | 1.28 | 2.7 |
| Nov-03 | 110 | 12 | 9.01 | 1.67 | 1.77 | 1.40 | 1.59 | 1.30 | 2.7 |
| Nov-04 | 111 | 13 | 14.88 | 1.76 | 1.80 | 1.44 | 1.66 | 1.26 | 2.6 |
| Nov-05 | 63 | 5 | 8.49 | 1.55 | 1.80 | 1.38 | 1.72 | 1.13 | 2.5 |
| Nov-06 | 135 | 11 | 9.55 | 1.78 | 1.98 | 1.47 | 1.57 | 1.17 | 2.4 |
| Nov-07 | 125 | 12 | 14.91 | 1.70 | 1.94 | 1.45 | 1.64 | 1.21 | 2.7 |
| Nov-08 | 111 | 12 | 14.28 | 3.32 | 1.91 | 1.42 | 1.65 | 1.15 | 2.3 |
| Nov-09 | 145 | 12 | 12.63 | 1.76 | 2.01 | 1.43 | 1.62 | 1.25 | 2.5 |
| Nov-10 | 100 | 9 | 8.65 | 1.49 | 1.75 | 1.41 | 2.72 | 2.31 | 10.5 |
| Nov-11 | 118 | 11 | 9.62 | 1.77 | 2.02 | 1.47 | 1.64 | 1.24 | 2.6 |
| Oct-00 | 114 | 12 | 14.99 | 3.56 | 2.08 | 1.49 | 2.04 | 1.37 | 4.1 |
| Oct-01 | 116 | 10 | 12.60 | 1.60 | 1.92 | 1.49 | 1.49 | 1.19 | 2.5 |
| Oct-04 | 117 | 12 | 10.88 | 2.54 | 1.87 | 1.49 | 1.58 | 1.15 | 2.5 |
| Oct-05 | 232 | 14 | 11.49 | 1.98 | 1.81 | 1.44 | 1.60 | 1.31 | 3.1 |
| Oct-06 | 111 | 12 | 8.85 | 1.68 | 1.85 | 1.43 | 1.62 | 1.21 | 2.8 |
| Oct-07 | 135 | 10 | 9.65 | 1.69 | 1.99 | 1.48 | 1.67 | 1.30 | 3.0 |
| Oct-08 | 212 | 24 | 11.49 | 2.87 | 1.92 | 1.39 | 1.57 | 1.14 | 2.9 |
| Oct-09 | 119 | 10 | 9.57 | 1.74 | 1.91 | 1.48 | 2.10 | 1.41 | 5.1 |

## Notes

- K = 6-state GNSS-only constant-acceleration Kalman filter (position + receiver speed/course, no IMU), K+RTS = K smoothed. K is the model that can run on the phone-only Sonoma log; here it is scored against truth.
- B's per-run spread is larger than A's: the bicycle parameters fitted on the dev run do not transfer perfectly (worst run Nov-10: B RMSE 2.72 m, NEES 10.5). Per-run refits of (cf, cr) vary from about 5 to 35 m/s^2/rad, so the identification itself is weakly determined.
- `holdout_rmse` (distance to the withheld degraded fixes, no truth needed) is also stored per estimator, to compare with the Sonoma protocol: G 11.04, K+RTS 1.67, C 1.22 m (the fix noise floor is about 1.0 m).
