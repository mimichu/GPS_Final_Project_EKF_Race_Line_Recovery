# Laguna Seca EKF/RTS Evaluation Summary

Tuned on Session 1347 Lap 2 only: `K` (`sigma_pos_scale=0.1`, `v_lag=Nones`), `A` (`sigma_pos_scale=0.1`, `sig_a_xy=4.0 m/s^2`, `sig_wz=0.05 rad/s`).

## Pooled Hold-Out RMSE (Rigid Sessions 1000, 1347, 1501; 2–4 s GPS outages, 20 seeds each)

| Placement | Estimator | Total RMSE (m) | Cross-Track RMSE (m) | Along-Track RMSE (m) | P95 Total (m) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| corner | **G** | 19.07 | 17.93 | 6.50 | 28.86 |
| corner | **K** | 27.34 | 22.13 | 16.05 | 56.17 |
| corner | **K+RTS** | 2.16 | 1.85 | 1.12 | 4.35 |
| corner | **A** | 8.14 | 6.31 | 5.15 | 17.36 |
| corner | **A+RTS** | 1.80 | 1.22 | 1.33 | 3.67 |
| random | **G** | 10.80 | 9.72 | 4.71 | 20.79 |
| random | **K** | 18.54 | 15.25 | 10.54 | 40.73 |
| random | **K+RTS** | 1.33 | 1.02 | 0.85 | 2.70 |
| random | **A** | 5.77 | 4.41 | 3.73 | 11.87 |
| random | **A+RTS** | 1.34 | 1.11 | 0.75 | 2.63 |

## Two-Phone Cross-Receiver Disagreement (Session 1347: Phone 1 RaceChrono vs. Phone 2 GnssLogger)

| Estimator (Phone 1) | 2D RMS (m) | Cross-Track RMS (m) | Straights Cross RMS (m) | Corners Cross RMS (m) |
| :--- | :---: | :---: | :---: | :---: |
| **G** | 4.36 | 3.17 | 2.57 | 4.11 |
| **K** | 4.38 | 3.17 | 2.58 | 4.13 |
| **K+RTS** | 4.37 | 3.17 | 2.58 | 4.12 |
| **A** | 4.38 | 3.19 | 2.62 | 4.12 |
| **A+RTS** | 4.36 | 3.14 | 2.53 | 4.12 |
