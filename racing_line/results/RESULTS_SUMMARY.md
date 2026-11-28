# Results summary (auto-generated from Monte Carlo output)

Nominal experiment: 100 paired seeds; 5 Hz GNSS, Gauss-Markov drift sigma 1.0 m / tau 20 s, white 0.3 m; 2-4 s outages centred on the 12 corners above 0.8 g (mean 34.1 s of outage per run). Values are mean +/- std over seeds. Lower is better.

| Metric | GNSS interp. | A: GNSS/INS EKF | A + RTS | B: bicycle EKF | C: B + RTS |
|---|---|---|---|---|---|
| Lateral RMSE in outages [m] | 11.22 +/- 1.17 | 1.43 +/- 0.44 | 0.94 +/- 0.27 | 1.26 +/- 0.42 | 0.77 +/- 0.23 |
| Along-track RMSE in outages [m] | 10.15 +/- 2.46 | 1.39 +/- 0.46 | 0.97 +/- 0.26 | 1.07 +/- 0.34 | 0.79 +/- 0.25 |
| Position RMSE in outages [m] | 15.21 +/- 2.22 | 2.01 +/- 0.57 | 1.36 +/- 0.34 | 1.67 +/- 0.50 | 1.11 +/- 0.32 |
| Max. lateral error in outages [m] | 26.09 +/- 3.50 | 3.85 +/- 1.51 | 2.11 +/- 0.49 | 3.17 +/- 1.15 | 1.59 +/- 0.44 |
| Position RMSE, whole run [m] | 9.00 +/- 1.38 | 1.70 +/- 0.37 | 1.38 +/- 0.31 | 1.43 +/- 0.39 | 1.08 +/- 0.32 |
| Apex offset error [m] | 13.91 +/- 1.45 | 1.11 +/- 0.37 | 0.77 +/- 0.26 | 1.03 +/- 0.36 | 0.63 +/- 0.22 |
| Apex speed error [m/s] | 1.947 +/- 0.212 | 0.325 +/- 0.079 | 0.135 +/- 0.032 | 0.137 +/- 0.032 | 0.088 +/- 0.024 |
| Sector time error [s] | 0.054 +/- 0.022 | 0.051 +/- 0.023 | 0.050 +/- 0.022 | 0.046 +/- 0.023 | 0.039 +/- 0.020 |

## Paired differences (mean +/- 95% CI; % of seeds improved)

- **B-A**: rmse_e_out -0.169 +/- 0.066 (72%); rmse_s_out -0.324 +/- 0.070 (83%); rmse_tot_out -0.349 +/- 0.082 (83%); apex_e_mae -0.079 +/- 0.056 (66%); apex_v_mae -0.188 +/- 0.016 (100%); sector_dt_mae -0.005 +/- 0.003 (57%)
- **C-B**: rmse_e_out -0.496 +/- 0.070 (96%); rmse_s_out -0.279 +/- 0.050 (91%); rmse_tot_out -0.559 +/- 0.080 (97%); apex_e_mae -0.396 +/- 0.059 (93%); apex_v_mae -0.049 +/- 0.005 (99%); sector_dt_mae -0.007 +/- 0.002 (69%)
- **C-A**: rmse_e_out -0.665 +/- 0.078 (99%); rmse_s_out -0.603 +/- 0.078 (100%); rmse_tot_out -0.909 +/- 0.097 (100%); apex_e_mae -0.475 +/- 0.064 (95%); apex_v_mae -0.237 +/- 0.016 (100%); sector_dt_mae -0.012 +/- 0.004 (70%)

## Ablations: outage position RMSE A / B / C [m], then apex offset A / B / C [m]

| Experiment | Seeds | A | B | C | A apex | B apex | C apex |
|---|---|---|---|---|---|---|---|
| Nominal (5 Hz, corner outages) | 100 | 2.01 | 1.67 | 1.11 | 1.11 | 1.03 | 0.63 |
| Random outage placement | 50 | 1.78 | 1.45 | 1.12 | 0.89 | 0.86 | 0.62 |
| GNSS rate 1 Hz | 50 | 2.34 | 1.64 | 1.13 | 1.24 | 0.95 | 0.62 |
| GNSS rate 10 Hz | 50 | 1.97 | 1.59 | 1.11 | 1.08 | 0.96 | 0.63 |
| A with drift states, B without | 50 | 2.09 | 1.78 | 1.28 | 1.13 | 1.04 | 0.73 |
| Drift sigma_drift = 0.5 m | 50 | 1.40 | 1.12 | 0.68 | 0.72 | 0.68 | 0.38 |
| Drift sigma_drift = 3 m | 50 | 5.35 | 4.20 | 2.81 | 3.02 | 2.65 | 1.61 |
| Drift T_c = 5 s | 50 | 2.51 | 1.79 | 0.84 | 1.37 | 1.10 | 0.49 |
| Drift T_c = 60 s | 50 | 1.94 | 1.65 | 1.26 | 1.07 | 1.01 | 0.73 |
| No injected IMU bias | 50 | 1.93 | 1.66 | 1.11 | 1.09 | 1.01 | 0.64 |
| Latency tau = 0.2 s | 50 | 5.87 | 6.14 | 3.59 | 3.13 | 3.13 | 1.28 |

## Filter consistency (nominal)

- A: position NEES whole run 6.39, in outages 2.78 (ideal 2), GNSS NIS 0.26 (ideal 2)
- A+RTS: position NEES whole run 23.34, in outages 11.68 (ideal 2)
- B: position NEES whole run 2.27, in outages 2.30 (ideal 2), GNSS NIS 1.99 (ideal 2)
- C: position NEES whole run 2.34, in outages 2.41 (ideal 2)

## Other facts

- Wheel radius estimated online by B: 0.3193 m (offline fit 0.3193 m; filter starts at 0.315 m).
- Error inside outages (40 seeds): A grows from 1.54 to 2.59 m, B from 1.37 to 1.88 m, C stays at or below 1.17 m.
- Raw GNSS fix error (by construction): about 1.04 m per axis, 1.48 m horizontal RMS.

Figures: figs/fig_metrics_bars.png, fig_corner_detail.png, fig_error_in_outage.png, fig_ablations.png, fig_track_map.png, fig_lateral_error_time.png
