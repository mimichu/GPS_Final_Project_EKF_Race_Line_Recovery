# Sonoma Raceway phone log: racing line without ground truth

Data: `session_20260704_160236_sonoma_v3 (1).csv` (RaceChrono v3 export). 23804 rows at 20 Hz, but only 1189 native receiver fixes at 1 Hz (accuracy, speed, altitude and satellite count change only on whole seconds; positions in between are RaceChrono's linear interpolation). 19.8 min, 8 laps (laps 2-7 are flying laps of about 4.02 km, 125-131 s). Reported accuracy median 4.6 m (P95 7.1 m), v_max 47.4 m/s. No IMU, steering or wheel-speed channel (lateral_acc / longitudinal_acc are RaceChrono's GNSS-derived 'calc' channels), so filters A, B and C cannot run; the GNSS-only filter K and its smoother K+RTS do. The OSM centerline file shipped with the data is a different, shorter layout (3.10 km vs 4.02 km driven; only 66% of fixes within 15 m) and is not used as a reference.

Tuning on laps 1-2 only (hold-out criterion): sigma_pos = 0.05 x reported accuracy, speed/course latency 0.4 s (a cross-check of reported speed and course against position differences shows the receiver's velocity lags its position by about 0.3-0.4 s). Everything below is on laps 3-7.


## (a) Hold-out of real fixes (30 seeds, 68 corner windows per seed)

| estimator | corner windows: RMSE [m] | cross-track [m] | P95 [m] | random windows: RMSE [m] | cross-track [m] | single-fix leave-one-out RMSE [m] |
|---|---|---|---|---|---|---|
| G | 21.11 | 19.69 | 42.7 | 11.61 | 10.59 | 3.40 |
| K | 60.01 | 48.79 | 126.3 | 36.75 | 28.23 | 6.37 |
| K+RTS | 5.37 | 4.36 | 10.4 | 2.58 | 2.05 | 1.08 |

K+RTS vs G: -15.77 ± 0.55 m (corner), -9.02 ± 0.26 m (random); better in every seed. Position-only K+RTS (no speed/course): 5.24 m corner, 2.42 m random. With speed/course but no latency model: 6.69 m corner. Sensitivity to the one Thunderhill-tuned parameter q_j (2-30): 4.82-5.75 m corner RMSE.

The withheld fixes are themselves noisy (reported accuracy about 4.6 m), so these numbers are upper bounds on the error to the true path; the single-fix floor is 1.08 m.


## (b) Consistency
K position NIS on laps 2-7: mean 1.73 (expected 2.0), 96% below the 95% chi-square bound (expected 95%). Smoother residual to the fixes: 0.22 m RMS per axis, lag-1 autocorrelation -0.07.


## (c) Physical plausibility
Lateral acceleration implied by the path (P99 over flying laps): G 3.9 g (max 6.9 g), K+RTS 1.57 g (max 2.6 g), RaceChrono's own channel 1.68 g (max 3.0 g). About 27% of flying-lap time is above 0.8 g.


## (d) Lap-to-lap repeatability
Lateral offset of laps 2,3,4,6,7 from lap 5 (K+RTS reference line): median 1-sigma spread 1.58 m (K+RTS) vs 1.63 m (interpolated fixes); corners 2.12 m, straights 2.12 m. The spread is the same for both because it mixes the driver's real lap-to-lap variation with slowly varying GNSS error (metres, correlated over tens of seconds), which no filter can remove without an independent sensor. What smoothing changes is the roughness of the line (second difference per metre: 0.037 vs 0.006 m).


## Limitations
- 1 Hz fixes and no IMU: a 2-4 s corner window removes 3-5 of the roughly 8-10 fixes a corner has, so the hold-out is a hard test, and the forward filter K is useless there (it has nothing to coast on); only the smoother recovers the line.
- No truth: absolute accuracy of the recovered line is unknown. The hold-out score is an upper bound (fix noise), the single-fix score a lower bound on what the smoother can be checked to.
- Reported accuracy had to be scaled by 0.05 to fit; Android's 'accuracy' is a 68% radius that includes slow bias the filter should not treat as white noise. The scale is a tuned quantity, chosen on laps 1-2.
- Receiver speed/course are RaceChrono/Android outputs of unknown provenance (possibly Doppler, possibly differenced). Their latency was estimated from the data itself.
- Figures: `figs/fig_sonoma_map.png`, `fig_sonoma_holdout_corner.png`, `fig_sonoma_holdout_bars.png`, `fig_sonoma_lap_spread.png`.
