# EKF Trajectory Denoising & Racing Line Recovery

**Course:** AA 272 (Stanford, Fall 2026)  
**Authors:** William Zhang & Chuer Pan  
**Repository:** `ekf-racing-line-recovery`

---

## 1. Motivation, Goal & Project Stages

Consumer-grade motorsport telemetry (1 Hz smartphone GNSS loggers) suffers from multi-meter position noise, time-correlated multipath drift, and tracking degradation under high lateral acceleration ($|a_y| > 0.8\text{--}1.5\text{ G}$). Linear interpolation between 1 Hz fixes cuts across corner apexes by 10–20 m, obscuring true racing lines and rendering driver coaching metrics unreliable.

**Core Goal:** Design, benchmark, and field-validate a **track-agnostic Extended Kalman Filter (EKF) + Rauch-Tung-Striebel (RTS) Backward Smoother** pipeline that fuses degraded consumer GNSS with inertial (IMU) measurements to recover smooth, physically consistent racing lines—even across multi-second cornering GNSS outages.

### Three-Stage Project Arc
1. **Stage 1 — Ground-Truth Benchmark (Thunderhill West, Stanford DDL RTK):** Synthetically degrade 20 runs of 200 Hz centimeter-level RTK-GPS + IMU + CAN telemetry to consumer GNSS/IMU rates and score every estimator against exact millimeter truth.
2. **Stage 2 — GPS-Only Smartphone Baseline (Sonoma Raceway, Pixel 10 Pro):** Characterize real 1 Hz smartphone GNSS noise, calibrate our synthetic degradation model empirically, extract an independent OpenStreetMap (OSM) track centerline, and validate GNSS-only `K+RTS` smoothing without ground truth.
3. **Stage 3 — Real Smartphone GNSS + IMU & Dual-Phone Validation (Laguna Seca, Pixel 11 Pro + OnePlus 5T):** Close the Sonoma IMU gap using real 1 Hz dual-band GNSS + 50 Hz smartphone IMU (`A` / `A+RTS` vs. `K` / `K+RTS`), perform independent two-phone cross-receiver validation, and inspect raw satellite `C/N0` / multipath behavior.

---

## 2. Data Cleanup & Ingestion Pipeline

All raw logs from three tracks and four logging formats are cleaned, aligned, and projected into two shared interfaces so every downstream estimator and plotting script is track-agnostic:

- **Unified Telemetry Schema (`data/processed/*_unified.csv`):**
  `time` (s), `pos_E`, `pos_N` (m, local ENU), `vx`, `vy` (m/s, body frame), `psi` (rad, ENU heading CCW from East: $\dot{E}=v\cos\psi, \dot{N}=v\sin\psi$), `ax`, `ay` (m/s², body frame, `+ay` = left / CCW), `yaw_rate` (rad/s, `+` CCW), `accuracy` (m), plus optional `lap_number`, `s_m`, `ve`, `vn`.
- **TUMFTM Centerline Schema (`data/*_osm_centerline.csv`):**
  `s_m, x_m, y_m, psi_rad, kappa_radpm, w_tr_right_m, w_tr_left_m` (following the [TUMFTM Racetrack Database](https://github.com/TUMFTM/racetrack-database) format).

### Dataset Inventory & Cleanup Steps

| Track / Dataset | Hardware & Sensors | Sessions / Laps | Cleanup & Calibration Pipeline |
| :--- | :--- | :--- | :--- |
| **Thunderhill West** (Stanford DDL) | 200 Hz NovAtel RTK-GPS (~6 mm), IMU, CAN steering & wheel speed | 20 unique runs (2 duplicates removed; ~54.7 km, 42 min, 238 corners) | `scripts/prepare_ddl_data.py` pulls from SDR, converts DDL yaw (CCW from North) $\to$ ENU heading ($\psi = \text{yaw} + \pi/2$), and exports 5.6× smaller unified CSVs (`data/processed/thunderhill_*`). |
| **Sonoma Raceway** | **Google Pixel 10 Pro** — RaceChrono v3 (1 Hz dual-band GPS resampled to 20 Hz, med 26 sats, no IMU) | 1 session (8 laps, 6 flying, `4.02 km`/lap) | `src/data_loader.py` strips RaceChrono headers and projects WGS84 $\to$ local ENU; `experiments/sonoma.py` extracts exact whole-second native 1 Hz fixes (`1,189` epochs). |
| **Laguna Seca — Phone 1** | **Google Pixel 11 Pro** — RaceChrono (1 Hz L1+L5 GNSS, med 52 sats, + ~50 Hz 3-axis Accel/Gyro/Mag) | 3 rigid sessions (`1000`, `1347`, `1501`; 22 timed laps) | `scripts/convert_racechrono_sessions.py` decodes raw binary `.rcz` channels, filters `INT32` sentinels, performs 3D gravity alignment + `SO(2)` Procrustes phone-to-vehicle rotation + closed-lap $2\pi$ gyro $z$-bias removal (`corr(ax)=0.91`, `corr(ay)=0.94`, `corr(yaw_rate)=0.93`). |
| **Laguna Seca — Phone 2** | **OnePlus 5T** (SD835, L1-only) — Android `GnssLogger` (`Fix` + `Raw` + `Status` C/N0) + RaceChrono (`1634`) | 3 sessions (`11:17`, `13:46`, `16:33`; ~26 laps total) | `scripts/trim_gnsslogger.py` strips early paddock waits and post-session/Hwy 68 driving (`69.7 MB` $\to$ `17.3 MB` trimmed, `325 KB` unified CSVs), keeping all `Raw`/`Fix`/`Status` records in Laguna Seca's shared ENU origin. |

### Independent Map Grounding & Synthetic Degradation
- **Telemetry-Guided OSM Track Stitcher (`src/track_map.py`):** Splits multi-way OSM `highway=raceway` networks at junction nodes, filters out Pit Road / Dragstrip, and greedily stitches the closed loop matching the driven telemetry—recovering both **Sonoma Full (`4.08 km`, `99.3%` of fixes within 15 m)** and **Laguna Seca (`3.60 km`, `99.1%` within 15 m)**.
- **Sonoma-Calibrated Synthetic Degradation (`src/degradation.py` & `src/benchmark_degrade.py`):** Empirically measures cornering accuracy inflation ($\text{acc} = 4.36 + 1.00\,|a_y|/g$), straight-line lap-to-lap multipath spread ($\sigma_{\text{GM}} = 1.91\text{ m}$), and white jitter from Sonoma to ground Thunderhill's 1st-order Gauss-Markov + high-G corner outage degradation.

---

## 3. Estimators & Data Analysis

All estimators are implemented from scratch in NumPy (`src/filters.py`) using Joseph-form covariance updates and Cholesky-solved extended RTS backward smoothing:

| Estimator | State Vector / Model | Sensors Used | Where Evaluated |
| :--- | :--- | :--- | :--- |
| **`G`** | Linear interpolation between GNSS fixes | GNSS pos | All 3 tracks |
| **`K` / `K+RTS`** | 6-state constant-acceleration KF + RTS smoother (with receiver speed/course latency model) | GNSS pos (+ optional speed/course) | All 3 tracks (only model viable on GPS-only Sonoma) |
| **`A` / `A+RTS`** | 8-state GNSS/INS EKF (`[pE, pN, vE, vN, psi, bax, bay, bg]`, optional 2 GM drift states) + RTS smoother with adaptive per-fix $R_k$ | GNSS pos + 20–100 Hz IMU (`ax, ay, wz`) | Thunderhill (19 held-out runs) & **Laguna Seca (real phone IMU)** |
| **`B` / `C`** | 15-state dynamic bicycle-model EKF (`C = B + RTS`) with offline NNLS-identified tire stiffnesses | GNSS pos + IMU + CAN steering & wheel speed | Thunderhill (19 held-out runs) |

### Diagnostic Data Findings
- **Native 1 Hz Phone GNSS & Velocity Latency:** RaceChrono's 20 Hz export linearly interpolates between native 1 Hz phone fixes; cross-checking speed/course against position differences reveals a `0.3–0.4 s` receiver velocity lag on Sonoma.
- **Generational GNSS Hardware & RF Contrast (Laguna Seca):** Pixel 11 Pro (L1+L5 multi-constellation, median **52 signals**, `p95 acc = 5.90 m`) dramatically outperforms OnePlus 5T (L1-only GPS+GLONASS, median **14 signals**, `p95 acc = 12.86 m`). In Session 3 (`16:33`), raw `GnssLogger` `Status` logs show OnePlus median `C/N0` dropping **-3.3 dB-Hz** (`32.5` $\to$ `29.2 dB-Hz`, p10 `21.1 dB-Hz`), directly explaining its `34.17 m` p95 scatter around the Corkscrew.

---

## 4. Method of Determining Metrics & Scoring

Because centimeter-level ground truth exists only on Thunderhill, we use a **tiered scoring framework** with strict train/test separation (hyperparameters tuned on a single dev run/lap, then frozen for all held-out runs/laps):

1. **Exact Ground-Truth Scoring (Thunderhill — 19 held-out runs, 25 MC seeds/run):**
   - **Outage 2D RMSE & Track-Relative Frenet $(s, e)$ Error:** Total, cross-track, and along-track RMSE inside 2–4 s corner outages ($|a_y| > 0.8\text{ G}$) and random outages.
   - **Driving Coaching Metrics:** Apex lateral offset MAE ($\Delta e_{\text{apex}}$), apex speed MAE ($\Delta v_{\text{apex}}$), and sector time error.
   - **Filter Consistency:** Normalized Estimation Error Squared (**NEES**) and Normalized Innovation Squared (**NIS**) checked against 95% $\chi^2$ bounds, plus paired t-test 95% CIs across runs.
2. **Ground-Truth-Free Field Validation (Sonoma & Laguna Seca — 4 complementary proxies):**
   - **Real-Fix Hold-Out Windows (20–30 seeds):** Withhold real 1 Hz GPS fixes in 2–4 s corner and random windows and score each estimator's prediction against the withheld fixes (with single-fix leave-one-out RMSE establishing the fix noise floor).
   - **Independent Two-Phone Cross-Receiver Validation (Laguna Seca Session `1347`):** Compare Phone 1 (Pixel 11 Pro) vs. Phone 2 (OnePlus 5T) at exact matching whole-second UTC epochs, split by straights vs. high-G corners.
   - **Physical Plausibility & Smoothness:** Path-implied lateral acceleration ($P_{99}\,|a_y|$ in G), lateral jerk, and second-difference trajectory roughness.
   - **OSM Track Limits & Lap-to-Lap Repeatability:** Fraction of fixes/trajectories within the independent ±6 m OSM boundaries and cross-track $1\sigma$ spread across flying laps.

---

## 5. Key Results & Conclusions

### Cross-Track Corner Outage Comparison (1 Hz GNSS, 2–4 s Corner Outages)

| Track / Dataset | Reference | `G` (Interp) | `K` (GNSS KF) | `K+RTS` | `A` (GNSS+IMU) | **`A+RTS`** | `C` (Bicycle+RTS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Thunderhill** (19 held-out runs, 1 Hz) | 200 Hz RTK truth | 18.56 m | 31.31 m | 3.55 m | 2.17 m | **1.34 m** | 1.26 m |
| **Thunderhill** (19 held-out runs, 5 Hz) | 200 Hz RTK truth | 11.61 m | 21.09 m | 2.12 m | 1.92 m | **1.44 m** | 1.30 m |
| **Sonoma** (Pixel 10 Pro, GPS-only) | Withheld fixes | 21.11 m | 60.01 m | **5.37 m** *(4.36 m cross)* | — | — | — |
| **Laguna Seca** (Pixel 11 Pro, 3 rigid sessions) | Withheld fixes | 19.07 m | 27.34 m | 2.16 m *(1.85 m cross)* | 8.14 m *(6.31 m cross)* | **1.80 m *(1.22 m cross)*** | — |

### Main Conclusions
1. **Backward RTS smoothing is essential for corner recovery:** Forward-only filters (`K`, `A`, `B`) accumulate drift during multi-second corner outages (`K` reaches `27–60 m` RMSE). Adding the RTS backward pass eliminates phase lag and bridges outages using post-corner re-acquisition fixes—cutting corner RMSE by **~10×** across all three tracks (`18.56` $\to$ `1.34 m` on Thunderhill, `21.11` $\to$ `5.37 m` on Sonoma, `19.07` $\to$ `1.80 m` on Laguna Seca).
2. **Real smartphone IMU fusion outperforms GPS-only smoothing in corners:** On rigidly mounted Laguna Seca sessions, calibrated 50 Hz phone IMU reduces forward corner RMSE by **3.4×** (`K: 27.34 m` $\to$ `A: 8.14 m`) and cuts smoothed **cross-track corner RMSE by 34%** (`K+RTS: 1.85 m` $\to$ `A+RTS: 1.22 m`, **14.7×** better than linear interpolation), cleanly tracking a 7.5 s Andretti Hairpin outage inside the OSM track limits.
3. **Dynamic bicycle models offer diminishing returns over GNSS/INS + RTS:** On Thunderhill, adding steering/wheel speed (`C`: `1.30 m` at 5 Hz, `1.26 m` at 1 Hz) improves on IMU-only `A+RTS` (`1.44 m` / `1.34 m`) by only ~`0.08–0.14 m` while suffering higher run-to-run sensitivity to tire-stiffness identification (`Nov-10` NEES = `10.5`). Thus, **`A+RTS` (phone GNSS + calibrated IMU + RTS)** is the practical sweet spot for accessible motorsport coaching.
4. **Cornering GNSS degradation is real and measurable without RTK:** Independent two-phone comparison on Laguna Seca Session `1347` shows inter-receiver cross-track disagreement jumping **~60%** from straights (`2.53 m` RMS) to high-G corners (`4.12 m` RMS), and raw `Status` logs confirm `C/N0` attenuation drives multi-decameter multipath excursions on older L1-only hardware.

---

## 6. Repository Structure & Reproducibility

```text
ekf-racing-line-recovery/
├── src/                                            # Core library modules
│   ├── filters.py                                  # EKF/RTS estimators (G, K, K+RTS, A, A+RTS, B, C)
│   ├── metrics.py                                  # Curvilinear (s, e) projection & driving coaching metrics
│   ├── ddl_data.py                                 # 100 Hz Thunderhill DDL loader & offline bicycle-model fit
│   ├── benchmark_degrade.py                        # Seeded Monte Carlo GNSS/IMU degradation operator
│   ├── data_loader.py                              # Unified loaders (RTK, RaceChrono v3, Android GnssLogger)
│   ├── track_map.py                                # Telemetry-guided OSM track stitcher & boundary generator
│   ├── degradation.py                              # Sonoma-calibrated synthetic degradation engine
│   ├── plotstyle.py                                # Shared publication figure palette & styling
│   └── visualization.py                            # Shared plotting & animated HTML5 track replays
├── experiments/                                    # Runnable benchmarks, evaluations & figure/table generators
│   ├── run_all.sh                                  # Full reproduction pipeline across all three tracks
│   ├── run_mc.py                                   # Thunderhill dev-run Monte Carlo + 10 ablations
│   ├── run_full.py                                 # Full 20-run Thunderhill held-out benchmark
│   ├── sonoma.py                                   # Sonoma GPS-only hold-out & repeatability evaluation
│   ├── laguna_seca.py                              # Laguna Seca GNSS+IMU & two-phone cross-validation
│   ├── make_figs.py                                # Thunderhill dev figures
│   ├── make_figs_full.py                           # Full Thunderhill + Sonoma figures & summaries
│   └── make_tables.py                              # LaTeX tables, macros & Markdown summaries
├── scripts/                                        # Data ingestion & preprocessing CLIs
│   ├── prepare_ddl_data.py                         # Downloads Stanford SDR RTK CSVs & converts to unified CSVs
│   ├── trim_gnsslogger.py                          # Trims Android GnssLogger logs to active on-track windows
│   └── convert_racechrono_sessions.py              # Decodes raw RaceChrono binary sessions & calibrates 3D IMU
├── notebooks/                                      # Interactive exploration & replay notebooks
│   ├── thunderhill.ipynb                           # Thunderhill RTK & synthetic degradation notebook
│   ├── sonoma.ipynb                                # Sonoma OSM layout & replay notebook
│   └── laguna_seca.ipynb                           # Laguna Seca GnssLogger + RaceChrono A+RTS notebook
├── data/
│   ├── processed/                                  # Compact unified-schema CSVs (Thunderhill, Sonoma, Laguna Seca)
│   ├── laguna_seca_trimmed/                        # Trimmed OnePlus 5T GnssLogger logs (Fix + Raw + Status C/N0)
│   ├── session_*_v3.csv                            # RaceChrono Format 3 CSVs (Sonoma + 5 Laguna Seca sessions)
│   ├── sonoma_reusable_osm_centerline.csv          # Stitched Sonoma Full 4.08 km centerline (TUMFTM schema)
│   ├── laguna_seca_osm_centerline.csv              # Stitched Laguna Seca 3.60 km centerline (TUMFTM schema)
│   └── ddl_rtk/                                    # Raw 58-column Stanford DDL downloads (gitignored)
├── results/                                        # Experiment JSON outputs & Markdown summaries
│   ├── thunderhill_dev/
│   ├── thunderhill_full/
│   ├── sonoma/
│   └── laguna_seca/
├── figs/                                           # Publication figures (fig_*, fig_sonoma_*, fig_laguna_*)
├── docs/
│   └── HANDOFF.md                                  # Detailed engineering notes & caveats
├── pyproject.toml
├── requirements.txt
└── README.md
```

### Quick Start / Reproduce

```bash
# 0. Install dependencies
pip install -r requirements.txt

# 1. Download Stanford DDL RTK dataset (only needed for full 20-run Thunderhill benchmark)
python3 scripts/prepare_ddl_data.py --all

# 2. Reproduce all benchmarks (Thunderhill + Sonoma + Laguna Seca), figures & tables (~30 min)
bash experiments/run_all.sh

# Or run individual track evaluations:
python3 experiments/sonoma.py                       # -> results/sonoma/ & figs/fig_sonoma_*.png
python3 experiments/laguna_seca.py                  # -> results/laguna_seca/ & figs/fig_laguna_*.png
```

---

## 7. References & Data Sources

- **Stanford Dynamic Design Lab (DDL) Vehicle Dynamics Dataset** — High-precision 200 Hz RTK-GPS, IMU, and CAN track telemetry (Thunderhill Raceway Park West, VW Golf GTI):  
  https://purl.stanford.edu/hh613qz0317
- **TUMFTM Racetrack Database** — Standardized racetrack centerline and track-boundary CSV schema (`s_m, x_m, y_m, psi_rad, kappa_radpm, w_tr_right_m, w_tr_left_m`):  
  https://github.com/TUMFTM/racetrack-database
