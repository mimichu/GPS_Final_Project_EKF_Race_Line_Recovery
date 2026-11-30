# EKF Trajectory Denoising & Racing Line Recovery

**Course:** AA 272  
**Repository:** `ekf-racing-line-recovery`

## Overview
Consumer-grade motorsport telemetry (1–20 Hz smartphone GNSS/IMU loggers) suffers from multi-meter position noise, multipath drift, and tracking degradation during high-G cornering. This project builds a track-agnostic **Extended Kalman Filter (EKF) + Rauch-Tung-Striebel (RTS) Backward Smoother** pipeline to fuse noisy GNSS fixes with IMU measurements, recover sub-meter racing lines, and extract Frenet-frame driver coaching metrics ($\Delta d$ apex offset and $\Delta t$ sector delta).

---

## Datasets & Evaluation Roles

| Dataset / Track | Hardware & Sensors | Sessions & Laps | Files in Repo | How We Use It |
| :--- | :--- | :--- | :--- | :--- |
| **Thunderhill West** (Stanford DDL) | 200 Hz RTK-GPS (~6 mm), IMU, CAN steering/wheel speed | 20+ runs (~1.9 laps each) | `data/processed/thunderhill_2023-10_{5,8}_unified.csv` (full set via `scripts/prepare_ddl_data.py`) | **Exact ground-truth benchmark:** synthetically degraded to consumer GNSS/IMU to score `G`, `K`, `K+RTS`, `A`, `A+RTS`, `B`, `C` in exact RMSE & ablations (`run_mc.py`, `run_full.py`, `thunderhill.ipynb`). |
| **Sonoma Raceway** | **Google Pixel 10 Pro** — RaceChrono (1 Hz GPS resampled to 20 Hz, no IMU) | 1 session (8 laps, 6 flying) | `data/session_20260704_160236_sonoma_v3.csv`, `data/processed/sonoma_20260704_unified.csv`, `data/sonoma_reusable_osm_centerline.csv` | **GPS-only smartphone baseline & noise calibration:** calibrates synthetic degradation parameters in `src/degradation.py` and validates GNSS-only `K+RTS` via corner/random hold-outs & lap repeatability (`sonoma.py`, `sonoma.ipynb`). |
| **Laguna Seca — RaceChrono (Phone 1)** | **Google Pixel 11 Pro** — RaceChrono (1 Hz dual-band multi-constellation GNSS + ~50 Hz 3-axis Accel/Gyro/Mag, calibrated to 20 Hz body frame) | 4 sessions (`1000`, `1117`, `1347`, `1501`; 29 timed laps; 3 rigid + `1117` mount-shift) | `data/session_20261128_{1000,1117,1347,1501}_laguna_seca_v3.csv`, `data/processed/laguna_seca_rc_{1000,1117,1347,1501}_unified.csv`, `data/laguna_seca_osm_centerline.csv` | **Real smartphone GNSS+IMU validation:** tests `A` and `A+RTS` vs. GNSS-only `K` and `K+RTS` on real cornering dropouts, lap-to-lap repeatability, and an IMU mount-shift stress test (`1117`) (`laguna_seca.py`, `laguna_seca.ipynb`). |
| **Laguna Seca — GnssLogger (Phone 2)** | **OnePlus 5T** (Qualcomm Snapdragon 835, L1-only) — Android `GnssLogger` (1 Hz GPS `Fix` + `Raw` + `Status` C/N0/elevation) | 3 sessions (`11:17`, `13:46`, `16:33`) | `data/laguna_seca_trimmed/gnss_log_*.txt`, `data/processed/laguna_seca_s{1,2,3}_unified.csv` | **Independent two-phone cross-validation & signal diagnostics:** overlaps Phone 1 on `1117` and `1347` to quantify real-world inter-receiver cornering dispersion without RTK, plus raw satellite `C/N0`/elevation diagnostics (`laguna_seca.py`, `laguna_seca.ipynb`). |
| **Laguna Seca — OnePlus 5T RaceChrono (`1634`)** | **OnePlus 5T** — RaceChrono (1 Hz L1-only GPS, no IMU) | 1 session (10 timed laps, matches GnssLogger S3) | `data/session_20261128_1634_laguna_seca_v3.csv`, `data/processed/laguna_seca_rc_1634_unified.csv` | **Session 3 lap timing & decoder verification:** supplies exact start/finish `lap_number` boundaries for the high-multipath Session 3 and verifies the binary `.rcz` decoder against raw Android `GnssLogger` fixes (`6.8 mm` median agreement). |

---

## Core Architecture & Shared Interfaces

All datasets—regardless of track or logger—map into a single **Unified Telemetry Schema** so downstream estimation and coaching modules are 100% reusable:

| Column | Units | Convention |
| :--- | :--- | :--- |
| `time` | s | Monotonic elapsed time |
| `pos_E`, `pos_N` | m | Local ENU coordinates relative to track origin |
| `vx`, `vy` | m/s | Body-frame longitudinal / lateral velocity |
| `psi` | rad | ENU heading (CCW from East: $\dot{E}=v\cos\psi$, $\dot{N}=v\sin\psi$) |
| `ax`, `ay` | m/s² | Body-frame longitudinal / lateral acceleration |
| `yaw_rate` | rad/s | Positive CCW ($\dot{\psi}$) |
| `accuracy` | m | Horizontal GNSS uncertainty (drives adaptive $R_k$) |

Track geometries follow the **TUMFTM Centerline Schema**:
`s_m, x_m, y_m, psi_rad, kappa_radpm, w_tr_right_m, w_tr_left_m`

---

## Repository Structure

```text
ekf-racing-line-recovery/
├── data/
│   ├── processed/                                  # Compact unified-schema CSVs (git-friendly)
│   │   ├── thunderhill_2023-10_8_unified.csv       # 200 Hz Thunderhill West (~1.9 laps, primary benchmark)
│   │   ├── thunderhill_2023-10_5_unified.csv       # 200 Hz Thunderhill West (~1.9 laps, cross-validation)
│   │   ├── sonoma_20260704_unified.csv             # 20 Hz Sonoma RaceChrono GPS-only field log
│   │   ├── laguna_seca_rc_{1000,1117,1347,1501}_unified.csv # 20 Hz Laguna Seca Pixel 11 Pro RaceChrono (1 Hz GPS + 50 Hz IMU)
│   │   ├── laguna_seca_rc_1634_unified.csv         # 20 Hz Laguna Seca OnePlus 5T RaceChrono (10 timed laps, GPS-only)
│   │   └── laguna_seca_s{1,2,3}_unified.csv        # 1 Hz Laguna Seca OnePlus 5T Android GnssLogger sessions
│   ├── laguna_seca_trimmed/                        # Trimmed OnePlus 5T Android GnssLogger logs (Fix + Raw + Status C/N0)
│   ├── session_*_v3.csv                            # RaceChrono Format 3 CSVs (Sonoma + 5 Laguna Seca sessions)
│   ├── sonoma_reusable_osm_centerline.csv          # Extracted Sonoma Full layout (TUMFTM schema)
│   ├── laguna_seca_osm_centerline.csv              # Extracted Laguna Seca 3.60 km layout (TUMFTM schema)
│   └── ddl_rtk/                                    # Raw 58-column Stanford DDL downloads (gitignored)
├── scripts/
│   ├── prepare_ddl_data.py                         # Downloads Stanford SDR RTK CSVs & converts to data/processed/
│   ├── trim_gnsslogger.py                          # Trims Android GnssLogger logs to on-track windows
│   └── convert_racechrono_sessions.py              # Decodes raw RaceChrono binary sessions -> v3 & unified CSVs
├── src/
│   ├── data_loader.py                              # Unified loaders (RTK, RaceChrono v3, Android GnssLogger)
│   ├── track_map.py                                # Telemetry-guided OSM track stitcher
│   ├── degradation.py                              # Empirically calibrated GNSS/IMU degradation
│   └── visualization.py                            # Shared plotting & animated HTML5 track replays
├── racing_line/                                    # Full EKF/RTS estimation & evaluation pipeline + report
│   ├── code/                                       # Filters (G, K, K+RTS, A, A+RTS, B, C), Thunderhill, Sonoma & Laguna Seca evals
│   ├── results*/                                   # JSON summaries & markdown tables (Thunderhill, Sonoma, Laguna Seca)
│   ├── figs/                                       # Publication figures (fig_*, fig_sonoma_*, fig_laguna_*)
│   └── report/                                     # ION-format LaTeX report source
├── thunderhill.ipynb                               # 200 Hz RTK-GPS benchmark & synthetic degradation validation
├── sonoma.ipynb                                    # Sonoma RaceChrono field log, OSM layout & replay
├── laguna_seca.ipynb                               # Laguna Seca multi-session GnssLogger + RaceChrono IMU & A+RTS analysis
└── README.md
```

---

## Project Roadmap & Workstreams

### 1. Data Ingestion & Track Map Pipeline (`src/data_loader.py`, `src/track_map.py`)
- **Status:** Prototyped in `thunderhill.ipynb` and `sonoma.ipynb`.
- **Tasks:**
  - Factor dataset loaders (high-rate RTK benchmark, RaceChrono v3, and optional raw Android `GnssLogger` / IMU logs) into a single module outputting the unified schema.
  - Factor the telemetry-guided OpenStreetMap (OSM) track stitcher into `src/track_map.py` so any multi-way circuit layout can be extracted automatically.
- **Deliverable:** Any session CSV loads into the unified DataFrame with verified ENU heading and IMU sign conventions.

### 2. Synthetic Degradation Engine (`src/degradation.py`)
- **Status:** Ready to build.
- **Tasks:**
  - Downsample high-precision RTK ground truth to consumer GNSS rates (1 Hz phone / 5 Hz external GPS) while retaining high-rate IMU.
  - Inject empirically calibrated **1st-order Gauss-Markov** correlated multipath drift, white position noise, $|a_y|$-dependent noise inflation, high-G GNSS outage masks ($|a_y| > 1.5\text{ G}$), and realistic IMU biases ($b_a, b_\omega$).
- **Deliverable:** Reproducible benchmark dataset with known ground truth and realistic consumer-grade failure modes.

### 3. Forward EKF & RTS Backward Smoother (`src/ekf.py`, `src/smoother.py`)
- **Status:** Ready to build.
- **Tasks:**
  - Implement a 6-state kinematic EKF ($\mathbf{x} = [p_E, p_N, v, \psi, b_a, b_\omega]^T$) with analytical Jacobians, adaptive measurement covariance $R_k$ driven by `accuracy`, and stationary bias initialization.
  - Validate filter consistency on the degraded RTK benchmark (zero-mean innovation residuals within $\pm 2\sqrt{S_k}$).
  - Implement the RTS backward smoothing pass to eliminate forward-filter lag and bridge GNSS dropouts.
- **Deliverable:** Quantitative benchmark table and plots comparing **Degraded GNSS vs. Forward EKF vs. EKF + RTS** ($\text{RMSE}_{\text{pos}}$ overall and inside high-G dropouts).

### 4. Frenet Projection & Driver Coaching Metrics (`src/frenet.py`, `src/optimal_line.py`)
- **Status:** Ready to build (can run in parallel with Workstream 3).
- **Tasks:**
  - Implement windowed arc-length Frenet projection $(E, N) \mapsto (s, d)$ onto any TUMFTM centerline spline (avoiding hairpin projection jumps).
  - Implement bounded **Minimum-Curvature Optimal Racing Line** optimization (`L-BFGS-B`) within track boundaries (`w_tr_left_m`, `w_tr_right_m`).
  - Compute lap-to-lap coaching outputs: lateral apex offset $\Delta d(s)$, sector time deltas $\Delta t(s)$, and lap-to-lap trajectory spread before vs. after smoothing.
- **Deliverable:** Coaching dashboard plots and animated track replays comparing raw vs. smoothed racing lines against the theoretical optimal line.

### 5. Validation, Visualization & Final Report
- **Tasks:**
  - Run the unified pipeline on both the **RTK benchmark** (quantitative $\text{RMSE}_{\text{pos}}$) and **real smartphone track logs** (field validation of jitter reduction and apex consistency).
  - Produce comparison figures, animated replays, and ablations (e.g., 1 Hz vs. 5 Hz, adaptive vs. fixed $R_k$, EKF vs. EKF+RTS).

---

## Suggested Split for Two Contributors

- **Track A (Estimation & Benchmarking):** Workstreams 2 & 3 — Synthetic degradation engine, 6-state EKF, RTS smoother, and RTK $\text{RMSE}_{\text{pos}}$ validation.
- **Track B (Data, Geometry & Coaching):** Workstreams 1 & 4 — Unified loaders, OSM track map module, Frenet projection, minimum-curvature optimal line, and visualization/animations.
- **Sync Point:** Both tracks meet at the **Unified Telemetry Schema** and **TUMFTM Centerline Schema**, then combine for Workstream 5.

---

## Synthetic Degradation Calibration Methodology (`src/degradation.py`)

Rather than using arbitrary flat noise, `calibrate_noise_profile_from_sonoma()` derives key GNSS degradation parameters directly from flying laps (Laps 2–7) of the real Sonoma RaceChrono session (`data/processed/sonoma_20260704_unified.csv`) and its OSM centerline (`data/sonoma_reusable_osm_centerline.csv`):

- **Cornering-dependent accuracy (`acc_intercept_m = 4.36 m`, `acc_ay_slope_m_per_g = 1.00 m/G`, `acc_scatter_m = 1.00 m`):** Linear fit of logged horizontal `accuracy` against $|a_y|/g$ (excluding top 2% outliers).
- **Correlated multipath drift (`sigma_gm_m = 1.91 m` per axis):** Median lap-to-lap cross-track standard deviation across 187 straight-line 10 m bins ($|\kappa| < 0.0015\text{ rad/m}$).
- **High-frequency white jitter (`sigma_white_m = 0.17 m` per axis):** Measured from Savitzky-Golay (`window=21`, cubic) position residuals (`0.084 m`) scaled by $2\times$ for RaceChrono's 1 Hz $\to$ 20 Hz interpolation.
- **Physics & hardware priors:** Configurable `gnss_hz` (5 Hz / 1 Hz), `tau_gm_s = 5.0 s`, `outage_ay_g = 1.5 G`, and consumer smartphone MEMS IMU biases/noise ($b_a = 0.12\text{ m/s}^2$, $b_\omega = 0.008\text{ rad/s}$).

---

## References & Data Sources

- **Stanford Dynamic Design Lab (DDL) Vehicle Dynamics Dataset** — High-precision 200 Hz RTK-GPS and IMU track telemetry (Thunderhill Raceway Park West, VW Golf GTI) used as ground truth for EKF/RTS benchmarking:  
  https://purl.stanford.edu/hh613qz0317
- **TUMFTM Racetrack Database** — Standardized racetrack centerline and track-boundary CSV schema (`s_m, x_m, y_m, psi_rad, kappa_radpm, w_tr_right_m, w_tr_left_m`) adopted for our OSM track extraction and Frenet-frame tooling:  
  https://github.com/TUMFTM/racetrack-database

---

## Added folder racing_line/ 

`racing_line/` contains the EKF/RTS racing-line recovery pipeline, benchmarks, figures, and ION-format report source:

- **Filters (`racing_line/code/filters.py`):** `G` (GNSS interpolation), `K` / `K+RTS` (6-state GNSS-only KF + RTS smoother), `A` / `A+RTS` (8-state GNSS/INS EKF + RTS smoother with adaptive $R_k$), and `B` / `C` (15-state dynamic bicycle EKF + RTS smoother).
- **Experiments:**
  - **Thunderhill (200 Hz RTK ground truth):** Full PURL dataset benchmark (`run_mc.py`, `run_full.py`).
  - **Sonoma (1 Hz GPS-only phone):** GNSS-only `K+RTS` field validation (`sonoma.py`).
  - **Laguna Seca (1 Hz GPS + 50 Hz phone IMU + dual-phone `GnssLogger`):** Real-world smartphone GNSS+IMU fusion (`laguna_seca.py` -> `racing_line/results_laguna/`, `racing_line/figs/fig_laguna_*.png`).

### Laguna Seca Field Validation Highlights (`racing_line/code/laguna_seca.py`)

Across 3 rigidly mounted RaceChrono sessions (`1000`, `1347`, `1501`; 2–4 s corner GPS outages, 20 seeds each, tuned once on Session `1347` Lap 2 only):

| Outage Placement | `G` (Interp) | `K` (GNSS KF) | `A` (GNSS+IMU EKF) | `K+RTS` | **`A+RTS`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Corner — Total RMSE** | 19.07 m | 27.34 m | **8.14 m** | 2.16 m | **1.80 m** |
| **Corner — Cross-Track RMSE** | 17.93 m | 22.13 m | **6.31 m** | 1.85 m | **1.22 m** (-34% vs. `K+RTS`) |
| **Random — Total RMSE** | 10.80 m | 18.54 m | **5.77 m** | 1.33 m | **1.34 m** |

- **Two-phone cross-validation (`1117` & `1347`):** Comparing Phone 1 (Google Pixel 11 Pro running RaceChrono) against Phone 2 (OnePlus 5T running `GnssLogger`) at matching whole-second GPS epochs shows cross-track disagreement jumping ~60% from straights (`2.53 m` RMS) to high-G corners (`4.12 m` RMS), directly confirming cornering GNSS degradation on real hardware.
- **Mount-shift stress test (`1117`, phone shifted laps 4–7):** Forward `A` degrades (`8.14 -> 13.89 m`, still 2.1x better than `K = 29.21 m`), while `A+RTS` (`2.34 m`) still outperforms `K+RTS` (`2.61 m`).

To reproduce the Thunderhill/Sonoma pipeline (about 30 minutes) and Laguna Seca evaluation:

```bash
bash racing_line/code/run_all.sh
python3 racing_line/code/laguna_seca.py
```
