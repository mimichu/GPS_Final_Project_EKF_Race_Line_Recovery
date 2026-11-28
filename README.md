# EKF Trajectory Denoising & Racing Line Recovery

**Course:** AA 272  
**Repository:** `ekf-racing-line-recovery`

## Overview
Consumer-grade motorsport telemetry (1–20 Hz smartphone GNSS/IMU loggers) suffers from multi-meter position noise, multipath drift, and tracking degradation during high-G cornering. This project builds a track-agnostic **Extended Kalman Filter (EKF) + Rauch-Tung-Striebel (RTS) Backward Smoother** pipeline to fuse noisy GNSS fixes with IMU measurements, recover sub-meter racing lines, and extract Frenet-frame driver coaching metrics ($\Delta d$ apex offset and $\Delta t$ sector delta).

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
│   ├── processed/                                  # Compact unified-schema CSVs (~5.6x smaller, git-friendly)
│   │   ├── thunderhill_2023-10_8_unified.csv       # 200 Hz Thunderhill West (~1.9 laps, primary benchmark)
│   │   ├── thunderhill_2023-10_5_unified.csv       # 200 Hz Thunderhill West (~1.9 laps, cross-validation)
│   │   └── sonoma_20260704_unified.csv             # 20 Hz Sonoma RaceChrono field log
│   ├── sonoma_reusable_osm_centerline.csv          # Extracted Sonoma Full layout (TUMFTM schema)
│   └── ddl_rtk/                                    # Raw 58-column Stanford DDL downloads (gitignored)
├── scripts/
│   └── prepare_ddl_data.py                         # Downloads Stanford SDR RTK CSVs & converts to data/processed/
├── src/
│   ├── data_loader.py                              # Unified loaders (RTK, RaceChrono) [implemented]
│   ├── track_map.py                                # Telemetry-guided OSM track stitcher [implemented]
│   ├── degradation.py                              # Empirically calibrated GNSS/IMU degradation [implemented]
│   ├── ekf.py                                      # 6-state kinematic EKF with adaptive R_k [planned]
│   ├── smoother.py                                 # RTS backward smoother [planned]
│   ├── frenet.py                                   # Windowed arc-length Frenet projection [planned]
│   └── optimal_line.py                             # Minimum-curvature racing line optimizer [planned]
├── thunderhill.ipynb                               # 200 Hz RTK-GPS benchmark & EKF/RTS validation
├── sonoma.ipynb                                    # Sonoma RaceChrono field log, OSM layout & replay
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

`racing_line/` contains Chuer's EKF/RTS racing-line recovery pipeline, imported with its full git history:

- **Filters:** A — GNSS/INS EKF; B — kinematic-bicycle EKF; C — bicycle EKF + RTS smoother; plus the GNSS-only KF used on the Sonoma log.
- **Experiments** on the full PURL Thunderhill dataset and on the Sonoma smartphone log, with results, figures, and the ION-format report source (`racing_line/report/`).

To reproduce everything (about 30 minutes), place the PURL CSVs as described in [`racing_line/README.md`](racing_line/README.md), then run:

```bash
bash racing_line/code/run_all.sh
```
