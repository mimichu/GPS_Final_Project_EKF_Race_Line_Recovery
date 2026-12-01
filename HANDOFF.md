# Project Handoff — EKF Trajectory Denoising & Racing Line Recovery (AA 272)

**Repository:** `ekf-racing-line-recovery`  
**Last Updated:** 2026-12-01  

This document captures the current state of the repository, all datasets and hardware collected, completed code/experiments, key quantitative findings, known caveats, and recommended next steps so any contributor or new session can pick up immediately.

---

## 1. Project Goal & Architecture

Consumer-grade smartphone motorsport telemetry (1 Hz GNSS + MEMS IMU) suffers from multi-meter position noise, multipath drift, and cornering degradation. This project builds a **track-agnostic EKF + Rauch-Tung-Striebel (RTS) backward smoother** pipeline to recover sub-meter racing lines across three tracks:

1. **Thunderhill West (Stanford DDL RTK):** Exact centimeter-level ground-truth benchmark (200 Hz RTK + IMU + CAN steering/wheel speed), synthetically degraded to consumer GNSS/IMU rates to score all estimators (`G`, `K`, `K+RTS`, `A`, `A+RTS`, `B`, `C`).
2. **Sonoma Raceway (Google Pixel 10 Pro, RaceChrono):** Real-world **GPS-only** smartphone baseline (1 Hz fixes resampled to 20 Hz, no IMU) used for noise calibration (`src/degradation.py`) and GNSS-only `K+RTS` field validation.
3. **WeatherTech Raceway Laguna Seca (Google Pixel 11 Pro + OnePlus 5T):** Real-world **GNSS + 50 Hz phone IMU** field validation (`A` / `A+RTS` vs. `K` / `K+RTS`), **two-phone independent cross-receiver validation**, and raw satellite `C/N0` diagnostics.

### Shared Schemas & Conventions
- **Unified Telemetry Schema (`data/processed/*_unified.csv`):**
  `time` (s), `pos_E`, `pos_N` (m, local ENU), `vx`, `vy` (m/s, body frame), `psi` (rad, ENU heading CCW from East: $\dot{E}=v\cos\psi, \dot{N}=v\sin\psi$), `ax`, `ay` (m/s², body frame, `+ay` = left / CCW), `yaw_rate` (rad/s, `+` CCW), `accuracy` (m), plus optional `lap_number`, `s_m`, `ve`, `vn`.
- **TUMFTM Centerline Schema (`data/*_osm_centerline.csv`):**
  `s_m, x_m, y_m, psi_rad, kappa_radpm, w_tr_right_m, w_tr_left_m`.
- **Shared Laguna Seca ENU Origin:** `(36.58675446, -121.75626825)` (Session 2 `GnssLogger` first GPS fix). `data/laguna_seca_osm_centerline.csv` and all `data/processed/laguna_seca_rc_*_unified.csv` files share this exact WGS84 ENU origin so sessions and OSM track limits align out of the box.

---

## 2. Dataset & Hardware Inventory

| Track / Dataset | Hardware & Sensors | Sessions / Laps | Repo Files | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Thunderhill West** (Stanford DDL) | 200 Hz RTK-GPS (~6 mm), IMU, CAN steering & wheel speed | 20 runs (~1.9 laps each; 1 dev + 19 held-out) | `data/processed/thunderhill_2023-10_{5,8}_unified.csv`; full PURL set via `scripts/prepare_ddl_data.py` | Exact RMSE benchmark for `G`, `K`, `K+RTS`, `A`, `A+RTS`, `B`, `C` (`run_mc.py`, `run_full.py`). |
| **Sonoma Raceway** | **Google Pixel 10 Pro** — RaceChrono (1 Hz dual-band GPS resampled to 20 Hz, med 26 sats, no IMU) | 1 session (8 laps, 6 flying) | `data/session_20260704_160236_sonoma_v3.csv`, `data/processed/sonoma_20260704_unified.csv`, `data/sonoma_reusable_osm_centerline.csv` | Calibrates `src/degradation.py`; GPS-only `K+RTS` field validation (`sonoma.py`, `sonoma.ipynb`). |
| **Laguna Seca — RaceChrono (Phone 1)** | **Google Pixel 11 Pro** — RaceChrono (1 Hz dual-band L1+L5 GNSS, med 52 sats, + ~50 Hz 3-axis Accel/Gyro/Mag, calibrated to 20 Hz body frame; no OBD-II) | 3 rigid sessions (`1000`, `1347`, `1501`; 22 timed laps) | `data/session_20261128_{1000,1347,1501}_laguna_seca_v3.csv`, `data/processed/laguna_seca_rc_{1000,1347,1501}_unified.csv`, `data/laguna_seca_osm_centerline.csv` | Real smartphone GNSS+IMU evaluation (`A` / `A+RTS` vs. `K` / `K+RTS`), corner hold-outs, and lap repeatability (`laguna_seca.py`, `laguna_seca.ipynb`). |
| **Laguna Seca — GnssLogger (Phone 2)** | **OnePlus 5T** (SD835, L1-only `1575.42`/`1602.0 MHz`, GPS+GLONASS+SBAS, med 14 sats) — Android `GnssLogger` (`Fix` + `Raw` + `Status` C/N0) | 3 sessions (`11:17`, `13:46`, `16:33`) | `data/laguna_seca_trimmed/gnss_log_*.txt`, `data/processed/laguna_seca_s{1,2,3}_unified.csv` | Independent two-phone cross-validation overlapping Pixel 11 Pro on Session `1347`; raw satellite `C/N0` / elevation / multipath diagnostics. |
| **Laguna Seca — OnePlus 5T RaceChrono (`1634`)** | **OnePlus 5T** — RaceChrono (1 Hz L1-only GPS, no IMU) | 1 session (10 timed laps; same phone & session as GnssLogger S3 `16:33`) | `data/session_20261128_1634_laguna_seca_v3.csv`, `data/processed/laguna_seca_rc_1634_unified.csv` | Adds exact `lap_number` boundaries for high-multipath Session 3; independently verified binary `.rcz` decoder (`6.8 mm` median agreement with raw Android `GnssLogger` across 1,353 epochs). |

> **Note on raw binary sessions:** Raw RaceChrono binary folders (`data/session_*/`, ~23 MB) are gitignored in `.gitignore` while their exported v3 and unified CSVs are tracked. Verified via `storageUsage` in `session.json` that no OBD-II channels (`channel_5_300_*`) were recorded in any Laguna Seca session.

---

## 3. Work Completed

### Data Ingestion & Conversion Tooling
- **`scripts/convert_racechrono_sessions.py` (stdlib-only Python):**
  - Reverse-engineered and decoded RaceChrono's raw binary `channel_*` format (little-endian `int64` timestamps/distances, `2×int32` lat/lon scaled by `6e6`, `int32` speed/alt/bearing/accuracy/accel/gyro/mag, `INT32_MAX`/`INT32_MIN` missing-value sentinel filtering).
  - Implemented per-lap closed-loop 3D gravity alignment + closed-form `SO(2)` Procrustes horizontal phone-to-vehicle IMU rotation + closed-lap $2\pi$ gyro $z$-bias removal (achieving `corr(ax) = 0.91`, `corr(ay) = 0.94`, `corr(yaw_rate) = 0.93` on rigid sessions `1000`, `1347`, `1501`).
  - Supports both IMU-equipped sessions (`1000`, `1117`, `1347`, `1501`) and GPS-only sessions (`1634`), outputting both RaceChrono v3 CSVs (`data/session_*_v3.csv`) and unified CSVs (`data/processed/laguna_seca_rc_*_unified.csv`).
- **`src/data_loader.py`:**
  - Restored missing `load_gnsslogger_fixes(filepath, provider='GPS', track_origin=None)` (matching `laguna_seca_s*_unified.csv` to 6 decimal places) so `laguna_seca.ipynb` and `scripts/trim_gnsslogger.py` run cleanly.
- **`.gitignore`:** Ignores raw binary RaceChrono folders (`data/session_*/`), raw 58-column DDL RTK downloads (`data/ddl_rtk/`, `data/VehicleDynamicsDataset_*.csv`), untrimmed `GnssLogger` logs (`data/gnss_log_*.txt`), `.DS_Store`, and WSL `*:Zone.Identifier` files while keeping exported/trimmed CSVs tracked.
- **OSM Centerlines (`src/track_map.py`):** Telemetry-guided OSM stitcher extracted both `data/sonoma_reusable_osm_centerline.csv` (`4.08 km`, `99.3%` of Sonoma flying-lap fixes within 15 m, replacing the old `3.10 km` / `66%` layout in `racing_line/code/sonoma.py` and `report/main.tex`) and `data/laguna_seca_osm_centerline.csv` (`3.60 km`, `99.1%` of Laguna Seca Session 2 fixes within 15 m).

### Estimation & Evaluation Pipeline
- **`racing_line/code/filters.py`:** Updated `ekf_A` to read `dt = float(t[1] - t[0])` dynamically and accept optional per-fix `sig_pos` + configurable IMU noise (`sig_ax`, `sig_ay`, `sig_wz`, `q_ba`, `q_bg`) — 100% backwards-compatible with Thunderhill's 100 Hz defaults while enabling 20 Hz / 50 Hz smartphone evaluation.
- **`racing_line/code/laguna_seca.py`:** Full evaluation pipeline across `G`, `K`, `K+RTS`, `A`, and `A+RTS` (tuned once on Session `1347` Lap 2 only, then frozen for all test laps & sessions). Generates:
  - `racing_line/results_laguna/summary_laguna.json` and `RESULTS_LAGUNA_SUMMARY.md`
  - 5 publication figures: `racing_line/figs/fig_laguna_{map,holdout_bars,holdout_corner,two_phone,lap_spread}.png`
- **`laguna_seca.ipynb`:** Extended with cells loading all 4 Pixel 11 Pro RaceChrono GPS+IMU sessions, running `A+RTS` vs. `K+RTS`, and plotting the Session `1347` Corkscrew two-phone overlay.
- **`README.md`:** Updated with the Datasets & Evaluation Roles table, hardware specs (Pixel 10 Pro / Pixel 11 Pro / OnePlus 5T), repo tree, and Laguna Seca results.

---

## 4. Verified Results Summary

### Cross-Track Corner Hold-Out Comparison (1 Hz GNSS, 2–4 s outages)

| Track / Dataset | Truth / Proxy | `G` (Interp) | `K` (GNSS KF) | `K+RTS` | `A` (GNSS+IMU) | **`A+RTS`** | `C` (Bicycle+RTS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Thunderhill** (19 held-out runs, 1 Hz) | 200 Hz RTK truth | 18.56 m | 31.31 m | 3.55 m | 2.17 m | **1.34 m** | 1.26 m |
| **Sonoma** (Pixel 10 Pro, GPS-only) | Withheld fixes | 21.11 m | 60.01 m | **5.37 m** *(4.36 m cross)* | — | — | — |
| **Laguna Seca** (Pixel 11 Pro, 3 rigid sessions pooled) | Withheld fixes | 19.07 m | 27.34 m | 2.16 m *(1.85 m cross)* | 8.14 m *(6.31 m cross)* | **1.80 m *(1.22 m cross)*** | — |

### Key Field Findings on Laguna Seca
1. **Phone IMU fusion beats GNSS-only on real smartphone corner outages:** Forward `A` cuts corner RMSE by **3.4×** over forward `K` (`27.34 -> 8.14 m`), and `A+RTS` cuts **cross-track corner RMSE by 34%** over `K+RTS` (`1.85 -> 1.22 m`, **14.7×** better than `G`). During a 7.5 s Andretti Hairpin outage (`fig_laguna_holdout_corner.png`), `K+RTS` cuts inside the apex while `A+RTS` tracks every withheld fix inside the OSM limits.
2. **Independent two-phone cross-validation (`1347`):** Comparing Pixel 11 Pro vs. OnePlus 5T at exact matching whole-second GPS epochs (~18 ms / ~0.5 m cabin offset, `-0.04 m/s` speed bias) shows cross-track disagreement jumping **~60% RMS from straights (`2.53 m`) to high-G corners (`4.12 m`)**, directly validating cornering GNSS degradation on real hardware without RTK.
3. **Generational GNSS hardware contrast:** Pixel 11 Pro tracks a median of **52 signals** (L1+L5 multi-constellation, `p95 acc = 5.90 m`) vs. OnePlus 5T's **14 signals** (L1-only GPS+GLONASS, `p95 acc = 12.86 m`), visibly reducing Corkscrew multipath scatter (`fig_laguna_two_phone.png`). In `GnssLogger` Session 3 (`16:33`), OnePlus median `C/N0` drops **-3.3 dB-Hz** (`32.5` $\to$ `29.2 dB-Hz`, p10 `21.1 dB-Hz`), explaining its `34.17 m` p95 scatter off the OSM centerline.

---

## 5. Known Caveats & Gotchas

- **No RTK truth at Laguna Seca or Sonoma:** Field accuracy is assessed via four complementary proxies (withheld GPS fixes, independent second phone, OSM ±6 m track limits, and NIS / implied lateral G / lap-to-lap repeatability).
- **Whole-second native GPS extraction:** In `data/processed/laguna_seca_rc_*_unified.csv`, `time` is relative to the first GPS epoch (not necessarily an integer Unix second). `laguna_seca.py` reads exact `t0_unix = timestamp - elapsed_time` from the matching v3 CSV so `unix_t = t0_unix + time` extracts exact whole-second native 1 Hz GPS epochs cleanly.
- **Python environments:** On WSL Linux, use `./env/bin/python` (has `numpy`, `pandas`, `scipy`, `matplotlib`, `gnss_lib_py`, `requests`, and `ffmpeg` at `/usr/bin/ffmpeg`; no local `pdflatex`). On macOS, system `/usr/bin/python3` has `numpy`/`pandas`/`matplotlib` (for `laguna_seca.py`), while Homebrew `/opt/homebrew/bin/python3` is stdlib-only (for `convert_racechrono_sessions.py`).

---

## 6. Reproducibility Commands

```bash
# 1. Re-export RaceChrono binary sessions (if raw data/session_*/ folders are present locally)
python3 scripts/convert_racechrono_sessions.py              # 20 Hz v3 + 20 Hz unified
python3 scripts/convert_racechrono_sessions.py --unified-hz 50  # optional 50 Hz native IMU rate

# 2. Run full Laguna Seca EKF/RTS evaluation & generate figs/fig_laguna_*.png
/usr/bin/python3 racing_line/code/laguna_seca.py

# 3. Run Thunderhill + Sonoma benchmark suite (requires PURL CSVs in data/ddl_rtk/)
bash racing_line/code/run_all.sh
```

---

## 7. Recommended Next Steps

1. **Integrate Laguna Seca into the ION LaTeX report (`racing_line/report/main.tex`):**
   - Copy `racing_line/figs/fig_laguna_*.png` to `racing_line/report/figures/`, add a LaTeX table (`tab_laguna.tex`) from `racing_line/results_laguna/summary_laguna.json`, and add a subsection highlighting `A+RTS` vs. `K+RTS` on real smartphone IMU data, the Andretti Hairpin outage figure, and the Pixel 11 Pro vs. OnePlus 5T two-phone comparison.
2. **Optional 50 Hz IMU ablation:** Re-export Laguna Seca unified CSVs at `--unified-hz 50` and compare `A` / `A+RTS` at 50 Hz vs. 20 Hz to test if higher IMU rate further improves forward dead-reckoning.
3. **Frenet coaching metrics (`src/frenet.py`, `src/optimal_line.py`):** If needed for the final presentation/demo, compute per-corner apex offset $\Delta d(s)$ and sector time delta $\Delta t(s)$ across the 20+ Laguna Seca flying laps using `data/laguna_seca_osm_centerline.csv`.
4. **Compile updated PDF:** Recompile `racing_line/report/main.pdf` on a machine with TeX Live (or Overleaf) once Laguna Seca results & figures are added to `main.tex`. *(Note: `.gitignore` hygiene—`.DS_Store`, `data/session_*/`, `data/gnss_log_*.txt`, `data/ddl_rtk/`—is already complete.)*
