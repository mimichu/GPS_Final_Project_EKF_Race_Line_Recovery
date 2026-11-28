"""Sonoma-calibrated synthetic GNSS/IMU degradation engine for RTK benchmarking.

Calibrates noise parameters directly from real consumer smartphone telemetry
(e.g., Sonoma RaceChrono CSV + OSM centerline) and applies realistic degradation
to high-precision 200 Hz RTK ground-truth data:
  1. Downsamples GNSS fixes to consumer rates (e.g., 1 Hz phone or 5 Hz external GPS)
     while keeping high-rate IMU measurements for EKF prediction.
  2. Injects 1st-order Gauss-Markov correlated multipath drift per axis (E, N),
     scaled by lateral acceleration |ay| as observed in Sonoma.
  3. Adds white measurement noise and synthesizes a realistic `accuracy` column
     so adaptive-R_k EKF logic can be benchmarked directly.
  4. Applies high-G GNSS outage masks (|ay| > threshold) to stress-test IMU
     dead-reckoning and RTS backward smoothing across corner apexes.
  5. Adds realistic smartphone-grade IMU biases (b_a, b_w) and sensor white noise.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

G0 = 9.80665


@dataclass
class NoiseProfile:
    """Empirical GNSS + IMU noise profile for synthetic RTK degradation."""
    gnss_hz: float = 5.0
    sigma_gm_m: float = 1.90          # 1-axis correlated multipath std (m)
    tau_gm_s: float = 5.0             # Gauss-Markov correlation time constant (s)
    sigma_white_m: float = 0.20       # 1-axis white GNSS fix jitter (m)
    acc_intercept_m: float = 4.39     # Baseline reported horizontal accuracy at 0 G (m)
    acc_ay_slope_m_per_g: float = 1.05  # Accuracy inflation per G of |ay| (m/G)
    acc_scatter_m: float = 0.80       # Random scatter in reported accuracy (m)
    outage_ay_g: float = 1.5          # High-G GNSS dropout threshold (G)
    # Realistic smartphone-grade IMU bias & noise
    imu_ba_mps2: float = 0.12         # Constant longitudinal accel bias (m/s^2)
    imu_bw_radps: float = 0.008       # Constant yaw-rate gyro bias (rad/s)
    imu_ax_noise_mps2: float = 0.15   # White accel noise std (m/s^2)
    imu_ay_noise_mps2: float = 0.15   # White lateral accel noise std (m/s^2)
    imu_w_noise_radps: float = 0.015  # White gyro noise std (rad/s)


def calibrate_noise_profile_from_sonoma(
    df_sonoma,
    track_df,
    gnss_hz=5.0,
    outage_ay_g=1.5,
    tau_gm_s=5.0,
):
    """Empirically calibrate a NoiseProfile from Sonoma telemetry + OSM centerline.

    Parameters
    ----------
    df_sonoma : pd.DataFrame
        Unified-schema Sonoma telemetry DataFrame (with 'lap_number', 'pos_E', 'pos_N', 'ay', 'accuracy').
    track_df : pd.DataFrame
        TUMFTM centerline DataFrame for Sonoma ('s_m', 'x_m', 'y_m', 'psi_rad', 'kappa_radpm').
    gnss_hz : float
        Target degraded GNSS fix rate (1.0 Hz matches phone GPS; 5.0 Hz matches external BT GPS).
    outage_ay_g : float
        Lateral G threshold above which GNSS fixes are dropped.
    tau_gm_s : float
        Gauss-Markov correlation time constant (s) for multipath drift.

    Returns
    -------
    profile : NoiseProfile
    stats : dict
        Summary dictionary of the measured Sonoma empirical statistics.
    """
    fly = df_sonoma.copy()
    if 'lap_number' in fly.columns:
        max_lap = int(fly['lap_number'].max())
        fly = fly[fly['lap_number'].between(2, max(2, max_lap - 1))]
    fly = fly.dropna(subset=['pos_E', 'pos_N', 'accuracy', 'ay']).copy()

    # 1. Fit reported accuracy vs |ay| (in G)
    ay_g = np.abs(fly['ay'].values) / G0
    acc = fly['accuracy'].values
    inliers = acc < np.percentile(acc, 98)
    slope, intercept = np.polyfit(ay_g[inliers], acc[inliers], 1)
    acc_scatter = float(np.std(acc[inliers] - (intercept + slope * ay_g[inliers])))

    # 2. Measure lap-to-lap cross-track spread on straight sections (|kappa| < 0.0015 rad/m)
    tree = cKDTree(track_df[['x_m', 'y_m']].values)
    _, idx = tree.query(fly[['pos_E', 'pos_N']].values)
    psi_t = track_df['psi_rad'].values[idx]
    dx = fly['pos_E'].values - track_df['x_m'].values[idx]
    dy = fly['pos_N'].values - track_df['y_m'].values[idx]
    fly['d_m'] = -dx * np.sin(psi_t) + dy * np.cos(psi_t)
    fly['s_bin'] = (track_df['s_m'].values[idx] // 10.0) * 10.0
    fly['kappa_t'] = np.abs(track_df['kappa_radpm'].values[idx])

    straights = fly[fly['kappa_t'] < 0.0015]
    lap_means = straights.groupby(['s_bin', 'lap_number'])['d_m'].mean().unstack()
    lap_std = lap_means.std(axis=1).dropna()
    sigma_gm_m = float(lap_std.median()) if len(lap_std) > 10 else 1.5

    # 3. High-frequency white jitter floor on flying laps
    e_res = fly['pos_E'].values - savgol_filter(fly['pos_E'].values, 21, 3)
    n_res = fly['pos_N'].values - savgol_filter(fly['pos_N'].values, 21, 3)
    hf_std = float(0.5 * (np.std(e_res) + np.std(n_res)))
    # Scale up slightly from 20 Hz interpolated floor to raw un-interpolated fix jitter
    sigma_white_m = max(0.15, hf_std * 2.0)

    profile = NoiseProfile(
        gnss_hz=float(gnss_hz),
        sigma_gm_m=sigma_gm_m,
        tau_gm_s=float(tau_gm_s),
        sigma_white_m=sigma_white_m,
        acc_intercept_m=float(intercept),
        acc_ay_slope_m_per_g=float(max(0.0, slope)),
        acc_scatter_m=min(acc_scatter, 1.0),
        outage_ay_g=float(outage_ay_g),
    )

    stats = {
        'acc_intercept_m': float(intercept),
        'acc_ay_slope_m_per_g': float(slope),
        'acc_scatter_m': acc_scatter,
        'straight_cross_track_std_m': sigma_gm_m,
        'sonoma_hf_jitter_m': hf_std,
        'n_straight_bins': int(len(lap_std)),
    }
    return profile, stats


def _simulate_gauss_markov(dt_arr, sigma, tau, rng):
    """Simulate a 1st-order Gauss-Markov process: b_k = phi*b_{k-1} + sigma*sqrt(1-phi^2)*w_k."""
    n = len(dt_arr)
    b = np.zeros(n)
    b[0] = rng.normal(0.0, sigma)
    for k in range(1, n):
        phi = np.exp(-max(dt_arr[k], 1e-6) / max(tau, 1e-3))
        b[k] = phi * b[k - 1] + sigma * np.sqrt(max(0.0, 1.0 - phi**2)) * rng.normal()
    return b


def degrade_rtk_dataset(df_rtk, profile=None, seed=42):
    """Generate a degraded consumer-grade GNSS + IMU dataset from 200 Hz RTK ground truth.

    Returns
    -------
    df_deg : pd.DataFrame
        Same length and timestamps as `df_rtk` (200 Hz IMU), with:
        - `gnss_pos_E`, `gnss_pos_N`: noisy GNSS fixes (NaN when no fix or during high-G outage)
        - `gnss_valid`: boolean mask of available GNSS fixes
        - `gnss_outage`: boolean mask of fixes dropped due to |ay| > outage_ay_g
        - `gnss_accuracy`: synthesized horizontal accuracy (m) reflecting |ay| inflation
        - `ax`, `ay`, `yaw_rate`: degraded IMU channels with bias + white noise
        - `true_pos_E`, `true_pos_N`, `true_vx`, `true_psi`: preserved RTK ground truth
    """
    if profile is None:
        profile = NoiseProfile()

    rng = np.random.default_rng(seed)
    n = len(df_rtk)
    t = df_rtk['time'].values
    dt_mean = float(np.median(np.diff(t)))
    stride = max(1, int(round((1.0 / profile.gnss_hz) / dt_mean)))

    # 1. Downsample mask for GNSS fix arrival times
    gnss_tick = np.zeros(n, dtype=bool)
    gnss_tick[::stride] = True

    # 2. High-G outage mask
    ay_g_true = np.abs(df_rtk['ay'].values) / G0
    high_g = ay_g_true > profile.outage_ay_g
    gnss_outage = gnss_tick & high_g
    gnss_valid = gnss_tick & (~high_g)

    # 3. Correlated 1st-order Gauss-Markov multipath drift on the GNSS ticks
    tick_idx = np.where(gnss_tick)[0]
    tick_dt = np.insert(np.diff(t[tick_idx]), 0, 1.0 / profile.gnss_hz)
    gm_E_ticks = _simulate_gauss_markov(tick_dt, profile.sigma_gm_m, profile.tau_gm_s, rng)
    gm_N_ticks = _simulate_gauss_markov(tick_dt, profile.sigma_gm_m, profile.tau_gm_s, rng)

    # Scale multipath & white noise dynamically with |ay| using Sonoma's accuracy slope
    ay_scale_ticks = 1.0 + (profile.acc_ay_slope_m_per_g / max(profile.acc_intercept_m, 1.0)) * ay_g_true[tick_idx]
    err_E_ticks = gm_E_ticks * ay_scale_ticks + rng.normal(0.0, profile.sigma_white_m * ay_scale_ticks)
    err_N_ticks = gm_N_ticks * ay_scale_ticks + rng.normal(0.0, profile.sigma_white_m * ay_scale_ticks)

    gnss_E = np.full(n, np.nan)
    gnss_N = np.full(n, np.nan)
    gnss_acc = np.full(n, np.nan)

    gnss_E[tick_idx] = df_rtk['pos_E'].values[tick_idx] + err_E_ticks
    gnss_N[tick_idx] = df_rtk['pos_N'].values[tick_idx] + err_N_ticks

    # Synthesize Sonoma-like reported horizontal accuracy (clipped >= 1.5 m)
    syn_acc = (
        profile.acc_intercept_m
        + profile.acc_ay_slope_m_per_g * ay_g_true[tick_idx]
        + rng.normal(0.0, profile.acc_scatter_m, size=len(tick_idx))
    )
    gnss_acc[tick_idx] = np.clip(syn_acc, 1.5, 15.0)

    # Mask out high-G dropouts
    gnss_E[gnss_outage] = np.nan
    gnss_N[gnss_outage] = np.nan
    gnss_acc[gnss_outage] = np.nan

    # 4. Degrade IMU channels with realistic smartphone biases + white noise
    ax_deg = df_rtk['ax'].values + profile.imu_ba_mps2 + rng.normal(0.0, profile.imu_ax_noise_mps2, size=n)
    ay_deg = df_rtk['ay'].values + rng.normal(0.0, profile.imu_ay_noise_mps2, size=n)
    w_deg = df_rtk['yaw_rate'].values + profile.imu_bw_radps + rng.normal(0.0, profile.imu_w_noise_radps, size=n)

    df_deg = pd.DataFrame({
        'time': t,
        'gnss_pos_E': gnss_E,
        'gnss_pos_N': gnss_N,
        'gnss_valid': gnss_valid,
        'gnss_outage': gnss_outage,
        'gnss_accuracy': gnss_acc,
        'ax': ax_deg,
        'ay': ay_deg,
        'yaw_rate': w_deg,
        # Ground truth preserved for exact RMSE evaluation
        'true_pos_E': df_rtk['pos_E'].values,
        'true_pos_N': df_rtk['pos_N'].values,
        'true_vx': df_rtk['vx'].values,
        'true_psi': df_rtk['psi'].values,
        's_m': df_rtk['s_m'].values if 's_m' in df_rtk.columns else np.nan,
        'lap_number': df_rtk['lap_number'].values if 'lap_number' in df_rtk.columns else 1,
    })

    return df_deg
