"""Unified telemetry data loaders for RTK benchmark and consumer GNSS/IMU logs.

All loaders return a DataFrame conforming to the project's Unified Telemetry Schema:
    ['time', 'pos_E', 'pos_N', 'vx', 'vy', 'psi', 'ax', 'ay', 'yaw_rate', 'accuracy']
along with dataset-specific auxiliary columns (e.g., 'lap_number', 's_m', 'latitude', 'longitude').
"""

import numpy as np
import pandas as pd
from gnss_lib_py.utils.coordinates import LocalCoord

G0 = 9.80665

UNIFIED_COLUMNS = [
    'time',
    'pos_E',
    'pos_N',
    'vx',
    'vy',
    'psi',
    'ax',
    'ay',
    'yaw_rate',
    'accuracy',
]


def load_racechrono_v3(filepath):
    """Load a RaceChrono v3 CSV export, project to local ENU, and populate unified columns.

    Parameters
    ----------
    filepath : str or Path
        Path to the RaceChrono v3 CSV file.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with unified telemetry columns plus original RaceChrono fields.
    track_origin : tuple[float, float]
        (lat0, lon0) WGS84 origin used for the local ENU projection.
    """
    header_idx = None
    with open(filepath, 'r') as f:
        for i, line in enumerate(f):
            if line.startswith('timestamp,'):
                header_idx = i
                break

    if header_idx is None:
        raise ValueError(f"Could not locate RaceChrono CSV header start line in {filepath}.")

    df_raw = pd.read_csv(filepath, skiprows=header_idx)
    df = df_raw.iloc[2:].reset_index(drop=True)
    df = df.apply(pd.to_numeric, errors='coerce')

    # Forward-fill lap numbers across out-laps and continuous driving
    if 'lap_number' in df.columns:
        df['lap_number'] = df['lap_number'].ffill()

    # Geodetic -> local ENU using first valid GPS fix as origin
    valid_gps = df.dropna(subset=['latitude', 'longitude']).copy()
    lat0 = float(valid_gps['latitude'].iloc[0])
    lon0 = float(valid_gps['longitude'].iloc[0])
    altitudes = (
        valid_gps['altitude'].fillna(0.0).values
        if 'altitude' in valid_gps.columns
        else np.zeros(len(valid_gps))
    )

    local_coord = LocalCoord.from_geodetic(np.array([[lat0, lon0, 0.0]]))
    lla_array = np.column_stack((
        valid_gps['latitude'].values,
        valid_gps['longitude'].values,
        altitudes,
    ))
    ned = local_coord.geodetic_to_ned(lla_array)

    # NED -> ENU
    df['pos_E'] = pd.Series(ned[:, 1], index=valid_gps.index)
    df['pos_N'] = pd.Series(ned[:, 0], index=valid_gps.index)

    # Populate unified schema columns
    df['time'] = df['elapsed_time']
    df['vx'] = df['speed'] if 'speed' in df.columns else np.nan
    df['vy'] = 0.0  # RaceChrono does not log sideslip velocity

    # Convert RaceChrono bearing (deg CW from North) -> ENU heading psi (rad CCW from East)
    if 'bearing' in df.columns:
        bearing_rad = np.radians(df['bearing'].values)
        psi_enu = np.arctan2(np.cos(bearing_rad), np.sin(bearing_rad))
        df['psi'] = psi_enu
    else:
        df['psi'] = np.nan

    # Convert RaceChrono accelerations (G) -> m/s^2
    df['ax'] = df['longitudinal_acc'] * G0 if 'longitudinal_acc' in df.columns else np.nan
    df['ay'] = df['lateral_acc'] * G0 if 'lateral_acc' in df.columns else np.nan

    # Fallback yaw_rate from unwrapped ENU heading derivative when no gyro channel is present
    if 'yaw_rate' not in df.columns:
        valid_t = df['time'].notna() & df['psi'].notna()
        yaw_rate = np.full(len(df), np.nan)
        if valid_t.sum() > 2:
            t_vals = df.loc[valid_t, 'time'].values
            psi_unwrapped = np.unwrap(df.loc[valid_t, 'psi'].values)
            yaw_rate[valid_t.values] = np.gradient(psi_unwrapped, t_vals)
        df['yaw_rate'] = yaw_rate

    if 'accuracy' not in df.columns:
        df['accuracy'] = np.nan

    return df, (lat0, lon0)


def load_ddl_rtk_unified(filepath):
    """Load a Stanford DDL 200 Hz RTK-GPS CSV into the unified telemetry schema.

    Coordinate convention:
        DDL `yawAngle_rad` is CCW from North (0 = North, +pi/2 = West).
        Converted to standard ENU heading `psi` (CCW from East):
            psi = arctan2(sin(yawAngle_rad + pi/2), cos(yawAngle_rad + pi/2))
        `yawRate_radps` is already positive CCW and matches d(psi)/dt.

    Parameters
    ----------
    filepath : str or Path
        Path to the Stanford DDL CSV file.

    Returns
    -------
    df_unified : pd.DataFrame
        DataFrame with unified telemetry columns plus 's_m', 'lap_number', 've', 'vn'.
    raw : pd.DataFrame
        Original raw DataFrame for any extra vehicle dynamics channels.
    """
    raw = pd.read_csv(filepath, comment='#')

    psi_enu = np.arctan2(
        np.sin(raw['yawAngle_rad'].values + np.pi / 2.0),
        np.cos(raw['yawAngle_rad'].values + np.pi / 2.0),
    )

    lap_wraps = (raw['s_m'].diff() < -1000.0).astype(int)
    lap_number = lap_wraps.cumsum() + 1

    df_unified = pd.DataFrame({
        'time': raw['t_s'].values,
        'pos_E': raw['posE_m'].values,
        'pos_N': raw['posN_m'].values,
        'vx': raw['Vx_mps'].values,
        'vy': raw['Vy_mps'].values,
        'psi': psi_enu,
        'ax': raw['axCG_mps2'].values,
        'ay': raw['ayCG_mps2'].values,
        'yaw_rate': raw['yawRate_radps'].values,
        'accuracy': raw['posRMSerror_m'].values,
        's_m': raw['s_m'].values,
        'lap_number': lap_number.values,
        've': raw['Ve_mps'].values,
        'vn': raw['Vn_mps'].values,
    })

    return df_unified, raw


def save_unified_csv(df, filepath, float_format='%.6f'):
    """Save a unified-schema DataFrame to a compact CSV file."""
    cols = [c for c in UNIFIED_COLUMNS + ['s_m', 'lap_number', 've', 'vn'] if c in df.columns]
    df[cols].to_csv(filepath, index=False, float_format=float_format)


def load_unified_csv(filepath):
    """Load a preprocessed unified-schema CSV file."""
    return pd.read_csv(filepath)
