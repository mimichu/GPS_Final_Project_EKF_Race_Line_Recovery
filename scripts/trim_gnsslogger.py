#!/usr/bin/env python3
"""Trim Android GnssLogger .txt files to their active on-track session windows
and export compact unified-schema CSVs.

Usage:
    python scripts/trim_gnsslogger.py
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_gnsslogger_fixes, save_unified_csv

# WeatherTech Raceway Laguna Seca bounding box (excludes Highway 68 / off-site driving)
LAGUNA_SECA_BBOX = (36.577, -121.760, 36.591, -121.747)


def find_on_track_window(
    df,
    bbox=LAGUNA_SECA_BBOX,
    speed_thresh_mps=12.0,
    min_session_peak_mps=28.0,
    max_gap_s=300.0,
    buffer_s=20.0,
):
    """Return (start_ms, end_ms) for the active track session inside `bbox`.

    Splits high-speed segments separated by > `max_gap_s` (e.g., long paddock waits
    before driving out of the facility) and keeps only clusters reaching track speed
    (>= `min_session_peak_mps`, ~100 km/h).
    """
    min_lat, min_lon, max_lat, max_lon = bbox
    in_bbox = (
        (df['latitude'] >= min_lat) & (df['latitude'] <= max_lat) &
        (df['longitude'] >= min_lon) & (df['longitude'] <= max_lon)
    )
    on_track_fast = in_bbox & (df['vx'].fillna(0.0) >= speed_thresh_mps)
    if not on_track_fast.any():
        raise ValueError('No high-speed on-track samples found inside the specified bounding box.')

    idx_fast = np.where(on_track_fast.values)[0]
    t_s = df['time'].values[idx_fast]
    splits = np.where(np.diff(t_s) > max_gap_s)[0] + 1
    clusters = np.split(idx_fast, splits)

    # Keep clusters that reach genuine track speed (>= 100 km/h)
    track_clusters = [c for c in clusters if df['vx'].values[c].max() >= min_session_peak_mps]
    if not track_clusters:
        track_clusters = [max(clusters, key=len)]

    # Pick the longest track cluster (covers brief pit stops < max_gap_s, excludes exit drives)
    best = max(track_clusters, key=len)
    start_ms = float(df['unix_time_ms'].values[best[0]]) - buffer_s * 1000.0
    end_ms = float(df['unix_time_ms'].values[best[-1]]) + buffer_s * 1000.0
    return start_ms, end_ms


def trim_gnsslogger_file(src_path, dst_path, start_ms, end_ms):
    """Stream-filter a GnssLogger .txt file, keeping all '#' headers and records in [start_ms, end_ms]."""
    kept = 0
    dropped = 0
    with open(src_path, 'r', errors='ignore') as fin, open(dst_path, 'w') as fout:
        for line in fin:
            if line.startswith('#') or not line.strip():
                fout.write(line)
                continue
            parts = line.split(',')
            tag = parts[0]
            if tag == 'Nav':
                fout.write(line)
                kept += 1
                continue
            ts_idx = 8 if tag == 'Fix' else 1
            if len(parts) <= ts_idx or not parts[ts_idx]:
                dropped += 1
                continue
            try:
                ts_ms = float(parts[ts_idx])
            except ValueError:
                dropped += 1
                continue
            if start_ms <= ts_ms <= end_ms:
                fout.write(line)
                kept += 1
            else:
                dropped += 1
    return kept, dropped


def main():
    parser = argparse.ArgumentParser(description='Trim Laguna Seca GnssLogger .txt files to on-track windows.')
    parser.add_argument('--buffer-s', type=float, default=20.0, help='Seconds of buffer before/after on-track driving.')
    parser.add_argument('--speed-mps', type=float, default=12.0, help='Speed threshold (m/s) for on-track detection.')
    args = parser.parse_args()

    raw_files = sorted(glob.glob(str(REPO_ROOT / 'data' / 'gnss_log_*.txt')))
    if not raw_files:
        print('No data/gnss_log_*.txt files found.')
        return

    trimmed_dir = REPO_ROOT / 'data' / 'laguna_seca_trimmed'
    processed_dir = REPO_ROOT / 'data' / 'processed'
    trimmed_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    for idx, src in enumerate(raw_files, start=1):
        src_path = Path(src)
        df_full, _ = load_gnsslogger_fixes(src_path, provider='GPS')
        t0_ms = float(df_full['unix_time_ms'].iloc[0])
        full_dur = float(df_full['time'].max())

        start_ms, end_ms = find_on_track_window(
            df_full,
            bbox=LAGUNA_SECA_BBOX,
            speed_thresh_mps=args.speed_mps,
            buffer_s=args.buffer_s,
        )

        dst_txt = trimmed_dir / f'{src_path.stem}_trimmed.txt'
        kept, dropped = trim_gnsslogger_file(src_path, dst_txt, start_ms, end_ms)

        # Reload trimmed file and save compact unified CSV
        df_trim, _ = load_gnsslogger_fixes(dst_txt, provider='GPS')
        dst_csv = processed_dir / f'laguna_seca_s{idx}_unified.csv'
        save_unified_csv(df_trim, dst_csv)

        dist_km = float(np.sum(np.hypot(np.diff(df_trim['pos_E']), np.diff(df_trim['pos_N'])))) / 1000.0
        src_mb = src_path.stat().st_size / 1e6
        dst_mb = dst_txt.stat().st_size / 1e6
        csv_kb = dst_csv.stat().st_size / 1e3
        print(
            f'Session {idx}: {src_path.name}\n'
            f'  Window   : t=[{(start_ms - t0_ms)/1000:.1f}s .. {(end_ms - t0_ms)/1000:.1f}s] '
            f'({(end_ms - start_ms)/60000:.1f} min kept of {full_dur/60:.1f} min)\n'
            f'  Trimmed  : {dst_txt.name} ({src_mb:.2f} MB -> {dst_mb:.2f} MB, kept {kept:,} / dropped {dropped:,} lines)\n'
            f'  Unified  : {dst_csv.name} ({csv_kb:.1f} KB, {len(df_trim):,} GPS fixes, {dist_km:.2f} km ~ {dist_km/3.602:.1f} laps, max {df_trim["vx"].max()*3.6:.1f} km/h)'
        )


if __name__ == '__main__':
    main()
