#!/usr/bin/env python3
"""Download Stanford DDL 200 Hz RTK-GPS CSVs from SDR and convert them to compact unified CSVs.

Source dataset: https://purl.stanford.edu/hh613qz0317

Usage:
    # Download & convert the two primary ~1.9-lap Thunderhill West runs (default):
    python scripts/prepare_ddl_data.py

    # Download & convert all 22 CSVs in the SDR archive:
    python scripts/prepare_ddl_data.py --all

    # Convert already-downloaded local CSVs without hitting the network:
    python scripts/prepare_ddl_data.py --convert-only
"""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

# Allow running directly as `python scripts/prepare_ddl_data.py` from repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_ddl_rtk_unified, load_racechrono_v3, save_unified_csv

SDR_META_URL = 'https://purl.stanford.edu/hh613qz0317.json'
SDR_FILE_BASE = 'https://stacks.stanford.edu/file/druid:hh613qz0317/'

DEFAULT_DDL_FILES = [
    'VehicleDynamicsDataset/Oct2023/2023-10_8.csv',
    'VehicleDynamicsDataset/Oct2023/2023-10_5.csv',
]


def list_all_sdr_csvs():
    """Fetch the full list of CSV paths from the Stanford Digital Repository JSON metadata."""
    resp = requests.get(SDR_META_URL, timeout=30)
    resp.raise_for_status()
    meta = resp.json()

    csvs = []

    def walk(obj):
        if isinstance(obj, dict):
            if 'filename' in obj and obj['filename'].endswith('.csv'):
                csvs.append(obj['filename'])
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for x in obj:
                walk(x)

    walk(meta)
    return sorted(csvs)


def download_file(remote_path, raw_dir):
    """Download a single CSV from SDR if not already present locally."""
    local_name = os.path.basename(remote_path)
    out_path = raw_dir / local_name
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        return out_path, f'SKIP {local_name} (already exists)'

    url = SDR_FILE_BASE + remote_path
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(out_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    return out_path, f'OK   {local_name} ({out_path.stat().st_size / 1e6:.2f} MB)'


def convert_ddl_file(raw_path, processed_dir):
    """Convert a raw 58-column DDL CSV into the compact unified-schema CSV."""
    stem = raw_path.stem  # e.g. '2023-10_8'
    out_path = processed_dir / f'thunderhill_{stem}_unified.csv'
    df, _ = load_ddl_rtk_unified(raw_path)
    save_unified_csv(df, out_path)
    src_mb = raw_path.stat().st_size / 1e6
    dst_mb = out_path.stat().st_size / 1e6
    print(f'CONVERTED {out_path.name:40s} | {src_mb:5.2f} MB -> {dst_mb:5.2f} MB ({src_mb / dst_mb:.1f}x smaller)')
    return out_path


def main():
    parser = argparse.ArgumentParser(description='Download and convert Stanford DDL RTK datasets.')
    parser.add_argument('--all', action='store_true', help='Download & convert all 22 CSVs from SDR.')
    parser.add_argument('--convert-only', action='store_true', help='Skip downloading; convert existing files.')
    parser.add_argument('--include-sonoma', action='store_true', help='Also convert data/session_*_sonoma_v3.csv.')
    parser.add_argument('--workers', type=int, default=4, help='Parallel download workers.')
    args = parser.parse_args()

    raw_dir = REPO_ROOT / 'data' / 'ddl_rtk'
    processed_dir = REPO_ROOT / 'data' / 'processed'
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if args.convert_only:
        if args.all:
            raw_files = sorted(raw_dir.glob('*.csv'))
        else:
            raw_files = [raw_dir / os.path.basename(p) for p in DEFAULT_DDL_FILES]
            raw_files = [p for p in raw_files if p.exists()]
    else:
        remote_files = list_all_sdr_csvs() if args.all else DEFAULT_DDL_FILES
        print(f'Downloading {len(remote_files)} file(s) from Stanford SDR to {raw_dir}...')
        raw_files = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for out_path, msg in ex.map(lambda p: download_file(p, raw_dir), remote_files):
                print(msg)
                raw_files.append(out_path)

    for raw_path in raw_files:
        convert_ddl_file(raw_path, processed_dir)

    if args.include_sonoma:
        sonoma_raw = REPO_ROOT / 'data' / 'session_20260704_160236_sonoma_v3.csv'
        if sonoma_raw.exists():
            sonoma_out = processed_dir / 'sonoma_20260704_unified.csv'
            df_s, _ = load_racechrono_v3(sonoma_raw)
            save_unified_csv(df_s, sonoma_out)
            print(f'CONVERTED {sonoma_out.name:40s} | {sonoma_out.stat().st_size / 1e6:5.2f} MB')


if __name__ == '__main__':
    main()
