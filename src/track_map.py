"""OpenStreetMap (OSM) racetrack extraction and TUMFTM centerline utilities."""

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree
from gnss_lib_py.utils.coordinates import LocalCoord


def compute_telemetry_bbox(df, margin=0.002):
    """Compute a (min_lat, min_lon, max_lat, max_lon) bounding box around telemetry GPS fixes."""
    valid_gps = df.dropna(subset=['latitude', 'longitude'])
    return (
        float(valid_gps['latitude'].min() - margin),
        float(valid_gps['longitude'].min() - margin),
        float(valid_gps['latitude'].max() + margin),
        float(valid_gps['longitude'].max() + margin),
    )


def compute_track_boundaries(track_df):
    """Compute left and right track boundary coordinates from a TUMFTM centerline DataFrame."""
    sin_psi = np.sin(track_df['psi_rad'].values)
    cos_psi = np.cos(track_df['psi_rad'].values)
    left_x = track_df['x_m'].values - track_df['w_tr_left_m'].values * sin_psi
    left_y = track_df['y_m'].values + track_df['w_tr_left_m'].values * cos_psi
    right_x = track_df['x_m'].values + track_df['w_tr_right_m'].values * sin_psi
    right_y = track_df['y_m'].values - track_df['w_tr_right_m'].values * cos_psi
    return left_x, left_y, right_x, right_y


def fetch_osm_data(bbox):
    """Fetch OSM elements for bbox=(min_lat, min_lon, max_lat, max_lon).

    Uses the official OSM v0.6 map JSON API for compact bounding boxes and
    falls back to Overpass API mirrors if needed.
    """
    min_lat, min_lon, max_lat, max_lon = [float(x) for x in bbox]
    headers = {
        'User-Agent': 'RacetrackGenerator/1.0 (https://github.com)'
    }

    if (max_lat - min_lat) * (max_lon - min_lon) < 0.05:
        osm_map_url = (
            f'https://api.openstreetmap.org/api/0.6/map.json'
            f'?bbox={min_lon},{min_lat},{max_lon},{max_lat}'
        )
        try:
            print(f'Querying OSM Map API for bounding box: {(min_lat, min_lon, max_lat, max_lon)}...')
            resp = requests.get(osm_map_url, headers=headers, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            print(f'OSM Map API failed ({e}); falling back to Overpass API...')

    overpass_query = f"""[out:json][timeout:25];
    (
      way["raceway"="track"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["highway"="raceway"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["sport"="motor_racing"]({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out body;
    >;
    out skel qt;"""
    overpass_query = ' '.join(overpass_query.strip().split())

    for url in [
        'https://overpass-api.de/api/interpreter',
        'https://overpass.kumi.systems/api/interpreter',
    ]:
        try:
            print(f'Querying Overpass API ({url})...')
            resp = requests.post(url, data={'data': overpass_query}, headers=headers, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            print(f'Overpass mirror failed ({url}): {e}')

    raise RuntimeError('Failed to fetch OSM data from both OSM Map API and Overpass mirrors.')


def stitch_osm_loop(data, track_origin, telemetry_df=None):
    """Build a directed graph from OSM raceway ways and stitch the closed track loop.

    When telemetry_df (with pos_E, pos_N) is provided, selects the branch at every
    track junction that best matches the driven telemetry (filtering out Pit Road,
    Dragstrip, and unused alternate configurations).
    """
    nodes = {e['id']: (e['lat'], e['lon']) for e in data.get('elements', []) if e.get('type') == 'node'}
    excluded_names = {'pit road', 'dragstrip'}
    ways = [
        e for e in data.get('elements', [])
        if e.get('type') == 'way'
        and (
            e.get('tags', {}).get('highway') == 'raceway'
            or e.get('tags', {}).get('raceway') == 'track'
            or e.get('tags', {}).get('sport') == 'motor_racing'
        )
        and e.get('tags', {}).get('name', '').strip().lower() not in excluded_names
    ]

    if not ways:
        raise ValueError('No raceway ways found in the specified bounding box.')

    lat0, lon0 = track_origin
    local_coord = LocalCoord.from_geodetic(np.array([[float(lat0), float(lon0), 0.0]]))

    # Project all referenced OSM nodes to local ENU in one batch
    all_nids = sorted({nid for w in ways for nid in w.get('nodes', []) if nid in nodes})
    lla = np.column_stack((
        [nodes[nid][0] for nid in all_nids],
        [nodes[nid][1] for nid in all_nids],
        np.zeros(len(all_nids)),
    ))
    ned = local_coord.geodetic_to_ned(lla)
    node_xy = {nid: (float(ned[i, 1]), float(ned[i, 0])) for i, nid in enumerate(all_nids)}

    if telemetry_df is None or not {'pos_E', 'pos_N'}.issubset(telemetry_df.columns):
        main_way = max(ways, key=lambda w: len(w.get('nodes', [])))
        loop_nids = [nid for nid in main_way['nodes'] if nid in node_xy]
        return np.array([node_xy[nid] for nid in loop_nids])

    tel_xy = telemetry_df.dropna(subset=['pos_E', 'pos_N'])[['pos_E', 'pos_N']].values
    tel_tree = cKDTree(tel_xy)

    node_count = {}
    for w in ways:
        for nid in w.get('nodes', []):
            if nid in node_xy:
                node_count[nid] = node_count.get(nid, 0) + 1

    adj = {}
    segments = []
    for w in ways:
        w_nids = [nid for nid in w.get('nodes', []) if nid in node_xy]
        if len(w_nids) < 2:
            continue
        split_idxs = [0] + [i for i in range(1, len(w_nids) - 1) if node_count[w_nids[i]] > 1] + [len(w_nids) - 1]
        for a, b in zip(split_idxs[:-1], split_idxs[1:]):
            seg_nids = w_nids[a:b + 1]
            xy = np.array([node_xy[nid] for nid in seg_nids])
            dense_pts = []
            for p0, p1 in zip(xy[:-1], xy[1:]):
                d = np.hypot(p1[0] - p0[0], p1[1] - p0[1])
                n_sub = max(2, int(np.ceil(d / 5.0)) + 1)
                t = np.linspace(0.0, 1.0, n_sub)[:, None]
                dense_pts.append(p0 + t * (p1 - p0))
            dists, _ = tel_tree.query(np.vstack(dense_pts))
            seg_len = float(np.sum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))))
            seg = {
                'u': seg_nids[0],
                'v': seg_nids[-1],
                'nids': seg_nids,
                'score': float(np.mean(dists)),
                'len': seg_len,
                'way_id': w['id'],
            }
            segments.append(seg)
            adj.setdefault(seg['u'], []).append(seg)

    good_segs = [s for s in segments if s['score'] < 15.0] or segments

    start_seg = max(good_segs, key=lambda s: s['len'])
    visited_edges = {(start_seg['u'], start_seg['v'], start_seg['way_id'])}
    path_segs = [start_seg]
    curr, target = start_seg['v'], start_seg['u']

    for _ in range(200):
        if curr == target:
            break
        candidates = [
            s for s in adj.get(curr, [])
            if (s['u'], s['v'], s['way_id']) not in visited_edges
        ]
        if not candidates:
            break
        best = min(candidates, key=lambda s: s['score'])
        visited_edges.add((best['u'], best['v'], best['way_id']))
        path_segs.append(best)
        curr = best['v']

    loop_nids = list(path_segs[0]['nids'])
    for s in path_segs[1:]:
        loop_nids.extend(s['nids'][1:])

    way_ids_used = list(dict.fromkeys(s['way_id'] for s in path_segs))
    print(f'Stitched {len(loop_nids)} OSM nodes across ways {way_ids_used} (closed={loop_nids[0] == loop_nids[-1]})')
    return np.array([node_xy[nid] for nid in loop_nids])


def generate_racetrack_from_osm(
    bbox,
    track_origin,
    track_width_total=12.0,
    num_points=1000,
    save_filename=None,
    telemetry_df=None,
    plot=True,
    title='Racetrack Layout from OSM Data',
):
    """Query OSM, stitch the driven track loop in local ENU, smooth via periodic spline,
    compute TUMFTM centerline fields, and optionally save and plot the result.
    """
    data = fetch_osm_data(bbox)
    xy = stitch_osm_loop(data, track_origin, telemetry_df=telemetry_df)

    # Remove consecutive duplicates before periodic spline fitting
    diffs = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    keep = np.insert(diffs > 1e-3, 0, True)
    E_osm, N_osm = xy[keep, 0], xy[keep, 1]

    if not np.allclose([E_osm[0], N_osm[0]], [E_osm[-1], N_osm[-1]]):
        E_osm = np.append(E_osm, E_osm[0])
        N_osm = np.append(N_osm, N_osm[0])

    tck, _ = splprep([E_osm, N_osm], s=0.0, per=True)
    u_new = np.linspace(0, 1, num_points)
    smooth_E, smooth_N = splev(u_new, tck)

    dx = np.diff(smooth_E)
    dy = np.diff(smooth_N)
    segment_lengths = np.sqrt(dx**2 + dy**2)
    s_m = np.insert(np.cumsum(segment_lengths), 0, 0.0)
    print(f'Smoothed track length: {s_m[-1]:.1f} m ({s_m[-1] / 1609.344:.2f} mi)')

    psi_rad = np.arctan2(dy, dx)
    psi_rad = np.append(psi_rad, psi_rad[-1])

    dpsi = np.diff(np.unwrap(psi_rad))
    kappa = np.zeros_like(smooth_E)
    kappa[:-1] = dpsi / (segment_lengths + 1e-6)
    kappa[-1] = kappa[-2]

    tum_df = pd.DataFrame({
        's_m': s_m,
        'x_m': smooth_E,
        'y_m': smooth_N,
        'psi_rad': psi_rad,
        'kappa_radpm': kappa,
        'w_tr_right_m': np.ones_like(smooth_E) * (track_width_total / 2.0),
        'w_tr_left_m': np.ones_like(smooth_E) * (track_width_total / 2.0),
    })

    if save_filename:
        tum_df.to_csv(save_filename, index=False)
        print(f"Saved dataset to '{save_filename}'")

    if plot:
        plt.figure(figsize=(10, 8))
        plt.plot(tum_df['x_m'], tum_df['y_m'], 'g-', linewidth=2, label='OSM Centerline')

        left_x, left_y, right_x, right_y = compute_track_boundaries(tum_df)
        plt.plot(left_x, left_y, 'r--', alpha=0.6, label=f'Left Boundary ({track_width_total/2:.1f}m)')
        plt.plot(right_x, right_y, 'b--', alpha=0.6, label=f'Right Boundary ({track_width_total/2:.1f}m)')

        if telemetry_df is not None and {'pos_E', 'pos_N'}.issubset(telemetry_df.columns):
            valid_tel = telemetry_df.dropna(subset=['pos_E', 'pos_N'])
            plt.plot(
                valid_tel['pos_E'].values[::10],
                valid_tel['pos_N'].values[::10],
                'k-',
                linewidth=0.8,
                alpha=0.35,
                label='Telemetry Overlay',
            )

        plt.title(title)
        plt.xlabel('East Position (meters)')
        plt.ylabel('North Position (meters)')
        plt.axis('equal')
        plt.grid(True)
        plt.legend()
        plt.show()

    return tum_df
