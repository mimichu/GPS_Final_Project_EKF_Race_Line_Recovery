#!/usr/bin/env python3
"""Convert raw RaceChrono binary session directories (`data/session_*`) into:
  1. RaceChrono Format 3 CSVs (`data/session_<date>_<time>_<track>_v3.csv`)
     matching the structure of `data/session_20260704_160236_sonoma_v3.csv`,
     plus raw 3-axis phone IMU channels when present.
  2. Compact Unified Telemetry Schema CSVs (`data/processed/<track>_rc_<time>_unified.csv`)
     conforming to the repo's Unified Telemetry Schema:
       time,pos_E,pos_N,vx,vy,psi,ax,ay,yaw_rate,accuracy,lap_number

Binary channel layout (little-endian, headerless):
  GPS (device 100, type 1):
    channel_1_100_0_1_1     : int64   unix timestamp [ms]
    channel_1_100_0_2_1     : int64   distance traveled [mm]
    channel_1_100_0_3_1     : 2xint32 (latitude, longitude) [deg * 6_000_000]
    channel_1_100_0_4_0     : int32   speed [mm/s]
    channel_1_100_0_5_0     : int32   altitude [mm]
    channel_1_100_0_6_0     : int32   bearing [mdeg, CW from North]
    channel_1_100_0_30002_0 : int32   satellites [count]
    channel_1_100_0_30003_0 : int32   fix_type [enum]
    channel_1_100_0_30007_0 : int32   horizontal accuracy [mm]
  Accelerometer (device 200, type 2, ~50 Hz):
    channel_2_200_0_1_1     : int64   unix timestamp [ms]
    channel_2_200_0_{9,10,11}_0 : int32 x, y, z specific force [mm/s^2]
  Gyroscope (device 201, type 3, ~50 Hz):
    channel_3_201_0_1_1     : int64   unix timestamp [ms]
    channel_3_201_0_{12,13,14}_0 : int32 x, y, z angular rate [mdeg/s]
  Magnetometer (device 202, type 8, ~50 Hz):
    channel_8_202_0_1_1     : int64   unix timestamp [ms]
    channel_8_202_0_{28,29,30}_0 : int32 x, y, z magnetic field [1e-4 uT]

Usage:
    python3 scripts/convert_racechrono_sessions.py
    python3 scripts/convert_racechrono_sessions.py --unified-hz 50
"""

import argparse
import bisect
import datetime
import json
import math
import os
import struct
from pathlib import Path

G0 = 9.80665

# WGS84 ellipsoid constants (matches gnss_lib_py LocalCoord.geodetic_to_ned)
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

# Shared Laguna Seca ENU origin used by data/laguna_seca_osm_centerline.csv
# (first GPS fix of GnssLogger Session 2 in laguna_seca.ipynb)
LAGUNA_SECA_ORIGIN = (36.58675446, -121.75626825, 0.0)


def read_bin(path, fmt):
    """Read a headerless little-endian binary channel file."""
    raw = Path(path).read_bytes()
    sz = struct.calcsize(fmt)
    n = len(raw) // sz
    if len(fmt) == 1:
        return [x[0] for x in struct.iter_unpack("<" + fmt, raw[: n * sz])]
    return list(struct.iter_unpack("<" + fmt, raw[: n * sz]))


def geodetic_to_ecef(lat_deg, lon_deg, alt_m):
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    so, co = math.sin(lon), math.cos(lon)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)
    x = (n + alt_m) * cl * co
    y = (n + alt_m) * cl * so
    z = (n * (1.0 - WGS84_E2) + alt_m) * sl
    return x, y, z


class LocalENU:
    """Exact WGS84 Geodetic -> Local ENU transformer (matches LocalCoord)."""

    def __init__(self, lat0_deg, lon0_deg, alt0_m=0.0):
        self.lat0 = lat0_deg
        self.lon0 = lon0_deg
        self.alt0 = alt0_m
        self.x0, self.y0, self.z0 = geodetic_to_ecef(lat0_deg, lon0_deg, alt0_m)
        lat = math.radians(lat0_deg)
        lon = math.radians(lon0_deg)
        self.sl, self.cl = math.sin(lat), math.cos(lat)
        self.so, self.co = math.sin(lon), math.cos(lon)

    def to_enu(self, lat_deg, lon_deg, alt_m=0.0):
        x, y, z = geodetic_to_ecef(lat_deg, lon_deg, alt_m)
        dx, dy, dz = x - self.x0, y - self.y0, z - self.z0
        east = -self.so * dx + self.co * dy
        north = -self.sl * self.co * dx - self.sl * self.so * dy + self.cl * dz
        up = self.cl * self.co * dx + self.cl * self.so * dy + self.sl * dz
        return east, north, up


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross3(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm3(a):
    return math.sqrt(dot3(a, a))


def scale3(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def sub3(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def load_raw_session(session_dir):
    """Parse all binary channels and metadata from a raw RaceChrono session folder."""
    d = Path(session_dir)
    meta = json.loads((d / "session.json").read_text())

    gps_t = read_bin(d / "channel_1_100_0_1_1", "q")
    gps_dist = [x / 1000.0 for x in read_bin(d / "channel_1_100_0_2_1", "q")]
    gps_pos = read_bin(d / "channel_1_100_0_3_1", "ii")
    gps_lat = [p[0] / 6_000_000.0 for p in gps_pos]
    gps_lon = [p[1] / 6_000_000.0 for p in gps_pos]
    def _decode_i32(path, scale=1000.0):
        return [
            float("nan") if x in (2147483647, -2147483648) else x / scale
            for x in read_bin(path, "i")
        ]

    gps_spd = _decode_i32(d / "channel_1_100_0_4_0", 1000.0)
    gps_alt = _decode_i32(d / "channel_1_100_0_5_0", 1000.0)
    gps_brg = _decode_i32(d / "channel_1_100_0_6_0", 1000.0)
    gps_sat = _decode_i32(d / "channel_1_100_0_30002_0", 1.0)
    gps_fix = _decode_i32(d / "channel_1_100_0_30003_0", 1.0)
    gps_acc = _decode_i32(d / "channel_1_100_0_30007_0", 1000.0)

    # Compute GPS update rate [Hz] per epoch
    gps_rate = [None] * len(gps_t)
    for i in range(1, len(gps_t)):
        dt_s = (gps_t[i] - gps_t[i - 1]) / 1000.0
        if dt_s > 0:
            gps_rate[i] = round(1.0 / dt_s, 3)

    data = {
        "meta": meta,
        "gps": {
            "t_ms": gps_t,
            "dist": gps_dist,
            "lat": gps_lat,
            "lon": gps_lon,
            "spd": gps_spd,
            "alt": gps_alt,
            "brg": gps_brg,
            "sat": gps_sat,
            "fix": gps_fix,
            "acc": gps_acc,
            "rate": gps_rate,
        },
        "acc": None,
        "gyr": None,
        "mag": None,
    }

    if (d / "channel_2_200_0_1_1").exists():
        data["acc"] = {
            "t_ms": read_bin(d / "channel_2_200_0_1_1", "q"),
            "x": [x / 1000.0 for x in read_bin(d / "channel_2_200_0_9_0", "i")],
            "y": [x / 1000.0 for x in read_bin(d / "channel_2_200_0_10_0", "i")],
            "z": [x / 1000.0 for x in read_bin(d / "channel_2_200_0_11_0", "i")],
        }
    if (d / "channel_3_201_0_1_1").exists():
        data["gyr"] = {
            "t_ms": read_bin(d / "channel_3_201_0_1_1", "q"),
            "x": [x / 1000.0 for x in read_bin(d / "channel_3_201_0_12_0", "i")],
            "y": [x / 1000.0 for x in read_bin(d / "channel_3_201_0_13_0", "i")],
            "z": [x / 1000.0 for x in read_bin(d / "channel_3_201_0_14_0", "i")],
        }
    if (d / "channel_8_202_0_1_1").exists():
        data["mag"] = {
            "t_ms": read_bin(d / "channel_8_202_0_1_1", "q"),
            "x": [x / 10000.0 for x in read_bin(d / "channel_8_202_0_28_0", "i")],
            "y": [x / 10000.0 for x in read_bin(d / "channel_8_202_0_29_0", "i")],
            "z": [x / 10000.0 for x in read_bin(d / "channel_8_202_0_30_0", "i")],
        }
    return data


def interp_linear(ts, vals, t_query):
    """Linearly interpolate vals(ts) at t_query, clamping at endpoints."""
    if t_query <= ts[0]:
        return vals[0]
    if t_query >= ts[-1]:
        return vals[-1]
    idx = bisect.bisect_right(ts, t_query)
    t0, t1 = ts[idx - 1], ts[idx]
    if t1 == t0:
        return vals[idx]
    alpha = (t_query - t0) / (t1 - t0)
    return vals[idx - 1] + alpha * (vals[idx] - vals[idx - 1])


def interp_zoh(ts, vals, t_query):
    """Zero-order hold (previous sample) of vals(ts) at t_query."""
    if t_query < ts[0]:
        return vals[0]
    idx = bisect.bisect_right(ts, t_query) - 1
    return vals[max(0, min(idx, len(vals) - 1))]


def boxcar_mean_3(t_ms, x, y, z, t_query_ms, half_win_ms):
    """Anti-aliased boxcar mean of a 3-axis stream over [t-hw, t+hw], falling back to linear interp."""
    l = bisect.bisect_left(t_ms, t_query_ms - half_win_ms)
    r = bisect.bisect_right(t_ms, t_query_ms + half_win_ms)
    if r > l:
        inv = 1.0 / (r - l)
        return (
            sum(x[l:r]) * inv,
            sum(y[l:r]) * inv,
            sum(z[l:r]) * inv,
        )
    return (
        interp_linear(t_ms, x, t_query_ms),
        interp_linear(t_ms, y, t_query_ms),
        interp_linear(t_ms, z, t_query_ms),
    )


def fit_lap_imu_frame(data, t0_ms, t1_ms, circuit_dir_sign=+1.0):
    """Estimate phone-to-vehicle rotation (u_fwd, u_left, u_up), gravity vector, and gyro z-bias
    over a complete closed lap [t0_ms, t1_ms].

    circuit_dir_sign: +1.0 for CCW track (Laguna Seca), -1.0 for CW track.
    Returns dict with g_vec, u_fwd, u_left, u_up, b_gz_radps, corr_ax, corr_ay, corr_yr.
    """
    gps = data["gps"]
    acc = data["acc"]
    gyr = data["gyr"]

    # 1. Closed-loop mean specific force -> gravity vector (+g * u_up)
    ia0 = bisect.bisect_left(acc["t_ms"], t0_ms)
    ia1 = bisect.bisect_right(acc["t_ms"], t1_ms)
    na = max(1, ia1 - ia0)
    g_vec = (
        sum(acc["x"][ia0:ia1]) / na,
        sum(acc["y"][ia0:ia1]) / na,
        sum(acc["z"][ia0:ia1]) / na,
    )
    gn = norm3(g_vec)
    u_up = scale3(g_vec, 1.0 / gn)

    # 2. Gyro bias along u_up using exact 2*pi closed-lap heading closure
    ig0 = bisect.bisect_left(gyr["t_ms"], t0_ms)
    ig1 = bisect.bisect_right(gyr["t_ms"], t1_ms)
    raw_dpsi = 0.0
    for i in range(ig0, max(ig0, ig1 - 1)):
        dt_s = (gyr["t_ms"][i + 1] - gyr["t_ms"][i]) / 1000.0
        w_rad = (
            math.radians(gyr["x"][i]),
            math.radians(gyr["y"][i]),
            math.radians(gyr["z"][i]),
        )
        raw_dpsi += dot3(u_up, w_rad) * dt_s
    lap_dur_s = max(1.0, (gyr["t_ms"][min(ig1 - 1, len(gyr["t_ms"]) - 1)] - gyr["t_ms"][ig0]) / 1000.0)
    b_gz_radps = (raw_dpsi - circuit_dir_sign * 2.0 * math.pi) / lap_dur_s

    # 3. Horizontal orthonormal basis (e1, e2) with e1 x e2 = u_up
    ref = (1.0, 0.0, 0.0) if abs(u_up[0]) < 0.8 else (0.0, 1.0, 0.0)
    e1 = sub3(ref, scale3(u_up, dot3(ref, u_up)))
    e1 = scale3(e1, 1.0 / norm3(e1))
    e2 = cross3(u_up, e1)

    # 4. Closed-form SO(2) Procrustes fit against 1 Hz GPS (dv/dt, v * dpsi/dt)
    igps0 = bisect.bisect_left(gps["t_ms"], t0_ms)
    igps1 = bisect.bisect_right(gps["t_ms"], t1_ms)
    c_cos, c_sin = 0.0, 0.0
    pairs = []
    yr_pairs = []
    for k in range(max(1, igps0 + 1), min(len(gps["t_ms"]) - 1, igps1 - 1)):
        dt_s = (gps["t_ms"][k + 1] - gps["t_ms"][k - 1]) / 1000.0
        if dt_s <= 0.0 or dt_s > 3.0:
            continue
        ax_ref = (gps["spd"][k + 1] - gps["spd"][k - 1]) / dt_s
        db = gps["brg"][k + 1] - gps["brg"][k - 1]
        while db > 180.0:
            db -= 360.0
        while db < -180.0:
            db += 360.0
        yr_ref = -math.radians(db) / dt_s  # CCW positive
        ay_ref = gps["spd"][k] * yr_ref

        m_acc = boxcar_mean_3(acc["t_ms"], acc["x"], acc["y"], acc["z"], gps["t_ms"][k], 500)
        kin = sub3(m_acc, g_vec)
        f1, f2 = dot3(e1, kin), dot3(e2, kin)
        # u_fwd = cos(th)*e1 + sin(th)*e2, u_left = -sin(th)*e1 + cos(th)*e2
        # ax_imu = cos(th)*f1 + sin(th)*f2, ay_imu = -sin(th)*f1 + cos(th)*f2
        c_cos += f1 * ax_ref + f2 * ay_ref
        c_sin += f2 * ax_ref - f1 * ay_ref
        pairs.append((f1, f2, ax_ref, ay_ref))

        m_gyr = boxcar_mean_3(gyr["t_ms"], gyr["x"], gyr["y"], gyr["z"], gps["t_ms"][k], 500)
        yr_imu = dot3(u_up, tuple(math.radians(v) for v in m_gyr)) - b_gz_radps
        yr_pairs.append((yr_imu, yr_ref))

    th = math.atan2(c_sin, c_cos)
    ct, st = math.cos(th), math.sin(th)
    u_fwd = (ct * e1[0] + st * e2[0], ct * e1[1] + st * e2[1], ct * e1[2] + st * e2[2])
    u_left = (-st * e1[0] + ct * e2[0], -st * e1[1] + ct * e2[1], -st * e1[2] + ct * e2[2])

    def corr(xs, ys):
        den = math.sqrt(sum(a * a for a in xs) * sum(b * b for b in ys))
        return sum(a * b for a, b in zip(xs, ys)) / den if den > 1e-12 else float("nan")

    ax_i = [ct * f1 + st * f2 for f1, f2, _, _ in pairs]
    ay_i = [-st * f1 + ct * f2 for f1, f2, _, _ in pairs]
    ax_g = [axr for _, _, axr, _ in pairs]
    ay_g = [ayr for _, _, _, ayr in pairs]
    return {
        "t0_ms": t0_ms,
        "t1_ms": t1_ms,
        "g_vec": g_vec,
        "u_fwd": u_fwd,
        "u_left": u_left,
        "u_up": u_up,
        "b_gz_radps": b_gz_radps,
        "corr_ax": corr(ax_i, ax_g),
        "corr_ay": corr(ay_i, ay_g),
        "corr_yr": corr([p[0] for p in yr_pairs], [p[1] for p in yr_pairs]),
    }


def build_imu_calibration(data):
    """Build per-lap phone-to-vehicle IMU calibration table across complete laps."""
    if data["acc"] is None or data["gyr"] is None:
        return []
    laps = [l for l in data["meta"].get("laps", []) if "finishTimestamp" in l]
    # Prefer flying laps (lap >= 2); fall back to all complete laps if < 2 laps
    cal_laps = [l for l in laps if l["number"] >= 2] or laps
    cal_table = []
    for l in cal_laps:
        cal = fit_lap_imu_frame(data, l["startTimestamp"], l["finishTimestamp"])
        cal["lap"] = l["number"]
        cal_table.append(cal)
    return cal_table


def select_cal(cal_table, t_ms):
    """Select the calibration entry covering t_ms (clamping to first/last flying lap)."""
    if not cal_table:
        return None
    for c in cal_table:
        if c["t0_ms"] <= t_ms < c["t1_ms"]:
            return c
    if t_ms < cal_table[0]["t0_ms"]:
        return cal_table[0]
    return cal_table[-1]


def lap_number_at(laps, t_ms):
    """Return RaceChrono lap_number (int) at timestamp t_ms, or None before Lap 1."""
    lap_num = None
    for l in laps:
        if t_ms >= l["startTimestamp"]:
            lap_num = l["number"]
        else:
            break
    return lap_num


def build_timeline_ms(data, hz=20, include_lap_marks=True):
    """Build a uniform grid at `hz` aligned to whole seconds (preserving exact native 1 Hz GPS epochs),
    optionally inserting exact lap start/finish timestamps (matching RaceChrono v3 CSV)."""
    gps_t = data["gps"]["t_ms"]
    t_start = gps_t[0]
    t_end = gps_t[-1]
    step_ms = int(round(1000 / hz))
    # First grid tick strictly >= t_start on the step_ms modulo grid
    first_tick = ((t_start + step_ms - 1) // step_ms) * step_ms
    ticks = set(range(first_tick, t_end + 1, step_ms))
    if include_lap_marks:
        for l in data["meta"].get("laps", []):
            for key in ("startTimestamp", "finishTimestamp"):
                if key in l and t_start <= l[key] <= t_end:
                    ticks.add(int(l[key]))
    return sorted(ticks)


def fmt_num(val, ndigits=5):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = f"{val:.{ndigits}f}"
    if "." in s:
        s = s.rstrip("0")
        if s.endswith("."):
            s += "0"
    return s


def compute_gps_kinematics(gps):
    """Compute GPS-derived (ax_mps2, ay_mps2, yaw_rate_radps) at native GPS epochs
    for GPS-only sessions (matching load_gnsslogger_fixes / RaceChrono calc convention)."""
    t_ms = gps["t_ms"]
    spd = gps["spd"]
    brg = gps["brg"]
    n = len(t_ms)
    ax = [0.0] * n
    ay = [0.0] * n
    yr = [0.0] * n
    for i in range(n):
        i0 = max(0, i - 1)
        i1 = min(n - 1, i + 1)
        dt = (t_ms[i1] - t_ms[i0]) / 1000.0
        if dt <= 0.0:
            continue
        if not (math.isnan(spd[i0]) or math.isnan(spd[i1])):
            ax[i] = (spd[i1] - spd[i0]) / dt
        if math.isnan(brg[i0]) or math.isnan(brg[i1]) or math.isnan(spd[i]):
            yr[i] = float("nan")
            ay[i] = float("nan")
            continue
        db = brg[i1] - brg[i0]
        while db > 180.0:
            db -= 360.0
        while db < -180.0:
            db += 360.0
        yr[i] = -math.radians(db) / dt  # CCW positive
        ay[i] = spd[i] * yr[i]
    return ax, ay, yr


def export_racechrono_v3_csv(data, cal_table, out_path, hz=20):
    """Write a RaceChrono Format 3 CSV matching `session_20260704_160236_sonoma_v3.csv`,
    extended with raw 3-axis IMU channels when present."""
    meta = data["meta"]
    gps = data["gps"]
    acc = data["acc"]
    gyr = data["gyr"]
    mag = data["mag"]
    has_imu = acc is not None and gyr is not None
    has_mag = mag is not None
    laps = meta.get("laps", [])
    gps_ax, gps_ay, gps_yr = compute_gps_kinematics(gps) if not has_imu else (None, None, None)

    t0_ms = gps["t_ms"][0]
    created_dt = datetime.datetime.fromtimestamp(
        meta["timeCreated"] / 1000.0, tz=datetime.timezone.utc
    )
    track_name = meta.get("trackName", "Unknown")

    grid_ms = build_timeline_ms(data, hz=hz, include_lap_marks=True)
    half_win_ms = int(round(500.0 / hz))  # anti-alias window = 1/hz

    # Build header rows (names, units, sources)
    cols = [
        ("timestamp", "unix time", ""),
        ("fragment_id", "", ""),
        ("lap_number", "", ""),
        ("elapsed_time", "s", ""),
        ("distance_traveled", "m", ""),
        ("accuracy", "m", "100: gps"),
        ("altitude", "m", "100: gps"),
        ("bearing", "deg", "100: gps"),
        ("device_update_rate", "Hz", "100: gps"),
        ("fix_type", "", "100: gps"),
        ("latitude", "deg", "100: gps"),
        ("longitude", "deg", "100: gps"),
        ("satellites", "sats", "100: gps"),
        ("speed", "m/s", "100: gps"),
    ]
    if has_imu:
        cols += [
            ("x_acc", "G", "200: acc"),
            ("y_acc", "G", "200: acc"),
            ("z_acc", "G", "200: acc"),
            ("x_rate_of_rotation", "deg/s", "201: gyr"),
            ("y_rate_of_rotation", "deg/s", "201: gyr"),
            ("z_rate_of_rotation", "deg/s", "201: gyr"),
        ]
    if has_mag:
        cols += [
            ("x_magnetic_field", "uT", "202: mag"),
            ("y_magnetic_field", "uT", "202: mag"),
            ("z_magnetic_field", "uT", "202: mag"),
        ]
    cols += [
        ("combined_acc", "G", "calc"),
        ("device_update_rate", "Hz", "calc"),
        ("lateral_acc", "G", "calc"),
        ("lean_angle", "deg", "calc"),
        ("longitudinal_acc", "G", "calc"),
        ("speed", "m/s", "calc"),
    ]

    with open(out_path, "w", newline="\n") as f:
        f.write("This file is created using RaceChrono v10.3.0 ( http://racechrono.com/ ).\n")
        f.write("Format,3\n")
        f.write(f'Session title,"{track_name}"\n')
        f.write("Session type,Lap timing\n")
        f.write(f'Track name,"{track_name}"\n')
        f.write("Driver name,\n")
        f.write(f"Created,{created_dt.strftime('%d/%m/%Y,%H:%M')}\n")
        f.write("Note,Converted from raw RaceChrono binary session\n")
        f.write("\n")
        f.write(",".join(c[0] for c in cols) + "\n")
        f.write(",".join(c[1] for c in cols) + "\n")
        f.write(",".join(c[2] for c in cols) + "\n")

        for t_ms in grid_ms:
            ts_s = t_ms / 1000.0
            elapsed_s = (t_ms - t0_ms) / 1000.0
            lap = lap_number_at(laps, t_ms)
            dist = interp_linear(gps["t_ms"], gps["dist"], t_ms)
            acc_m = interp_linear(gps["t_ms"], gps["acc"], t_ms)
            alt_m = interp_linear(gps["t_ms"], gps["alt"], t_ms)
            brg_deg = interp_zoh(gps["t_ms"], gps["brg"], t_ms)
            rate_hz = interp_zoh(gps["t_ms"], gps["rate"], t_ms)
            fix_t = float(interp_zoh(gps["t_ms"], gps["fix"], t_ms))
            lat_deg = interp_linear(gps["t_ms"], gps["lat"], t_ms)
            lon_deg = interp_linear(gps["t_ms"], gps["lon"], t_ms)
            sats = interp_linear(gps["t_ms"], gps["sat"], t_ms)
            spd_mps = interp_linear(gps["t_ms"], gps["spd"], t_ms)

            row = [
                fmt_num(ts_s, 3),
                "0",
                "" if lap is None else str(lap),
                fmt_num(elapsed_s, 5),
                fmt_num(dist, 5),
                fmt_num(acc_m, 5),
                fmt_num(alt_m, 5),
                fmt_num(brg_deg, 3),
                fmt_num(rate_hz, 3),
                fmt_num(fix_t, 1),
                fmt_num(lat_deg, 7),
                fmt_num(lon_deg, 7),
                fmt_num(sats, 5),
                fmt_num(spd_mps, 5),
            ]

            lat_acc_g = None
            lon_acc_g = None
            comb_acc_g = None
            lean_deg = None

            if has_imu:
                ax_m, ay_m, az_m = boxcar_mean_3(
                    acc["t_ms"], acc["x"], acc["y"], acc["z"], t_ms, half_win_ms
                )
                gx_d, gy_d, gz_d = boxcar_mean_3(
                    gyr["t_ms"], gyr["x"], gyr["y"], gyr["z"], t_ms, half_win_ms
                )
                row += [
                    fmt_num(ax_m / G0, 5),
                    fmt_num(ay_m / G0, 5),
                    fmt_num(az_m / G0, 5),
                    fmt_num(gx_d, 4),
                    fmt_num(gy_d, 4),
                    fmt_num(gz_d, 4),
                ]
                cal = select_cal(cal_table, t_ms)
                if cal is not None:
                    kin = sub3((ax_m, ay_m, az_m), cal["g_vec"])
                    lon_acc_g = dot3(cal["u_fwd"], kin) / G0
                    lat_acc_g = dot3(cal["u_left"], kin) / G0
                    comb_acc_g = math.hypot(lat_acc_g, lon_acc_g)
                    lean_deg = -math.degrees(math.atan(lat_acc_g))
            else:
                lon_acc_g = interp_linear(gps["t_ms"], gps_ax, t_ms) / G0
                lat_acc_g = interp_linear(gps["t_ms"], gps_ay, t_ms) / G0
                comb_acc_g = math.hypot(lat_acc_g, lon_acc_g)
                lean_deg = -math.degrees(math.atan(lat_acc_g))

            if has_mag:
                mx, my, mz = boxcar_mean_3(
                    mag["t_ms"], mag["x"], mag["y"], mag["z"], t_ms, half_win_ms
                )
                row += [fmt_num(mx, 4), fmt_num(my, 4), fmt_num(mz, 4)]

            row += [
                fmt_num(comb_acc_g, 5),
                f"{float(hz):.1f}",
                fmt_num(lat_acc_g, 5),
                fmt_num(lean_deg, 5),
                fmt_num(lon_acc_g, 5),
                fmt_num(spd_mps, 5),
            ]
            f.write(",".join(row) + "\n")

    return len(grid_ms)


def export_unified_csv(data, cal_table, out_path, origin_lla, hz=20):
    """Write a compact Unified Telemetry Schema CSV matching `data/processed/*_unified.csv`:
    time,pos_E,pos_N,vx,vy,psi,ax,ay,yaw_rate,accuracy,lap_number
    """
    gps = data["gps"]
    acc = data["acc"]
    gyr = data["gyr"]
    has_imu = acc is not None and gyr is not None and len(cal_table) > 0
    laps = data["meta"].get("laps", [])
    gps_ax, gps_ay, gps_yr = compute_gps_kinematics(gps) if not has_imu else (None, None, None)

    enu = LocalENU(*origin_lla)
    t0_ms = gps["t_ms"][0]
    grid_ms = build_timeline_ms(data, hz=hz, include_lap_marks=False)
    half_win_ms = int(round(500.0 / hz))

    with open(out_path, "w", newline="\n") as f:
        f.write("time,pos_E,pos_N,vx,vy,psi,ax,ay,yaw_rate,accuracy,lap_number\n")
        for t_ms in grid_ms:
            t_s = (t_ms - t0_ms) / 1000.0
            lat_deg = interp_linear(gps["t_ms"], gps["lat"], t_ms)
            lon_deg = interp_linear(gps["t_ms"], gps["lon"], t_ms)
            alt_m = interp_linear(gps["t_ms"], gps["alt"], t_ms)
            pos_e, pos_n, _ = enu.to_enu(lat_deg, lon_deg, alt_m)

            vx = interp_linear(gps["t_ms"], gps["spd"], t_ms)
            vy = 0.0
            brg_deg = interp_zoh(gps["t_ms"], gps["brg"], t_ms)
            if brg_deg is None or math.isnan(brg_deg):
                psi_s = ""
            else:
                brg_rad = math.radians(brg_deg)
                psi = math.atan2(math.cos(brg_rad), math.sin(brg_rad))
                psi_s = f"{psi:.6f}"
            acc_m = interp_linear(gps["t_ms"], gps["acc"], t_ms)
            lap = lap_number_at(laps, t_ms)

            if has_imu:
                cal = select_cal(cal_table, t_ms)
                m_acc = boxcar_mean_3(acc["t_ms"], acc["x"], acc["y"], acc["z"], t_ms, half_win_ms)
                m_gyr = boxcar_mean_3(gyr["t_ms"], gyr["x"], gyr["y"], gyr["z"], t_ms, half_win_ms)
                kin = sub3(m_acc, cal["g_vec"])
                ax = dot3(cal["u_fwd"], kin)
                ay = dot3(cal["u_left"], kin)
                yaw_rate = dot3(cal["u_up"], tuple(math.radians(v) for v in m_gyr)) - cal["b_gz_radps"]
            else:
                ax = interp_linear(gps["t_ms"], gps_ax, t_ms)
                ay = interp_linear(gps["t_ms"], gps_ay, t_ms)
                yaw_rate = interp_linear(gps["t_ms"], gps_yr, t_ms)
            ax_s = "" if math.isnan(ax) else f"{ax:.6f}"
            ay_s = "" if math.isnan(ay) else f"{ay:.6f}"
            yr_s = "" if math.isnan(yaw_rate) else f"{yaw_rate:.6f}"

            lap_s = "" if lap is None else f"{float(lap):.6f}"
            f.write(
                f"{t_s:.6f},{pos_e:.6f},{pos_n:.6f},{vx:.6f},{vy:.6f},{psi_s},"
                f"{ax_s},{ay_s},{yr_s},{acc_m:.6f},{lap_s}\n"
            )

    return len(grid_ms)


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw RaceChrono binary sessions into RaceChrono v3 and unified CSVs."
    )
    parser.add_argument(
        "--sessions",
        nargs="*",
        default=None,
        help="Specific session directories under data/ (default: all data/session_20261128_*).",
    )
    parser.add_argument(
        "--v3-hz",
        type=int,
        default=20,
        help="Resampling rate [Hz] for RaceChrono v3 CSVs (default: 20).",
    )
    parser.add_argument(
        "--unified-hz",
        type=int,
        default=20,
        help="Resampling rate [Hz] for unified CSVs (default: 20; use 50 for native IMU rate).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    processed_dir = data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    if args.sessions:
        session_dirs = [Path(s) for s in args.sessions]
    else:
        session_dirs = sorted(
            p for p in data_dir.glob("session_20261128_*") if p.is_dir()
        )

    if not session_dirs:
        print("No matching RaceChrono session directories found.")
        return

    for sdir in session_dirs:
        data = load_raw_session(sdir)
        meta = data["meta"]
        track_slug = meta.get("trackName", "track").lower().replace(" ", "_")
        # Parse suffix e.g. session_20261128_1000 -> date=20261128, hhmm=1000
        parts = sdir.name.split("_")
        date_tag = parts[1] if len(parts) > 1 else "unknown"
        time_tag = parts[2] if len(parts) > 2 else "0000"

        cal_table = build_imu_calibration(data)

        v3_path = data_dir / f"session_{date_tag}_{time_tag}_{track_slug}_v3.csv"
        n_v3 = export_racechrono_v3_csv(data, cal_table, v3_path, hz=args.v3_hz)

        # Use shared Laguna Seca OSM origin when track is Laguna Seca
        if track_slug == "laguna_seca":
            origin_lla = LAGUNA_SECA_ORIGIN
        else:
            origin_lla = (data["gps"]["lat"][0], data["gps"]["lon"][0], 0.0)

        uni_path = processed_dir / f"{track_slug}_rc_{time_tag}_unified.csv"
        n_uni = export_unified_csv(data, cal_table, uni_path, origin_lla, hz=args.unified_hz)

        v3_mb = v3_path.stat().st_size / 1e6
        uni_mb = uni_path.stat().st_size / 1e6
        dur_s = (data["gps"]["t_ms"][-1] - data["gps"]["t_ms"][0]) / 1000.0
        print(f"=== {sdir.name} ({meta.get('trackName')}, {dur_s/60:.1f} min, {meta.get('lapCount')} laps) ===")
        print(f"  v3 CSV      : {v3_path.relative_to(repo_root)} ({n_v3:,} rows, {v3_mb:.2f} MB)")
        print(f"  Unified CSV : {uni_path.relative_to(repo_root)} ({n_uni:,} rows, {uni_mb:.2f} MB)")
        if cal_table:
            c_ax = sum(c["corr_ax"] for c in cal_table) / len(cal_table)
            c_ay = sum(c["corr_ay"] for c in cal_table) / len(cal_table)
            c_yr = sum(c["corr_yr"] for c in cal_table) / len(cal_table)
            print(
                f"  IMU align   : {len(cal_table)} flying laps | "
                f"mean corr(ax)={c_ax:.3f}, corr(ay)={c_ay:.3f}, corr(yaw_rate)={c_yr:.3f}"
            )


if __name__ == "__main__":
    main()
