"""Seeded degradation operator D_theta: RTK/INS truth -> consumer-grade measurements."""
import numpy as np
from src.ddl_data import G, DT

NOMINAL = dict(
    rate_hz=5.0,        # GNSS update rate
    sigma_gm=1.0,       # Gauss-Markov drift std [m]
    tau_gm=20.0,        # GM correlation time [s]
    sigma_w=0.3,        # white GNSS noise [m]
    latency=0.0,        # receiver latency [s]
    ay_thresh_g=0.8,    # corner detection threshold
    out_min=2.0, out_max=4.0,   # outage durations [s]
    placement="corner",  # 'corner' or 'random'
    b_acc=0.05,         # accel bias std [m/s^2]
    b_gyro=np.deg2rad(0.2),  # gyro bias std [rad/s]
    b_steer=np.deg2rad(0.5), n_steer=np.deg2rad(0.1),
    n_wheel=0.005,      # wheel speed relative noise
    imu_bias=True,
    sigma_spd=0.2,      # receiver speed noise [m/s]      (used by the GNSS-only filter K only)
    sigma_crs=np.deg2rad(1.0),  # receiver course noise [rad] (used by K only)
)


def corner_windows(raw, thresh_g=0.8, smooth_s=0.5, merge_s=1.0):
    """Corner windows from 0.5 s moving-average |a_y| > thresh, merging gaps < 1 s."""
    t, ay = raw["t"], raw["ay"]
    k = int(round(smooth_s / (t[1] - t[0])))
    ays = np.convolve(ay, np.ones(k) / k, "same")
    m = np.abs(ays) > thresh_g * G
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    segs = list(zip(edges[0::2], edges[1::2] - 1))
    merged = []
    for a, b in segs:
        if merged and t[a] - t[merged[-1][1]] < merge_s:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    wins = []
    for a, b in merged:
        ipk = a + np.argmax(np.abs(ays[a:b + 1]))
        wins.append(dict(t0=t[a], t1=t[b], tpk=t[ipk], peak_g=abs(ays[ipk]) / G))
    return wins, ays


def make_outages(wins, rng, p, t_start, t_end, durations=None):
    D = rng.uniform(p["out_min"], p["out_max"], len(wins)) if durations is None else durations
    if p["placement"] == "corner":
        iv = [(w["tpk"] - d / 2, w["tpk"] + d / 2) for w, d in zip(wins, D)]
    else:  # random, non-overlapping, after the vehicle is in motion
        for _ in range(10000):
            c = np.sort(rng.uniform(t_start + 3, t_end - 3, len(D)))
            iv = [(ci - d / 2, ci + d / 2) for ci, d in zip(c, D)]
            if all(iv[i + 1][0] > iv[i][1] + 0.5 for i in range(len(iv) - 1)):
                break
    iv = sorted(iv)
    out = []
    for a, b in iv:  # merge overlaps
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out, D


def in_intervals(t, iv):
    m = np.zeros_like(t, dtype=bool)
    for a, b in iv:
        m |= (t >= a) & (t <= b)
    return m


def degrade(T, S, wins, seed, p=None, t_start=7.5):
    p = dict(NOMINAL, **(p or {}))
    rng = np.random.default_rng(seed)
    t = T["t"]
    # --- outages (durations drawn first so that corner/random share them for a seed)
    outages, D = make_outages(wins, rng, p, t_start, t[-1])
    # --- GNSS epochs
    dtg = 1.0 / p["rate_hz"]
    tk = np.arange(np.ceil(t[0] / dtg) * dtg, t[-1], dtg)
    n = len(tk)
    phi = np.exp(-dtg / p["tau_gm"])
    eps = np.zeros((n, 2))
    eps[0] = rng.normal(0, p["sigma_gm"], 2)
    for k in range(1, n):
        eps[k] = phi * eps[k - 1] + np.sqrt(1 - phi ** 2) * p["sigma_gm"] * rng.normal(size=2)
    w = rng.normal(0, p["sigma_w"], (n, 2))
    pE = np.interp(tk - p["latency"], t, T["pE"])
    pN = np.interp(tk - p["latency"], t, T["pN"])
    z = np.column_stack([pE, pN]) + eps + w
    keep = ~in_intervals(tk, outages)
    # index of the 100 Hz sample at each epoch
    kidx = np.clip(np.round((tk - t[0]) / DT).astype(int), 0, len(t) - 1)
    # --- inertial / vehicle channels
    if p["imu_bias"]:
        bax, bay = rng.normal(0, p["b_acc"], 2)
        bg = rng.normal(0, p["b_gyro"])
    else:
        bax = bay = bg = 0.0
    bd = rng.normal(0, p["b_steer"])
    Sd = dict(
        ax=S["ax"] + bax,
        ay=S["ay"] + bay,
        wz=S["wz"] + bg,
        delta=S["delta"] + bd + rng.normal(0, p["n_steer"], len(t)),
        wr=S["wr"] * (1 + rng.normal(0, p["n_wheel"], len(t))),
    )
    gnss = dict(t=tk[keep], z=z[keep], idx=kidx[keep], all_t=tk, all_z=z, all_eps=eps)
    # --- receiver speed and course over ground (Doppler-derived on a phone). Only the GNSS-only
    # filter K uses them. Drawn last so the random stream of everything above is unchanged.
    spd = np.interp(tk - p["latency"], t, T["speed"]) + rng.normal(0, p["sigma_spd"], n)
    crs = (np.interp(tk - p["latency"], t, np.unwrap(np.arctan2(T["vN"], T["vE"])))
           + rng.normal(0, p["sigma_crs"], n))
    gnss.update(spd=spd[keep], crs=crs[keep])
    return dict(gnss=gnss, S=Sd, outages=outages, durations=D, params=p,
                biases=dict(bax=bax, bay=bay, bg=bg, bd=bd))
