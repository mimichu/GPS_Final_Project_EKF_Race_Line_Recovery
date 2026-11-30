"""WeatherTech Raceway Laguna Seca — Smartphone GPS + 50 Hz IMU EKF/RTS Evaluation.

Evaluates five estimators on the Laguna Seca RaceChrono field logs (1 Hz phone GPS +
calibrated 20 Hz body-frame accelerometer & gyroscope):
  - G      : linear GNSS interpolation
  - K      : 6-state GNSS-only constant-acceleration KF
  - K+RTS  : GNSS-only KF + RTS backward smoother
  - A      : 8-state GNSS/INS EKF (fusing phone a_x, a_y, yaw_rate)
  - A+RTS  : GNSS/INS EKF + RTS backward smoother

Three rigidly mounted sessions (1000, 1347, 1501) form the primary benchmark, while
session 1117 (phone mount shifted on laps 4-7) is reported separately as a real-world
IMU mount-shift stress test.  Sessions 1347 and 1117 also overlap with an independent
second smartphone running Android GnssLogger, enabling ground-truth-free cross-receiver
validation.

Usage:
    python3 racing_line/code/laguna_seca.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import filters
from degrade import in_intervals
from plotstyle import LAB, PAL, setup, shadow_bar
from sonoma import LapRef, corner_windows, implied_lat_acc, make_windows, score

DATA_DIR = os.path.join(REPO, "data")
PROC_DIR = os.path.join(DATA_DIR, "processed")
TRIM_DIR = os.path.join(DATA_DIR, "laguna_seca_trimmed")
OUT = os.environ.get("RESULTS_LAGUNA_DIR", os.path.join(HERE, "..", "results_laguna"))
FIGS = os.environ.get("FIGS_DIR", os.path.join(HERE, "..", "figs"))

G = 9.80665
DT = 0.05  # 20 Hz unified CSV grid
N_SEEDS = 20
SIG_SPD, SIG_CRS = 0.3, np.deg2rad(2.0)

METHODS = ("G", "K", "K+RTS", "A", "A+RTS")
COL = {k: PAL[k] for k in METHODS}

# Session definitions: tune laps (for hyperparameter selection), test laps (held out),
# and flying laps (for repeatability / NIS / plausibility).
SESSIONS = {
    "1000": dict(
        csv=os.path.join(PROC_DIR, "laguna_seca_rc_1000_unified.csv"),
        v3=os.path.join(DATA_DIR, "session_20261128_1000_laguna_seca_v3.csv"),
        tune_laps=(2, 3),
        test_laps=(4, 5, 6, 7, 8),
        flying=(2, 3, 4, 5, 6, 7, 8),
        ref_lap=6,
        rigid=True,
        gl_txt=None,
    ),
    "1347": dict(
        csv=os.path.join(PROC_DIR, "laguna_seca_rc_1347_unified.csv"),
        v3=os.path.join(DATA_DIR, "session_20261128_1347_laguna_seca_v3.csv"),
        tune_laps=(2,),
        test_laps=(3, 4, 5, 6),
        flying=(2, 3, 4, 5, 6),
        ref_lap=4,
        rigid=True,
        gl_txt=os.path.join(TRIM_DIR, "gnss_log_2026_11_28_13_46_49_trimmed.txt"),
    ),
    "1501": dict(
        csv=os.path.join(PROC_DIR, "laguna_seca_rc_1501_unified.csv"),
        v3=os.path.join(DATA_DIR, "session_20261128_1501_laguna_seca_v3.csv"),
        tune_laps=(2, 3),
        test_laps=(4, 5, 6, 7, 8),
        flying=(2, 3, 4, 5, 6, 7, 8),
        ref_lap=6,
        rigid=True,
        gl_txt=None,
    ),
    "1117": dict(
        csv=os.path.join(PROC_DIR, "laguna_seca_rc_1117_unified.csv"),
        v3=os.path.join(DATA_DIR, "session_20261128_1117_laguna_seca_v3.csv"),
        tune_laps=(2,),
        test_laps=(3, 4, 5, 6, 7),
        flying=(2, 3, 4, 5, 6, 7),
        ref_lap=3,
        rigid=False,  # phone mount shifted on laps 4-7
        gl_txt=os.path.join(TRIM_DIR, "gnss_log_2026_11_28_11_17_41_trimmed.txt"),
    ),
}

LAGUNA_SECA_ORIGIN = (36.58675446, -121.75626825)


def _read_v3_t0(v3_path):
    """Return the exact starting Unix timestamp t0 = timestamp - elapsed_time of a v3 CSV."""
    with open(v3_path, "r") as fh:
        for line in fh:
            if line.startswith("timestamp,"):
                next(fh)
                next(fh)
                first_row = next(fh).split(",")
                ts = float(first_row[0])
                el = float(first_row[3])
                return ts - el
    raise ValueError(f"Could not read t0 from {v3_path}")


def load_laguna_session(sid):
    """Load a Laguna Seca unified CSV (20 Hz) into native 1 Hz fixes F and 20 Hz IMU S."""
    spec = SESSIONS[sid]
    df = pd.read_csv(spec["csv"])
    t0_unix = _read_v3_t0(spec["v3"])

    t = df["time"].to_numpy(dtype=float)
    unix_t = t0_unix + t
    # Uniform 20 Hz grid
    t_grid = np.arange(0, int(round(t[-1] / DT)) + 1) * DT
    # Map unified rows onto t_grid
    ax_g = np.interp(t_grid, t, df["ax"].fillna(0.0).to_numpy(dtype=float))
    ay_g = np.interp(t_grid, t, df["ay"].fillna(0.0).to_numpy(dtype=float))
    wz_g = np.interp(t_grid, t, df["yaw_rate"].fillna(0.0).to_numpy(dtype=float))
    S = dict(ax=ax_g, ay=ay_g, wz=wz_g)

    # Native 1 Hz GPS fixes lie on whole Unix seconds
    native = np.abs(unix_t - np.round(unix_t)) < 1e-3
    fx = df[native].drop_duplicates(subset=["time"]).reset_index(drop=True)
    t_fx = fx["time"].to_numpy(dtype=float)
    unix_fx = np.round(t0_unix + t_fx).astype(np.int64)
    idx = np.clip(np.round(t_fx / DT).astype(int), 0, len(t_grid) - 1)

    F = dict(
        t=t_fx,
        unix_s=unix_fx,
        z=np.column_stack([fx["pos_E"].to_numpy(dtype=float), fx["pos_N"].to_numpy(dtype=float)]),
        acc=np.clip(fx["accuracy"].fillna(5.0).to_numpy(dtype=float), 1.5, 25.0),
        spd=fx["vx"].fillna(0.0).to_numpy(dtype=float),
        crs=fx["psi"].to_numpy(dtype=float),
        lap=fx["lap_number"].ffill().fillna(0).to_numpy().astype(int),
    )
    info = dict(
        session=sid,
        rigid=spec["rigid"],
        n_rows=int(len(df)),
        n_fixes=int(len(fx)),
        duration_s=float(t_fx[-1]),
        v_max_mps=float(F["spd"].max()),
        accuracy_med_m=float(np.median(F["acc"])),
        accuracy_p95_m=float(np.percentile(F["acc"], 95)),
    )
    return F, S, t_grid, idx, info


def load_gnsslogger_phone2(txt_path):
    """Load Phone 2 (Android GnssLogger) 1 Hz GPS fixes in the shared Laguna Seca ENU frame."""
    from scripts.convert_racechrono_sessions import LocalENU

    enu = LocalENU(*LAGUNA_SECA_ORIGIN)
    unix_s, z_list, spd_list, crs_list, acc_list = [], [], [], [], []
    seen = set()
    with open(txt_path, "r", errors="ignore") as f:
        for line in f:
            if not line.startswith("Fix,GPS,"):
                continue
            p = line.strip().split(",")
            if len(p) < 9 or not p[2] or not p[3] or not p[8]:
                continue
            t_sec = int(round(float(p[8]) / 1000.0))
            if t_sec in seen:
                continue
            seen.add(t_sec)
            lat, lon = float(p[2]), float(p[3])
            alt = float(p[4]) if p[4] else 0.0
            spd = float(p[5]) if p[5] else 0.0
            acc = float(p[6]) if p[6] else np.nan
            if p[7]:
                brg = np.radians(float(p[7]))
                psi = float(np.arctan2(np.cos(brg), np.sin(brg)))
            else:
                psi = np.nan
            e, n, _ = enu.to_enu(lat, lon, alt)
            unix_s.append(t_sec)
            z_list.append((e, n))
            spd_list.append(spd)
            crs_list.append(psi)
            acc_list.append(acc)
    return dict(
        unix_s=np.array(unix_s, dtype=np.int64),
        z=np.array(z_list, dtype=float),
        spd=np.array(spd_list, dtype=float),
        crs=np.array(crs_list, dtype=float),
        acc=np.array(acc_list, dtype=float),
    )


def estimate_all(F, S, t, idx, keep, cfg_K, cfg_A, t_init):
    """Run G, K, K+RTS, A, and A+RTS on the kept fixes."""
    sc_k, v_lag = cfg_K
    gn_k = dict(t=F["t"][keep], z=F["z"][keep], idx=idx[keep], sig_pos=sc_k * F["acc"][keep])
    if v_lag is not None:
        gn_k.update(spd=F["spd"][keep], crs=F["crs"][keep], v_lag=v_lag)
    p_k = dict(sigma_spd=SIG_SPD, sigma_crs=SIG_CRS)
    k_fwd = filters.ekf_K(t, gn_k, p_k, t_init=t_init, store=True)

    sc_a, sig_a_xy, sig_wz = cfg_A
    gn_a = dict(t=F["t"][keep], z=F["z"][keep], idx=idx[keep], sig_pos=sc_a * F["acc"][keep])
    p_a = dict(sig_ax=sig_a_xy, sig_ay=sig_a_xy, sig_wz=sig_wz, q_ba=0.02, q_bg=np.deg2rad(0.05))
    a_fwd = filters.ekf_A(t, S, gn_a, p_a, t_init=t_init, drift_states=False, store=True)

    return {
        "G": filters.gnss_interp(t, gn_k, t_init=t_init),
        "K": k_fwd,
        "K+RTS": filters.smooth(t, k_fwd, "K"),
        "A": a_fwd,
        "A+RTS": filters.smooth(t, a_fwd, "A"),
    }


def holdout_eval(F, S, t, idx, wins, laps, placement, cfg_K, cfg_A, t_init, seeds):
    """Hold out 2-4 s GPS windows and score all 5 estimators on the withheld fixes."""
    w = [x for x in wins if x["lap"] in laps]
    inlap = np.isin(F["lap"], laps)
    span = (F["t"][inlap].min(), F["t"][inlap].max())
    pool = {k: dict(tot=[], along=[], cross=[]) for k in METHODS}
    n_held, gap = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        iv = make_windows(w, rng, placement, span)
        held = in_intervals(F["t"], iv) & inlap & np.isfinite(F["crs"])
        if held.sum() == 0:
            continue
        est = estimate_all(F, S, t, idx, ~in_intervals(F["t"], iv), cfg_K, cfg_A, t_init)
        for k, e in est.items():
            sc = score(e, F, idx, held)
            for m in sc:
                pool[k][m].append(sc[m])
        n_held.append(int(held.sum()))
        gap += [float(np.sum(in_intervals(F["t"], [i])) + 1) for i in iv]

    rms = lambda x: float(np.sqrt(np.mean(np.concatenate(x) ** 2)))
    res = {
        k: dict(
            rmse_tot=rms(v["tot"]),
            rmse_cross=rms(v["cross"]),
            rmse_along=rms(v["along"]),
            p95_tot=float(np.percentile(np.concatenate(v["tot"]), 95)),
            per_seed_tot=[float(np.sqrt(np.mean(a ** 2))) for a in v["tot"]],
            per_seed_cross=[float(np.sqrt(np.mean(a ** 2))) for a in v["cross"]],
        )
        for k, v in pool.items()
    }
    for a, b in (("A+RTS", "K+RTS"), ("A+RTS", "G"), ("K+RTS", "G"), ("A", "K")):
        for m in ("tot", "cross"):
            d = np.array(res[a][f"per_seed_{m}"]) - np.array(res[b][f"per_seed_{m}"])
            res[f"{a}-{b}:{m}"] = dict(
                mean=float(d.mean()),
                ci95=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0,
                frac_improved=float(np.mean(d < 0)),
            )
    res["_n_windows"] = len(w)
    res["_held_fixes_per_seed"] = float(np.mean(n_held))
    res["_mean_gap_s"] = float(np.mean(gap))
    return res, pool


def tune_configs(F, S, t, idx, wins, tune_laps, t_init):
    """Select K and A hyperparameters on tuning laps only (zero test-lap leakage)."""
    # Tune K (sigma_pos scale, v_lag)
    best_k, best_k_err = (0.2, 0.4), np.inf
    for sc in (0.1, 0.2, 0.4):
        for lag in (None, 0.2, 0.4):
            errs = []
            for pl in ("corner", "random"):
                w = [x for x in wins if x["lap"] in tune_laps]
                inlap = np.isin(F["lap"], tune_laps)
                span = (F["t"][inlap].min(), F["t"][inlap].max())
                for seed in range(1000, 1004):
                    rng = np.random.default_rng(seed)
                    iv = make_windows(w, rng, pl, span)
                    held = in_intervals(F["t"], iv) & inlap & np.isfinite(F["crs"])
                    if held.sum() == 0:
                        continue
                    keep = ~in_intervals(F["t"], iv)
                    gn = dict(t=F["t"][keep], z=F["z"][keep], idx=idx[keep], sig_pos=sc * F["acc"][keep])
                    if lag is not None:
                        gn.update(spd=F["spd"][keep], crs=F["crs"][keep], v_lag=lag)
                    kf = filters.ekf_K(t, gn, dict(sigma_spd=SIG_SPD, sigma_crs=SIG_CRS), t_init=t_init, store=True)
                    ks = filters.smooth(t, kf, "K")
                    errs.append(score(ks, F, idx, held)["tot"])
            if errs:
                val = float(np.sqrt(np.mean(np.concatenate(errs) ** 2)))
                if val < best_k_err:
                    best_k_err, best_k = val, (sc, lag)

    # Tune A (sigma_pos scale, sig_a_xy, sig_wz)
    best_a, best_a_err = (0.2, 2.5, 0.03), np.inf
    for sc in (0.1, 0.2, 0.4):
        for sig_a in (1.5, 2.5, 4.0):
            for sig_w in (0.02, 0.05):
                errs = []
                for pl in ("corner", "random"):
                    w = [x for x in wins if x["lap"] in tune_laps]
                    inlap = np.isin(F["lap"], tune_laps)
                    span = (F["t"][inlap].min(), F["t"][inlap].max())
                    for seed in range(1000, 1004):
                        rng = np.random.default_rng(seed)
                        iv = make_windows(w, rng, pl, span)
                        held = in_intervals(F["t"], iv) & inlap & np.isfinite(F["crs"])
                        if held.sum() == 0:
                            continue
                        keep = ~in_intervals(F["t"], iv)
                        gn = dict(t=F["t"][keep], z=F["z"][keep], idx=idx[keep], sig_pos=sc * F["acc"][keep])
                        pa = dict(sig_ax=sig_a, sig_ay=sig_a, sig_wz=sig_w, q_ba=0.02, q_bg=np.deg2rad(0.05))
                        af = filters.ekf_A(t, S, gn, pa, t_init=t_init, drift_states=False, store=True)
                        as_ = filters.smooth(t, af, "A")
                        errs.append(score(as_, F, idx, held)["tot"])
                if errs:
                    val = float(np.sqrt(np.mean(np.concatenate(errs) ** 2)))
                    if val < best_a_err:
                        best_a_err, best_a = val, (sc, sig_a, sig_w)

    return best_k, best_a, dict(K_tune_rmse=best_k_err, A_tune_rmse=best_a_err)


def two_phone_cross_validation(F, S, t, idx, full_est, gl_txt):
    """Compare Phone 1 (RaceChrono) estimators against independent Phone 2 (GnssLogger)."""
    P2 = load_gnsslogger_phone2(gl_txt)
    p2_map = {int(u): j for j, u in enumerate(P2["unix_s"])}

    # Match native Phone 1 epochs to Phone 2 whole-second fixes (fast on-track: vx > 15 m/s)
    m_i1, m_i2 = [], []
    for i, u in enumerate(F["unix_s"]):
        j = p2_map.get(int(u))
        if j is not None and F["spd"][i] > 15.0 and P2["spd"][j] > 15.0 and np.isfinite(F["crs"][i]):
            if idx[i] >= full_est["K"]["k0"]:
                m_i1.append(i)
                m_i2.append(j)
    m_i1, m_i2 = np.array(m_i1, dtype=int), np.array(m_i2, dtype=int)
    ay_abs = np.abs(S["ay"][idx[m_i1]]) / G
    is_straight = ay_abs < 0.4
    is_corner = ay_abs > 0.8

    c = np.cos(F["crs"][m_i1])
    s = np.sin(F["crs"][m_i1])
    out = dict(n_epochs=int(len(m_i1)), n_straights=int(is_straight.sum()), n_corners=int(is_corner.sum()))
    for k in METHODS:
        eE = full_est[k]["pE"][idx[m_i1]] - P2["z"][m_i2, 0]
        eN = full_est[k]["pN"][idx[m_i1]] - P2["z"][m_i2, 1]
        tot = np.hypot(eE, eN)
        cross = np.abs(-eE * s + eN * c)
        out[k] = dict(
            tot_rms=float(np.sqrt(np.mean(tot ** 2))),
            tot_med=float(np.median(tot)),
            cross_rms=float(np.sqrt(np.mean(cross ** 2))),
            cross_med=float(np.median(cross)),
            cross_straights_rms=float(np.sqrt(np.mean(cross[is_straight] ** 2))),
            cross_corners_rms=float(np.sqrt(np.mean(cross[is_corner] ** 2))),
            cross_corners_p95=float(np.percentile(cross[is_corner], 95)),
        )
    return out, P2, m_i1, m_i2


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    setup()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)

    cl_path = os.path.join(DATA_DIR, "laguna_seca_osm_centerline.csv")
    cl = pd.read_csv(cl_path) if os.path.exists(cl_path) else None
    cl_bounds = None
    if cl is not None and {"psi_rad", "w_tr_left_m", "w_tr_right_m"}.issubset(cl.columns):
        sp, cp = np.sin(cl["psi_rad"].to_numpy()), np.cos(cl["psi_rad"].to_numpy())
        cl_bounds = (
            cl["x_m"].to_numpy() - cl["w_tr_left_m"].to_numpy() * sp,
            cl["y_m"].to_numpy() + cl["w_tr_left_m"].to_numpy() * cp,
            cl["x_m"].to_numpy() + cl["w_tr_right_m"].to_numpy() * sp,
            cl["y_m"].to_numpy() - cl["w_tr_right_m"].to_numpy() * cp,
        )

    # Tune hyperparameters ONCE on Session 1347's tuning lap (Lap 2) and freeze for all sessions
    F_tune, S_tune, t_tune, idx_tune, _ = load_laguna_session("1347")
    t_init_tune = float(F_tune["t"][np.argmax(F_tune["spd"] > 5.0)] + 2.0)
    wins_tune, _ = corner_windows(F_tune)
    wins_tune = [w for w in wins_tune if w["tpk"] > t_init_tune + 5.0]
    cfg_K, cfg_A, tune_diag = tune_configs(F_tune, S_tune, t_tune, idx_tune, wins_tune, SESSIONS["1347"]["tune_laps"], t_init_tune)
    print(f"Tuned on 1347 Lap 2: cfg_K={cfg_K}, cfg_A={cfg_A}, diag={tune_diag}", flush=True)

    summary = dict(
        tuning=dict(
            session="1347",
            laps=list(SESSIONS["1347"]["tune_laps"]),
            cfg_K=dict(sigma_pos_scale=cfg_K[0], v_lag_s=cfg_K[1]),
            cfg_A=dict(sigma_pos_scale=cfg_A[0], sig_a_xy=cfg_A[1], sig_wz=cfg_A[2]),
            **tune_diag,
        ),
        sessions={},
        pooled_rigid={},
    )

    pooled_pools = {pl: {k: dict(tot=[], cross=[], along=[]) for k in METHODS} for pl in ("corner", "random")}
    cache_1347 = {}

    for sid, spec in SESSIONS.items():
        F, S, t, idx, info = load_laguna_session(sid)
        t_init = float(F["t"][np.argmax(F["spd"] > 5.0)] + 2.0)
        wins, _ = corner_windows(F)
        wins = [w for w in wins if w["tpk"] > t_init + 5.0]

        sres = dict(info=info, holdout={})
        for pl in ("corner", "random"):
            h_res, h_pool = holdout_eval(F, S, t, idx, wins, spec["test_laps"], pl, cfg_K, cfg_A, t_init, range(N_SEEDS))
            sres["holdout"][pl] = h_res
            if spec["rigid"]:
                for k in METHODS:
                    for m in ("tot", "cross", "along"):
                        pooled_pools[pl][k][m].extend(h_pool[k][m])
            print(
                f"[{sid}] {pl:6s} holdout RMSE [m]: "
                + ", ".join(f"{k}={h_res[k]['rmse_tot']:.2f}" for k in METHODS),
                flush=True,
            )

        # Full-data estimates
        full = estimate_all(F, S, t, idx, np.ones(len(F["t"]), bool), cfg_K, cfg_A, t_init)
        lap_t = np.interp(t, F["t"], F["lap"]).round().astype(int)
        fly = np.isin(lap_t, spec["flying"])

        # NIS consistency on flying laps
        sres["nis"] = {}
        for k in ("K", "A"):
            nis = full[k]["nis"]
            ep = F["t"][idx > full[k]["k0"]] if k == "K" else F["t"][idx >= full[k]["k0"]]
            n_use = min(len(nis), len(ep))
            nm = np.isin(np.interp(ep[:n_use], F["t"], F["lap"]).round(), spec["flying"])
            sres["nis"][k] = dict(
                mean=float(np.mean(nis[:n_use][nm])),
                expected=2.0,
                frac_below_5p99=float(np.mean(nis[:n_use][nm] < 5.99)),
                n=int(nm.sum()),
            )

        # Physical plausibility: implied lateral acceleration
        pl_ = {k: implied_lat_acc(full[k]["pE"], full[k]["pN"]) for k in METHODS}
        sres["implied_lat_acc_g"] = {
            k: dict(
                p99=float(np.nanpercentile(np.abs(v[fly]), 99)),
                max=float(np.nanmax(np.abs(v[fly]))),
                rms_jerk_gps=float(np.sqrt(np.nanmean(np.gradient(v[fly], DT) ** 2))),
            )
            for k, v in pl_.items()
        }
        sres["implied_lat_acc_g"]["IMU_ay"] = dict(
            p99=float(np.nanpercentile(np.abs(S["ay"][fly]) / G, 99)),
            max=float(np.nanmax(np.abs(S["ay"][fly]) / G)),
        )

        # Lap-to-lap repeatability
        ref_lap = spec["ref_lap"]
        m_ref = lap_t == ref_lap
        ref = LapRef(full["A+RTS"]["pE"][m_ref], full["A+RTS"]["pN"][m_ref])
        others = [l for l in spec["flying"] if l != ref_lap]
        E_lap = {
            k: np.array([ref.offset(full[k]["pE"][lap_t == l], full[k]["pN"][lap_t == l]) for l in others])
            for k in ("G", "K+RTS", "A+RTS")
        }
        inner = (ref.s > 30) & (ref.s < ref.L - 30)
        kap = np.gradient(np.unwrap(np.arctan2(ref.tan[:, 1], ref.tan[:, 0])), ref.ds)
        kap = np.convolve(kap, np.ones(21) / 21, "same")
        vref = np.interp(
            ref.s,
            np.r_[0, np.cumsum(np.hypot(np.diff(full["A+RTS"]["pE"][m_ref]), np.diff(full["A+RTS"]["pN"][m_ref])))],
            full["A+RTS"]["speed"][m_ref],
        )
        corner_s = (np.abs(kap) * vref ** 2 > 0.8 * G) & inner
        sres["lap_spread_m"] = {}
        for k, e in E_lap.items():
            sd = e.std(axis=0, ddof=1)
            rough = np.sqrt(np.mean(np.diff(e[:, inner], 2, axis=1) ** 2))
            sres["lap_spread_m"][k] = dict(
                median=float(np.median(sd[inner])),
                mean=float(np.mean(sd[inner])),
                corners=float(np.mean(sd[corner_s])),
                straights=float(np.mean(sd[inner & ~corner_s])),
                roughness=float(rough),
            )

        # Two-phone cross-validation when overlapping GnssLogger exists
        if spec["gl_txt"] and os.path.exists(spec["gl_txt"]):
            tp_res, P2, m_i1, m_i2 = two_phone_cross_validation(F, S, t, idx, full, spec["gl_txt"])
            sres["two_phone"] = tp_res
            print(
                f"[{sid}] Two-phone cross-track corner RMS [m]: "
                + ", ".join(f"{k}={tp_res[k]['cross_corners_rms']:.2f}" for k in METHODS),
                flush=True,
            )
            if sid == "1347":
                cache_1347.update(P2=P2, m_i1=m_i1, m_i2=m_i2, tp_res=tp_res)

        if sid == "1347":
            cache_1347.update(
                F=F, S=S, t=t, idx=idx, wins=wins, full=full, lap_t=lap_t, fly=fly,
                ref=ref, ref_lap=ref_lap, others=others, E_lap=E_lap, corner_s=corner_s, t_init=t_init,
            )

        summary["sessions"][sid] = sres

    # Pooled metrics across the 3 rigidly mounted sessions (1000, 1347, 1501)
    rms = lambda x: float(np.sqrt(np.mean(np.concatenate(x) ** 2)))
    for pl in ("corner", "random"):
        pr = {}
        for k in METHODS:
            v = pooled_pools[pl][k]
            pr[k] = dict(
                rmse_tot=rms(v["tot"]),
                rmse_cross=rms(v["cross"]),
                rmse_along=rms(v["along"]),
                p95_tot=float(np.percentile(np.concatenate(v["tot"]), 95)),
            )
        summary["pooled_rigid"][pl] = pr
        print(
            f"[POOLED RIGID] {pl:6s} holdout RMSE [m]: "
            + ", ".join(f"{k}={pr[k]['rmse_tot']:.2f}" for k in METHODS),
            flush=True,
        )

    with open(os.path.join(OUT, "summary_laguna.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    # Write concise Markdown summary
    md_lines = [
        "# Laguna Seca EKF/RTS Evaluation Summary",
        "",
        f"Tuned on Session 1347 Lap 2 only: `K` (`sigma_pos_scale={cfg_K[0]}`, `v_lag={cfg_K[1]}s`), "
        f"`A` (`sigma_pos_scale={cfg_A[0]}`, `sig_a_xy={cfg_A[1]} m/s^2`, `sig_wz={cfg_A[2]} rad/s`).",
        "",
        "## Pooled Hold-Out RMSE (Rigid Sessions 1000, 1347, 1501; 2–4 s GPS outages, 20 seeds each)",
        "",
        "| Placement | Estimator | Total RMSE (m) | Cross-Track RMSE (m) | Along-Track RMSE (m) | P95 Total (m) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for pl in ("corner", "random"):
        for k in METHODS:
            r = summary["pooled_rigid"][pl][k]
            md_lines.append(
                f"| {pl} | **{k}** | {r['rmse_tot']:.2f} | {r['rmse_cross']:.2f} | {r['rmse_along']:.2f} | {r['p95_tot']:.2f} |"
            )
    md_lines += [
        "",
        "## Two-Phone Cross-Receiver Disagreement (Session 1347: Phone 1 RaceChrono vs. Phone 2 GnssLogger)",
        "",
        "| Estimator (Phone 1) | 2D RMS (m) | Cross-Track RMS (m) | Straights Cross RMS (m) | Corners Cross RMS (m) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    tp1347 = summary["sessions"]["1347"]["two_phone"]
    for k in METHODS:
        r = tp1347[k]
        md_lines.append(
            f"| **{k}** | {r['tot_rms']:.2f} | {r['cross_rms']:.2f} | {r['cross_straights_rms']:.2f} | {r['cross_corners_rms']:.2f} |"
        )
    with open(os.path.join(OUT, "RESULTS_LAGUNA_SUMMARY.md"), "w") as fh:
        fh.write("\n".join(md_lines) + "\n")

    # ---------------------------------------------------------------- figures
    F = cache_1347["F"]; S = cache_1347["S"]; t = cache_1347["t"]; idx = cache_1347["idx"]
    full = cache_1347["full"]; fly = cache_1347["fly"]; wins = cache_1347["wins"]
    ref = cache_1347["ref"]; ref_lap = cache_1347["ref_lap"]; others = cache_1347["others"]
    E_lap = cache_1347["E_lap"]; corner_s = cache_1347["corner_s"]; t_init = cache_1347["t_init"]
    fm = np.isin(F["lap"], SESSIONS["1347"]["flying"])

    # 1. Track map
    fig, ax = plt.subplots(figsize=(10, 7.5))
    if cl is not None:
        if cl_bounds is not None:
            lx, ly, rx, ry = cl_bounds
            ax.plot(lx, ly, "-", color="#cccccc", lw=1.0, zorder=1)
            ax.plot(rx, ry, "-", color="#cccccc", lw=1.0, zorder=1, label="OSM track limits (±6 m)")
        ax.plot(cl["x_m"], cl["y_m"], "--", color="#999999", lw=1.1, zorder=1, label="OSM centerline (3.60 km)")
    ax.plot(F["z"][fm, 0], F["z"][fm, 1], ".", color="k", ms=3, alpha=0.55, label="1 Hz phone fixes (laps 2-6)")
    ax.plot(full["K+RTS"]["pE"][fly], full["K+RTS"]["pN"][fly], color=COL["K+RTS"], lw=1.2, alpha=0.8, label=LAB["K+RTS"])
    ax.plot(full["A+RTS"]["pE"][fly], full["A+RTS"]["pN"][fly], color=COL["A+RTS"], lw=1.4, label=LAB["A+RTS"])
    ax.set_aspect("equal"); ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
    ax.set_title("Laguna Seca (Session 1347): Phone GNSS + 50 Hz IMU Smoothed Lines")
    ax.legend(loc="best", fontsize=10.5); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_laguna_map.png")); plt.close(fig)

    # 2. Pooled hold-out bars (G, K, K+RTS, A, A+RTS)
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    ymax = 1.18 * max(summary["pooled_rigid"][pl][k]["rmse_tot"] for pl in ("corner", "random") for k in METHODS)
    for ax, pl in zip(axs, ("corner", "random")):
        pr = summary["pooled_rigid"][pl]
        x = np.arange(3); wd = 0.16
        ax.set_ylim(0, ymax); ax.set_xlim(-0.55, 2.55)
        for i, k in enumerate(METHODS):
            vals = [pr[k]["rmse_tot"], pr[k]["rmse_cross"], pr[k]["rmse_along"]]
            offs = (i - 2) * wd
            shadow_bar(ax, x + offs, vals, wd * 0.92, COL[k], label=LAB[k])
            for xi, v in zip(x + offs, vals):
                ax.text(xi, v + 0.012 * ymax, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels(["total", "cross-track", "along-track"])
        ax.set_title(f"{pl} outages (2-4 s)"); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("RMSE to withheld fixes [m]"); axs[1].legend(loc="upper right", fontsize=10)
    fig.suptitle(f"Laguna Seca Hold-Out (Rigid Sessions 1000, 1347, 1501; {N_SEEDS} seeds each)", fontsize=15)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_laguna_holdout_bars.png")); plt.close(fig)

    # 3. Corner hold-out zoom (Session 1347, seed 0)
    rng = np.random.default_rng(0)
    wt_ = [x for x in wins if x["lap"] in SESSIONS["1347"]["test_laps"]]
    iv = make_windows(wt_, rng, "corner", None)
    keep = ~in_intervals(F["t"], iv)
    est0 = estimate_all(F, S, t, idx, keep, cfg_K, cfg_A, t_init)
    errs = [
        np.max(np.hypot(
            est0["G"]["pE"][idx[in_intervals(F["t"], [i])]] - F["z"][in_intervals(F["t"], [i]), 0],
            est0["G"]["pN"][idx[in_intervals(F["t"], [i])]] - F["z"][in_intervals(F["t"], [i]), 1],
        ))
        for i in iv
    ]
    pick = np.argsort(errs)[[-1, len(errs) // 2]]
    fig, axs = plt.subplots(1, 3, figsize=(19, 6.2), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    ov = axs[0]
    if cl_bounds is not None:
        lx, ly, rx, ry = cl_bounds
        ov.plot(lx, ly, "-", color="#d8d8d8", lw=0.9, zorder=0)
        ov.plot(rx, ry, "-", color="#d8d8d8", lw=0.9, zorder=0, label="OSM track limits")
    ov.plot(full["A+RTS"]["pE"][fly], full["A+RTS"]["pN"][fly], color="#c8c8c8", lw=1.5, label="A+RTS line (laps 2-6)")
    for ax, j, tag in zip(axs[1:], pick, ["(a)", "(b)"]):
        a, b = iv[j]
        mt = (t > a - 4) & (t < b + 4)
        mf = (F["t"] > a - 4) & (F["t"] < b + 4)
        for k, ls in (("G", "--"), ("K+RTS", "-"), ("A+RTS", "-")):
            ax.plot(est0[k]["pE"][mt], est0[k]["pN"][mt], ls, color=COL[k], lw=2.4 if "RTS" in k else 1.7, label=LAB[k])
        ax.plot(F["z"][mf & keep, 0], F["z"][mf & keep, 1], "o", color="k", ms=6.5, label="kept fixes")
        ax.plot(F["z"][mf & ~keep, 0], F["z"][mf & ~keep, 1], "o", mfc="none", mec="#e74c3c", ms=9.5, mew=2.1, label="withheld fixes")
        ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=0.3); ax.set_xlabel("East [m]")
        if cl_bounds is not None:
            xl, yl = ax.get_xlim(), ax.get_ylim()
            ax.plot(lx, ly, "-", color="#bbbbbb", lw=1.1, zorder=0)
            ax.plot(rx, ry, "-", color="#bbbbbb", lw=1.1, zorder=0)
            ax.set_xlim(xl); ax.set_ylim(yl)
        ax.set_title(f"{tag} lap {int(F['lap'][np.argmin(np.abs(F['t'] - a))])}, {b - a:.1f} s outage")
        mw = (t >= a) & (t <= b)
        ov.plot(full["A+RTS"]["pE"][mw], full["A+RTS"]["pN"][mw], color="#e74c3c", lw=4.5, solid_capstyle="round")
        xE, xN = est0["A+RTS"]["pE"][mt], est0["A+RTS"]["pN"][mt]
        ov.add_patch(Rectangle((xE.min() - 35, xN.min() - 35), xE.ptp() + 70, xN.ptp() + 70, fill=False, ec="#1f1f1f", lw=1.5, ls="--"))
        ov.annotate(tag, (xE.max() + 35, xN.max() + 35), xytext=(4, 2), textcoords="offset points", fontsize=13, fontweight="bold")
    ov.set_aspect("equal"); ov.grid(alpha=0.3); ov.set_xlabel("East [m]"); ov.set_ylabel("North [m]")
    ov.set_title("Laguna Seca: outage locations"); ov.legend(loc="lower left", fontsize=10)
    axs[1].set_ylabel("North [m]"); axs[1].legend(loc="best", fontsize=9.5)
    fig.suptitle("Laguna Seca Corner Hold-Out: GNSS-Only (K+RTS) vs. GNSS+IMU (A+RTS)", fontsize=15)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_laguna_holdout_corner.png")); plt.close(fig)

    # 4. Two-phone cross-validation figure (Session 1347)
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2))
    tp = cache_1347["tp_res"]
    x = np.arange(3); wd = 0.16
    ymax2 = 1.2 * max(tp[k]["cross_corners_rms"] for k in METHODS)
    axs[0].set_ylim(0, ymax2); axs[0].set_xlim(-0.55, 2.55)
    for i, k in enumerate(METHODS):
        vals = [tp[k]["cross_rms"], tp[k]["cross_straights_rms"], tp[k]["cross_corners_rms"]]
        offs = (i - 2) * wd
        shadow_bar(axs[0], x + offs, vals, wd * 0.92, COL[k], label=LAB[k])
        for xi, v in zip(x + offs, vals):
            axs[0].text(xi, v + 0.015 * ymax2, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    axs[0].set_xticks(x); axs[0].set_xticklabels(["overall", "straights\n(|ay|<0.4g)", "corners\n(|ay|>0.8g)"])
    axs[0].set_ylabel("Cross-track RMS vs. Phone 2 [m]")
    axs[0].set_title("Independent Two-Phone Disagreement (1347)")
    axs[0].legend(loc="upper left", fontsize=9)
    axs[0].grid(axis="x", visible=False)

    # Right panel: Corkscrew zoom comparing Phone 1 fixes, Phone 2 fixes, K+RTS, A+RTS
    ax = axs[1]
    P2 = cache_1347["P2"]
    if cl_bounds is not None:
        lx, ly, rx, ry = cl_bounds
        ax.plot(lx, ly, "-", color="#bbbbbb", lw=1.2, label="OSM limits (±6 m)")
        ax.plot(rx, ry, "-", color="#bbbbbb", lw=1.2)
    ax.plot(F["z"][fm, 0], F["z"][fm, 1], ".", color="#555555", ms=4, alpha=0.6, label="Phone 1 (RaceChrono 1 Hz)")
    ax.plot(P2["z"][:, 0], P2["z"][:, 1], "x", color="#e67e22", ms=4.5, alpha=0.65, label="Phone 2 (GnssLogger 1 Hz)")
    ax.plot(full["K+RTS"]["pE"][fly], full["K+RTS"]["pN"][fly], color=COL["K+RTS"], lw=1.3, alpha=0.85, label=LAB["K+RTS"])
    ax.plot(full["A+RTS"]["pE"][fly], full["A+RTS"]["pN"][fly], color=COL["A+RTS"], lw=1.5, alpha=0.9, label=LAB["A+RTS"])
    ax.set_xlim(450, 720); ax.set_ylim(-280, -40)
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
    ax.set_title("Corkscrew Zoom (Session 1347)")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_laguna_two_phone.png")); plt.close(fig)

    # 5. Lap-to-lap spread
    fig, axs = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for e, l in zip(E_lap["A+RTS"], others):
        axs[0].plot(ref.s, e, lw=1.2, label=f"lap {l}")
    axs[0].set_ylabel(f"offset from lap {ref_lap} [m]"); axs[0].legend(ncol=5, loc="upper right"); axs[0].grid(alpha=0.3)
    axs[0].set_title(f"Session 1347 Lap-to-Lap Line ({LAB['A+RTS']}) Relative to Lap {ref_lap}")
    for k in ("G", "K+RTS", "A+RTS"):
        axs[1].plot(ref.s, E_lap[k].std(axis=0, ddof=1), color=COL[k], lw=1.8 if "RTS" in k else 1.4, label=LAB[k])
    axs[1].fill_between(ref.s, 0, 1, where=corner_s, transform=axs[1].get_xaxis_transform(), color="#e74c3c", alpha=0.12, label="corners (> 0.8 g)")
    axs[1].set_ylabel("spread across laps (1 sigma) [m]"); axs[1].set_xlabel("distance along lap [m]")
    axs[1].legend(loc="upper right", fontsize=10.5); axs[1].grid(alpha=0.3); axs[1].set_ylim(0, None)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fig_laguna_lap_spread.png")); plt.close(fig)

    print(f"Saved results to {OUT}/ and figures to {FIGS}/fig_laguna_*.png")


if __name__ == "__main__":
    main()
