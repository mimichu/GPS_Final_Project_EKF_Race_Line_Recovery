"""Sonoma Raceway phone log (RaceChrono export, Pixel phone): racing line without ground truth.

The log holds 1 Hz receiver fixes (position, reported accuracy, speed, bearing) that RaceChrono
resampled to 20 Hz by linear interpolation.  It has no IMU, steering or wheel-speed channel, so
filters A and B/C cannot run on it.  What runs is the GNSS-only filter K and its RTS smoother
(K+RTS), the same code that is scored against truth on Thunderhill by run_full.py.

Because there is no truth, the evaluation is:
  (a) hold-out: real fixes are withheld in 2-4 s windows (in corners, or at random) and each
      estimator is scored on how well it predicts the withheld fixes;
  (b) innovation (NIS) consistency of K;
  (c) physical plausibility: lateral acceleration implied by each path;
  (d) lap-to-lap repeatability of the line over the flying laps.

    python3 experiments/sonoma.py   # writes results/sonoma/ and figs/fig_sonoma_*.png
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from src import filters
from src.benchmark_degrade import in_intervals
from src.plotstyle import PAL, LAB

_DEFAULT_SONOMA_DIR = (
    os.path.join(REPO, "data")
    if glob.glob(os.path.join(REPO, "data", "session_*sonoma*.csv"))
    else os.path.join(REPO, "..", "custom_sonoma_race_data")
)
DATA_DIR = os.environ.get("SONOMA_DIR", _DEFAULT_SONOMA_DIR)
OUT = os.environ.get("RESULTS_SONOMA_DIR", os.path.join(REPO, "results", "sonoma"))
FIGS = os.environ.get("FIGS_DIR", os.path.join(REPO, "figs"))
G = 9.81
DT = 0.05                    # output grid: 20 Hz
R_EARTH = 6378137.0
TUNE_LAPS, TEST_LAPS = (1, 2), (3, 4, 5, 6, 7)   # lap 8 contains the in-lap and is not scored
FLYING = (2, 3, 4, 5, 6, 7)
N_SEEDS = 30
SIG_SPD, SIG_CRS = 0.3, np.deg2rad(2.0)          # assumed receiver speed / course noise
SCALES = (0.05, 0.1, 0.2, 0.4, 0.71)   # candidates for sigma_pos = scale * reported accuracy
LAGS = (None, 0.0, 0.2, 0.4, 0.6)      # candidate speed/course latency [s]; None = position only
COL = {k: PAL[k] for k in ("G", "K", "K+RTS")}   # shared palette (src/plotstyle.py)


def load_session(path=None):
    """Return the native 1 Hz fixes of a RaceChrono v3 CSV in a local ENU frame."""
    if path is None:
        candidates = sorted(glob.glob(os.path.join(DATA_DIR, "session_*sonoma*.csv")))
        if not candidates:
            candidates = sorted(glob.glob(os.path.join(DATA_DIR, "session_*.csv")))
        path = candidates[0]
    with open(path) as fh:
        hi = next(i for i, l in enumerate(fh) if l.startswith("timestamp,"))
    df = pd.read_csv(path, skiprows=hi).iloc[2:].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    t = df["timestamp"].to_numpy()
    native = np.abs(t - np.round(t)) < 1e-3          # receiver epochs are on whole seconds
    fx = df[native].reset_index(drop=True)
    lat0, lon0 = df["latitude"].iloc[0], df["longitude"].iloc[0]   # same origin as the notebook
    N = np.radians(fx["latitude"] - lat0).to_numpy() * R_EARTH
    E = np.radians(fx["longitude"] - lon0).to_numpy() * R_EARTH * np.cos(np.radians(lat0))
    crs = np.pi / 2 - np.radians(fx["bearing"].to_numpy())          # CCW from East
    F = dict(t=fx["timestamp"].to_numpy() - fx["timestamp"].iloc[0], z=np.column_stack([E, N]),
             acc=fx["accuracy"].to_numpy(), spd=fx["speed"].to_numpy(), crs=crs,
             lap=fx["lap_number"].ffill().fillna(0).to_numpy().astype(int),
             sats=fx["satellites"].to_numpy())
    rc = dict(t=t - fx["timestamp"].iloc[0], lat_acc_g=df["lateral_acc"].to_numpy(),
              lap=df["lap_number"].ffill().fillna(0).to_numpy().astype(int))
    info = dict(file=os.path.basename(path), n_rows=int(len(df)), n_fixes=int(len(fx)),
                native_rate_hz=float(1 / np.median(np.diff(F["t"]))), logged_rate_hz=20.0,
                duration_s=float(F["t"][-1]), origin=[float(lat0), float(lon0)],
                accuracy_m=dict(p05=float(np.percentile(F["acc"], 5)), median=float(np.median(F["acc"])),
                                p95=float(np.percentile(F["acc"], 95))),
                satellites_median=float(np.median(F["sats"])), v_max=float(F["spd"].max()),
                laps={int(l): dict(time_s=float(np.ptp(df.loc[df.lap_number == l, "elapsed_time"])),
                                   length_m=float(np.ptp(df.loc[df.lap_number == l, "distance_traveled"])))
                      for l in sorted(df["lap_number"].dropna().unique())})
    return F, rc, info


def lat_acc_from_fixes(F):
    """Lateral acceleration from receiver speed x course rate (central difference, 1 Hz)."""
    c = np.unwrap(np.nan_to_num(F["crs"]))
    return F["spd"] * np.gradient(c, F["t"])


def corner_windows(F, thresh_g=0.8, merge_s=1.5):
    """Same rule as on Thunderhill (|a_y| > 0.8 g), with a_y from the fixes themselves."""
    ay = lat_acc_from_fixes(F)
    m = np.abs(ay) > thresh_g * G
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    segs = list(zip(edges[0::2], edges[1::2] - 1))
    merged = []
    for a, b in segs:
        if merged and F["t"][a] - F["t"][merged[-1][1]] <= merge_s:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    wins = []
    for a, b in merged:
        k = a + int(np.argmax(np.abs(ay[a:b + 1])))
        wins.append(dict(t0=float(F["t"][a]), t1=float(F["t"][b]), tpk=float(F["t"][k]),
                         peak_g=float(abs(ay[k]) / G), lap=int(F["lap"][k])))
    return wins, ay


def make_windows(wins, rng, placement, span):
    """2-4 s hold-out windows: centred near each corner peak, or as many placed at random."""
    D = rng.uniform(2.0, 4.0, len(wins))
    if placement == "corner":
        iv = [(w["tpk"] + rng.uniform(-0.5, 0.5) - d / 2,) for w, d in zip(wins, D)]
        iv = [(a[0], a[0] + d) for a, d in zip(iv, D)]
    else:   # non-overlapping by construction: spread the free time between the windows at random
        lo, hi = span
        free = (hi - lo) - D.sum() - 2.0 * (len(D) + 1)
        cuts = np.sort(rng.uniform(0, free, len(D)))
        start = lo + 2.0 + cuts + np.r_[0, np.cumsum(D[:-1] + 2.0)]
        iv = [(a, a + d) for a, d in zip(start, D)]
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1] + 1.0:      # keep at least one fix between windows
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def grid(F):
    t = np.arange(0, int(round(F["t"][-1] / DT)) + 1) * DT
    return t, np.round(F["t"] / DT).astype(int)


def estimate(F, t, idx, keep, cfg, t_init, tune=None):
    """cfg = (scale, v_lag): sigma_pos = scale * reported accuracy; v_lag = latency of the
    reported speed/course in seconds, or None to ignore speed/course (position only)."""
    scale, v_lag = cfg
    gn = dict(t=F["t"][keep], z=F["z"][keep], idx=idx[keep], sig_pos=scale * F["acc"][keep])
    if v_lag is not None:
        gn.update(spd=F["spd"][keep], crs=F["crs"][keep], v_lag=v_lag)
    p = dict(sigma_spd=SIG_SPD, sigma_crs=SIG_CRS)
    k = filters.ekf_K(t, gn, p, t_init=t_init, store=True, tune=tune)
    return {"G": filters.gnss_interp(t, gn, t_init=t_init), "K": k, "K+RTS": filters.smooth(t, k, "K")}


def score(est, F, idx, held):
    """Error at the withheld fixes, split along/across the fix's own course."""
    e = np.column_stack([est["pE"][idx[held]], est["pN"][idx[held]]]) - F["z"][held]
    c, s = np.cos(F["crs"][held]), np.sin(F["crs"][held])
    return dict(tot=np.hypot(e[:, 0], e[:, 1]), along=e[:, 0] * c + e[:, 1] * s, cross=-e[:, 0] * s + e[:, 1] * c)


def holdout(F, t, idx, wins, laps, placement, cfg, t_init, seeds, tune=None):
    w = [x for x in wins if x["lap"] in laps]
    inlap = np.isin(F["lap"], laps)
    span = (F["t"][inlap].min(), F["t"][inlap].max())
    pool = {k: dict(tot=[], along=[], cross=[]) for k in ("G", "K", "K+RTS")}
    n_held, gap = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        iv = make_windows(w, rng, placement, span)
        held = in_intervals(F["t"], iv) & inlap & np.isfinite(F["crs"])
        est = estimate(F, t, idx, ~in_intervals(F["t"], iv), cfg, t_init, tune)
        for k, e in est.items():
            sc = score(e, F, idx, held)
            for m in sc:
                pool[k][m].append(sc[m])
        n_held.append(int(held.sum()))
        gap += [float(np.sum(in_intervals(F["t"], [i])) + 1) for i in iv]
    rms = lambda x: float(np.sqrt(np.mean(np.concatenate(x) ** 2)))
    res = {k: dict(rmse_tot=rms(v["tot"]), rmse_cross=rms(v["cross"]), rmse_along=rms(v["along"]),
                   p95_tot=float(np.percentile(np.concatenate(v["tot"]), 95)),
                   per_seed_tot=[float(np.sqrt(np.mean(a ** 2))) for a in v["tot"]],
                   per_seed_cross=[float(np.sqrt(np.mean(a ** 2))) for a in v["cross"]]) for k, v in pool.items()}
    for a, b in (("K+RTS", "G"), ("K+RTS", "K"), ("K", "G")):
        for m in ("tot", "cross"):
            d = np.array(res[a][f"per_seed_{m}"]) - np.array(res[b][f"per_seed_{m}"])
            res[f"{a}-{b}:{m}"] = dict(mean=float(d.mean()), ci95=float(1.96 * d.std(ddof=1) / np.sqrt(len(d))),
                                       frac_improved=float(np.mean(d < 0)))
    res["_n_windows"] = len(w)
    res["_held_fixes_per_seed"] = float(np.mean(n_held))
    res["_mean_gap_s"] = float(np.mean(gap))
    return res


def implied_lat_acc(pE, pN, h=5):
    """Lateral acceleration [g] implied by a 20 Hz path (central differences over +/- h samples)."""
    v = np.column_stack([pE[2 * h:] - pE[:-2 * h], pN[2 * h:] - pN[:-2 * h]]) / (2 * h * DT)
    a = np.column_stack([pE[2 * h:] - 2 * pE[h:-h] + pE[:-2 * h], pN[2 * h:] - 2 * pN[h:-h] + pN[:-2 * h]]) / (h * DT) ** 2
    out = np.full(len(pE), np.nan)
    out[h:-h] = (v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]) / np.maximum(np.hypot(v[:, 0], v[:, 1]), 1.0) / G
    return out


class LapRef:
    """Reference line = K+RTS path of one lap; other laps are expressed as lateral offset e(s)."""

    def __init__(self, pE, pN, ds=1.0):
        seg = np.hypot(np.diff(pE), np.diff(pN))
        s = np.r_[0, np.cumsum(seg)]
        self.s = np.arange(0, s[-1], ds)
        self.c = np.column_stack([np.interp(self.s, s, pE), np.interp(self.s, s, pN)])
        d = np.gradient(self.c, ds, axis=0)
        self.tan = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.nor = np.column_stack([-self.tan[:, 1], self.tan[:, 0]])
        self.L, self.ds = s[-1], ds

    def offset(self, pE, pN, win_m=150.0):
        own = np.r_[0, np.cumsum(np.hypot(np.diff(pE), np.diff(pN)))]
        g = np.round(own * self.L / own[-1] / self.ds).astype(int)
        w = int(win_m / self.ds)
        cand = np.clip(g[:, None] + np.arange(-w, w + 1)[None, :], 0, len(self.s) - 1)
        d2 = (pE[:, None] - self.c[cand, 0]) ** 2 + (pN[:, None] - self.c[cand, 1]) ** 2
        j = cand[np.arange(len(pE)), np.argmin(d2, axis=1)]
        d = np.column_stack([pE - self.c[j, 0], pN - self.c[j, 1]])
        s = self.s[j] + np.sum(d * self.tan[j], axis=1)
        e = np.sum(d * self.nor[j], axis=1)
        o = np.argsort(s)
        return np.interp(self.s, s[o], e[o])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from src.plotstyle import setup, shadow_bar
    setup()
    os.makedirs(OUT, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
    F, rc, info = load_session()
    t, idx = grid(F)
    t_init = float(F["t"][np.argmax(F["spd"] > 5.0)] + 2.0)
    wins, ay = corner_windows(F)
    wins = [w for w in wins if w["tpk"] > t_init + 5]
    info.update(t_init=t_init, n_corner_windows={int(l): sum(w["lap"] == l for w in wins) for l in range(1, 9)},
                corner_time_frac_flying=float(np.mean(np.abs(ay[np.isin(F["lap"], FLYING)]) > 0.8 * G)),
                assumed=dict(sigma_spd=SIG_SPD, sigma_crs_deg=float(np.degrees(SIG_CRS)), q_j=filters.K_TUNE["q_j"]))

    # ---- choose sigma_pos scale and the speed/course latency on the tuning laps only
    #      (criterion: hold-out error of K+RTS; candidates include "ignore speed/course")
    tune = {}
    for sc in SCALES:
        for lag in LAGS:
            r = [holdout(F, t, idx, wins, TUNE_LAPS, pl, (sc, lag), t_init, range(1000, 1006)) for pl in ("corner", "random")]
            tune[(sc, lag)] = float(np.sqrt(np.mean([x["K+RTS"]["rmse_tot"] ** 2 for x in r])))
            print("tune", sc, lag, round(tune[(sc, lag)], 2), flush=True)
    cfg = min(tune, key=tune.get)
    cfg_pos = min((k for k in tune if k[1] is None), key=tune.get)       # best position-only
    cfg_nolag = min((k for k in tune if k[1] == 0.0), key=tune.get)      # best without latency model
    scale = cfg
    info["tuning"] = dict(chosen=dict(sigma_pos_scale=cfg[0], v_lag_s=cfg[1]), tuned_on_laps=list(TUNE_LAPS),
                          grid=[dict(scale=k[0], v_lag=k[1], krts_holdout_rmse=v) for k, v in tune.items()])

    # ---- (a) hold-out on the test laps
    res = dict(info=info, holdout={})
    for pl in ("corner", "random"):
        res["holdout"][pl] = holdout(F, t, idx, wins, TEST_LAPS, pl, scale, t_init, range(N_SEEDS))
        print(pl, {k: round(v["rmse_tot"], 2) for k, v in res["holdout"][pl].items() if k in COL}, flush=True)
    # sensitivity of the hold-out result to the one Thunderhill-tuned parameter of K
    res["holdout_qj_sensitivity"] = {
        str(q): holdout(F, t, idx, wins, TEST_LAPS, "corner", scale, t_init, range(10), tune=dict(q_j=q))["K+RTS"]["rmse_tot"]
        for q in (2.0, 4.0, 8.0, 15.0, 30.0)}
    # ablation: the same smoother without the receiver speed/course measurements
    res["holdout_variants"] = {
        name: dict(cfg=dict(sigma_pos_scale=c[0], v_lag_s=c[1]),
                   **{pl: {k: holdout(F, t, idx, wins, TEST_LAPS, pl, c, t_init, range(10))[k]["rmse_tot"]
                           for k in ("K", "K+RTS")} for pl in ("corner", "random")})
        for name, c in (("position_only", cfg_pos), ("velocity_no_latency_model", cfg_nolag))}
    # leave-one-out: every 5th fix withheld on its own -> close to the fix-noise floor
    loo = []
    for off in range(5):
        held = (np.arange(len(F["t"])) % 5 == off) & np.isin(F["lap"], TEST_LAPS) & np.isfinite(F["crs"])
        est = estimate(F, t, idx, ~held, scale, t_init)
        loo.append({k: score(e, F, idx, held) for k, e in est.items()})
    res["leave_one_out"] = {k: {m: float(np.sqrt(np.mean(np.concatenate([l[k][m] for l in loo]) ** 2)))
                                for m in ("tot", "cross", "along")} for k in COL}

    # ---- full-data estimates
    full = estimate(F, t, idx, np.ones(len(F["t"]), bool), scale, t_init)
    lap_t = np.interp(t, F["t"], F["lap"]).round().astype(int)
    fly = np.isin(lap_t, FLYING)
    # (b) NIS of K
    nis = full["K"]["nis"]
    ep = F["t"][idx > full["K"]["k0"]]
    nm = np.isin(np.interp(ep, F["t"], F["lap"]).round(), FLYING)
    res["nis"] = dict(mean=float(np.mean(nis[nm])), expected=2.0, frac_below_5p99=float(np.mean(nis[nm] < 5.99)),
                      n=int(nm.sum()))
    resid = np.column_stack([full["K+RTS"]["pE"][idx], full["K+RTS"]["pN"][idx]]) - F["z"]
    fm = np.isin(F["lap"], FLYING)
    rr = resid[fm]
    res["smoother_residual"] = dict(rms_per_axis=float(np.sqrt(np.mean(rr ** 2))),
                                    lag1_autocorr=float(np.mean(rr[1:] * rr[:-1]) / np.mean(rr ** 2)))
    # (c) implied lateral acceleration
    pl_ = {k: implied_lat_acc(full[k]["pE"], full[k]["pN"]) for k in COL}
    res["implied_lat_acc_g"] = {k: dict(p99=float(np.nanpercentile(np.abs(v[fly]), 99)), max=float(np.nanmax(np.abs(v[fly]))),
                                        rms_jerk_gps=float(np.sqrt(np.nanmean(np.gradient(v[fly], DT) ** 2))))
                                for k, v in pl_.items()}
    rcm = np.isin(rc["lap"], FLYING)
    res["implied_lat_acc_g"]["RaceChrono channel"] = dict(
        p99=float(np.nanpercentile(np.abs(rc["lat_acc_g"][rcm]), 99)), max=float(np.nanmax(np.abs(rc["lat_acc_g"][rcm]))))
    # (d) lap-to-lap repeatability
    REF = 5
    m = lap_t == REF
    ref = LapRef(full["K+RTS"]["pE"][m], full["K+RTS"]["pN"][m])
    others = [l for l in FLYING if l != REF]
    E = {k: np.array([ref.offset(full[k]["pE"][lap_t == l], full[k]["pN"][lap_t == l]) for l in others]) for k in ("G", "K+RTS")}
    inner = (ref.s > 30) & (ref.s < ref.L - 30)
    kap = np.gradient(np.unwrap(np.arctan2(ref.tan[:, 1], ref.tan[:, 0])), ref.ds)
    kap = np.convolve(kap, np.ones(21) / 21, "same")
    vref = np.interp(ref.s, np.r_[0, np.cumsum(np.hypot(np.diff(full["K+RTS"]["pE"][m]), np.diff(full["K+RTS"]["pN"][m])))],
                     full["K+RTS"]["speed"][m])
    corner_s = (np.abs(kap) * vref ** 2 > 0.8 * G) & inner
    res["lap_spread_m"] = {}
    for k, e in E.items():
        sd = e.std(axis=0, ddof=1)
        rough = np.sqrt(np.mean(np.diff(e[:, inner], 2, axis=1) ** 2))
        res["lap_spread_m"][k] = dict(median=float(np.median(sd[inner])), mean=float(np.mean(sd[inner])),
                                      corners=float(np.mean(sd[corner_s])), straights=float(np.mean(sd[inner & ~corner_s])),
                                      roughness=float(rough))
    res["lap_spread_m"]["_ref_lap"] = REF
    res["lap_spread_m"]["_laps"] = others
    res["lap_spread_m"]["_ref_length_m"] = float(ref.L)
    # OSM centreline check (fixed 4.08 km Full Sonoma layout)
    cl_path = os.path.join(DATA_DIR, "sonoma_reusable_osm_centerline.csv")
    cl = pd.read_csv(cl_path) if os.path.exists(cl_path) else None
    cl_bounds = None
    if cl is not None:
        c = cl[["x_m", "y_m"]].to_numpy()
        d = np.min(np.hypot(F["z"][fm, 0][:, None] - c[None, :, 0], F["z"][fm, 1][:, None] - c[None, :, 1]), axis=1)
        res["osm_centerline"] = dict(length_m=float(cl["s_m"].iloc[-1]), driven_lap_m=float(ref.L),
                                     frac_fixes_within_15m=float(np.mean(d < 15)), max_dist_m=float(d.max()))
        if {"psi_rad", "w_tr_left_m", "w_tr_right_m"}.issubset(cl.columns):
            sp, cp = np.sin(cl["psi_rad"].to_numpy()), np.cos(cl["psi_rad"].to_numpy())
            lx = cl["x_m"].to_numpy() - cl["w_tr_left_m"].to_numpy() * sp
            ly = cl["y_m"].to_numpy() + cl["w_tr_left_m"].to_numpy() * cp
            rx = cl["x_m"].to_numpy() + cl["w_tr_right_m"].to_numpy() * sp
            ry = cl["y_m"].to_numpy() - cl["w_tr_right_m"].to_numpy() * cp
            cl_bounds = (lx, ly, rx, ry)
    json.dump(res, open(f"{OUT}/summary_sonoma.json", "w"), indent=1)

    # ---------------------------------------------------------------- figures
    fig, ax = plt.subplots(figsize=(10, 7.5))
    if cl is not None:
        if cl_bounds is not None:
            lx, ly, rx, ry = cl_bounds
            ax.plot(lx, ly, "-", color="#cccccc", lw=1.0, zorder=1)
            ax.plot(rx, ry, "-", color="#cccccc", lw=1.0, zorder=1, label="OSM track limits (±6 m)")
        ax.plot(cl["x_m"], cl["y_m"], "--", color="#999999", lw=1.2, zorder=1,
                label=f"OSM centerline ({cl['s_m'].iloc[-1]/1e3:.2f} km)")
    ax.plot(F["z"][fm, 0], F["z"][fm, 1], ".", color="k", ms=3, label="1 Hz phone fixes (laps 2-7)")
    ax.plot(full["K+RTS"]["pE"][fly], full["K+RTS"]["pN"][fly], color=COL["K+RTS"], lw=1.2, label=f"{LAB['K+RTS']} line")
    wt = np.array([w["tpk"] for w in wins if w["lap"] == REF])
    ax.plot(np.interp(wt, t, full["K+RTS"]["pE"]), np.interp(wt, t, full["K+RTS"]["pN"]), "o", mfc="none", mec="#e74c3c",
            ms=13, mew=2, label=f"corner windows (|a_y| > 0.8 g), lap {REF}")
    ax.set_aspect("equal"); ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
    ax.set_title("Sonoma Raceway: phone GNSS and smoothed line"); ax.legend(loc="best"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_sonoma_map.png"); plt.close(fig)

    # corner hold-out example (seed 0, test lap), two corners
    rng = np.random.default_rng(0)
    wt_ = [x for x in wins if x["lap"] in TEST_LAPS]
    iv = make_windows(wt_, rng, "corner", None)
    keep = ~in_intervals(F["t"], iv)
    est = estimate(F, t, idx, keep, scale, t_init)
    errs = [np.max(np.hypot(est["G"]["pE"][idx[in_intervals(F["t"], [i])]] - F["z"][in_intervals(F["t"], [i]), 0],
                            est["G"]["pN"][idx[in_intervals(F["t"], [i])]] - F["z"][in_intervals(F["t"], [i]), 1])) for i in iv]
    pick = np.argsort(errs)[[-1, len(errs) // 2]]
    fig, axs = plt.subplots(1, 3, figsize=(19, 6.3), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    # left panel: where the two windows sit on the whole track
    ov = axs[0]
    if cl is not None and cl_bounds is not None:
        lx, ly, rx, ry = cl_bounds
        ov.plot(lx, ly, "-", color="#d8d8d8", lw=0.9, zorder=0)
        ov.plot(rx, ry, "-", color="#d8d8d8", lw=0.9, zorder=0, label="OSM track limits")
    ov.plot(full["K+RTS"]["pE"][fly], full["K+RTS"]["pN"][fly], color="#c8c8c8", lw=1.6,
            label=f"{LAB['K+RTS']} line, laps 2-7")
    ov.plot(F["z"][fm, 0], F["z"][fm, 1], ".", color="#777777", ms=2, label="1 Hz phone fixes")
    tags = ["(a)", "(b)"]
    for ax, j, tag in zip(axs[1:], pick, tags):
        a, b = iv[j]
        mt = (t > a - 4) & (t < b + 4)
        mf = (F["t"] > a - 4) & (F["t"] < b + 4)
        for k, ls in (("G", "--"), ("K", "-"), ("K+RTS", "-")):
            ax.plot(est[k]["pE"][mt], est[k]["pN"][mt], ls, color=COL[k], lw=2.5 if k == "K+RTS" else 1.8,
                    label=LAB[k])
        ax.plot(F["z"][mf & keep, 0], F["z"][mf & keep, 1], "o", color="k", ms=7, label="fixes given to the filter")
        ax.plot(F["z"][mf & ~keep, 0], F["z"][mf & ~keep, 1], "o", mfc="none", mec="#e74c3c", ms=10, mew=2.2, label="withheld fixes")
        ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=0.3); ax.set_xlabel("East [m]")
        # Overlay local OSM track boundaries without expanding zoom limits
        if cl is not None and cl_bounds is not None:
            xl, yl = ax.get_xlim(), ax.get_ylim()
            lx, ly, rx, ry = cl_bounds
            ax.plot(lx, ly, "-", color="#bbbbbb", lw=1.2, zorder=0)
            ax.plot(rx, ry, "-", color="#bbbbbb", lw=1.2, zorder=0, label="OSM track limits")
            ax.plot(cl["x_m"], cl["y_m"], ":", color="#cccccc", lw=1.0, zorder=0)
            ax.set_xlim(xl); ax.set_ylim(yl)
        ax.set_title(f"{tag} lap {int(F['lap'][np.argmin(np.abs(F['t'] - a))])}, {b - a:.1f} s window")
        # mark this window on the overview: the withheld stretch in red plus a labelled box
        mw = (t >= a) & (t <= b)
        ov.plot(full["K+RTS"]["pE"][mw], full["K+RTS"]["pN"][mw], color="#e74c3c", lw=5, solid_capstyle="round")
        xE, xN = est["K+RTS"]["pE"][mt], est["K+RTS"]["pN"][mt]
        pad = 40
        x0, y0, x1, y1 = xE.min() - pad, xN.min() - pad, xE.max() + pad, xN.max() + pad
        ov.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#1f1f1f", lw=1.6, ls="--", zorder=4))
        ov.annotate(tag, (x1, y1), xytext=(4, 2), textcoords="offset points", ha="left", va="bottom",
                    fontsize=14, fontweight="bold", color="#1f1f1f")
    ov.plot([], [], color="#e74c3c", lw=5, label="withheld windows (a), (b)")
    ov.set_aspect("equal"); ov.grid(alpha=0.3); ov.set_xlabel("East [m]"); ov.set_ylabel("North [m]")
    ov.set_title("whole track: where the windows are"); ov.legend(loc="lower left", fontsize=10.5)
    axs[1].set_ylabel("North [m]"); axs[1].legend(loc="best")
    fig.suptitle("Sonoma hold-out: predicting withheld phone fixes in a corner", fontsize=17)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_sonoma_holdout_corner.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    ymax = 1.15 * max(res["holdout"][pl]["K"]["rmse_tot"] for pl in ("corner", "random"))
    for ax, pl in zip(axs, ("corner", "random")):
        r = res["holdout"][pl]
        x = np.arange(3); wd = 0.26
        ax.set_ylim(0, ymax); ax.set_xlim(-0.55, 2.55)
        for i, k in enumerate(COL):
            vals = [r[k]["rmse_tot"], r[k]["rmse_cross"], r[k]["rmse_along"]]
            shadow_bar(ax, x + (i - 1) * wd, vals, wd, COL[k], label=LAB[k])
            for xi, v in zip(x + (i - 1) * wd, vals):
                ax.text(xi, v + 0.012 * ymax, f"{v:.1f}", ha="center", va="bottom", fontsize=11)
        ax.axhline(res["leave_one_out"]["K+RTS"]["tot"], color="k", ls=":", lw=1.5, zorder=6,
                   label=f"single-fix floor {res['leave_one_out']['K+RTS']['tot']:.1f} m")
        ax.set_xticks(x); ax.set_xticklabels(["total", "cross-track", "along-track"])
        ax.set_title(f"{pl} windows (2-4 s)"); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("RMSE to withheld fixes [m]"); axs[1].legend(loc="upper right", fontsize=11)
    fig.suptitle(f"Sonoma hold-out, laps 3-7, {N_SEEDS} seeds", fontsize=17)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_sonoma_holdout_bars.png"); plt.close(fig)

    fig, axs = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for e, l in zip(E["K+RTS"], others):
        axs[0].plot(ref.s, e, lw=1.2, label=f"lap {l}")
    axs[0].set_ylabel(f"offset from lap {REF} [m]"); axs[0].legend(ncol=5, loc="upper right"); axs[0].grid(alpha=0.3)
    axs[0].set_title(f"Lap-to-lap line ({LAB['K+RTS']}) relative to the reference lap")
    axs[1].plot(ref.s, E["G"].std(axis=0, ddof=1), color=COL["G"], lw=1.5, label=LAB["G"])
    axs[1].plot(ref.s, E["K+RTS"].std(axis=0, ddof=1), color=COL["K+RTS"], lw=2, label=LAB["K+RTS"])
    axs[1].fill_between(ref.s, 0, 1, where=corner_s, transform=axs[1].get_xaxis_transform(), color="#e74c3c", alpha=0.12,
                        label="corners (> 0.8 g)")
    axs[1].set_ylabel("spread across laps (1 sigma) [m]"); axs[1].set_xlabel("distance along lap [m]")
    axs[1].legend(loc="upper right", fontsize=11); axs[1].grid(alpha=0.3); axs[1].set_ylim(0, None)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_sonoma_lap_spread.png"); plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k not in ("holdout", "info")}, indent=1))


if __name__ == "__main__":
    main()
