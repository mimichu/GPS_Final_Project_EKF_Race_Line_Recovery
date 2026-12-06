"""Full-dataset experiment: every run of the Stanford DDL Thunderhill dataset (Oct + Nov 2023).

The vehicle parameters and all filter tuning come from the development run
(VehicleDynamicsDataset_Nov2023_2023-11.csv, the only run used by run_mc.py); every other
run is held out.  Writes results/thunderhill_full/*.json.

    python3 experiments/run_full.py                 # all configs
    python3 experiments/run_full.py nominal         # one config
"""
import glob, hashlib, json, os, sys, time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from src import ddl_data as data, benchmark_degrade as degrade, filters, metrics

_DEFAULT_DATA_DIR = (
    os.path.join(REPO, "data", "ddl_rtk")
    if os.path.isdir(os.path.join(REPO, "data", "ddl_rtk"))
    else os.path.join(REPO, "..", "purl_dataset")
)
DATA_DIR = os.environ.get("PURL_DIR", _DEFAULT_DATA_DIR)
OUT = os.environ.get("RESULTS_FULL_DIR", os.path.join(REPO, "results", "thunderhill_full"))
DEV_NAMES = ("VehicleDynamicsDataset_Nov2023_2023-11.csv", "2023-11.csv")

CONFIGS = {
    "nominal": dict(seeds=25),                              # 5 Hz, corner outages (as in run_mc)
    "random_placement": dict(seeds=10, deg=dict(placement="random")),
    "rate_1hz": dict(seeds=10, deg=dict(rate_hz=1.0)),      # phone-like rate (the Sonoma log is 1 Hz)
}


def run_id(path):
    b = os.path.basename(path).replace("VehicleDynamicsDataset_", "").replace(".csv", "")
    if b.startswith(("Nov", "Oct")):
        mon, rest = b.split("_", 1)        # 'Nov2023', '2023-11_3'
    else:
        rest = b                           # '2023-11_3' or '2023-10'
        mon = "Nov2023" if "-11" in rest else "Oct2023"
    k = rest.split("_")[1] if "_" in rest else "0"
    return f"{mon[:3]}-{int(k):02d}"


def discover():
    """All run files, with byte-identical duplicates removed (keeps the first by name)."""
    files = glob.glob(os.path.join(DATA_DIR, "**", "VehicleDynamicsDataset_*.csv"), recursive=True)
    if not files:
        files = glob.glob(os.path.join(DATA_DIR, "**", "2023-*.csv"), recursive=True)
    files = sorted(files, key=lambda f: (run_id(f)[:3], run_id(f)))
    seen, runs, dups = {}, [], []
    for f in files:
        h = hashlib.md5(open(f, "rb").read()).hexdigest()
        if h in seen:
            dups.append((os.path.basename(f), os.path.basename(seen[h])))
        else:
            seen[h] = f
            runs.append(f)
    return runs, dups


_CACHE = {}
VEH = None


def prepare(path):
    """Load one run and set its start-up times and corner windows from the data."""
    if path in _CACHE:
        return _CACHE[path]
    T, S, raw = data.load(path)
    t = T["t"]
    i5 = int(np.argmax(T["speed"] > 5.0))                   # first sample above 5 m/s
    t_init = float(np.ceil(max(t[0] + 1.5, t[i5] + 1.0)))   # filters start here (integer second)
    t_eval0 = t_init + 4.0                                  # metrics start here
    wins_all, ays = degrade.corner_windows(raw)
    wins = [w for w in wins_all if t_eval0 + 1.0 <= w["tpk"] <= t[-1] - 3.0]
    ev = metrics.Evaluator(T, raw, wins, ays, t_eval0=t_eval0)
    _CACHE[path] = dict(T=T, S=S, raw=raw, t=t, t_init=t_init, t_eval0=t_eval0, wins=wins,
                        n_wins_all=len(wins_all), EV=ev)
    return _CACHE[path]


def _init(veh):
    global VEH
    VEH = veh


def nees(est, T, mask):
    e = np.column_stack([est["pE"] - T["pE"], est["pN"] - T["pN"]])[mask]
    P = est["P2"][mask]
    return float(np.mean(np.einsum("ki,ki->k", e, np.linalg.solve(P, e[..., None])[..., 0])))


def run_one(args):
    path, seed, cfg = args
    R = prepare(path)
    T, S, t, EV, ti = R["T"], R["S"], R["t"], R["EV"], R["t_init"]
    D = degrade.degrade(T, S, R["wins"], seed, cfg.get("deg", {}), t_start=ti - 0.5)
    pr = D["params"]
    est = {}
    est["G"] = filters.gnss_interp(t, D["gnss"], t_init=ti)
    k = filters.ekf_K(t, D["gnss"], pr, t_init=ti, store=True)
    est["K"] = k
    est["K+RTS"] = filters.smooth(t, k, "K")
    a = filters.ekf_A(t, D["S"], D["gnss"], pr, t_init=ti, store=True)
    est["A"] = a
    est["A+RTS"] = filters.smooth(t, a, "A")
    b = filters.ekf_B(t, D["S"], D["gnss"], pr, VEH, t_init=ti, store=True)
    est["B"] = b
    est["C"] = filters.smooth(t, b, "B")
    ev = t >= EV.t_eval0
    mo = degrade.in_intervals(t, D["outages"]) & ev
    g = D["gnss"]
    held = degrade.in_intervals(g["all_t"], D["outages"]) & (g["all_t"] >= EV.t_eval0)
    hk = np.clip(np.round((g["all_t"][held] - t[0]) / data.DT).astype(int), 0, len(t) - 1)
    hz = g["all_z"][held]
    res = {}
    for name, e in est.items():
        r, _ = EV(e, D["outages"])
        if "P2" in e:
            r["nees_all"] = nees(e, T, ev)
            r["nees_out"] = nees(e, T, mo) if mo.any() else float("nan")
        if "nis" in e and len(e["nis"]):
            r["nis_mean"] = float(np.mean(e["nis"]))
        # hold-out score (needs no truth): distance to the withheld degraded fixes.  Reported so
        # the Sonoma protocol (sonoma.py) can be calibrated against truth on this dataset.
        r["holdout_rmse"] = float(np.sqrt(np.mean(
            (e["pE"][hk] - hz[:, 0]) ** 2 + (e["pN"][hk] - hz[:, 1]) ** 2))) if len(hk) else float("nan")
        res[name] = r
    res["_outage_s"] = float(sum(b_ - a_ for a_, b_ in D["outages"]))
    res["_n_outages"] = len(D["outages"])
    return res


METS = ["rmse_e_out", "rmse_s_out", "rmse_tot_out", "rmse_e_all", "rmse_tot_all", "max_e_out",
        "apex_e_mae", "apex_v_mae", "sector_dt_mae", "nees_all", "nees_out", "nis_mean", "holdout_rmse"]
PAIRS = [("B", "A"), ("C", "B"), ("C", "A"), ("A", "G"), ("K", "G"), ("K+RTS", "K"), ("A", "K"),
         ("C", "K+RTS"), ("C", "A+RTS")]


def run_means(rs):
    """Mean over seeds of every metric of every estimator for one run."""
    out = {}
    for k in [k for k in rs[0] if not k.startswith("_")]:
        out[k] = {m: float(np.nanmean([r[k][m] for r in rs])) for m in METS if m in rs[0][k]}
    return out


def pooled(per_run, ids):
    """Statistics across runs (the run is the independent unit; seeds within a run share the
    trajectory).  mean/std over run means, paired differences with a t-based 95% CI."""
    from math import sqrt
    T975 = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
            10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
            18: 2.101, 19: 2.093, 20: 2.086}
    ests = list(per_run[ids[0]].keys())
    out = {}
    for k in ests:
        out[k] = {}
        for m in per_run[ids[0]][k]:
            v = np.array([per_run[i][k][m] for i in ids])
            out[k][m] = dict(mean=float(np.nanmean(v)), std=float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0,
                             min=float(np.nanmin(v)), max=float(np.nanmax(v)))
    out["_paired"] = {}
    for x, y in PAIRS:
        d = {}
        for m in per_run[ids[0]][x]:
            if m in per_run[ids[0]][y]:
                v = np.array([per_run[i][x][m] - per_run[i][y][m] for i in ids])
                v = v[~np.isnan(v)]
                n = len(v)
                ci = T975.get(n - 1, 1.96) * v.std(ddof=1) / sqrt(n) if n > 1 else float("nan")
                d[m] = dict(mean=float(v.mean()), ci95=float(ci), runs_improved=int(np.sum(v < 0)), n_runs=n)
        out["_paired"][f"{x}-{y}"] = d
    out["_n_runs"] = len(ids)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1:] or list(CONFIGS)
    runs, dups = discover()
    dev = [f for f in runs if os.path.basename(f) in DEV_NAMES][0]
    Rd = prepare(dev)
    veh = data.identify_vehicle(Rd["T"], Rd["S"])
    _init(veh)
    meta = dict(dev_run=run_id(dev), vehicle=veh, duplicates_skipped=dups, runs={},
                nominal_degradation={k: (float(v) if not isinstance(v, str) else v)
                                     for k, v in degrade.NOMINAL.items()})
    usable = []
    for f in runs:
        R = prepare(f)
        T = R["T"]
        own = data.identify_vehicle(T, R["S"])
        path_len = float(np.sum(np.hypot(np.diff(T["pE"]), np.diff(T["pN"]))))
        ok = len(R["wins"]) >= 3 and (T["t"][-1] - R["t_eval0"]) >= 30.0
        meta["runs"][run_id(f)] = dict(
            file=os.path.relpath(f, DATA_DIR), duration_s=float(T["t"][-1] - T["t"][0]), length_m=path_len,
            v_max=float(T["speed"].max()), t_init=R["t_init"], t_eval0=R["t_eval0"],
            n_corners=len(R["wins"]), n_corners_before_trim=R["n_wins_all"],
            peak_g=float(max(w["peak_g"] for w in R["wins"])) if R["wins"] else 0.0,
            corner_time_frac=float(sum(w["t1"] - w["t0"] for w in R["wins"]) / (T["t"][-1] - R["t_eval0"])),
            own_fit=dict(cf=own["cf"], cr=own["cr"], Rw=own["Rw_fit"]), used=bool(ok))
        if ok:
            usable.append(f)
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
    print(f"{len(runs)} unique runs ({len(dups)} duplicates skipped), {len(usable)} usable; dev = {run_id(dev)}", flush=True)
    with Pool(int(os.environ.get("NPROC", 4)), initializer=_init, initargs=(veh,)) as pool:
        for name in names:
            cfg = CONFIGS[name]
            t0 = time.time()
            jobs = [(f, s, cfg) for f in usable for s in range(cfg["seeds"])]
            rs = pool.map(run_one, jobs, chunksize=1)
            per_run, raw = {}, {}
            for i, f in enumerate(usable):
                r = rs[i * cfg["seeds"]:(i + 1) * cfg["seeds"]]
                per_run[run_id(f)] = run_means(r)
                raw[run_id(f)] = r
            ids = list(per_run)
            held = [i for i in ids if i != run_id(dev)]
            sm = dict(per_run=per_run, pooled_heldout=pooled(per_run, held), pooled_all=pooled(per_run, ids),
                      n_seeds=cfg["seeds"], heldout_runs=held,
                      outage_s_mean={i: float(np.mean([r["_outage_s"] for r in raw[i]])) for i in ids})
            json.dump(sm, open(f"{OUT}/summary_{name}.json", "w"), indent=1)
            json.dump(raw, open(f"{OUT}/raw_{name}.json", "w"))
            print(name, f"{time.time() - t0:.0f}s",
                  {k: round(v["rmse_tot_out"]["mean"], 3) for k, v in sm["pooled_heldout"].items() if not k.startswith("_")},
                  flush=True)
