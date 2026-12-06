"""Monte Carlo driver: nominal experiment + ablations. Writes results/thunderhill_dev/*.json."""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from src import ddl_data as data, benchmark_degrade as degrade, filters, metrics

_CANDIDATES = [
    os.path.join(REPO, "data", "ddl_rtk", "2023-11.csv"),
    os.path.join(REPO, "data", "VehicleDynamicsDataset_Nov2023_2023-11.csv"),
    *[os.path.join(REPO, "..", "purl_dataset", d, "VehicleDynamicsDataset_Nov2023_2023-11.csv")
      for d in ("purl_Nov2023", "")],
]
CSV = os.environ.get("THUNDERHILL_CSV", next((c for c in _CANDIDATES if os.path.exists(c)), _CANDIDATES[0]))
OUT = os.environ.get("RESULTS_DIR", os.path.join(REPO, "results", "thunderhill_dev"))
T, S, raw = data.load(CSV)
VEH = data.identify_vehicle(T, S)
WINS, AYS = degrade.corner_windows(raw)
EV = metrics.Evaluator(T, raw, WINS, AYS)
t = T["t"]

def nees(est, mask):
    e = np.column_stack([est["pE"] - T["pE"], est["pN"] - T["pN"]])[mask]
    P = est["P2"][mask]
    return float(np.mean(np.einsum("ki,ki->k", e, np.linalg.solve(P, e[..., None])[..., 0])))

def run_one(args):
    seed, cfg = args
    p = cfg.get("deg", {})
    D = degrade.degrade(T, S, WINS, seed, p)
    pr = D["params"]
    res = {}
    est = {}
    est["G"] = filters.gnss_interp(t, D["gnss"])
    a = filters.ekf_A(t, D["S"], D["gnss"], pr, drift_states=cfg.get("A_drift", False), store=cfg.get("A_rts", False))
    est["A"] = a
    if cfg.get("A_rts"):
        est["A+RTS"] = filters.smooth(t, a, "A")
    b = filters.ekf_B(t, D["S"], D["gnss"], pr, VEH, drift_states=cfg.get("B_drift", True), store=True, tune=cfg.get("tune"))
    est["B"] = b
    est["C"] = filters.smooth(t, b, "B")
    mo = degrade.in_intervals(t, D["outages"]) & (t >= EV.t_eval0)
    ev = t >= EV.t_eval0
    for k, e in est.items():
        r, _ = EV(e, D["outages"])
        if "P2" in e:
            r["nees_all"] = nees(e, ev); r["nees_out"] = nees(e, mo)
        if "nis" in e and len(e["nis"]):
            r["nis_mean"] = float(np.mean(e["nis"]))
        res[k] = r
    res["_outage_s"] = float(sum(b_ - a_ for a_, b_ in D["outages"]))
    res["_n_outages"] = len(D["outages"])
    res["_Rw_final"] = float(b["x"][-1, filters.IRW])
    return res

CONFIGS = {
    "nominal": dict(seeds=100, A_rts=True),
    "random_placement": dict(seeds=50, deg=dict(placement="random")),
    "rate_1hz": dict(seeds=50, deg=dict(rate_hz=1.0)),
    "rate_10hz": dict(seeds=50, deg=dict(rate_hz=10.0)),
    "A_with_drift_B_without": dict(seeds=50, A_drift=True, B_drift=False),
    "sigma_gm_0.5": dict(seeds=50, deg=dict(sigma_gm=0.5)),
    "sigma_gm_3": dict(seeds=50, deg=dict(sigma_gm=3.0)),
    "tau_gm_5": dict(seeds=50, deg=dict(tau_gm=5.0)),
    "tau_gm_60": dict(seeds=50, deg=dict(tau_gm=60.0)),
    "no_imu_bias": dict(seeds=50, deg=dict(imu_bias=False)),
    "latency_0.2": dict(seeds=50, deg=dict(latency=0.2)),
}

def summarize(rs):
    keys = [k for k in rs[0] if not k.startswith("_")]
    out = {}
    for k in keys:
        mets = [m for m in rs[0][k] if not m.startswith("_")]
        out[k] = {m: dict(mean=float(np.nanmean([r[k][m] for r in rs])),
                          std=float(np.nanstd([r[k][m] for r in rs]))) for m in mets}
    # paired differences with 95% CI
    pairs = [("B", "A"), ("C", "B"), ("C", "A"), ("A", "G")]
    out["_paired"] = {}
    for x, y in pairs:
        if x in rs[0] and y in rs[0]:
            d = {}
            for m in out[x]:
                if m in out[y]:
                    v = np.array([r[x][m] - r[y][m] for r in rs])
                    v = v[~np.isnan(v)]
                    d[m] = dict(mean=float(v.mean()), ci95=float(1.96 * v.std(ddof=1) / np.sqrt(len(v))),
                                frac_improved=float(np.mean(v < 0)))
            out["_paired"][f"{x}-{y}"] = d
    out["_n_seeds"] = len(rs)
    out["_outage_s_mean"] = float(np.mean([r["_outage_s"] for r in rs]))
    out["_Rw_final_mean"] = float(np.mean([r["_Rw_final"] for r in rs]))
    return out

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names = sys.argv[1:] or list(CONFIGS)
    meta = dict(vehicle=VEH, corners=[{k: float(v) for k, v in w.items()} for w in WINS],
                apex_s=EV.apex_s.tolist(), sectors=EV.sectors.tolist(),
                nominal_degradation={k: (float(v) if not isinstance(v, str) else v) for k, v in degrade.NOMINAL.items()})
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
    with Pool(4) as pool:
        for name in names:
            cfg = CONFIGS[name]
            t0 = time.time()
            rs = pool.map(run_one, [(s, cfg) for s in range(cfg["seeds"])])
            json.dump(rs, open(f"{OUT}/raw_{name}.json", "w"))
            sm = summarize(rs)
            json.dump(sm, open(f"{OUT}/summary_{name}.json", "w"), indent=1)
            print(name, f"{time.time()-t0:.0f}s", {k: round(v["rmse_tot_out"]["mean"], 3) for k, v in sm.items() if not k.startswith("_")}, flush=True)
