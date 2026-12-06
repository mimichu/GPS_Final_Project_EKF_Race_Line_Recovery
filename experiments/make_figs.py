"""Result figures for the Thunderhill development run (white background, large fonts)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from experiments import run_mc as R
from src import benchmark_degrade as degrade, filters
from src.plotstyle import PAL, LAB as _LAB, setup, shadow_bar

OUT = os.environ.get("FIG_DIR", os.path.join(REPO, "figs"))
RES = os.environ.get("RESULTS_DIR", os.path.join(REPO, "results", "thunderhill_dev"))
os.makedirs(OUT, exist_ok=True)
COL = dict(PAL, T="#1a1a1a")   # shared palette (src/plotstyle.py); truth in black
LAB = dict(_LAB, G="GNSS fixes / interp.")
LS = dict(A="-", B="--", C="-")
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
                     "legend.fontsize": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "figure.facecolor": "white",
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
t = R.t
T = R.T


def run_seed(seed, cfg=None):
    cfg = cfg or {}
    D = degrade.degrade(T, R.S, R.WINS, seed, cfg.get("deg"))
    a = filters.ekf_A(t, D["S"], D["gnss"], D["params"])
    b = filters.ekf_B(t, D["S"], D["gnss"], D["params"], R.VEH, store=True)
    c = filters.smooth(t, b, "B")
    g = filters.gnss_interp(t, D["gnss"])
    return D, dict(G=g, A=a, B=b, C=c)


def errs(est):
    out = {}
    for k, e in est.items():
        _, d = R.EV(e, [])
        out[k] = d
    return out


def outage_profiles(seed):
    D, est = run_seed(seed)
    E = errs(est)
    prof = {k: [] for k in "GABC"}
    nb = 20
    for a, b in D["outages"]:
        if a < R.EV.t_eval0:
            continue
        m = (t >= a) & (t <= b)
        u = (t[m] - a) / (b - a)
        bins = np.minimum((u * nb).astype(int), nb - 1)
        for k in prof:
            e = np.hypot(E[k]["de"][m], E[k]["ds"][m])
            prof[k].append([np.sqrt(np.mean(e[bins == i] ** 2)) for i in range(nb)])
    return prof


def fig_corner(seed=0):
    D, est = run_seed(seed)
    E = errs(est)
    w = max(R.WINS, key=lambda w: w["peak_g"])
    a, b = next((a, b) for a, b in D["outages"] if a <= w["tpk"] <= b)
    m = (t >= a - 1.5) & (t <= b + 1.5)
    ka = int(np.argmin(np.abs(t - w["tpk"])))
    cx, cy = T["pE"][ka], T["pN"][ka]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[1, 1.35]))
    mo = (t >= a) & (t <= b)
    ax.plot(T["pE"][m], T["pN"][m], color=COL["T"], lw=3, label=LAB["T"], zorder=5)
    gm = (D["gnss"]["all_t"] >= a - 1.5) & (D["gnss"]["all_t"] <= b + 1.5)
    gz, gt = D["gnss"]["all_z"][gm], D["gnss"]["all_t"][gm]
    lost = (gt >= a) & (gt <= b)
    ax.scatter(gz[lost, 0], gz[lost, 1], s=60, facecolors="none", edgecolors=COL["G"],
               label="fixes removed by outage", zorder=4)
    for k in "ABC":
        ax.plot(est[k]["pE"][m], est[k]["pN"][m], color=COL[k], ls=LS[k], lw=2.6, label=LAB[k], zorder=6)
    ax.set_xlim(cx - 12, cx + 12); ax.set_ylim(cy - 12, cy + 12)
    ax.set_aspect("equal")
    ax.set_xlabel("East [m]"); ax.set_ylabel("North [m]")
    ax.set_title(f"Apex zoom (24 m box), peak {w['peak_g']:.2f} g")
    ax2.axvspan(0, b - a, color="#eeeeee", zorder=0, label=f"GNSS outage ({b - a:.1f} s)")
    for k in "ABC":
        ax2.plot(t[m] - a, np.hypot(E[k]["de"][m], E[k]["ds"][m]), color=COL[k], ls=LS[k], lw=2.6, label=LAB[k])
    ax2.set_xlabel("time since last fix before outage [s]"); ax2.set_ylabel("position error [m]")
    ax2.set_title("Position error through the same corner")
    ax2.set_ylim(0, None)
    h, l = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h + [h2[0]], l + [l2[0]], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17), fontsize=13)
    fig.savefig(f"{OUT}/fig_corner_detail.png"); plt.close(fig)
    # lateral error along time for the whole run
    E = errs(est)
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for a_, b_ in D["outages"]:
        ax.axvspan(a_, b_, color="#eeeeee", zorder=0)
    for k in "ABC":
        ax.plot(t, E[k]["de"], color=COL[k], ls=LS[k], lw=1.6, label=LAB[k])
    ax.set_xlim(R.EV.t_eval0, t[-1]); ax.set_ylim(-4, 4)
    ax.set_xlabel("time [s]"); ax.set_ylabel("lateral error $\\Delta e$ [m]")
    ax.set_title(f"Lateral (cross-track) error over the run, seed {seed}; gray = GNSS outages")
    ax.legend(ncol=3, loc="upper left")
    fig.savefig(f"{OUT}/fig_lateral_error_time.png"); plt.close(fig)
    return D, est


def fig_profiles(nseeds=40):
    with Pool(4) as p:
        profs = p.map(outage_profiles, range(nseeds))
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x = (np.arange(20) + 0.5) / 20
    summ = {}
    for k in "ABC":
        arr = np.array([row for pr in profs for row in pr[k]])
        mu = np.sqrt(np.mean(arr ** 2, axis=0))
        summ[k] = mu.tolist()
        ax.plot(x, mu, color=COL[k], ls=LS[k], lw=2.5, marker="o", ms=5, label=LAB[k])
    garr = np.array([row for pr in profs for row in pr["G"]])
    summ["G"] = np.sqrt(np.mean(garr ** 2, axis=0)).tolist()
    ax.set_xlabel("normalised time inside outage (0 = last fix, 1 = first fix after)")
    ax.set_ylabel("position error RMS [m]")
    ax.set_title(f"Error growth inside outages ({nseeds} seeds)")
    ax.set_ylim(0, None)
    ax.legend()
    fig.savefig(f"{OUT}/fig_error_in_outage.png"); plt.close(fig)
    json.dump(dict(x=x.tolist(), rms=summ, n_seeds=nseeds), open(f"{RES}/outage_error_profile.json", "w"))


def fig_bars():
    s = json.load(open(f"{RES}/summary_nominal.json"))
    mets = [("rmse_tot_out", "Outage position\nRMSE [m]"), ("rmse_e_out", "Outage lateral\nRMSE [m]"),
            ("apex_e_mae", "Apex offset\nerror [m]"), ("apex_v_mae", "Apex speed\nerror [m/s]"),
            ("sector_dt_mae", "Sector time\nerror [s]")]
    fig, axs = plt.subplots(1, len(mets), figsize=(19, 5.0))
    for ax, (m, lab) in zip(axs, mets):
        ks = ["A", "B", "C"]
        mu = [s[k][m]["mean"] for k in ks]
        sd = [s[k][m]["std"] for k in ks]
        ax.set_ylim(0, 1.25 * max(m_ + s_ for m_, s_ in zip(mu, sd)))
        ax.set_xlim(-0.6, len(ks) - 0.4)
        for xi, (k, m_, s_) in enumerate(zip(ks, mu, sd)):
            shadow_bar(ax, xi, m_, 0.65, COL[k], yerr=s_)
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([LAB[k].replace(": ", ":\n").replace("/INS ", "/INS\n").replace(" EKF", "\nEKF").replace(" + ", "\n+ ") for k in ks], fontsize=9.5)
        for xi, (v, s_) in enumerate(zip(mu, sd)):
            ax.text(xi, v + s_ + 0.02 * ax.get_ylim()[1], (f"{v:.3f}" if v < 0.1 else f"{v:.2f}"), ha="center", va="bottom",
                    fontsize=13, fontweight="bold")
        ax.set_title(lab); ax.grid(axis="x", visible=False)
    fig.suptitle(f"Nominal experiment: mean ± std over {s['_n_seeds']} paired seeds", y=1.12)
    fig.savefig(f"{OUT}/fig_metrics_bars.png"); plt.close(fig)


def fig_ablation():
    names = [("nominal", "Nominal (5 Hz, corners)"), ("random_placement", "Random outage placement"),
             ("rate_1hz", "GNSS 1 Hz"), ("rate_10hz", "GNSS 10 Hz"),
             ("A_with_drift_B_without", "GNSS/INS EKF +drift, bicycle EKF −drift"),
             ("sigma_gm_0.5", "Drift σ = 0.5 m"), ("sigma_gm_3", "Drift σ = 3 m"),
             ("tau_gm_5", "Drift τ = 5 s"), ("tau_gm_60", "Drift τ = 60 s"),
             ("no_imu_bias", "No injected IMU bias"), ("latency_0.2", "Latency 0.2 s")]
    names = [(n, l) for n, l in names if os.path.exists(f"{RES}/summary_{n}.json")]
    fig, ax = plt.subplots(figsize=(10, 0.62 * len(names) + 1.5))
    y = np.arange(len(names))[::-1]
    h = 0.26
    for i, k in enumerate("ABC"):
        v = [json.load(open(f"{RES}/summary_{n}.json"))[k]["rmse_tot_out"]["mean"] for n, _ in names]
        ax.barh(y + (1 - i) * h, v, height=h, color=COL[k], label=LAB[k], edgecolor="#1f1f1f", linewidth=1.2)
    ax.set_yticks(y); ax.set_yticklabels([l for _, l in names])
    ax.set_xlabel("outage position RMSE [m] (mean over seeds)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right")
    fig.savefig(f"{OUT}/fig_ablations.png"); plt.close(fig)


def fig_track(seed=0):
    """Track map drawn landscape: North on the x-axis, East on the y-axis (the circuit is
    elongated north-south, so this fits a full-width figure)."""
    D = degrade.degrade(T, R.S, R.WINS, seed)
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.plot(T["pN"], T["pE"], color="#b0b0b0", lw=2, label="RTK reference path")
    mo = degrade.in_intervals(t, D["outages"])
    ax.scatter(T["pN"][mo], T["pE"][mo], s=6, color="#d03b3b", label=f"GNSS outages, seed {seed}", zorder=3)
    ref = R.EV.ref
    for j, (w, sa) in enumerate(zip(R.WINS, R.EV.apex_s)):
        i = int(sa / ref.ds)
        ax.plot(ref.c[i, 1], ref.c[i, 0], marker="^", color="#1a1a1a", ms=8, zorder=4, label="corner apex" if j == 0 else None)
        ax.annotate(str(j + 1), (ref.c[i, 1], ref.c[i, 0]), xytext=(5, 6), textcoords="offset points", fontsize=12)
    for j, sb in enumerate(R.EV.sectors):
        i = min(int(sb / ref.ds), len(ref.s) - 1)
        ax.plot(ref.c[i, 1], ref.c[i, 0], marker="s", color=COL["A+RTS"], ms=9, zorder=4, label="sector boundary" if j == 0 else None)
    ax.plot(T["pN"][0], T["pE"][0], "o", color="#008a17", ms=10, label="start")
    ax.set_aspect("equal"); ax.set_xlabel("North [m]"); ax.set_ylabel("East [m]")
    ax.legend(loc="best", fontsize=10, framealpha=0.95, ncol=2)
    fig.savefig(f"{OUT}/fig_track_map.png"); plt.close(fig)


if __name__ == "__main__":
    fig_track(0)
    fig_corner(0)
    fig_profiles(40)
    if os.path.exists(f"{RES}/summary_nominal.json"):
        fig_bars()
        fig_ablation()
