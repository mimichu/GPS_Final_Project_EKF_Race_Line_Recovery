"""Figures and tables for the full-dataset experiment (results/thunderhill_full/) and the Sonoma study
(results/sonoma/). Writes figs/fig_full_*.png, results/tables/tab_*.tex, results/tables/numbers_full.tex,
results/thunderhill_full/RESULTS_FULL_SUMMARY.md, and results/sonoma/RESULTS_SONOMA_SUMMARY.md."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

RF = os.environ.get("RESULTS_FULL_DIR", os.path.join(REPO, "results", "thunderhill_full"))
RS = os.environ.get("RESULTS_SONOMA_DIR", os.path.join(REPO, "results", "sonoma"))
FIGS = os.environ.get("FIGS_DIR", os.path.join(REPO, "figs"))
REP = os.environ.get("TEX_DIR", os.path.join(REPO, "results", "tables"))
from src.plotstyle import PAL as COL, LAB, setup, shadow_bar, legend_patches
setup()


def load(name):
    return json.load(open(os.path.join(RF, f"summary_{name}.json")))


def main():
    os.makedirs(FIGS, exist_ok=True); os.makedirs(REP, exist_ok=True)
    meta = json.load(open(os.path.join(RF, "meta.json")))
    S = {n: load(n) for n in ("nominal", "random_placement", "rate_1hz")}
    dev = meta["dev_run"]
    nom = S["nominal"]
    runs = list(nom["per_run"])
    held = nom["heldout_runs"]
    ests = ["G", "K+RTS", "A", "A+RTS", "B", "C"]

    # ---- Fig 1: per-run outage RMSE (nominal), held-out runs + dev run marked
    fig, ax = plt.subplots(figsize=(14, 5.5))
    x = np.arange(len(runs)); w = 0.15
    ax.set_ylim(0, 4.2); ax.set_xlim(-0.6, len(runs) - 0.4)
    for i, k in enumerate(["K+RTS", "A", "A+RTS", "B", "C"]):
        v = [nom["per_run"][r][k]["rmse_tot_out"] for r in runs]
        shadow_bar(ax, x + (i - 2) * w, v, w, COL[k], label=k)
    ax.set_xticks(x); ax.set_xticklabels([r + ("*" if r == dev else "") for r in runs], rotation=60, ha="right", fontsize=11)
    ax.set_ylabel("outage RMSE (s, e) [m]")
    ax.set_title(f"Every Thunderhill run (nominal degradation, {nom['n_seeds']} seeds per run); * = development run")
    gm = np.mean([nom["per_run"][r]["G"]["rmse_tot_out"] for r in runs])
    from matplotlib.patches import Patch
    hs = legend_patches(["K+RTS", "A", "A+RTS", "B", "C"]) + [Patch(facecolor=COL["G"], edgecolor="#1f1f1f", label=f"GNSS interpolation: {gm:.1f} m mean (off scale)")]
    ax.legend(handles=hs, ncol=3, loc="upper left", fontsize=11); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_full_per_run.png"); plt.close(fig)

    # ---- Fig 2: pooled held-out means across the three configurations
    cfgs = [("nominal", "5 Hz\ncorner outages"), ("random_placement", "5 Hz\nrandom outages"), ("rate_1hz", "1 Hz\ncorner outages")]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, met, lab, lim in ((axs[0], "rmse_tot_out", "outage RMSE (s, e) [m]", 4.5), (axs[1], "apex_e_mae", "apex lateral-offset MAE [m]", 2.6)):
        x = np.arange(len(cfgs)); w = 0.135
        ax.set_ylim(0, lim); ax.set_xlim(-0.5, len(cfgs) - 0.5)
        order = ["A", "B", "K+RTS", "A+RTS", "C"]
        # Small visual gap between causal filters (A, B) and RTS smoothers (K+RTS, A+RTS, C)
        offsets = [-2.15 * w, -1.15 * w, 0.15 * w, 1.15 * w, 2.15 * w]
        for k, off in zip(order, offsets):
            m = [S[c]["pooled_heldout"][k][met]["mean"] for c, _ in cfgs]
            sd = [S[c]["pooled_heldout"][k][met]["std"] for c, _ in cfgs]
            shadow_bar(ax, x + off, m, w, COL[k], label=k, yerr=sd)
        for xi, (c, _) in zip(x, cfgs):
            tx = xi - 0.22 if c == "rate_1hz" else xi
            ax.text(tx, lim * 0.985, f"interp.\n{S[c]['pooled_heldout']['G'][met]['mean']:.1f} m", ha="center", va="top", fontsize=10, color="#666666")
        ax.set_xticks(x); ax.set_xticklabels([l for _, l in cfgs], fontsize=12); ax.set_ylabel(lab); ax.grid(axis="x", visible=False)
    axs[0].legend(handles=legend_patches(["A", "B", "K+RTS", "A+RTS", "C"]), ncol=1, loc="upper left", bbox_to_anchor=(0, 0.88), fontsize=10.5)
    fig.suptitle(f"{len(held)} unseen Thunderhill laps: mean ± std of per-lap means (grey: linear interpolation, off scale)", fontsize=15)
    fig.tight_layout(); fig.savefig(f"{FIGS}/fig_full_pooled.png"); plt.close(fig)

    # ---- LaTeX table: held-out pooled, nominal + 1 Hz
    def f(v, d=2):
        return f"{v:.{d}f}"
    rows = []
    for k in ests:
        a, b, c = (S[n]["pooled_heldout"][k] for n in ("nominal", "random_placement", "rate_1hz"))
        rows.append(f"{LAB[k]} & {f(a['rmse_tot_out']['mean'])} $\\pm$ {f(a['rmse_tot_out']['std'])} & {f(a['apex_e_mae']['mean'])} & {f(a['apex_v_mae']['mean'])} & "
                    f"{f(b['rmse_tot_out']['mean'])} & {f(c['rmse_tot_out']['mean'])} & {f(c['apex_e_mae']['mean'])} \\\\")
    P = nom["pooled_heldout"]["_paired"]
    tab = ("\\begin{tabular}{lcccccc}\n\\hline\n & \\multicolumn{3}{c}{5 Hz, corner outages} & random & \\multicolumn{2}{c}{1 Hz, corner outages} \\\\\n"
           " & RMSE$_{\\rm out}$ [m] & apex $e$ [m] & apex $v$ [m/s] & RMSE$_{\\rm out}$ [m] & RMSE$_{\\rm out}$ [m] & apex $e$ [m] \\\\\n\\hline\n"
           + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")
    open(f"{REP}/tab_full.tex", "w").write(tab)

    # ---- Sonoma table
    so = json.load(open(os.path.join(RS, "summary_sonoma.json")))
    H = so["holdout"]; L = so["leave_one_out"]
    rows = []
    for k, lab in (("G", LAB["G"]), ("K", LAB["K"]), ("K+RTS", LAB["K+RTS"])):
        rows.append(f"{lab} & {f(H['corner'][k]['rmse_tot'])} & {f(H['corner'][k]['rmse_cross'])} & {f(H['corner'][k]['p95_tot'])} & "
                    f"{f(H['random'][k]['rmse_tot'])} & {f(H['random'][k]['rmse_cross'])} & {f(L[k]['tot'])} \\\\")
    tab = ("\\begin{tabular}{lcccccc}\n\\hline\n & \\multicolumn{3}{c}{corner windows (2--4 s)} & \\multicolumn{2}{c}{random windows} & single fix \\\\\n"
           " & RMSE [m] & cross [m] & P95 [m] & RMSE [m] & cross [m] & RMSE [m] \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n")
    open(f"{REP}/tab_sonoma.tex", "w").write(tab)

    # ---- numbers_full.tex macros
    def mac(name, val, d=2):
        return f"\\newcommand{{\\{name}}}{{{val:.{d}f}}}\n"
    N = ""
    N += f"\\newcommand{{\\fullNRuns}}{{{len(runs)}}}\n\\newcommand{{\\fullNHeld}}{{{len(held)}}}\n\\newcommand{{\\fullSeeds}}{{{nom['n_seeds']}}}\n"
    N += f"\\newcommand{{\\fullDevRun}}{{{dev}}}\n"
    tot_len = sum(v["length_m"] for v in meta["runs"].values()); tot_dur = sum(v["duration_s"] for v in meta["runs"].values())
    N += mac("fullTotalKm", tot_len / 1000, 1) + mac("fullTotalMin", tot_dur / 60, 0)
    N += f"\\newcommand{{\\fullNCorners}}{{{sum(v['n_corners'] for v in meta['runs'].values())}}}\n"
    for n, tag in (("nominal", "Nom"), ("random_placement", "Rnd"), ("rate_1hz", "OneHz")):
        p = S[n]["pooled_heldout"]
        for k, kt in (("G", "G"), ("K", "K"), ("K+RTS", "KR"), ("A", "A"), ("A+RTS", "AR"), ("B", "B"), ("C", "C")):
            N += mac(f"full{tag}{kt}Out", p[k]["rmse_tot_out"]["mean"]) + mac(f"full{tag}{kt}OutSd", p[k]["rmse_tot_out"]["std"])
            N += mac(f"full{tag}{kt}Apex", p[k]["apex_e_mae"]["mean"]) + mac(f"full{tag}{kt}ApexV", p[k]["apex_v_mae"]["mean"])
            N += mac(f"full{tag}{kt}All", p[k]["rmse_tot_all"]["mean"])
        for pr, pt in (("C-A", "CA"), ("C-B", "CB"), ("B-A", "BA"), ("C-K+RTS", "CKR"), ("C-A+RTS", "CAR")):
            d = p["_paired"][pr]["rmse_tot_out"]
            N += mac(f"full{tag}{pt}Diff", d["mean"]) + mac(f"full{tag}{pt}CI", d["ci95"]) + f"\\newcommand{{\\full{tag}{pt}Wins}}{{{d['runs_improved']}}}\n"
    N += mac("fullBOutMin", min(nom["per_run"][r]["B"]["rmse_tot_out"] for r in held)) + mac("fullBOutMax", max(nom["per_run"][r]["B"]["rmse_tot_out"] for r in held))
    N += mac("fullCOutMin", min(nom["per_run"][r]["C"]["rmse_tot_out"] for r in held)) + mac("fullCOutMax", max(nom["per_run"][r]["C"]["rmse_tot_out"] for r in held))
    worstB = max(held, key=lambda r: nom["per_run"][r]["B"]["rmse_tot_out"])
    N += f"\\newcommand{{\\fullWorstBRun}}{{{worstB}}}\n" + mac("fullWorstBNees", nom["per_run"][worstB]["B"]["nees_out"], 1)
    hv = lambda k: nom["pooled_heldout"][k].get("holdout_rmse", {"mean": float("nan")})["mean"]
    N += mac("fullKRHoldout", hv("K+RTS")) + mac("fullCHoldout", hv("C")) + mac("fullGHoldout", hv("G"))
    i = so["info"]
    N += f"\\newcommand{{\\sonFixes}}{{{i['n_fixes']}}}\n\\newcommand{{\\sonRows}}{{{i['n_rows']}}}\n" + mac("sonDurMin", i["duration_s"] / 60, 1)
    N += mac("sonAccMed", i["accuracy_m"]["median"], 1) + mac("sonAccPninetyfive", i["accuracy_m"]["p95"], 1) + mac("sonVmax", i["v_max"], 1)
    N += mac("sonLapLen", so["lap_spread_m"]["_ref_length_m"] / 1000, 2) + mac("sonCornerFrac", 100 * i["corner_time_frac_flying"], 0)
    N += mac("sonScale", i["tuning"]["chosen"]["sigma_pos_scale"]) + mac("sonLag", i["tuning"]["chosen"]["v_lag_s"], 1)
    N += f"\\newcommand{{\\sonSeeds}}{{{len(H['corner']['G']['per_seed_tot'])}}}\n\\newcommand{{\\sonNWin}}{{{H['corner']['_n_windows']}}}\n"
    for pl, pt in (("corner", "Cor"), ("random", "Rnd")):
        for k, kt in (("G", "G"), ("K", "K"), ("K+RTS", "KR")):
            N += mac(f"son{pt}{kt}", H[pl][k]["rmse_tot"]) + mac(f"son{pt}{kt}Cross", H[pl][k]["rmse_cross"]) + mac(f"son{pt}{kt}Pnf", H[pl][k]["p95_tot"])
        N += mac(f"son{pt}KRGDiff", H[pl]["K+RTS-G:tot"]["mean"]) + mac(f"son{pt}KRGCI", H[pl]["K+RTS-G:tot"]["ci95"])
    for k, kt in (("G", "G"), ("K", "K"), ("K+RTS", "KR")):
        N += mac(f"sonLoo{kt}", L[k]["tot"])
    N += mac("sonPosOnlyCor", so["holdout_variants"]["position_only"]["corner"]["K+RTS"]) + mac("sonPosOnlyRnd", so["holdout_variants"]["position_only"]["random"]["K+RTS"])
    N += mac("sonNoLagCor", so["holdout_variants"]["velocity_no_latency_model"]["corner"]["K+RTS"])
    N += mac("sonNis", so["nis"]["mean"]) + mac("sonNisFrac", 100 * so["nis"]["frac_below_5p99"], 0)
    N += mac("sonAyKR", so["implied_lat_acc_g"]["K+RTS"]["p99"]) + mac("sonAyG", so["implied_lat_acc_g"]["G"]["p99"]) + mac("sonAyRC", so["implied_lat_acc_g"]["RaceChrono channel"]["p99"])
    N += mac("sonAyKRMax", so["implied_lat_acc_g"]["K+RTS"]["max"]) + mac("sonAyGMax", so["implied_lat_acc_g"]["G"]["max"])
    N += mac("sonSpreadKR", so["lap_spread_m"]["K+RTS"]["median"]) + mac("sonSpreadG", so["lap_spread_m"]["G"]["median"])
    N += mac("sonSpreadKRCor", so["lap_spread_m"]["K+RTS"]["corners"]) + mac("sonSpreadKRStr", so["lap_spread_m"]["K+RTS"]["straights"])
    N += mac("sonOsmLen", so["osm_centerline"]["length_m"] / 1000, 2) + mac("sonOsmFrac", 100 * so["osm_centerline"]["frac_fixes_within_15m"], 0)
    open(f"{REP}/numbers_full.tex", "w").write(N)

    # ---- Markdown summaries
    md = [f"# Full Thunderhill dataset: {len(runs)} runs\n",
          f"Vehicle parameters and all tuning come from the development run `{dev}` (the run used by `run_mc.py`). "
          f"The other {len(held)} runs are held out. Statistics below are over the {len(held)} held-out runs (mean ± std of per-run means; "
          f"paired differences with a t-based 95% CI across runs). {nom['n_seeds']} seeds per run for nominal, "
          f"{S['random_placement']['n_seeds']} for the two variants. Total data: {tot_len/1000:.1f} km, {tot_dur/60:.0f} min, "
          f"{sum(v['n_corners'] for v in meta['runs'].values())} corner windows.\n",
          "Two Oct files were byte-identical duplicates of other files and were skipped: " + ", ".join(f"{a} = {b}" for a, b in meta["duplicates_skipped"]) + ".\n" if meta["duplicates_skipped"] else "",
          "\n## Held-out runs, pooled\n", "| estimator | 5 Hz corner: RMSE_out [m] | apex e MAE [m] | apex v MAE [m/s] | RMSE_all [m] | 5 Hz random: RMSE_out | 1 Hz corner: RMSE_out | apex e |", "|---|---|---|---|---|---|---|---|"]
    for k in ["G", "K", "K+RTS", "A", "A+RTS", "B", "C"]:
        a, b, c = (S[n]["pooled_heldout"][k] for n in ("nominal", "random_placement", "rate_1hz"))
        md.append(f"| {k} | {a['rmse_tot_out']['mean']:.2f} ± {a['rmse_tot_out']['std']:.2f} | {a['apex_e_mae']['mean']:.2f} | {a['apex_v_mae']['mean']:.2f} | {a['rmse_tot_all']['mean']:.2f} | {b['rmse_tot_out']['mean']:.2f} | {c['rmse_tot_out']['mean']:.2f} | {c['apex_e_mae']['mean']:.2f} |")
    md += ["\n## Paired differences in outage RMSE (nominal, held-out runs)\n", "| pair | mean [m] | 95% CI | runs improved |", "|---|---|---|---|"]
    for pr, d in nom["pooled_heldout"]["_paired"].items():
        v = d["rmse_tot_out"]; md.append(f"| {pr} | {v['mean']:+.2f} | ± {v['ci95']:.2f} | {v['runs_improved']}/{v['n_runs']} |")
    md += ["\n## Per run (nominal): outage RMSE [m]\n", "| run | dur [s] | corners | G | K+RTS | A | A+RTS | B | C | B NEES_out |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        v = nom["per_run"][r]; mr = meta["runs"][r]
        md.append(f"| {r}{' (dev)' if r == dev else ''} | {mr['duration_s']:.0f} | {mr['n_corners']} | " + " | ".join(f"{v[k]['rmse_tot_out']:.2f}" for k in ests) + f" | {v['B']['nees_out']:.1f} |")
    md += ["\n## Notes\n",
           "- K = 6-state GNSS-only constant-acceleration Kalman filter (position + receiver speed/course, no IMU), K+RTS = K smoothed. "
           "K is the model that can run on the phone-only Sonoma log; here it is scored against truth.",
           "- B's per-run spread is larger than A's: the bicycle parameters fitted on the dev run do not transfer perfectly "
           f"(worst run {worstB}: B RMSE {nom['per_run'][worstB]['B']['rmse_tot_out']:.2f} m, NEES {nom['per_run'][worstB]['B']['nees_out']:.1f}). "
           "Per-run refits of (cf, cr) vary from about 5 to 35 m/s^2/rad, so the identification itself is weakly determined.",
           "- `holdout_rmse` (distance to the withheld degraded fixes, no truth needed) is also stored per estimator, to compare with the Sonoma protocol: "
           f"G {hv('G'):.2f}, K+RTS {hv('K+RTS'):.2f}, C {hv('C'):.2f} m (the fix noise floor is about 1.0 m)."]
    open(os.path.join(RF, "RESULTS_FULL_SUMMARY.md"), "w").write("\n".join(md) + "\n")

    sm = [f"# Sonoma Raceway phone log: racing line without ground truth\n",
          f"Data: `{i['file']}` (RaceChrono v3 export). {i['n_rows']} rows at 20 Hz, but only {i['n_fixes']} native receiver fixes at {i['native_rate_hz']:.0f} Hz "
          f"(accuracy, speed, altitude and satellite count change only on whole seconds; positions in between are RaceChrono's linear interpolation). "
          f"{i['duration_s']/60:.1f} min, 8 laps (laps 2-7 are flying laps of about {so['lap_spread_m']['_ref_length_m']/1000:.2f} km, 125-131 s). "
          f"Reported accuracy median {i['accuracy_m']['median']:.1f} m (P95 {i['accuracy_m']['p95']:.1f} m), v_max {i['v_max']:.1f} m/s. "
          "No IMU, steering or wheel-speed channel (lateral_acc / longitudinal_acc are RaceChrono's GNSS-derived 'calc' channels), so filters A, B and C cannot run; "
          "the GNSS-only filter K and its smoother K+RTS do. The telemetry-matched OSM centerline covers the full driven layout "
          f"({so['osm_centerline']['length_m']/1000:.2f} km vs {so['osm_centerline']['driven_lap_m']/1000:.2f} km driven; {100*so['osm_centerline']['frac_fixes_within_15m']:.1f}% of fixes within 15 m) and provides track-limit context.\n",
          f"Tuning on laps 1-2 only (hold-out criterion): sigma_pos = {i['tuning']['chosen']['sigma_pos_scale']} x reported accuracy, speed/course latency {i['tuning']['chosen']['v_lag_s']} s "
          f"(a cross-check of reported speed and course against position differences shows the receiver's velocity lags its position by about 0.3-0.4 s). "
          f"Everything below is on laps 3-7.\n",
          f"\n## (a) Hold-out of real fixes ({len(H['corner']['G']['per_seed_tot'])} seeds, {H['corner']['_n_windows']} corner windows per seed)\n",
          "| estimator | corner windows: RMSE [m] | cross-track [m] | P95 [m] | random windows: RMSE [m] | cross-track [m] | single-fix leave-one-out RMSE [m] |", "|---|---|---|---|---|---|---|"]
    for k in ("G", "K", "K+RTS"):
        sm.append(f"| {k} | {H['corner'][k]['rmse_tot']:.2f} | {H['corner'][k]['rmse_cross']:.2f} | {H['corner'][k]['p95_tot']:.1f} | {H['random'][k]['rmse_tot']:.2f} | {H['random'][k]['rmse_cross']:.2f} | {L[k]['tot']:.2f} |")
    sm += [f"\nK+RTS vs G: {H['corner']['K+RTS-G:tot']['mean']:+.2f} ± {H['corner']['K+RTS-G:tot']['ci95']:.2f} m (corner), {H['random']['K+RTS-G:tot']['mean']:+.2f} ± {H['random']['K+RTS-G:tot']['ci95']:.2f} m (random); better in every seed. "
           f"Position-only K+RTS (no speed/course): {so['holdout_variants']['position_only']['corner']['K+RTS']:.2f} m corner, {so['holdout_variants']['position_only']['random']['K+RTS']:.2f} m random. "
           f"With speed/course but no latency model: {so['holdout_variants']['velocity_no_latency_model']['corner']['K+RTS']:.2f} m corner. "
           f"Sensitivity to the one Thunderhill-tuned parameter q_j (2-30): {min(so['holdout_qj_sensitivity'].values()):.2f}-{max(so['holdout_qj_sensitivity'].values()):.2f} m corner RMSE.",
           f"\nThe withheld fixes are themselves noisy (reported accuracy about {i['accuracy_m']['median']:.1f} m), so these numbers are upper bounds on the error to the true path; the single-fix floor is {L['K+RTS']['tot']:.2f} m.\n",
           f"\n## (b) Consistency\nK position NIS on laps 2-7: mean {so['nis']['mean']:.2f} (expected 2.0), {100*so['nis']['frac_below_5p99']:.0f}% below the 95% chi-square bound (expected 95%). "
           f"Smoother residual to the fixes: {so['smoother_residual']['rms_per_axis']:.2f} m RMS per axis, lag-1 autocorrelation {so['smoother_residual']['lag1_autocorr']:.2f}.\n",
           f"\n## (c) Physical plausibility\nLateral acceleration implied by the path (P99 over flying laps): G {so['implied_lat_acc_g']['G']['p99']:.1f} g (max {so['implied_lat_acc_g']['G']['max']:.1f} g), "
           f"K+RTS {so['implied_lat_acc_g']['K+RTS']['p99']:.2f} g (max {so['implied_lat_acc_g']['K+RTS']['max']:.1f} g), RaceChrono's own channel {so['implied_lat_acc_g']['RaceChrono channel']['p99']:.2f} g (max {so['implied_lat_acc_g']['RaceChrono channel']['max']:.1f} g). "
           f"About {100*i['corner_time_frac_flying']:.0f}% of flying-lap time is above 0.8 g.\n",
           f"\n## (d) Lap-to-lap repeatability\nLateral offset of laps 2,3,4,6,7 from lap 5 (K+RTS reference line): median 1-sigma spread {so['lap_spread_m']['K+RTS']['median']:.2f} m (K+RTS) vs {so['lap_spread_m']['G']['median']:.2f} m (interpolated fixes); "
           f"corners {so['lap_spread_m']['K+RTS']['corners']:.2f} m, straights {so['lap_spread_m']['K+RTS']['straights']:.2f} m. "
           "The spread is the same for both because it mixes the driver's real lap-to-lap variation with slowly varying GNSS error (metres, correlated over tens of seconds), which no filter can remove without an independent sensor. "
           f"What smoothing changes is the roughness of the line (second difference per metre: {so['lap_spread_m']['G']['roughness']:.3f} vs {so['lap_spread_m']['K+RTS']['roughness']:.3f} m).\n",
           "\n## Limitations\n- 1 Hz fixes and no IMU: a 2-4 s corner window removes 3-5 of the roughly 8-10 fixes a corner has, so the hold-out is a hard test, and the forward filter K is useless there (it has nothing to coast on); only the smoother recovers the line.",
           "- No truth: absolute accuracy of the recovered line is unknown. The hold-out score is an upper bound (fix noise), the single-fix score a lower bound on what the smoother can be checked to.",
           "- Reported accuracy had to be scaled by 0.05 to fit; Android's 'accuracy' is a 68% radius that includes slow bias the filter should not treat as white noise. The scale is a tuned quantity, chosen on laps 1-2.",
           "- Receiver speed/course are RaceChrono/Android outputs of unknown provenance (possibly Doppler, possibly differenced). Their latency was estimated from the data itself.",
           "- Figures: `figs/fig_sonoma_map.png`, `fig_sonoma_holdout_corner.png`, `fig_sonoma_holdout_bars.png`, `fig_sonoma_lap_spread.png`."]
    open(os.path.join(RS, "RESULTS_SONOMA_SUMMARY.md"), "w").write("\n".join(sm) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
