"""Generate LaTeX tables / macros and the Markdown results summary from results/thunderhill_dev/*.json."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
RES = os.environ.get("RESULTS_DIR", os.path.join(REPO, "results", "thunderhill_dev"))
TEX = os.environ.get("TEX_DIR", os.path.join(REPO, "results", "tables"))
os.makedirs(TEX, exist_ok=True)
L = lambda n: json.load(open(f"{RES}/summary_{n}.json"))
nom = L("nominal")
meta = json.load(open(f"{RES}/meta.json"))
prof = json.load(open(f"{RES}/outage_error_profile.json"))

MET = [("rmse_e_out", "Lateral RMSE in outages [m]", 2),
       ("rmse_s_out", "Along-track RMSE in outages [m]", 2),
       ("rmse_tot_out", "Position RMSE in outages [m]", 2),
       ("max_e_out", "Max. lateral error in outages [m]", 2),
       ("rmse_tot_all", "Position RMSE, whole run [m]", 2),
       ("apex_e_mae", "Apex offset error [m]", 2),
       ("apex_v_mae", "Apex speed error [m/s]", 3),
       ("sector_dt_mae", "Sector time error [s]", 3)]
EST = [("G", "\\shortstack{GNSS\\\\interpolation}"), ("A", "\\shortstack{A: GNSS/INS\\\\EKF}"),
       ("A+RTS", "\\shortstack{A: GNSS/INS EKF\\\\+ RTS smoother}"), ("B", "\\shortstack{B: bicycle\\\\EKF}"),
       ("C", "\\shortstack{C: bicycle EKF\\\\+ RTS smoother}")]
FULL = {"G": "GNSS interpolation", "A": "A: GNSS/INS EKF", "A+RTS": "A: GNSS/INS EKF + RTS smoother",
        "B": "B: bicycle EKF", "C": "C: bicycle EKF + RTS smoother"}


def pm(d, nd):
    return f"{d['mean']:.{nd}f} $\\pm$ {d['std']:.{nd}f}"


# ---- main results table
rows = []
for m, lab, nd in MET:
    best = min(nom[k][m]["mean"] for k, _ in EST if k != "G")
    cells = []
    for k, _ in EST:
        s = pm(nom[k][m], nd)
        if abs(nom[k][m]["mean"] - best) < 1e-12:
            s = "\\textbf{" + s + "}"
        cells.append(s)
    rows.append(lab + " & " + " & ".join(cells) + " \\\\")
open(f"{TEX}/tab_main.tex", "w").write(
    "\\begin{tabular}{l" + "c" * len(EST) + "}\n\\toprule\nMetric & " +
    " & ".join(l for _, l in EST) + " \\\\\n\\midrule\n" + "\n".join(rows) +
    "\n\\bottomrule\n\\end{tabular}\n")

# ---- paired differences
prow = []
for pair, lab in [("B-A", "bicycle EKF $-$ GNSS/INS EKF (vehicle model)"), ("C-B", "bicycle EKF + RTS smoother $-$ bicycle EKF (smoothing)"), ("C-A", "bicycle EKF + RTS smoother $-$ GNSS/INS EKF (total)")]:
    d = nom["_paired"][pair]
    cells = []
    for m, nd in [("rmse_e_out", 2), ("rmse_s_out", 2), ("apex_e_mae", 2), ("apex_v_mae", 3), ("sector_dt_mae", 3)]:
        cells.append(f"{d[m]['mean']:+.{nd}f} $\\pm$ {d[m]['ci95']:.{nd}f} ({100 * d[m]['frac_improved']:.0f}\\%)")
    prow.append(lab + " & " + " & ".join(cells) + " \\\\")
open(f"{TEX}/tab_paired.tex", "w").write(
    "\\begin{tabular}{lccccc}\n\\toprule\nPaired difference & Lat. RMSE [m] & Along RMSE [m] & Apex offset [m] & Apex speed [m/s] & Sector time [s]\\\\\n\\midrule\n"
    + "\n".join(prow) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- ablations
ABL = [("nominal", "Nominal (5 Hz, corner outages)"), ("random_placement", "Random outage placement"),
       ("rate_1hz", "GNSS rate 1 Hz"), ("rate_10hz", "GNSS rate 10 Hz"),
       ("A_with_drift_B_without", "A with drift states, B without"),
       ("sigma_gm_0.5", "Drift $\\sigma_\\varepsilon = 0.5$ m"), ("sigma_gm_3", "Drift $\\sigma_\\varepsilon = 3$ m"),
       ("tau_gm_5", "Drift $T_c = 5$ s"), ("tau_gm_60", "Drift $T_c = 60$ s"),
       ("no_imu_bias", "No injected IMU bias"), ("latency_0.2", "Latency $\\tau = 0.2$ s")]
arow = []
abl_md = []
for n, lab in ABL:
    if not os.path.exists(f"{RES}/summary_{n}.json"):
        continue
    s = L(n)
    c = [f"{s[k]['rmse_tot_out']['mean']:.2f}" for k in "ABC"]
    c += [f"{s[k]['apex_e_mae']['mean']:.2f}" for k in "ABC"]
    arow.append(f"{lab} & {s['_n_seeds']} & " + " & ".join(c) + " \\\\")
    abl_md.append(f"| {lab.replace('$', '').replace(chr(92)+'sigma_'+chr(92)+'varepsilon', 'sigma_drift').replace(chr(92)+'tau', 'tau')} | {s['_n_seeds']} | " + " | ".join(c) + " |")
open(f"{TEX}/tab_ablation.tex", "w").write(
    "\\begin{tabular}{lccccccc}\n\\toprule\n & & \\multicolumn{3}{c}{Outage position RMSE [m]} & \\multicolumn{3}{c}{Apex offset error [m]}\\\\\n"
    "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nExperiment & Seeds & \\shortstack{GNSS/INS\\\\EKF} & \\shortstack{bicycle\\\\EKF} & \\shortstack{bicycle EKF\\\\+ RTS smoother} & \\shortstack{GNSS/INS\\\\EKF} & \\shortstack{bicycle\\\\EKF} & \\shortstack{bicycle EKF\\\\+ RTS smoother}\\\\\n\\midrule\n"
    + "\n".join(arow) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- consistency
crow = []
for k in ["A", "A+RTS", "B", "C"]:
    s = nom[k]
    nis = f"{s['nis_mean']['mean']:.2f}" if "nis_mean" in s else "--"
    crow.append(f"{FULL[k]} & {s['nees_all']['mean']:.2f} & {s['nees_out']['mean']:.2f} & {nis} \\\\")
open(f"{TEX}/tab_consistency.tex", "w").write(
    "\\begin{tabular}{lccc}\n\\toprule\nEstimator & Pos. NEES (run) & Pos. NEES (outages) & GNSS NIS\\\\\n\\midrule\n"
    + "\n".join(crow) + "\n\\bottomrule\n\\end{tabular}\n")

# ---- macros
v = meta["vehicle"]
mac = {
    "NSeeds": nom["_n_seeds"], "OutageSec": f"{nom['_outage_s_mean']:.1f}",
    "RwFinal": f"{nom['_Rw_final_mean']:.4f}", "RwFit": f"{v['Rw_fit']:.4f}",
    "Cf": f"{v['cf']:.1f}", "Cr": f"{v['cr']:.1f}", "UncCf": f"{v['unconstrained_ay_only']['cf']:.1f}",
    "UncCr": f"{v['unconstrained_ay_only']['cr']:.1f}", "AyRmse": f"{v['ay_rmse']:.2f}", "AyStd": f"{v['ay_std']:.2f}",
    "RdotRmse": f"{v['rdot_rmse']:.3f}", "RdotStd": f"{v['rdot_std']:.3f}", "BetaMax": f"{v['beta_max']:.3f}",
    "ProfAend": f"{prof['rms']['A'][-1]:.2f}", "ProfBend": f"{prof['rms']['B'][-1]:.2f}",
    "ProfCmax": f"{max(prof['rms']['C']):.2f}", "ProfAstart": f"{prof['rms']['A'][0]:.2f}",
    "ProfBstart": f"{prof['rms']['B'][0]:.2f}", "ProfSeeds": prof["n_seeds"],
}
for k, tag in [("A", "A"), ("B", "B"), ("C", "C"), ("G", "G"), ("A+RTS", "AR")]:
    for m, nd in [("rmse_e_out", 2), ("rmse_s_out", 2), ("rmse_tot_out", 2), ("apex_e_mae", 2),
                  ("apex_v_mae", 2), ("sector_dt_mae", 3), ("rmse_tot_all", 2), ("max_e_out", 2)]:
        name = tag + {"rmse_e_out": "Lat", "rmse_s_out": "Along", "rmse_tot_out": "Tot", "apex_e_mae": "Apex",
                      "apex_v_mae": "ApexV", "sector_dt_mae": "Sector", "rmse_tot_all": "All", "max_e_out": "Max"}[m]
        mac[name] = f"{nom[k][m]['mean']:.{nd}f}"
for pair, tag in [("B-A", "BA"), ("C-B", "CB"), ("C-A", "CA")]:
    d = nom["_paired"][pair]
    mac[tag + "Tot"] = f"{-d['rmse_tot_out']['mean']:.2f}"
    mac[tag + "Lat"] = f"{-d['rmse_e_out']['mean']:.2f}"
    mac[tag + "Pct"] = f"{100 * d['rmse_tot_out']['frac_improved']:.0f}"
    mac[tag + "TotPctRed"] = f"{100 * (-d['rmse_tot_out']['mean']) / nom[pair[2]]['rmse_tot_out']['mean']:.0f}"
for n, tag in [("random_placement", "Rand"), ("rate_1hz", "OneHz"), ("rate_10hz", "TenHz"),
               ("A_with_drift_B_without", "Drift"), ("sigma_gm_3", "SigThree"), ("sigma_gm_0.5", "SigHalf"),
               ("tau_gm_5", "TauFive"), ("tau_gm_60", "TauSixty"), ("no_imu_bias", "NoBias"), ("latency_0.2", "Lat")]:
    if os.path.exists(f"{RES}/summary_{n}.json"):
        s = L(n)
        for k in "ABC":
            mac[f"{tag}{k}Tot"] = f"{s[k]['rmse_tot_out']['mean']:.2f}"
            mac[f"{tag}{k}Apex"] = f"{s[k]['apex_e_mae']['mean']:.2f}"
# nominal restricted to the first 50 seeds (ablations use seeds 0-49, so these are paired)
raw50 = json.load(open(f"{RES}/raw_nominal.json"))[:50]
for k in "ABC":
    mac[f"NomFifty{k}Tot"] = f"{np.mean([r[k]['rmse_tot_out'] for r in raw50]):.2f}"
with open(f"{TEX}/numbers.tex", "w") as f:
    f.write("% auto-generated by code/make_tables.py -- do not edit\n")
    for k, val in mac.items():
        f.write(f"\\newcommand{{\\res{k}}}{{{val}}}\n")

# ---- markdown summary for the slides thread
md = ["# Results summary (auto-generated from Monte Carlo output)", "",
      f"Nominal experiment: {nom['_n_seeds']} paired seeds; 5 Hz GNSS, Gauss-Markov drift sigma 1.0 m / tau 20 s, "
      f"white 0.3 m; 2-4 s outages centred on the 12 corners above 0.8 g (mean {nom['_outage_s_mean']:.1f} s of outage per run). "
      "Values are mean +/- std over seeds. Lower is better.", "",
      "| Metric | GNSS interp. | A: GNSS/INS EKF | A + RTS | B: bicycle EKF | C: B + RTS |", "|---|---|---|---|---|---|"]
for m, lab, nd in MET:
    md.append(f"| {lab} | " + " | ".join(f"{nom[k][m]['mean']:.{nd}f} +/- {nom[k][m]['std']:.{nd}f}" for k, _ in EST) + " |")
md += ["", "## Paired differences (mean +/- 95% CI; % of seeds improved)", ""]
for pair in ["B-A", "C-B", "C-A"]:
    d = nom["_paired"][pair]
    md.append(f"- **{pair}**: " + "; ".join(
        f"{m} {d[m]['mean']:+.3f} +/- {d[m]['ci95']:.3f} ({100 * d[m]['frac_improved']:.0f}%)"
        for m in ["rmse_e_out", "rmse_s_out", "rmse_tot_out", "apex_e_mae", "apex_v_mae", "sector_dt_mae"]))
md += ["", "## Ablations: outage position RMSE A / B / C [m], then apex offset A / B / C [m]", "",
       "| Experiment | Seeds | A | B | C | A apex | B apex | C apex |", "|---|---|---|---|---|---|---|---|"] + abl_md
md += ["", "## Filter consistency (nominal)", ""]
for k in ["A", "A+RTS", "B", "C"]:
    s = nom[k]
    md.append(f"- {k}: position NEES whole run {s['nees_all']['mean']:.2f}, in outages {s['nees_out']['mean']:.2f} (ideal 2)"
              + (f", GNSS NIS {s['nis_mean']['mean']:.2f} (ideal 2)" if "nis_mean" in s else ""))
md += ["", "## Other facts", "",
       f"- Wheel radius estimated online by B: {nom['_Rw_final_mean']:.4f} m (offline fit {v['Rw_fit']:.4f} m; filter starts at 0.315 m).",
       f"- Error inside outages ({prof['n_seeds']} seeds): A grows from {prof['rms']['A'][0]:.2f} to {prof['rms']['A'][-1]:.2f} m, "
       f"B from {prof['rms']['B'][0]:.2f} to {prof['rms']['B'][-1]:.2f} m, C stays at or below {max(prof['rms']['C']):.2f} m.",
       "- Raw GNSS fix error (by construction): about 1.04 m per axis, 1.48 m horizontal RMS.",
       "", "Figures: figs/fig_metrics_bars.png, fig_corner_detail.png, fig_error_in_outage.png, fig_ablations.png, "
       "fig_track_map.png, fig_lateral_error_time.png"]
open(f"{RES}/RESULTS_SUMMARY.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
