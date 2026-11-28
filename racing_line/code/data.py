"""Load the Stanford DDL Thunderhill dataset and build the 100 Hz truth/sensor arrays.

All conventions: local ENU plane, heading psi measured CCW from East
(psi = yawAngle + pi/2, verified against the velocity course angle).
"""
import numpy as np
import pandas as pd

G = 9.81
DT = 0.01          # filter / evaluation rate: 100 Hz (pairs of 200 Hz samples averaged)
WHEELBASE = 2.63   # VW Golf Mk7 wheelbase [m] (manufacturer spec)


def load(path):
    d = pd.read_csv(path, comment="#")
    n = (len(d) // 2) * 2
    d = d.iloc[:n]

    def avg(col):  # 200 Hz -> 100 Hz by averaging consecutive pairs
        x = d[col].to_numpy()
        return 0.5 * (x[0::2] + x[1::2])

    def take(col):
        return d[col].to_numpy()[1::2]

    T = {}
    T["t"] = take("t_s")
    T["pE"] = take("posE_m")
    T["pN"] = take("posN_m")
    T["psi"] = np.unwrap(take("yawAngle_rad")) + np.pi / 2
    T["vx"] = take("Vx_mps")
    T["vy"] = take("Vy_mps")
    T["vE"] = take("Ve_mps")
    T["vN"] = take("Vn_mps")
    T["r"] = take("yawRate_radps")
    T["speed"] = np.hypot(T["vx"], T["vy"])
    # sensors (averaged to 100 Hz)
    S = {}
    S["ax"] = avg("axCG_mps2")
    S["ay"] = avg("ayCG_mps2")
    S["wz"] = avg("yawRate_radps")
    S["delta"] = avg("roadWheelAngle_rad")
    S["wr"] = 0.5 * (avg("wheelspeed_rl") + avg("wheelspeed_rr"))  # rad/s
    # raw 200 Hz ay for corner detection
    raw = {"t": d["t_s"].to_numpy(), "ay": d["ayCG_mps2"].to_numpy(),
           "pE": d["posE_m"].to_numpy(), "pN": d["posN_m"].to_numpy()}
    return T, S, raw


def identify_vehicle(T, S, lf=1.05, kz=2.0):
    """Offline identification of the mass-normalised linear bicycle parameters.

    cf = C_f/m, cr = C_r/m [m/s^2/rad]; kz = I_z/m [m^2]; l_r = L - l_f.
    l_f (approx. 60/40 front weight split of a FWD Golf) and kz are fixed a priori because
    an unconstrained least-squares fit returns a non-physical negative rear stiffness.
    cf, cr are fitted by non-negative least squares jointly to the lateral-acceleration
    and yaw-acceleration equations, using 0.5 s-smoothed signals with v_x > 10 m/s.
    Returns also the unconstrained a_y-only fit for reporting.
    """
    from scipy.optimize import nnls
    k = 50
    sm = lambda x: np.convolve(x, np.ones(k) / k, "same")
    vx, vy, r, dl, ay = (sm(a) for a in (T["vx"], T["vy"], T["r"], S["delta"], S["ay"]))
    rdot = np.gradient(r, DT)
    m = vx > 10
    m[:k] = m[-k:] = False
    lr = WHEELBASE - lf
    af = np.arctan((vy + lf * r) / vx) - dl
    ar = np.arctan((vy - lr * r) / vx)
    A1 = np.column_stack([-af * np.cos(dl), -ar])[m]
    A2 = np.column_stack([-lf * af * np.cos(dl) / kz, lr * ar / kz])[m]
    w = np.std(ay[m]) / np.std(rdot[m])
    sol, _ = nnls(np.vstack([A1, w * A2]), np.r_[ay[m], w * rdot[m]])
    unc = np.linalg.lstsq(A1, ay[m], rcond=None)[0]
    e1, e2 = A1 @ sol - ay[m], A2 @ sol - rdot[m]
    return dict(lf=lf, lr=lr, kz=kz, cf=float(sol[0]), cr=float(sol[1]),
                ay_rmse=float(np.sqrt(np.mean(e1 ** 2))), ay_std=float(np.std(ay[m])),
                rdot_rmse=float(np.sqrt(np.mean(e2 ** 2))), rdot_std=float(np.std(rdot[m])),
                unconstrained_ay_only=dict(cf=float(unc[0]), cr=float(unc[1])),
                Rw_fit=float(np.polyfit(S["wr"][m], T["vx"][m], 1)[0]),
                beta_max=float(np.max(np.abs(np.arctan2(T["vy"], T["vx"])[m]))))
