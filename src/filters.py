"""Estimators A (8-state GNSS/INS EKF), B (15-state dynamic bicycle EKF), C (B + extended RTS),
K (6-state GNSS-only constant-acceleration KF, the phone-only model) and the GNSS interpolation reference.  Written from scratch with numpy."""
import numpy as np
from src.ddl_data import DT

# ---------------------------------------------------------------- shared helpers
SIG_AX = 0.30          # HF noise of logged a_x at 100 Hz [m/s^2]
SIG_AY = 2.90          # HF noise of logged a_y at 100 Hz [m/s^2] (vibration, ~0.3 g)
SIG_WZ = 0.0075        # HF noise of logged yaw rate at 100 Hz [rad/s]


def _init_from_gnss(gn, t, t_init, dt=DT):
    """Initial position / course / speed from GNSS fixes in the second before t_init."""
    sel = (gn["t"] <= t_init + 1e-6) & (gn["t"] >= t_init - 1.0 - 1e-6)
    tt, zz = gn["t"][sel], gn["z"][sel]
    v = (zz[-1] - zz[0]) / (tt[-1] - tt[0])
    k0 = int(round((tt[-1] - t[0]) / dt))
    return k0, zz[-1].copy(), v


def _joseph(P, K, H, R):
    I_KH = np.eye(P.shape[0]) - K @ H
    return I_KH @ P @ I_KH.T + K @ R @ K.T


def rts(store, wrap_idx=None):
    """Extended RTS fixed-interval smoother over a stored forward pass."""
    xf, Pf, xp, Pp, F = store["xf"], store["Pf"], store["xp"], store["Pp"], store["F"]
    N = xf.shape[0]
    xs, Ps = xf.copy(), Pf.copy()
    for k in range(N - 2, -1, -1):
        # G = Pf_k F_k^T Pp_{k+1}^{-1}  via Cholesky solve
        Lc = np.linalg.cholesky(Pp[k + 1])
        Gt = np.linalg.solve(Lc.T, np.linalg.solve(Lc, F[k] @ Pf[k]))  # = Pp^{-1} F Pf
        G = Gt.T
        xs[k] = xf[k] + G @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
    return xs, Ps


# ---------------------------------------------------------------- baseline A
def ekf_A(t, S, gn, p, t_init=8.0, drift_states=False, store=False):
    """x = [pE, pN, vE, vN, psi, bax, bay, bg] (+ [eE, eN] if drift_states).
    IMU (a_x, a_y, w_z) drives the time update; GNSS position fixes the measurement update."""
    dt = float(t[1] - t[0])
    nx = 10 if drift_states else 8
    k0, p0, v0 = _init_from_gnss(gn, t, t_init, dt=dt)
    x = np.zeros(nx)
    x[0:2], x[2:4], x[4] = p0, v0, np.arctan2(v0[1], v0[0])
    P = np.diag([3.0, 3.0, 1.0, 1.0, np.deg2rad(5), 0.1, 0.1, np.deg2rad(0.5)] +
                ([p["sigma_gm"]] * 2 if drift_states else [])) ** 2
    sig_ax = float(p.get("sig_ax", SIG_AX))
    sig_ay = float(p.get("sig_ay", SIG_AY))
    sig_wz = float(p.get("sig_wz", SIG_WZ))
    q = np.zeros(nx)
    q[2:4] = (np.hypot(sig_ax, sig_ay) / np.sqrt(2) * dt) ** 2 * 1.5
    q[4] = (sig_wz * dt) ** 2 * 2
    q[5:7] = (float(p.get("q_ba", 2e-3))) ** 2 * dt
    q[7] = (float(p.get("q_bg", np.deg2rad(0.01)))) ** 2 * dt
    phi = 1.0
    if drift_states:
        phi = np.exp(-dt / p["tau_gm"])
        q[8:10] = p["sigma_gm"] ** 2 * (1 - phi ** 2)
        Rg_default = np.eye(2) * p["sigma_w"] ** 2
        H = np.zeros((2, nx)); H[:, 0:2] = np.eye(2); H[:, 8:10] = np.eye(2)
    else:
        Rg_default = np.eye(2) * (p.get("sigma_gm", 0.0) ** 2 + p.get("sigma_w", 0.0) ** 2)
        H = np.zeros((2, nx)); H[:, 0:2] = np.eye(2)
    Q = np.diag(q)
    N = len(t)
    gi = {int(i): j for j, i in enumerate(gn["idx"])}
    has_sig_pos = "sig_pos" in gn
    xs = np.full((N, nx), np.nan)
    Ps = np.full((N, nx), np.nan)
    P2 = np.full((N, 2, 2), np.nan)
    st = None
    if store:
        st = {k: np.zeros((N - k0, nx) if k.startswith("x") else (N - k0, nx, nx))
              for k in ("xf", "xp", "Pf", "Pp", "F")}
    nis = []
    for k in range(k0, N):
        if k > k0:  # time update with inputs at k-1
            psi = x[4]
            c, s = np.cos(psi), np.sin(psi)
            ab = np.array([S["ax"][k - 1] - x[5], S["ay"][k - 1] - x[6]])
            Rm = np.array([[c, -s], [s, c]])
            dR = np.array([[-s, -c], [c, -s]])
            an = Rm @ ab
            F = np.eye(nx)
            F[0:2, 2:4] = np.eye(2) * dt
            F[0:2, 4] = 0.5 * dt ** 2 * (dR @ ab)
            F[2:4, 4] = dt * (dR @ ab)
            F[0:2, 5:7] = -0.5 * dt ** 2 * Rm
            F[2:4, 5:7] = -dt * Rm
            F[4, 7] = -dt
            if drift_states:
                F[8, 8] = F[9, 9] = phi
            x = x.copy()
            x[0:2] += x[2:4] * dt + 0.5 * an * dt ** 2
            x[2:4] += an * dt
            x[4] += (S["wz"][k - 1] - x[7]) * dt
            if drift_states:
                x[8:10] *= phi
            P = F @ P @ F.T + Q
            if store:
                st["F"][k - k0 - 1] = F
        if store:
            st["xp"][k - k0], st["Pp"][k - k0] = x, P
        if k in gi:
            j = gi[k]
            Rg = np.eye(2) * (float(gn["sig_pos"][j]) ** 2) if (has_sig_pos and not drift_states) else Rg_default
            y = gn["z"][j] - H @ x
            Sm = H @ P @ H.T + Rg
            K = P @ H.T @ np.linalg.inv(Sm)
            x = x + K @ y
            P = _joseph(P, K, H, Rg)
            nis.append(float(y @ np.linalg.solve(Sm, y)))
        if store:
            st["xf"][k - k0], st["Pf"][k - k0] = x, P
        xs[k], Ps[k] = x, np.diag(P)
        P2[k] = P[0:2, 0:2]
    out = dict(P2=P2, pE=xs[:, 0], pN=xs[:, 1], speed=np.hypot(xs[:, 2], xs[:, 3]), psi=xs[:, 4],
               x=xs, Pdiag=Ps, k0=k0, nis=np.array(nis))
    if store:
        out["store"] = st
    return out


# ---------------------------------------------------------------- baseline B
# x = [pE, pN, psi, vx, vy, r, bax, bay, br, bd, Rw, cf, cr, eE, eN]
IPE, IPN, IPSI, IVX, IVY, IR, IBAX, IBAY, IBR, IBD, IRW, ICF, ICR, IEE, IEN = range(15)


def _bike(x, ax, dl_meas, veh):
    """Continuous dynamics f(x,u), its Jacobian, and the model lateral acceleration."""
    lf, lr, kz = veh["lf"], veh["lr"], veh["kz"]
    psi, vx, vy, r = x[IPSI], max(x[IVX], 1.0), x[IVY], x[IR]
    dl = dl_meas - x[IBD]
    cf, cr = x[ICF], x[ICR]
    qf, qr = (vy + lf * r) / vx, (vy - lr * r) / vx
    af, ar = np.arctan(qf) - dl, np.arctan(qr)
    gf, gr = 1 / (1 + qf ** 2), 1 / (1 + qr ** 2)
    Fyf, Fyr = -cf * af, -cr * ar
    cd, sd = np.cos(dl), np.sin(dl)
    aym = Fyf * cd + Fyr
    c, s = np.cos(psi), np.sin(psi)
    f = np.zeros(15)
    f[IPE] = vx * c - vy * s
    f[IPN] = vx * s + vy * c
    f[IPSI] = r
    f[IVX] = ax - x[IBAX] + r * vy
    f[IVY] = aym - r * vx
    f[IR] = (lf * Fyf * cd - lr * Fyr) / kz
    # partials of slip angles: [d/dvx, d/dvy, d/dr, d/dbd]
    daf = np.array([-gf * (vy + lf * r) / vx ** 2, gf / vx, gf * lf / vx, 1.0])
    dar = np.array([-gr * (vy - lr * r) / vx ** 2, gr / vx, -gr * lr / vx, 0.0])
    dFyf = -cf * daf
    dFyr = -cr * dar
    J = np.zeros((15, 15))
    J[IPE, IPSI], J[IPE, IVX], J[IPE, IVY] = -vx * s - vy * c, c, -s
    J[IPN, IPSI], J[IPN, IVX], J[IPN, IVY] = vx * c - vy * s, s, c
    J[IPSI, IR] = 1
    J[IVX, IBAX], J[IVX, IR], J[IVX, IVY] = -1, vy, r
    cols = [IVX, IVY, IR, IBD]
    # aym partials
    daym = dFyf * cd + dFyr
    daym[3] += Fyf * sd       # d cos(dl)/d bd = +sin(dl)
    dmom = (lf * dFyf * cd - lr * dFyr)
    dmom[3] += lf * Fyf * sd
    J[IVY, cols] = daym
    J[IVY, IVX] -= r
    J[IVY, IR] -= vx
    J[IVY, ICF], J[IVY, ICR] = -af * cd, -ar
    J[IR, cols] = dmom / kz
    J[IR, ICF], J[IR, ICR] = -lf * af * cd / kz, lr * ar / kz
    daym_full = np.zeros(15)
    daym_full[cols] = daym
    daym_full[ICF], daym_full[ICR] = -af * cd, -ar
    return f, J, aym, daym_full


def ekf_B(t, S, gn, p, veh, t_init=8.0, drift_states=True, store=False, tune=None):
    tn = dict(q_vy=1.0, q_r=0.3, q_vx=0.5, r_ay=3.5, q_c=3.0)
    tn.update(tune or {})
    k0, p0, v0 = _init_from_gnss(gn, t, t_init)
    x = np.zeros(15)
    x[IPE:IPN + 1] = p0
    x[IPSI] = np.arctan2(v0[1], v0[0])
    x[IRW] = 0.315
    x[IVX] = S["wr"][k0] * x[IRW]
    x[IR] = S["wz"][k0]
    x[ICF], x[ICR] = veh["cf"], veh["cr"]
    sd = [3.0, 3.0, np.deg2rad(5), 1.0, 0.5, 0.05, 0.1, 0.1, np.deg2rad(0.5), np.deg2rad(1.0),
          0.01, 0.3 * veh["cf"], 0.3 * veh["cr"], p["sigma_gm"], p["sigma_gm"]]
    P = np.diag(sd) ** 2
    phi = np.exp(-DT / p["tau_gm"])
    q = np.zeros(15)
    q[IVX] = (tn["q_vx"] * DT) ** 2
    q[IVY] = (tn["q_vy"] * DT) ** 2
    q[IR] = (tn["q_r"] * DT) ** 2
    q[IPSI] = (1e-4) ** 2
    q[IBAX] = q[IBAY] = (2e-3) ** 2 * DT
    q[IBR] = np.deg2rad(0.01) ** 2 * DT
    q[IBD] = np.deg2rad(0.01) ** 2 * DT
    q[IRW] = (1e-5) ** 2 * DT
    q[ICF] = q[ICR] = tn["q_c"] ** 2 * DT
    if drift_states:
        q[IEE] = q[IEN] = p["sigma_gm"] ** 2 * (1 - phi ** 2)
        Rg = np.eye(2) * p["sigma_w"] ** 2
        Hg = np.zeros((2, 15)); Hg[:, 0:2] = np.eye(2); Hg[:, IEE:] = np.eye(2)
    else:
        P[IEE:, IEE:] = np.eye(2) * 1e-12
        Rg = np.eye(2) * (p["sigma_gm"] ** 2 + p["sigma_w"] ** 2)
        Hg = np.zeros((2, 15)); Hg[:, 0:2] = np.eye(2)
    Q = np.diag(q)
    N = len(t)
    gmap = {int(i): z for i, z in zip(gn["idx"], gn["z"])}
    xs = np.full((N, 15), np.nan)
    Pd = np.full((N, 15), np.nan)
    P2 = np.full((N, 2, 2), np.nan)
    st = None
    if store:
        st = {k: np.zeros((N - k0, 15) if k.startswith("x") else (N - k0, 15, 15))
              for k in ("xf", "xp", "Pf", "Pp", "F")}
    nis = []
    I15 = np.eye(15)
    for k in range(k0, N):
        if k > k0:
            f, J, _, _ = _bike(x, S["ax"][k - 1], S["delta"][k - 1], veh)
            F = I15 + J * DT
            if drift_states:
                F[IEE, IEE] = F[IEN, IEN] = phi
                f[IEE:] = 0
                x = x + f * DT
                x[IEE:] *= phi
            else:
                f[IEE:] = 0
                x = x + f * DT
            P = F @ P @ F.T + Q
            if store:
                st["F"][k - k0 - 1] = F
        if store:
            st["xp"][k - k0], st["Pp"][k - k0] = x, P
        # high-rate measurements: gyro, lateral accel, rear wheel speed
        _, _, aym, daym = _bike(x, S["ax"][k], S["delta"][k], veh)
        H = np.zeros((3, 15))
        H[0, IR] = 1; H[0, IBR] = 1
        H[1] = daym; H[1, IBAY] = 1
        H[2, IVX] = 1 / x[IRW]; H[2, IRW] = -x[IVX] / x[IRW] ** 2
        hx = np.array([x[IR] + x[IBR], aym + x[IBAY], x[IVX] / x[IRW]])
        zz = np.array([S["wz"][k], S["ay"][k], S["wr"][k]])
        Rm = np.diag([SIG_WZ ** 2, tn["r_ay"] ** 2, (0.1 + 0.005 * abs(zz[2])) ** 2])
        y = zz - hx
        Sm = H @ P @ H.T + Rm
        K = np.linalg.solve(Sm, H @ P).T
        x = x + K @ y
        P = _joseph(P, K, H, Rm)
        if k in gmap:
            y = gmap[k] - Hg @ x
            Sm = Hg @ P @ Hg.T + Rg
            K = np.linalg.solve(Sm, Hg @ P).T
            x = x + K @ y
            P = _joseph(P, K, Hg, Rg)
            nis.append(float(y @ np.linalg.solve(Sm, y)))
        if store:
            st["xf"][k - k0], st["Pf"][k - k0] = x, P
        xs[k], Pd[k] = x, np.diag(P)
        P2[k] = P[0:2, 0:2]
    out = dict(P2=P2, pE=xs[:, IPE], pN=xs[:, IPN], speed=np.hypot(xs[:, IVX], xs[:, IVY]),
               psi=xs[:, IPSI], x=xs, Pdiag=Pd, k0=k0, nis=np.array(nis))
    if store:
        out["store"] = st
    return out


# ---------------------------------------------------------------- GNSS-only filter K
# x = [pE, pN, vE, vN, aE, aN]: linear constant-acceleration Kalman filter (white jerk).
# No IMU, steering or wheel speed: the only inputs are receiver position and, if present,
# receiver speed and course (combined into a velocity-vector measurement).  This is the
# model that can run on a phone-only log (the Sonoma session); on Thunderhill it is scored
# against truth next to A, B and C.  (A CTRA EKF was tried first and diverged after
# outages at 1 Hz, so the linear model is used.)
K_TUNE = dict(q_j=8.0)   # jerk noise density [m/s^3 / sqrt(Hz)] per axis


def ekf_K(t, gn, p, t_init=8.0, store=False, tune=None):
    """gn: t, z (N,2), idx (index into t), optional spd, crs [rad, CCW from East],
    sig_pos (per-fix 1-sigma per axis), v_lag (latency of the reported speed/course [s]).  p: sigma_gm, sigma_w (used if gn has no sig_pos),
    sigma_spd, sigma_crs."""
    tn = dict(K_TUNE); tn.update(tune or {})
    dt = float(t[1] - t[0])
    k0, p0, v0 = _init_from_gnss(gn, t, t_init, dt)
    x = np.zeros(6)
    x[0:2], x[2:4] = p0, v0
    P = np.diag([3.0, 3.0, 3.0, 3.0, 5.0, 5.0]) ** 2
    F = np.eye(6)
    F[0, 2] = F[1, 3] = F[2, 4] = F[3, 5] = dt
    F[0, 4] = F[1, 5] = 0.5 * dt ** 2
    g = np.array([dt ** 3 / 6, dt ** 2 / 2, dt])           # white-jerk discretisation
    Q1 = tn["q_j"] ** 2 * dt * np.outer(g, g) / dt ** 2
    Q = np.zeros((6, 6))
    for ax in (0, 1):
        ii = [ax, 2 + ax, 4 + ax]
        Q[np.ix_(ii, ii)] = Q1
    sig0 = np.sqrt(p.get("sigma_gm", 0) ** 2 + p.get("sigma_w", 0) ** 2)
    N = len(t)
    gi = {int(i): j for j, i in enumerate(gn["idx"])}
    has_v = "spd" in gn and "crs" in gn
    Hp = np.zeros((2, 6)); Hp[0, 0] = Hp[1, 1] = 1
    Hv = np.zeros((4, 6)); Hv[0, 0] = Hv[1, 1] = Hv[2, 2] = Hv[3, 3] = 1
    Hv[2, 4] = Hv[3, 5] = -float(gn.get("v_lag", 0.0))   # reported velocity = v(t - lag) = v - a*lag
    xs = np.full((N, 6), np.nan); Pd = np.full((N, 6), np.nan); P2 = np.full((N, 2, 2), np.nan)
    st = None
    if store:
        st = {k: np.zeros((N - k0, 6) if k.startswith("x") else (N - k0, 6, 6))
              for k in ("xf", "xp", "Pf", "Pp", "F")}
    nis = []
    for k in range(k0, N):
        if k > k0:
            x = F @ x
            P = F @ P @ F.T + Q
            if store:
                st["F"][k - k0 - 1] = F
        if store:
            st["xp"][k - k0], st["Pp"][k - k0] = x, P
        if k in gi and k > k0:
            j = gi[k]
            sp = gn["sig_pos"][j] if "sig_pos" in gn else sig0
            if has_v and np.isfinite(gn["spd"][j]) and np.isfinite(gn["crs"][j]) and gn["spd"][j] > 3.0:
                c, s = np.cos(gn["crs"][j]), np.sin(gn["crs"][j])
                Rot = np.array([[c, -s], [s, c]])
                Rv = Rot @ np.diag([p["sigma_spd"] ** 2, (gn["spd"][j] * p["sigma_crs"]) ** 2]) @ Rot.T
                H, R = Hv, np.zeros((4, 4))
                R[0, 0] = R[1, 1] = sp ** 2
                R[2:, 2:] = Rv
                zz = np.r_[gn["z"][j], gn["spd"][j] * c, gn["spd"][j] * s]
            else:
                H, R, zz = Hp, np.eye(2) * sp ** 2, gn["z"][j]
            y = zz - H @ x
            Sm = H @ P @ H.T + R
            nis.append(float(y[:2] @ np.linalg.solve(Sm[:2, :2], y[:2])))   # position NIS (2 dof)
            Kg = np.linalg.solve(Sm, H @ P).T
            x = x + Kg @ y
            P = _joseph(P, Kg, H, R)
        if store:
            st["xf"][k - k0], st["Pf"][k - k0] = x, P
        xs[k], Pd[k] = x, np.diag(P)
        P2[k] = P[0:2, 0:2]
    out = dict(P2=P2, pE=xs[:, 0], pN=xs[:, 1], speed=np.hypot(xs[:, 2], xs[:, 3]),
               psi=np.arctan2(xs[:, 3], xs[:, 2]), x=xs, Pdiag=Pd, k0=k0, nis=np.array(nis))
    if store:
        out["store"] = st
    return out


def smooth(t, fwd, kind="B"):
    xs, Ps = rts(fwd["store"])
    k0 = fwd["k0"]
    N = len(t)
    X = np.full((N, xs.shape[1]), np.nan)
    Pd = np.full((N, xs.shape[1]), np.nan)
    X[k0:] = xs
    Pd[k0:] = np.einsum("kii->ki", Ps)
    P2 = np.full((N, 2, 2), np.nan)
    P2[k0:] = Ps[:, 0:2, 0:2]
    if kind == "K":
        return dict(pE=X[:, 0], pN=X[:, 1], speed=np.hypot(X[:, 2], X[:, 3]),
                    psi=np.arctan2(X[:, 3], X[:, 2]), x=X, Pdiag=Pd, P2=P2, k0=k0)
    if kind == "B":
        spd = np.hypot(X[:, IVX], X[:, IVY])
        return dict(pE=X[:, IPE], pN=X[:, IPN], speed=spd, psi=X[:, IPSI], x=X, Pdiag=Pd, P2=P2, k0=k0)
    return dict(pE=X[:, 0], pN=X[:, 1], speed=np.hypot(X[:, 2], X[:, 3]), psi=X[:, 4],
                x=X, Pdiag=Pd, P2=P2, k0=k0)


def gnss_interp(t, gn, t_init=8.0):
    """GNSS-only reference: linear interpolation between available fixes."""
    pE = np.interp(t, gn["t"], gn["z"][:, 0])
    pN = np.interp(t, gn["t"], gn["z"][:, 1])
    # speed: central difference over +/- 0.5 s of the interpolated track
    dt = float(t[1] - t[0])
    h = int(round(0.5 / dt))
    spd = np.full_like(t, np.nan)
    spd[h:-h] = np.hypot(pE[2 * h:] - pE[:-2 * h], pN[2 * h:] - pN[:-2 * h]) / (2 * h * dt)
    k0 = int(round((t_init - t[0]) / dt))
    pE[:k0] = np.nan; pN[:k0] = np.nan
    return dict(pE=pE, pN=pN, speed=spd, k0=k0)
