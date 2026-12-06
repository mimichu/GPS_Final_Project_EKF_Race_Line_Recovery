"""Track-relative (curvilinear) evaluation: reference curve c(s), projection to (s, e),
outage RMSE, apex offset / speed error and sector time error."""
import numpy as np
from src.ddl_data import DT, G


class RefCurve:
    """Reference curve = RTK path resampled every ds metres in arc length."""

    def __init__(self, T, ds=0.25, smooth_m=8.0):
        p = np.column_stack([T["pE"], T["pN"]])
        seg = np.hypot(*np.diff(p, axis=0).T)
        s = np.r_[0, np.cumsum(seg)]
        keep = np.r_[True, seg > 1e-4]
        s, p = s[keep], p[keep]
        self.s = np.arange(0, s[-1], ds)
        self.c = np.column_stack([np.interp(self.s, s, p[:, 0]), np.interp(self.s, s, p[:, 1])])
        self.ds = ds
        k = int(smooth_m / ds) | 1
        ker = np.ones(k) / k
        sm = np.column_stack([np.convolve(self.c[:, i], ker, "same") for i in range(2)])
        sm[:k] = self.c[:k]; sm[-k:] = self.c[-k:]
        d1 = np.gradient(sm, ds, axis=0)
        d2 = np.gradient(d1, ds, axis=0)
        tan = d1 / np.linalg.norm(d1, axis=1, keepdims=True)
        self.tan = tan
        self.nor = np.column_stack([-tan[:, 1], tan[:, 0]])  # left normal
        self.kappa = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.linalg.norm(d1, axis=1) ** 3
        # truth arc length at each time sample
        self.s_true = np.interp(np.arange(len(T["pE"])), np.flatnonzero(keep),
                                np.r_[0, np.cumsum(seg)][keep])

    def project(self, pE, pN, s_guess, win_m=40.0):
        """Nearest-point projection searched within +/- win_m of s_guess (avoids
        associating with nearby, different parts of the circuit)."""
        n = len(pE)
        s_out = np.full(n, np.nan)
        e_out = np.full(n, np.nan)
        ok = ~np.isnan(pE)
        idx = np.flatnonzero(ok)
        w = int(win_m / self.ds)
        offs = np.arange(-w, w + 1)
        M = len(self.s)
        for chunk in np.array_split(idx, max(1, len(idx) // 2000)):
            i0 = np.clip(np.round(s_guess[chunk] / self.ds).astype(int), 0, M - 1)
            cand = np.clip(i0[:, None] + offs[None, :], 0, M - 1)
            dx = pE[chunk, None] - self.c[cand, 0]
            dy = pN[chunk, None] - self.c[cand, 1]
            j = cand[np.arange(len(chunk)), np.argmin(dx ** 2 + dy ** 2, axis=1)]
            d = np.column_stack([pE[chunk] - self.c[j, 0], pN[chunk] - self.c[j, 1]])
            along = np.sum(d * self.tan[j], axis=1)
            s_out[chunk] = self.s[j] + along
            e_out[chunk] = np.sum(d * self.nor[j], axis=1)
        return s_out, e_out


def sector_bounds(ref, T, ays, t_eval0, n=4):
    """Sector boundaries at the middles of the n-1 longest low-|a_y| (straight) segments."""
    st = np.abs(ays) < 0.2 * G
    s_true = ref.s_true
    s0 = np.interp(t_eval0, T["t"], s_true)
    edges = np.flatnonzero(np.diff(np.r_[0, st.astype(int), 0]))
    segs = [(a, b - 1) for a, b in zip(edges[0::2], edges[1::2])]
    segs = [(a, b) for a, b in segs if s_true[a] > s0 + 20 and s_true[b] < s_true[-1] - 20]
    segs.sort(key=lambda ab: s_true[ab[1]] - s_true[ab[0]], reverse=True)
    mids = []
    for a, b in segs:  # longest straights first, at least 300 m apart
        sm = 0.5 * (s_true[a] + s_true[b])
        if all(abs(sm - x) > 300 for x in mids):
            mids.append(sm)
        if len(mids) == n - 1:
            break
    mids = sorted(mids)
    return np.r_[s0 + 5, mids, s_true[-1] - 5]


def crossing(s_est, vals, s_target):
    """Interpolated value of `vals` where the (monotone-ish) s_est first crosses s_target."""
    ok = ~np.isnan(s_est)
    i = np.flatnonzero(ok[:-1] & ok[1:] & (s_est[:-1] < s_target) & (s_est[1:] >= s_target))
    if len(i) == 0:
        return np.nan
    i = i[0]
    a = (s_target - s_est[i]) / (s_est[i + 1] - s_est[i])
    return vals[i] + a * (vals[i + 1] - vals[i])


class Evaluator:
    def __init__(self, T, raw, wins, ays200, t_eval0=12.0):
        self.T = T
        self.t = T["t"]
        self.ref = RefCurve(T)
        self.t_eval0 = t_eval0
        ays = np.interp(self.t, raw["t"], ays200)
        self.ays = ays
        st = self.ref.s_true
        # apex of every corner window: point of peak smoothed |a_y| (also the outage centre)
        self.apex_s = [float(np.interp(w["tpk"], self.t, st)) for w in wins]
        self.apex_s = np.array(self.apex_s)
        self.sectors = sector_bounds(self.ref, T, ays, t_eval0)
        self.apex_v_true = np.array([crossing(st, T["speed"], s) for s in self.apex_s])
        self.t_sec_true = np.array([crossing(st, self.t, s) for s in self.sectors])

    def __call__(self, est, outages):
        from src.benchmark_degrade import in_intervals
        t = self.t
        st = self.ref.s_true
        s_hat, e_hat = self.ref.project(est["pE"], est["pN"], st)
        ds = s_hat - st
        de = e_hat  # e* == 0 on the reference curve
        ev = (t >= self.t_eval0) & ~np.isnan(ds)
        mo = in_intervals(t, outages) & ev
        rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if len(x) else float('nan')
        res = dict(
            rmse_e_out=rms(de[mo]), rmse_s_out=rms(ds[mo]),
            rmse_tot_out=rms(np.hypot(de[mo], ds[mo])),
            rmse_e_all=rms(de[ev]), rmse_s_all=rms(ds[ev]),
            rmse_tot_all=rms(np.hypot(de[ev], ds[ev])),
            max_e_out=float(np.max(np.abs(de[mo]))) if mo.any() else float('nan'),
        )
        apex_e = np.array([crossing(s_hat, e_hat, s) for s in self.apex_s])
        apex_v = np.array([crossing(s_hat, est["speed"], s) for s in self.apex_s]) - self.apex_v_true
        tsec = np.array([crossing(s_hat, t, s) for s in self.sectors])
        dT = np.diff(tsec) - np.diff(self.t_sec_true)
        res.update(apex_e_mae=float(np.nanmean(np.abs(apex_e))),
                   apex_v_mae=float(np.nanmean(np.abs(apex_v))),
                   sector_dt_mae=float(np.nanmean(np.abs(dT))),
                   lap_dt=float(tsec[-1] - tsec[0] - (self.t_sec_true[-1] - self.t_sec_true[0])))
        res["_apex_e"] = apex_e.tolist()
        res["_apex_v"] = apex_v.tolist()
        res["_sector_dt"] = dT.tolist()
        return res, dict(ds=ds, de=de)
