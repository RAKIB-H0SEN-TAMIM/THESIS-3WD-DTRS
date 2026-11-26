"""Confirmatory pipeline (locked plan: CONFIRMATORY_PLAN.md). One pass per cached run.
Usage: CACHE_DIR=cache_conf python conf_pipeline.py <shard> <nshards> <tag>
Outputs <tag>_rules_<shard>.csv (one row per rule x true reviewer) and <tag>_audit_<shard>.csv (one row per run).

SE-supremum correction (makes Proposition 2 exact for the finite-sample constraint):
for fixed thresholds, e_F(r,b) and e_M(r) are affine, so over the box each lies in [min, max] of its corner values;
SE_sup = sqrt(sup e_F(1-e_F)/n_F + sup e_M(1-e_M)/n_M) with sup of e(1-e) over an interval in closed form.
Constraint: max_corners |G| + k * SE_sup <= eps  ==>  |G(r,b)| + k * SE(r,b) <= eps for EVERY (r,b) in the box.
"""
import glob, os, sys
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from analyse import thresholds, decide, rule_table, evaluate

PN, NP, B = 4, 2, 0.5
EPS, K = 0.05, 1.645
BOXES = {"D": [(0.9, 0.05)], "RB": [(0.9, 0.0), (0.9, 0.1)],
         "RN": [(r, b) for r in (0.8, 0.9) for b in (0.0, 0.1)], "R": [(r, b) for r in (0.6, 0.9) for b in (0.0, 0.1)]}
DELTAS = {"d1": 0.01, "d05": 0.005, "d2": 0.02}          # d1 = PRIMARY (locked); others sensitivity only
TRUTHS = [(r, b) for r in (1.0, 0.9, 0.8, 0.6) for b in (0.0, 0.05, 0.1)]


def sup_var(lo, hi):
    """sup of e(1-e) for e in [lo, hi] (elementwise)."""
    lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
    inside = (lo <= 0.5) & (hi >= 0.5)
    edge = np.maximum(lo * (1 - lo), hi * (1 - hi))
    return np.where(inside, 0.25, edge)


def robust_parity_ok(tF, tM, box):
    eF = np.stack([tF[:, 3] + (1 - (r - b)) * tF[:, 4] for r, b in box])      # corners x nF
    eM = np.stack([tM[:, 3] + (1 - r) * tM[:, 4] for r, b in box])            # corners x nM
    gmax = np.max(np.abs(eF[:, :, None] - eM[:, None, :]), axis=0)
    se = np.sqrt(sup_var(eF.min(0), eF.max(0))[:, None] / tF[0, 5] + sup_var(eM.min(0), eM.max(0))[None, :] / tM[0, 5])
    return gmax + K * se <= EPS


def noharm_ok(tF, tM, box, io, jo, d):
    ok = np.ones((len(tF), len(tM)), dtype=bool)
    for r, b in box:                                  # affine in (r,b): corners are exact
        eF = tF[:, 3] + (1 - (r - b)) * tF[:, 4]; eM = tM[:, 3] + (1 - r) * tM[:, 4]
        ok &= (eF <= eF[io] + d)[:, None] & (eM <= eM[jo] + d)[None, :]
    return ok


def pick(cost, ok, tF, tM):
    if ok is not None:
        if not ok.any():
            return None
        cost = np.where(ok, cost, np.inf)
    i, j = np.unravel_index(np.argmin(cost), cost.shape)
    return (tF[i, :2], tM[j, :2])


def group_stats(p, y, g, thF, thM):
    out = {}
    for s, th in (("F", thF), ("M", thM)):
        d = decide(p[g == s], *th); yy = y[g == s]
        out.update({f"FR_{s}": (d[yy == 1] == "N").mean(), f"DFpos_{s}": (d[yy == 1] == "B").mean(),
                    f"FA_{s}": (d[yy == 0] == "P").mean(), f"npos_{s}": int((yy == 1).sum())})
    return out


def main():
    shard, nsh, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    cdir = os.environ.get("CACHE_DIR", "cache")
    paths = [p for p in sorted(glob.glob(f"{cdir}/*.npz")) if "__rf__" not in p][shard::nsh]
    a, b = thresholds(PN, NP, B)
    rule_rows, audit_rows = [], []
    for path in paths:
        ds, model, seed = os.path.basename(path)[:-4].split("__")
        z = np.load(path, allow_pickle=True)
        pv, pt, yv, yt, gv, gt = z["p_va"], z["p_te"], z["y_va"], z["y_te"], z["g_va"], z["g_te"]
        cal = {s: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv[gv == s], yv[gv == s]) for s in "FM"}
        pgc = pt.copy()
        for s in "FM":
            pgc[gt == s] = cal[s].predict(pt[gt == s])
        base = dict(data=ds, model=model, seed=int(seed))
        au = dict(base)
        for reg, p in (("blind", pt), ("groupcal", pgc)):
            st = group_stats(p, yt, gt, (a, b), (a, b))
            au.update({f"{reg}_{k}": v for k, v in st.items()})
            au[f"{reg}_gapFR"] = st["FR_F"] - st["FR_M"]
        for s in "FM":
            m = gt == s; pp, yy = pgc[m], yt[m]; low = pp <= b
            au[f"pi_{s}"] = yy.mean(); au[f"mass_{s}"] = low.mean()
            au[f"meanlow_{s}"] = pp[low].mean() if low.any() else np.nan
            au[f"ident_{s}"] = (pp * low).mean() / yy.mean()
            au[f"bias_{s}"] = pt[m].mean() - yy.mean()
        audit_rows.append(au)
        F = gv == "F"; w = F.mean()
        tF, tM = rule_table(pv[F], yv[F], PN, NP, B), rule_table(pv[~F], yv[~F], PN, NP, B)
        cost = w * tF[:, 2][:, None] + (1 - w) * tM[:, 2][None, :]
        io, jo = np.unravel_index(np.argmin(cost), cost.shape)
        rF, rM = tF[:, 3][:, None], tM[:, 3][None, :]
        okC = np.abs(rF - rM) + K * np.sqrt(rF * (1 - rF) / tF[0, 5] + rM * (1 - rM) / tM[0, 5]) <= EPS
        rules = {"shared": ((a, b), (a, b)), "opt": (tF[io, :2], tM[jo, :2]), "C": pick(cost, okC, tF, tM),
                 "D": pick(cost, robust_parity_ok(tF, tM, BOXES["D"]), tF, tM)}
        for bx in ("D", "RB", "RN", "R"):
            par = robust_parity_ok(tF, tM, BOXES[bx])
            for dn, dv in DELTAS.items():
                rules[f"NH_{bx}_{dn}"] = pick(cost, par & noharm_ok(tF, tM, BOXES[bx], io, jo, dv), tF, tM)
        for name, th in rules.items():
            if th is None:
                rule_rows.append({**base, "rule": name, "feasible": False}); continue
            e = evaluate(pt, yt, gt, tuple(th[0]), tuple(th[1]), PN, NP, B)
            st = group_stats(pt, yt, gt, tuple(th[0]), tuple(th[1]))
            impl = {f"cal_b_{s}": float(cal[s].predict([th[0 if s == "F" else 1][1]])[0]) for s in "FM"}
            for (rt, bt) in TRUTHS:
                evF = st["FR_F"] + (1 - (rt - bt)) * st["DFpos_F"]; evM = st["FR_M"] + (1 - rt) * st["DFpos_M"]
                rule_rows.append({**base, "rule": name, "feasible": True, "r_true": rt, "b_true": bt, "cost": e["cost"],
                                  "DF": e["DF"], **st, **impl, "aF": th[0][0], "bF": th[0][1], "aM": th[1][0], "bM": th[1][1],
                                  "evF": evF, "evM": evM, "evGap": evF - evM})
        print(ds, model, seed, flush=True)
    pd.DataFrame(rule_rows).to_csv(f"{tag}_rules_{shard}.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(f"{tag}_audit_{shard}.csv", index=False)


if __name__ == "__main__":
    main()
