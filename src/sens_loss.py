"""POST-HOC loss-matrix sensitivity on the confirmatory splits (NOT part of the analysis plan).
Usage: CACHE_DIR=cache_conf python sens_loss.py PN NP B
Writes sens_<PN>_<NP>_<B>.csv (one row per run x rule x true reviewer) and sens_audit_<PN>_<NP>_<B>.csv (one row per run).

Identical to conf_pipeline.py except that (i) the loss (lambda_PN, lambda_NP, lambda_B) is an argument,
(ii) only the primary no-harm tolerance (delta = 1 pp) is used, and (iii) the parity-only robust rules
P_RB and P_RN (robust eventual parity WITHOUT no-harm, as in appendix_extra.py) are added so that the
levelling-down mechanism of Section 5.3 can be checked under each loss. Everything else (eps, k, boxes,
reviewer grid, splits, models) is unchanged. With PN NP B = 4 2 0.5 the shared rules reproduce conf_pipeline.py.
"""
import glob, os, sys
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from analyse import thresholds, rule_table, evaluate
from conf_pipeline import EPS, K, BOXES, TRUTHS, robust_parity_ok, noharm_ok, pick, group_stats

DELTA = 0.01


def main():
    PN, NP, B = (float(x) for x in sys.argv[1:4])
    tag = f"{PN:g}_{NP:g}_{B:g}"
    cdir = os.environ.get("CACHE_DIR", "cache_conf")
    paths = [p for p in sorted(glob.glob(f"{cdir}/*.npz")) if "__rf__" not in p]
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
        base = dict(data=ds, model=model, seed=int(seed), PN=PN, NP=NP, B=B, alpha=a, beta=b)
        au = dict(base)
        for reg, p in (("blind", pt), ("groupcal", pgc)):
            st = group_stats(p, yt, gt, (a, b), (a, b))
            au.update({f"{reg}_{k}": v for k, v in st.items()})
            au[f"{reg}_gapFR"] = st["FR_F"] - st["FR_M"]
            au[f"{reg}_DF"] = float(((p > b) & (p < a)).mean())
        for s in "FM":
            au[f"pi_{s}"] = yt[gt == s].mean()
        audit_rows.append(au)
        F = gv == "F"; w = F.mean()
        tF, tM = rule_table(pv[F], yv[F], PN, NP, B), rule_table(pv[~F], yv[~F], PN, NP, B)
        cost = w * tF[:, 2][:, None] + (1 - w) * tM[:, 2][None, :]
        io, jo = np.unravel_index(np.argmin(cost), cost.shape)
        rF, rM = tF[:, 3][:, None], tM[:, 3][None, :]
        okC = np.abs(rF - rM) + K * np.sqrt(rF * (1 - rF) / tF[0, 5] + rM * (1 - rM) / tM[0, 5]) <= EPS
        rules = {"shared": ((a, b), (a, b)), "opt": (tF[io, :2], tM[jo, :2]), "C": pick(cost, okC, tF, tM),
                 "D": pick(cost, robust_parity_ok(tF, tM, BOXES["D"]), tF, tM)}
        for bx in ("D", "RB", "RN"):
            par = robust_parity_ok(tF, tM, BOXES[bx])
            rules[f"NH_{bx}"] = pick(cost, par & noharm_ok(tF, tM, BOXES[bx], io, jo, DELTA), tF, tM)
            if bx != "D":
                rules[f"P_{bx}"] = pick(cost, par, tF, tM)
        for name, th in rules.items():
            if th is None:
                rule_rows.append({**base, "rule": name, "feasible": False}); continue
            e = evaluate(pt, yt, gt, tuple(th[0]), tuple(th[1]), PN, NP, B)
            st = group_stats(pt, yt, gt, tuple(th[0]), tuple(th[1]))
            impl = {f"cal_b_{s}": float(cal[s].predict([th[0 if s == "F" else 1][1]])[0]) for s in "FM"}
            for (rt, bt) in TRUTHS:
                evF = st["FR_F"] + (1 - (rt - bt)) * st["DFpos_F"]; evM = st["FR_M"] + (1 - rt) * st["DFpos_M"]
                rule_rows.append({**base, "rule": name, "feasible": True, "r_true": rt, "b_true": bt, "cost": e["cost"],
                                  "DF": e["DF"], **st, **impl, "evF": evF, "evM": evM, "evGap": evF - evM})
        print(tag, ds, model, seed, flush=True)
    pd.DataFrame(rule_rows).to_csv(f"sens_{tag}.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(f"sens_audit_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
