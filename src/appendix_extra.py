"""Exploratory appendix analyses (development splits only; NOT part of the locked confirmatory plan).
Usage: CACHE_DIR=cache_expl python appendix_extra.py <outdir>
  (1) review-cost sweep (lambda_BP, lambda_BN) for the shared rule  -> tab_reviewcost.tex
  (2) robust eventual parity WITHOUT no-harm vs the NH rules          -> tab_levelling.tex
  (3) corner-only SE vs SE-supremum: interior violations on a grid    -> macros in numbers_appendix.tex
"""
import glob, os, sys
import numpy as np, pandas as pd
from analyse import decide, rule_table, evaluate
from conf_pipeline import (PN, NP, B, EPS, K, BOXES, robust_parity_ok, noharm_ok, pick, group_stats)

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
paths = [p for p in sorted(glob.glob(f"{os.environ.get('CACHE_DIR', 'cache_expl')}/*.npz")) if "__rf__" not in p]
TRUTH = (0.9, 0.05)


def corner_only_ok(tF, tM, box):
    """Old constraint: |G| + k*SE checked at the corners only (no SE supremum)."""
    ok = np.ones((len(tF), len(tM)), dtype=bool)
    for r, b in box:
        eF = (tF[:, 3] + (1 - (r - b)) * tF[:, 4])[:, None]; eM = (tM[:, 3] + (1 - r) * tM[:, 4])[None, :]
        se = np.sqrt(eF * (1 - eF) / tF[0, 5] + eM * (1 - eM) / tM[0, 5])
        ok &= np.abs(eF - eM) + K * se <= EPS
    return ok


def interior_excess(tF, tM, i, j, box):
    """max over a fine grid inside the box of |G|+k*SE - eps, on VALIDATION, for the chosen pair (i, j)."""
    rs = sorted({r for r, _ in box}); bs = sorted({b for _, b in box})
    rg = np.linspace(rs[0], rs[-1], 31) if rs[0] < rs[-1] else np.array(rs)
    bg = np.linspace(bs[0], bs[-1], 21) if bs[0] < bs[-1] else np.array(bs)
    R, Bb = np.meshgrid(rg, bg)
    eF = tF[i, 3] + (1 - (R - Bb)) * tF[i, 4]; eM = tM[j, 3] + (1 - R) * tM[j, 4]
    v = np.abs(eF - eM) + K * np.sqrt(eF * (1 - eF) / tF[0, 5] + eM * (1 - eM) / tM[0, 5]) - EPS
    return v.max()


sweep, lev, viol = [], [], []
for path in paths:
    ds, model, seed = os.path.basename(path)[:-4].split("__")
    z = np.load(path, allow_pickle=True)
    pv, pt, yv, yt, gv, gt = z["p_va"], z["p_te"], z["y_va"], z["y_te"], z["g_va"], z["g_te"]
    base = dict(data=ds, model=model, seed=int(seed))
    # (1) review-cost sweep, shared rule on the blind score, TEST
    for BP in (0.25, 0.5, 1.0):
        for BN in (0.25, 0.5, 1.0):
            a = (PN - BN) / ((PN - BN) + BP); b = BN / (BN + (NP - BP))
            if b >= a:
                continue
            st = group_stats(pt, yt, gt, (a, b), (a, b))
            d = decide(pt, a, b)
            sweep.append({**base, "BP": BP, "BN": BN, "beta": b, "gapFR": st["FR_F"] - st["FR_M"], "DF": (d == "B").mean()})
    # rule tables on VALIDATION
    F = gv == "F"; w = F.mean()
    tF, tM = rule_table(pv[F], yv[F], PN, NP, B), rule_table(pv[~F], yv[~F], PN, NP, B)
    cost = w * tF[:, 2][:, None] + (1 - w) * tM[:, 2][None, :]
    io, jo = np.unravel_index(np.argmin(cost), cost.shape)
    rules = {"opt": (tF[io, :2], tM[jo, :2])}
    for bx in ("RB", "RN", "R"):
        par = robust_parity_ok(tF, tM, BOXES[bx])
        rules[f"P_{bx}"] = pick(cost, par, tF, tM)                                            # parity only
        rules[f"NH_{bx}"] = pick(cost, par & noharm_ok(tF, tM, BOXES[bx], io, jo, 0.01), tF, tM)  # parity + no harm
        # (3) corner-only SE rule and its worst interior excess
        ok = corner_only_ok(tF, tM, BOXES[bx])
        if ok.any():
            c = np.where(ok, cost, np.inf); i, j = np.unravel_index(np.argmin(c), c.shape)
            viol.append({**base, "box": bx, "excess": interior_excess(tF, tM, i, j, BOXES[bx])})
    # (2) evaluate on TEST at the true reviewer
    r_, b_ = TRUTH
    for name, th in rules.items():
        if th is None:
            lev.append({**base, "rule": name, "feasible": False}); continue
        st = group_stats(pt, yt, gt, tuple(th[0]), tuple(th[1]))
        e = evaluate(pt, yt, gt, tuple(th[0]), tuple(th[1]), PN, NP, B)
        lev.append({**base, "rule": name, "feasible": True, **st, "cost": e["cost"],
                    "evF": st["FR_F"] + (1 - (r_ - b_)) * st["DFpos_F"], "evM": st["FR_M"] + (1 - r_) * st["DFpos_M"]})
    print(ds, model, seed, flush=True)

sw, lv, vi = pd.DataFrame(sweep), pd.DataFrame(lev), pd.DataFrame(viol)
sw.to_csv(f"{OUT}/expl_reviewcost.csv", index=False); lv.to_csv(f"{OUT}/expl_levelling.csv", index=False); vi.to_csv(f"{OUT}/expl_cornerse.csv", index=False)


def table(path, header, rows, colspec, caption, label, note=None):
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\\small\n")
        f.write(f"\\caption{{{caption}}}\\label{{{label}}}\n")
        f.write(f"\\begin{{adjustbox}}{{max width=\\linewidth}}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n")
        f.write(" \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n")
        if note:
            f.write(f"\\par\\smallskip\\parbox{{\\linewidth}}{{\\footnotesize {note}}}\n")
        f.write("\\end{table}\n")


# (1) table
t = sw.groupby(["BP", "BN"]).agg(beta=("beta", "first"), gap=("gapFR", "mean"), pos=("gapFR", lambda s: (s > 0).mean()), DF=("DF", "mean")).reset_index()
rows = [f"{r.BP:.2f} & {r.BN:.2f} & {r.beta:.3f} & ${100*r.gap:+.1f}$ & {100*r.pos:.0f} & {100*r.DF:.1f}" for r in t.itertuples()]
table(f"{OUT}/tab_reviewcost.tex", "$\\lambda_{BP}$ & $\\lambda_{BN}$ & $\\beta$ & mean FR gap (pp) & \\% runs gap $>0$ & DF (\\%)", rows, "rrrrrr",
      f"Review cost as a fairness lever: shared DTRS rule on the group-blind score, $\\lambda_{{PN}}=4$, $\\lambda_{{NP}}=2$ (exploratory, {sw[['data','model','seed']].drop_duplicates().shape[0]} runs, pooled).",
      "tab:reviewcost", "Exploratory analysis on the development splits; not part of the confirmatory plan.")
# (2) table
f_ = lv[lv.feasible].set_index(["data", "model", "seed"]); o = f_[f_.rule == "opt"]
LAB = {"opt": "Cost-optimal (B$'$)", "P_RB": "Parity only, $b\\in[0,0.1]$", "NH_RB": "NH, $b\\in[0,0.1]$",
       "P_RN": "Parity only, $r\\in[0.8,0.9]$", "NH_RN": "NH, $r\\in[0.8,0.9]$", "P_R": "Parity only, $r\\in[0.6,0.9]$", "NH_R": "NH, $r\\in[0.6,0.9]$"}
rows, mac = [], {}
for k, l in LAB.items():
    x = f_[f_.rule == k]; oo = o.reindex(x.index)
    dF, dM = 100 * (x.evF - oo.evF), 100 * (x.evM - oo.evM)
    worse = 100 * ((x[["evF", "evM"]].sub(oo[["evF", "evM"]].values).max(axis=1)) > 0.02).mean()
    rows.append(f"{l} & {len(x)}/{lv[lv.rule == k].shape[0]} & {100*x.FR_F.mean():.1f} / {100*x.FR_M.mean():.1f} & ${dF.mean():+.1f}$ & ${dM.mean():+.1f}$ & {worse:.0f} & "
                f"{100*((x.cost - oo.cost)/oo.cost).mean():+.1f} & {100*x.FA_F.mean():.2f} / {100*x.FA_M.mean():.2f}")
    tag = k.replace("_", "")
    mac[f"lev{tag}dF"] = f"{dF.mean():+.1f}"; mac[f"lev{tag}dM"] = f"{dM.mean():+.1f}"; mac[f"lev{tag}worse"] = f"{worse:.0f}"
    mac[f"lev{tag}FRM"] = f"{100*x.FR_M.mean():.1f}"
table(f"{OUT}/tab_levelling.tex", "Rule & feasible & FR P/R (\\%) & $\\Delta$evFR$_P$ & $\\Delta$evFR$_R$ & a group $>$2pp worse (\\%) & extra cost (\\%) & FA P/R (\\%)",
      rows, "lrrrrrrr", "Robust eventual parity with and without the no-harm constraint (exploratory, $r=0.9$, $b=0.05$, $\\delta=1$\\,pp).",
      "tab:levelling", "Exploratory analysis on the development splits; the parity-only rules are not part of the confirmatory plan. $\\Delta$evFR relative to the cost-optimal rule (pp).")
# (3) macros
mac.update(cseN=f"{len(vi)}", cseViol=f"{(vi.excess > 1e-12).sum()}", cseMax=f"{100*vi.excess.max():.3f}")
with open(f"{OUT}/numbers_appendix.tex", "w") as fh:
    fh.write("% generated by appendix_extra.py -- do not edit by hand (exploratory)\n")
    for k, v in mac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(t.round(4).to_string()); print(mac)
