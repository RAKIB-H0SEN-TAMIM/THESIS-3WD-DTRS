"""Bootstrap confidence intervals for the headline rule comparison (confirmatory runs).
Usage: python bootstrap_ci.py <conf_tag> <outdir>
Writes <outdir>/tab_ci.tex and <outdir>/numbers_ci.tex.

Runs of one configuration share the same data (they differ only in the split), so they are not independent.
The resampling unit is therefore the CONFIGURATION (cluster bootstrap): draw the 16 configurations with
replacement, keep all their runs (both models, all seeds), and recompute each statistic exactly as in
make_tables.py (mean over feasible runs at the main reviewer r=0.9, b=0.05). Percentile intervals, B=10000.
A run-level bootstrap (runs treated as independent) is printed for comparison only; it gives narrower intervals.
Every comparison is paired: each rule is compared with the cost-optimal rule on the same run.
"""
import glob, sys, os
import numpy as np, pandas as pd

PRIMARY = "d1"
RLAB = {"C": "FR-parity (C)", "D": "Reviewer-aware, point (D)", f"NH_D_{PRIMARY}": "NH, point",
        f"NH_RB_{PRIMARY}": "NH, $b\\in[0,0.1]$", f"NH_RN_{PRIMARY}": "NH, $r\\in[0.8,0.9]$"}   # same labels as make_tables.py


def load(tag):
    r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{tag}_rules_*.csv"))])
    a = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{tag}_audit_*.csv"))])
    return r[r.model != "rf"], a[a.model != "rf"]

B, SEED, TRUTH = 10000, 20261126, (0.9, 0.05)
RULES = ["C", "D", f"NH_D_{PRIMARY}", f"NH_RB_{PRIMARY}", f"NH_RN_{PRIMARY}"]
METRICS = ["dF", "dM", "gap", "rel"]


def per_run(rc):
    f = rc[rc.feasible & (rc.r_true == TRUTH[0]) & (rc.b_true == TRUTH[1])].set_index(["data", "model", "seed"])
    o = f[f.rule == "opt"]
    rows = []
    for rule in RULES:
        t = f[f.rule == rule]; oo = o.reindex(t.index)
        rows.append(pd.DataFrame({"rule": rule, "dF": 100 * (t.evF - oo.evF), "dM": 100 * (t.evM - oo.evM),
                                  "gap": 100 * t.evGap.abs(), "rel": 100 * (t.cost - oo.cost) / oo.cost}))
    rb, rn = f[f.rule == f"NH_RB_{PRIMARY}"], f[f.rule == f"NH_RN_{PRIMARY}"]
    idx = rb.index.intersection(rn.index)
    price = pd.DataFrame({"rule": "price", "rel": 100 * ((rn.cost - rb.cost) / o.cost).reindex(idx)})
    return pd.concat(rows + [price]).reset_index()


def boot(d, unit, rng):
    """Percentile CI of the pooled mean of each (rule, metric) when resampling `unit` (cluster or run)."""
    d = d.assign(u=d[unit] if unit == "data" else d.index)
    units = d.u.unique(); U = len(units); pos = {u: i for i, u in enumerate(units)}
    W = rng.multinomial(U, np.full(U, 1 / U), size=B)                       # B x U resampling weights
    out = {}
    for (rule, ), g in d.groupby(["rule"]):
        ui = g.u.map(pos).to_numpy()
        for m in (["rel"] if rule == "price" else METRICS):
            v = g[m].to_numpy(); ok = ~np.isnan(v)
            s = np.bincount(ui[ok], v[ok], minlength=U); n = np.bincount(ui[ok], minlength=U).astype(float)
            est = s.sum() / n.sum()
            bs = (W @ s) / np.maximum(W @ n, 1e-12)
            out[(rule, m)] = (est, *np.percentile(bs, [2.5, 97.5]))
    return out


def main():
    tag, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    rc, _ = load(tag)
    d = per_run(rc)
    cl = boot(d, "data", np.random.default_rng(SEED))
    rn = boot(d, "run", np.random.default_rng(SEED))
    f = lambda e: f"${e[0]:+.1f}$\\,[${e[1]:+.1f}$, ${e[2]:+.1f}$]"
    fa = lambda e: f"{e[0]:.1f}\\,[{e[1]:.1f}, {e[2]:.1f}]"
    rows = [f"{RLAB[r]} & {f(cl[(r,'dF')])} & {f(cl[(r,'dM')])} & {fa(cl[(r,'gap')])} & {f(cl[(r,'rel')])}" for r in RULES]
    with open(f"{outdir}/tab_ci.tex", "w") as fh:
        fh.write("\\begin{table}[t]\n\\centering\\small\n")
        fh.write("\\caption{Headline rule comparison with 95\\% cluster-bootstrap confidence intervals (confirmatory; true reviewer "
                 "$r=0.9$, $b=0.05$).}\\label{tab:ci}\n")
        fh.write("\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}{lrrrr}\n\\toprule\n"
                 "Rule & $\\Delta$evFR$_P$ (pp) & $\\Delta$evFR$_R$ (pp) & $|$eventual gap$|$ (pp) & extra cost (\\%) \\\\\n\\midrule\n")
        fh.write(" \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n")
        fh.write("\\par\\smallskip\\parbox{\\linewidth}{\\footnotesize Point estimates equal those of Table~\\ref{tab:rules}. "
                 f"Intervals: percentile bootstrap with the configuration as the resampling unit ({d.data.nunique()} configurations, "
                 f"all runs of a drawn configuration kept), $B={B}$. Changes are paired with the cost-optimal rule on the same run.}}\n")
        fh.write("\\end{table}\n")
    mac = {}
    for r in RULES:
        t = r.replace("_", "").replace(PRIMARY, "")
        for m in METRICS:
            e = cl[(r, m)]; mac[f"ci{t}{m}lo"] = f"{e[1]:.1f}"; mac[f"ci{t}{m}hi"] = f"{e[2]:.1f}"
    e = cl[("price", "rel")]
    mac.update(ciPriceR=f"{e[0]:.1f}", ciPriceRlo=f"{e[1]:.1f}", ciPriceRhi=f"{e[2]:.1f}", ciB=str(B), ciNclusters=str(d.data.nunique()))
    with open(f"{outdir}/numbers_ci.tex", "w") as fh:
        fh.write("%% GENERATED by bootstrap_ci.py -- do not edit\n")
        for k, v in mac.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("rule metric  estimate  cluster-CI  run-level-CI")
    for k in cl:
        print(k, "%.2f  [%.2f, %.2f]" % cl[k], "  [%.2f, %.2f]" % rn[k][1:])


if __name__ == "__main__":
    main()
