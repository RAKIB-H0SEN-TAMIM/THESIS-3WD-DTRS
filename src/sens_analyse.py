"""Tables for the POST-HOC loss-matrix sensitivity (sens_loss.py). Usage: python sens_analyse.py <outdir>
Writes <outdir>/tab_loss_audit.tex, <outdir>/tab_loss_rules.tex and <outdir>/numbers_loss.tex.
Statistics are computed exactly as in make_tables.py (pooled means over feasible runs, changes paired with the
cost-optimal rule of the SAME loss on the same run, true reviewer r=0.9, b=0.05)."""
import glob, os, sys
import numpy as np, pandas as pd

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
LOSSES = [(4, 2, 0.5), (2, 4, 0.5), (2, 2, 0.5), (4, 2, 1.0), (4, 2, 0.25)]   # first = baseline of the paper
KEY = ["data", "model", "seed"]
TRUTH = (0.9, 0.05)
INBOX = [(r, b) for r in (0.6, 0.8, 0.9) for b in (0.0, 0.05, 0.1)]


def tag(l): return f"{l[0]:g}_{l[1]:g}_{l[2]:g}"
def mtag(l): return {0: "Base", 1: "Flip", 2: "Sym", 3: "HiB", 4: "LoB"}[LOSSES.index(l)]
def lab(l): return f"({l[0]:g}, {l[1]:g}, {l[2]:g})"


def table(path, header, rows, colspec, caption, label, note):
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\\small\n")
        f.write(f"\\caption{{{caption}}}\\label{{{label}}}\n")
        f.write(f"\\begin{{adjustbox}}{{max width=\\linewidth}}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n")
        f.write(" \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n")
        f.write(f"\\par\\smallskip\\parbox{{\\linewidth}}{{\\footnotesize {note}}}\n\\end{{table}}\n")


arows, rrows, mac = [], [], {}
for l in LOSSES:
    if not os.path.exists(f"sens_{tag(l)}.csv"):
        print("missing", tag(l)); continue
    au = pd.read_csv(f"sens_audit_{tag(l)}.csv"); ru = pd.read_csv(f"sens_{tag(l)}.csv")
    n = len(au); t = mtag(l)
    a_, b_ = au.alpha.iloc[0], au.beta.iloc[0]
    sh, gc = au.blind_gapFR, au.groupcal_gapFR
    cfgpos = au.groupby(["data", "model"]).blind_gapFR.mean().gt(0)
    base = ru[(ru.r_true == 1.0) & (ru.b_true == 0.0) & ru.feasible].copy()
    base["ratio"] = base.cal_b_M.clip(lower=1e-3) / base.cal_b_F.clip(lower=1e-3)
    impl = {k: base[base.rule == k].ratio.median() for k in ("opt", "C")}
    arows.append(f"{lab(l)} & {a_:.3f} & {b_:.3f} & {(sh > 0).sum()}/{n} & ${100*sh.mean():+.1f}$ & {cfgpos.sum()}/{len(cfgpos)} & "
                 f"{(gc > sh).sum()}/{n} & {100*au.blind_DF.mean():.1f} & {impl['opt']:.2f} & {impl['C']:.2f}")
    mac.update({f"loss{t}SharedPos": f"{(sh > 0).sum()}/{n}", f"loss{t}SharedGap": f"{100*sh.mean():+.1f}",
                f"loss{t}CfgPos": f"{cfgpos.sum()}/{len(cfgpos)}", f"loss{t}GcWorse": f"{(gc > sh).sum()}/{n}",
                f"loss{t}ImplOpt": f"{impl['opt']:.2f}", f"loss{t}ImplC": f"{impl['C']:.2f}",
                f"loss{t}alpha": f"{a_:.3f}", f"loss{t}beta": f"{b_:.3f}", f"loss{t}DF": f"{100*au.blind_DF.mean():.1f}"})
    f = ru[ru.feasible].set_index(KEY + ["r_true", "b_true"])
    opt = f[f.rule == "opt"]
    o = opt.xs(TRUTH, level=["r_true", "b_true"])
    mac.update({f"loss{t}OptEvF": f"{100*o.evF.mean():.1f}", f"loss{t}OptEvM": f"{100*o.evM.mean():.1f}"})
    for rule, rl in (("C", "C"), ("NH_D", "NH point"), ("NH_RB", "NH $b$-box"), ("NH_RN", "NH $r$-box"), ("P_RB", "parity only, $b$-box"), ("P_RN", "parity only, $r$-box")):
        x = f[f.rule == rule]; oo = opt.reindex(x.index)
        d = x.assign(dF=x.evF - oo.evF, dM=x.evM - oo.evM, rel=(x.cost - oo.cost) / oo.cost)
        xt = d.xs(TRUTH, level=["r_true", "b_true"])
        nfeas = xt.shape[0]
        worse = max(100 * (d.xs(rb, level=["r_true", "b_true"])[["dF", "dM"]].max(axis=1) > .02).mean() for rb in INBOX)
        sep = "\\midrule\n" if (rule == "C" and l != LOSSES[0]) else ""
        rrows.append(f"{sep}{lab(l) if rule == 'C' else ''} & {rl} & {nfeas}/{n} & ${100*xt.dF.mean():+.1f}$ & ${100*xt.dM.mean():+.1f}$ & "
                     f"{100*(xt.evGap.abs() <= .05).mean():.0f} & {100*xt.rel.mean():+.1f} & {100*xt.FA_F.mean():.2f} / {100*xt.FA_M.mean():.2f} & {worse:.0f}")
        rt = rule.replace("_", "")
        mac.update({f"loss{t}{rt}dF": f"{100*xt.dF.mean():+.1f}", f"loss{t}{rt}dM": f"{100*xt.dM.mean():+.1f}",
                    f"loss{t}{rt}rel": f"{100*xt.rel.mean():.1f}", f"loss{t}{rt}within": f"{100*(xt.evGap.abs() <= .05).mean():.0f}",
                    f"loss{t}{rt}FAF": f"{100*xt.FA_F.mean():.2f}", f"loss{t}{rt}worse": f"{worse:.0f}", f"loss{t}{rt}feas": f"{nfeas}/{n}"})

table(f"{OUT}/tab_loss_audit.tex",
      "Loss $(\\lambda_{PN},\\lambda_{NP},\\lambda_B)$ & $\\alpha$ & $\\beta$ & gap $>0$ & mean gap (pp) & cfg.\\ mean $>0$ & B widens & DF (\\%) & $\\tilde\\rho$ opt & $\\tilde\\rho$ C",
      arows, "lrrrrrrrrr",
      "Post-hoc loss-matrix sensitivity: audit and implied loss (confirmatory splits, 180 runs per loss).", "tab:loss-audit",
      "Not part of the analysis plan. Gap: FR gap of the shared rule (A), protected minus reference. cfg.\\ mean $>0$: configuration--model cells (out of 32) "
      "with a positive mean gap. B widens: runs in which group calibration enlarges the gap. DF: deferral rate of the shared rule. "
      "$\\tilde\\rho$: median implied FR-cost ratio on the calibrated scale (Section~\\ref{sec:implied}). First row: the loss used everywhere else in the paper.")
table(f"{OUT}/tab_loss_rules.tex",
      "Loss & Rule & feasible & $\\Delta$evFR$_P$ & $\\Delta$evFR$_R$ & $\\le$5pp (\\%) & extra cost (\\%) & FA P/R (\\%) & group $>$2pp worse (\\%, max)",
      rrows, "llrrrrrrr",
      "Post-hoc loss-matrix sensitivity: rules under a reviewer with $r=0.9$, $b=0.05$ (confirmatory splits, $\\delta=1$\\,pp).", "tab:loss-rules",
      "Not part of the analysis plan. Changes are relative to the cost-optimal group rule of the same loss on the same run. Last column: the largest share of runs, "
      "over the reviewer grid $r\\in\\{0.6,0.8,0.9\\}$, $b\\in\\{0,0.05,0.1\\}$, in which a group is more than 2\\,pp worse off. "
      "Parity-only rules impose robust eventual parity without the no-harm constraint (as in \\ref{app:levelling}).")
# ranges across the five losses (used in the text so that no number is typed by hand)
T = [mtag(l) for l in LOSSES]
num = lambda k: float(mac[k].replace("+", ""))
mac.update(lossImplOptLo=f"{min(num(f'loss{t}ImplOpt') for t in T):.2f}", lossImplOptHi=f"{max(num(f'loss{t}ImplOpt') for t in T):.2f}",
           lossImplCLo=f"{min(num(f'loss{t}ImplC') for t in T):.2f}", lossImplCHi=f"{max(num(f'loss{t}ImplC') for t in T):.2f}",
           lossNHwithinMin=f"{min(num(f'loss{t}{r}within') for t in T for r in ('NHD', 'NHRB', 'NHRN')):.0f}",
           lossNHdMmaxabs=f"{max(abs(num(f'loss{t}{r}dM')) for t in T for r in ('NHD', 'NHRB', 'NHRN')):.1f}",
           lossSharedPosMin=min((mac[f"loss{t}SharedPos"] for t in T), key=lambda s: int(s.split("/")[0])),
           lossGcWorseMin=min((mac[f"loss{t}GcWorse"] for t in T), key=lambda s: int(s.split("/")[0])))
with open(f"{OUT}/numbers_loss.tex", "w") as fh:
    fh.write("%% GENERATED by sens_analyse.py -- do not edit\n")
    for k, v in mac.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print("\n".join(arows)); print("\n".join(rrows))
